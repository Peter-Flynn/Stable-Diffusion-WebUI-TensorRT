import atexit
import contextlib
import ctypes
import math
import mmap
import os
import sys
import time
import weakref
from collections import deque

import tensorrt as trt
import torch

from . import gpu, staging
from .. import common
from ..build import quant
from ..common import gib, logger

# The refitter prepares host weights on one CPU thread by default and scans every weight for NaN/Inf. Weights come from
# PyTorch tensors and each pass checks the engine's first output for NaN/Inf, so the scan is skipped.
REFITTER_SETTINGS = {"max_threads": os.cpu_count() or 1, "weights_validation": False}
_unsettable = set()
# TRT_EXTENSION_PROFILE=1: per-layer GPU times from TensorRT's profiler, logged after each sampling pass, decode and
# encode. Every engine run then waits for the GPU, so everything is slower.
PROFILE = os.environ.get("TRT_EXTENSION_PROFILE", "").lower() in ("1", "true", "yes")
CUDA_GRAPH = os.environ.get("TRT_EXTENSION_CUDA_GRAPH", "1").lower() not in ("0", "false", "no")
ASYNC_REFIT = os.environ.get("TRT_EXTENSION_ASYNC_REFIT", "1").lower() not in ("0", "false", "no")
DMA_REFIT = os.environ.get("TRT_EXTENSION_DMA_REFIT", "1").lower() not in ("0", "false", "no")
_layer_times = {}


def _bg_cuda_busy() -> bool:
    root = __package__.split(".", 1)[0] if __package__ else ""
    vr = sys.modules.get(f"{root}.vae.run") if root else None
    fn = getattr(vr, "is_warming", None)
    return bool(fn()) if fn is not None else False

_TRT_INT8 = getattr(trt.DataType, "INT8", None)
_TRT_FP8 = getattr(trt.DataType, "FP8", None)
_TRT_INT4 = getattr(trt.DataType, "INT4", None)
_TRT_FP4 = getattr(trt.DataType, "FP4", None)
_TRT_E8M0 = getattr(trt.DataType, "E8M0", None)
_TRT_UINT8 = getattr(trt.DataType, "UINT8", None)

_DTYPES = {
    trt.DataType.FLOAT: torch.float32,
    trt.DataType.HALF: torch.float16,
    trt.DataType.BF16: torch.bfloat16,
    trt.DataType.INT32: torch.int32,
    trt.DataType.INT64: torch.int64,
    trt.DataType.BOOL: torch.bool,
}
for _trt_dt, _torch_dt in (
    (_TRT_INT8, torch.int8),
    (_TRT_FP8, torch.float8_e4m3fn),
    (_TRT_UINT8, torch.uint8),
    (_TRT_E8M0, torch.uint8),
):
    if _trt_dt is not None:
        _DTYPES[_trt_dt] = _torch_dt


def torch_dtype(dtype):
    if dtype not in _DTYPES:
        raise TypeError(f"Unsupported TensorRT dtype {dtype}")
    return _DTYPES[dtype]


def _is_packed_4bit(trt_dtype) -> bool:
    return trt_dtype is not None and trt_dtype in (_TRT_INT4, _TRT_FP4)


_QUANT_KINDS = {_TRT_INT8: quant.INT8, _TRT_INT4: quant.INT4, _TRT_FP4: quant.FP4}


def _quant_kind(trt_dtype, scale_dtype=None):
    if trt_dtype is None:
        return None
    if trt_dtype == _TRT_FP8:
        return quant.MXFP8 if scale_dtype is not None and scale_dtype in (_TRT_E8M0, _TRT_UINT8) else quant.FP8
    return _QUANT_KINDS.get(trt_dtype)


def _proto_nbytes(proto) -> int:
    return (int(proto.size) + 1) // 2 if _is_packed_4bit(proto.dtype) else int(proto.size) * torch_dtype(proto.dtype).itemsize


class Logger(trt.ILogger):
    def __init__(self):
        trt.ILogger.__init__(self)
        self.errors = []
        self.messages = deque(maxlen=50)

    def clear(self):
        self.errors.clear()
        self.messages.clear()

    def log(self, severity, msg):
        if severity == trt.ILogger.Severity.VERBOSE:
            return
        self.messages.append(msg)
        if int(severity) <= int(trt.ILogger.Severity.ERROR):
            self.errors.append(msg)
        logger.debug(f"Runtime {severity.name.lower()}: {msg}")

    @property
    def out_of_memory(self) -> bool:
        return any("OutOfMemory" in m for m in self.messages)


LOGGER = Logger()


class RefitFailed(RuntimeError):
    pass


def is_oom(error, failures_before: int = None, *, failed: bool = False) -> bool:
    return (
        isinstance(error, torch.cuda.OutOfMemoryError)
        or failed
        or (failures_before is not None and gpu.failures() != failures_before)
        or LOGGER.out_of_memory
    )


_runtime = None
_set_aside = []  # runtimes replaced after an allocator failure, kept alive: engines may still belong to them


class _LayerTimes(trt.IProfiler):
    def __init__(self, plan_path: str):
        trt.IProfiler.__init__(self)
        self.times = _layer_times.setdefault(plan_path, {})

    def report_layer_time(self, layer_name, ms):
        self.times[layer_name] = self.times.get(layer_name, 0.0) + ms


def profile_report(where: str, top: int = 12):
    if not PROFILE:
        return
    for plan, times in sorted(_layer_times.items(), key=lambda kv: -sum(kv[1].values())):
        total = sum(times.values())
        if not total:
            continue
        longest = sorted(times.items(), key=lambda kv: -kv[1])[:top]
        logger.info(
            f"Layer times of {os.path.basename(plan)} for the {where}: {total:.1f} ms in {len(times)} layers. The slowest:\n"
            + "\n".join(f"    {ms:8.1f} ms  {name}" for name, ms in longest)
        )
        times.clear()


def runtime():
    global _runtime
    if _runtime is None:
        _runtime = trt.Runtime(LOGGER)
        gpu.attach(_runtime)  # must happen before the first deserialize
    return _runtime


def _deserialize(plan, owner):
    global _runtime
    before = gpu.failures()
    had_live = gpu.ledger(owner) > 0 or any(e.loaded for e in Engine.instances)
    with gpu.owner(owner):
        engine = runtime().deserialize_cuda_engine(plan)
    if engine is not None or LOGGER.out_of_memory or had_live or not gpu.suspect(before, owner):
        return engine
    own = trt.Runtime(LOGGER)
    engine = own.deserialize_cuda_engine(plan)
    if engine is not None:
        _set_aside.append(_runtime)
        _runtime = own
        gpu.retire()
        logger.warning("An engine wouldn't load with PyTorch's allocator, so TensorRT manages its own VRAM from now on.")
    return engine


def own_allocator(failures_before: int, owner, error) -> bool:
    global _runtime
    if any(e.loaded for e in Engine.instances) or not gpu.suspect(failures_before, owner):
        return False
    _set_aside.append(_runtime)
    with common.on_device():
        _runtime = trt.Runtime(LOGGER)
    gpu.retire()
    logger.warning(f"Loading the {owner} failed with PyTorch's allocator ({error}), so TensorRT manages its own VRAM from now on. Trying again.")
    return True


# Engines free through PyTorch's allocator, which must happen before interpreter shutdown tears it down.
@atexit.register
def _unload_all():
    for engine in list(Engine.instances):
        try:
            engine.unload()
        except Exception:
            pass


def other_tensorrt(maps="/proc/self/maps") -> str:
    if os.name == "nt":  # Windows binds each DLL to the libraries it names, so this can't happen
        return ""
    major = int(trt.__version__.split(".")[0])
    try:
        version = ctypes.CDLL(None).getInferLibVersion()
    except (AttributeError, OSError):
        return ""
    if version // 10000 == major:
        return ""
    try:
        with open(maps) as f:
            paths = sorted({line.split()[-1] for line in f if "/libnvinfer.so." in line and not line.rstrip().endswith(f"libnvinfer.so.{major}")})
    except OSError:
        paths = []
    where = f" ({', '.join(paths)})" if paths else ""
    return (
        f"TensorRT {version // 10000}.{version // 100 % 100}{where} is loaded process-wide, likely by another extension, "
        f"and may be answering in place of TensorRT {trt.__version__}. This extension's preload.py loads its own "
        "TensorRT first to prevent that, but something loaded the other one even earlier."
    )


class Arena:
    # Activation memory shared by engines that never run at once (an engine and its Speed Hacks partner). It only
    # grows until released. `version` changes on every reallocation; an engine whose bound_version differs rebinds.
    instances = weakref.WeakSet()

    def __init__(self):
        self.memory, self.version = None, 0
        Arena.instances.add(self)

    def get(self, size: int):
        if self.memory is None or self.memory.numel() < size:
            dev = common.device()
            self.release()  # bumps the version even if the allocation below fails, so nothing stays bound to freed memory
            try:
                self.memory = torch.empty(max(size, 1), dtype=torch.uint8, device=dev)
            except torch.cuda.OutOfMemoryError:
                if not common.pooled():
                    raise
                common.trim()  # PyTorch's freed blocks may be unusable for this size until returned to the driver
                self.memory = torch.empty(max(size, 1), dtype=torch.uint8, device=dev)
            self.version += 1
        return self.memory

    def release(self):
        if self.memory is not None:
            for e in list(Engine.instances):
                if e.arena is self:
                    e._drop_graph()
            self.memory = None
            self.version += 1


_weight_names_cache = {}  # plan_path -> ((ino, mtime_ns, size), tuple[str, ...])
_WEIGHT_NAMES_CACHE_MAX = 256


_GRAPH_ALIGN = 256


def _align_graph(nbytes: int) -> int:
    return (nbytes + _GRAPH_ALIGN - 1) & ~(_GRAPH_ALIGN - 1)


class _GraphEntry:
    __slots__ = ("graph", "sin", "sout", "out_shapes", "static_zeros", "streams")

    def __init__(self, graph, sin: dict, sout: dict, out_shapes: dict, static_zeros: frozenset, streams: set):
        self.graph = graph
        self.sin = sin
        self.sout = sout
        self.out_shapes = out_shapes
        self.static_zeros = static_zeros
        self.streams = streams


class Engine:
    instances = weakref.WeakSet()
    MAX_GRAPHS = 8

    def __init__(self, plan_path: str, arena: Arena = None, owner=None, *, use_cuda_graph: bool = False):
        self.plan_path = plan_path
        self.arena = arena or Arena()
        self.owner = owner
        self.use_cuda_graph = bool(use_cuda_graph)
        self.engine = self.context = self._refitter = None
        self.extra = 0  # VRAM TensorRT took after load (context creation, first run), added to the owner's gpu._held
        self.weight_names = ()
        self._inputs = ()
        self._outputs = ()
        self._is_twin = False
        self._alt = None
        self._last_evicted_key = None
        self._calls_on_key = 0
        self._graphs = {}
        self._graphs_arena_version = None
        self._graph_io_slab = None
        self._graph_zero_slab = None
        self._graph_seen = set()
        self._graph_failed = set()
        self._bound_ptrs = {}
        self._zero_buf = None
        self._active_key = None
        self._ctx_warm_key = None
        self._reset_context_state()
        Engine.instances.add(self)

    @property
    def _graph(self):
        return next(reversed(self._graphs.values())).graph if self._graphs else None

    def _drop_graph(self):
        self._graphs.clear()
        self._graphs_arena_version = None
        self._graph_io_slab = None
        self._graph_zero_slab = None
        self._bound_ptrs.clear()

    @property
    def total_extra(self) -> int:
        return self.extra + (self._alt.extra if self._alt is not None else 0)

    def _drop_alt(self):
        alt, self._alt = self._alt, None
        if alt is not None:
            alt.unload()

    def _teardown_native(self):
        if self._alt is not None or self.context is not None or self._refitter is not None or self.engine is not None:
            dev = common.device()
            with common.on_device(dev), gpu.owner(self.owner), gpu.synced_free(dev):
                self._drop_alt()
                self.context = None  # before the engine it belongs to
                self._profiler = None
                self._refitter = None  # py::keep_alive pins self.engine
                self.engine = None
        if self.extra:
            gpu.unloaded(self.owner, self.extra)
            self.extra = 0

    def _reset_context_state(self):
        self._drop_graph()
        self._graph_seen.clear()
        self.profile = None
        self.shapes = {}
        self._out_shapes = {}
        self.memory_bound = False
        self.bound_version = None
        self.size = None
        self.size_is_most = False  # TensorRT gave no figure for these shapes: `size` is the profile's maximum
        self.ran = False
        self._active_key = None
        self._ctx_warm_key = None

    # Another execution context on the same engine and weights so callers alternating shapes avoid thrashing one context.
    def twin(self):
        other = Engine(self.plan_path, self.arena, self.owner, use_cuda_graph=self.use_cuda_graph)
        other._is_twin = True
        other.engine, other.weight_names = self.engine, self.weight_names
        other._inputs, other._outputs = self._inputs, self._outputs
        return other

    @property
    def loaded(self) -> bool:
        return self.engine is not None

    def refitter(self):
        # Under native allocation, one IRefitter serves the engine's lifetime with every weight unset after each refit
        # (TensorRT re-reads weights still set), saving ~200-250 ms of construction/teardown per SDXL refit. Under
        # PyTorch's cudaMallocAsync, a live IRefitter keeps per-weight streams that stall device synchronizes, so keep it per-refit.
        if self._refitter is not None:
            return self._refitter
        r = trt.Refitter(self.engine, LOGGER)
        for setting, value in REFITTER_SETTINGS.items():
            try:
                setattr(r, setting, value)
            except (AttributeError, TypeError) as e:
                if setting not in _unsettable:
                    _unsettable.add(setting)
                    logger.debug(f"Couldn't set the refitter's {setting}: {e}")
        if gpu.backend() != "cudaMallocAsync":
            self._refitter = r
        return r

    def load(self, serialized=None) -> float:
        start = time.perf_counter()
        self._drop_graph()
        self._teardown_native()
        LOGGER.clear()
        with contextlib.ExitStack() as stack:
            plan = serialized
            if plan is None:
                f = stack.enter_context(open(self.plan_path, "rb"))
                try:
                    mm = stack.enter_context(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
                    if hasattr(mm, "madvise") and hasattr(mmap, "MADV_SEQUENTIAL"):
                        with contextlib.suppress(OSError):
                            mm.madvise(mmap.MADV_SEQUENTIAL)
                    plan = mm
                except (OSError, ValueError):
                    plan = f.read()
            with common.on_device():
                self.engine = _deserialize(plan, self.owner)
        with common.on_device():
            if self.engine is None:
                said = LOGGER.errors[-1] if LOGGER.errors else "no reason given"
                other = "" if LOGGER.out_of_memory else other_tensorrt()
                what = os.path.basename(self.plan_path) + ("" if serialized is None else " as kept in RAM")
                raise RuntimeError(f"TensorRT {trt.__version__} couldn't load {what}: {said}" + (f" {other}" if other else ""))
            inputs, outputs = [], []
            for i in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(i)
                is_input = self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
                dtype = torch_dtype(self.engine.get_tensor_dtype(name))
                (inputs if is_input else outputs).append((name, dtype))
            self._inputs, self._outputs = tuple(inputs), tuple(outputs)
            version = common.file_stat(self.plan_path)
            cached = _weight_names_cache.get(self.plan_path) if version is not None else None
            if cached is not None and cached[0] == version:
                self.weight_names = list(cached[1])
            else:
                with gpu.owner(self.owner):
                    self.weight_names = list(self.refitter().get_all_weights())
                if version is not None:
                    _weight_names_cache.pop(self.plan_path, None)
                    while len(_weight_names_cache) >= _WEIGHT_NAMES_CACHE_MAX:
                        _weight_names_cache.pop(next(iter(_weight_names_cache)))
                    _weight_names_cache[self.plan_path] = (version, tuple(self.weight_names))
        self._last_evicted_key = None
        self._calls_on_key = 0
        self._graph_failed.clear()
        self._reset_context_state()
        return time.perf_counter() - start

    @contextlib.contextmanager
    def _taking(self, what: str = None):
        # Inside gpu.loading for this owner, the load's own accounting already counts what's allocated here.
        if gpu.counting(self.owner):
            with gpu.owner(self.owner):
                yield
            return
        before = gpu.ledger(self.owner)
        try:
            with gpu.owner(self.owner):
                yield
        finally:
            more = gpu.ledger(self.owner) - before
            if more > 0:
                self.extra += more
                gpu.grew(self.owner, more)
                if what and more >= 16 * 2**20:
                    logger.debug(f"{os.path.basename(self.plan_path)} took {gib(more)} more VRAM {what}.")
            elif more < 0 and self.extra:
                freed = min(self.extra, -more)
                self.extra -= freed
                gpu.unloaded(self.owner, freed)

    def _context(self):
        if self.context is None:
            LOGGER.clear()
            err = None
            try:
                with common.on_device(), self._taking():
                    self.context = self.engine.create_execution_context(trt.ExecutionContextAllocationStrategy.USER_MANAGED)
            except torch.cuda.OutOfMemoryError:
                self.context = None
                raise
            except Exception as e:
                self.context = None
                err = e
            if self.context is None:
                said = f": {LOGGER.errors[-1]}" if LOGGER.errors else (f": {err}" if err is not None else "")
                raise RuntimeError(f"Could not create a TensorRT execution context{said}") from err
            if PROFILE:
                try:
                    self._profiler = _LayerTimes(self.plan_path)  # TensorRT doesn't keep the Python object alive
                    self.context.profiler = self._profiler
                    self.context.enqueue_emits_profile = False  # report_to_profiler() after the GPU finishes instead
                except Exception as e:
                    logger.warning(f"Couldn't profile {os.path.basename(self.plan_path)}: {e}")
            self._reset_context_state()
        return self.context

    def _drop_context(self):
        # TensorRT 11 keeps stale dynamic-resize state in live IExecutionContexts across refit_cuda_engine(), causing
        # execute_async_v3() to allocate max-profile scratch on every call (+11.9 GiB on SDXL VAE post, +1.1 GiB on UNet).
        self._drop_alt()
        self._drop_graph()
        self._last_evicted_key = None
        self._calls_on_key = 0
        if self.context is not None:
            dev = common.device()
            with common.on_device(dev), gpu.owner(self.owner), gpu.synced_free(dev):
                before = gpu.ledger(self.owner)
                self.context = None
                self._profiler = None
                freed = min(self.extra, max(0, before - gpu.ledger(self.owner)))
                if freed:
                    self.extra -= freed
                    gpu.unloaded(self.owner, freed)
            self._reset_context_state()

    def unload(self):
        self._drop_graph()
        self._last_evicted_key = None
        self._calls_on_key = 0
        self._graph_failed.clear()
        self._teardown_native()
        self._reset_context_state()
        self._zero_buf = None
        if not self._is_twin:
            self.arena.release()

    def serialize(self):
        with common.on_device():
            config = self.engine.create_serialization_config()
            config.clear_flag(trt.SerializationFlag.EXCLUDE_WEIGHTS)  # inherited from the weight-stripped plan
            config.set_flag(trt.SerializationFlag.INCLUDE_REFIT)  # without it, the reloaded engine can never be refitted again
            LOGGER.clear()
            with gpu.owner(self.owner):
                serialized = self.engine.serialize_with_config(config)
        if serialized is None:
            raise RuntimeError("TensorRT could not serialize the engine" + (f": {LOGGER.errors[-1]}" if LOGGER.errors else ""))
        return serialized

    # Under --cuda-malloc, ~Refitter() scales super-linearly with weights per instance while each chunk pays fixed
    # sync overhead; 600 balances both on SDXL FP16 (1,470 weights, 3 chunks) and FP8 (2,733 weights, 5 chunks).
    ASYNC_REFIT_CHUNK = 600

    def refit(self, names, tensor_for) -> float:
        names = list(names)
        if not names:
            return 0.0
        return _RefitSession(self, names, tensor_for).run()

    def _set_shapes(self, profile: int, shapes: dict, stream: int):
        self._context()
        if profile != self.profile:
            self._drop_graph()
            self.profile, self.shapes, self._out_shapes, self.memory_bound, self.size = None, {}, {}, False, None
            self._active_key = self._ctx_warm_key = None
            if not self.context.set_optimization_profile_async(profile, stream):
                raise RuntimeError(f"Could not select optimization profile {profile}")
            self.profile = profile
        for name, shape in shapes.items():
            if self.shapes.get(name) != shape:
                self.shapes.pop(name, None)
                self._out_shapes.clear()
                self.memory_bound, self.size = False, None
                self._active_key = self._ctx_warm_key = None
                if not self.context.set_input_shape(name, shape):
                    raise RuntimeError(f"Input {name} {shape} is outside profile {profile}")
                self.shapes[name] = shape

    def activation_bytes(self) -> int:
        if self.size is None:
            size = int(self.context.update_device_memory_size_for_shapes())
            self.size_is_most = size <= 0
            self.size = size if size > 0 else int(self.engine.get_device_memory_size_for_profile_v2(self.profile))
        return self.size

    def estimate_activation_bytes(self, profile: int, shapes: dict, stream: int) -> int:
        dev = common.device()
        with common.on_device(dev), _non_default_stream(dev, stream) as run_stream:
            self._set_shapes(profile, shapes, run_stream)
            return self.activation_bytes()

    def io_bytes(self) -> dict:
        return {name: math.prod(self.context.get_tensor_shape(name)) * dtype.itemsize for name, dtype in (*self._inputs, *self._outputs)}

    @staticmethod
    def _alloc_output(name: str, dtype: torch.dtype, shape: tuple, dev, into):
        given = into.get(name) if into is not None else None
        if given is not None and tuple(given.shape) == shape and given.dtype == dtype and given.device == dev and given.is_contiguous():
            return given
        return torch.empty(shape, dtype=dtype, device=dev)

    def _record_streams(self, streams, tensors):
        for s_obj in streams:
            for t in tensors:
                if t is not None and t.is_cuda:
                    t.record_stream(s_obj)

    def _record_graph_streams(self, streams, seen: set):
        fresh = []
        for s_obj in streams:
            sid = int(s_obj.cuda_stream)
            if sid not in seen:
                seen.add(sid)
                fresh.append(s_obj)
        if fresh:
            self._record_streams(fresh, (self._graph_io_slab, self._graph_zero_slab, self._zero_buf, self.arena.memory))

    def _copy_graph_outputs(self, entry: _GraphEntry, dev, into):
        outputs = {}
        out_shapes, sout = entry.out_shapes, entry.sout
        for name, dtype in self._outputs:
            t = outputs[name] = self._alloc_output(name, dtype, out_shapes[name], dev, into)
            if t.numel():
                t.copy_(sout[name])
        return outputs

    def _tensor_ptr(self, t: torch.Tensor, dev) -> int:
        # PyTorch returns data_ptr() == 0 for 0-element tensors, which TensorRT 11 rejects in set_tensor_address.
        ptr = t.data_ptr()
        if ptr:
            return ptr
        buf = self._zero_buf
        if buf is None or buf.device != dev:
            buf = self._zero_buf = torch.empty((16,), dtype=torch.uint8, device=dev)
        return buf.data_ptr()

    def _can_graph(self, shapes: dict, skey, stream: int, dev) -> bool:
        has_ref_kv = "ref_kv" in shapes and len(shapes["ref_kv"]) >= 4 and shapes["ref_kv"][3] > 0
        return (
            self.use_cuda_graph
            and CUDA_GRAPH
            and not PROFILE
            and not has_ref_kv
            and dev.type == "cuda"
            and skey not in self._graph_failed
            and (stream == 0 or torch.cuda.current_stream(dev).cuda_stream == stream)
        )

    def _try_capture_graph(self, feed: dict, shapes: dict, skey, stream: int, into, dev, *, need_warmup: bool = False):
        ctx = self.context
        out_shapes = self._out_shapes
        for name, _ in self._outputs:
            if name not in out_shapes:
                out_shapes[name] = tuple(ctx.get_tensor_shape(name))
        static_zeros = frozenset(name for name, _ in self._inputs if getattr(feed[name], "_trt_static_zero", False))
        z_max = max((math.prod(shapes[n]) * dt.itemsize for n, dt in self._inputs if n in static_zeros), default=0)
        io_need = 0
        for name, dt in self._inputs:
            if name not in static_zeros:
                nb = math.prod(shapes[name]) * dt.itemsize
                if nb:
                    io_need += _align_graph(nb)
        for name, dt in self._outputs:
            nb = math.prod(out_shapes[name]) * dt.itemsize
            if nb:
                io_need += _align_graph(nb)
        if self._graphs and self._graphs_arena_version != self.arena.version:
            self._drop_graph()
        old_io = self._graph_io_slab.numel() if self._graph_io_slab is not None else 0
        old_z = self._graph_zero_slab.numel() if self._graph_zero_slab is not None else 0
        grow_io = io_need > old_io
        grow_z = z_max > old_z
        # Size slabs above small-tile needs (e.g. SWG tiles before full-frame + ~29 MiB SDXL deep output) so later
        # larger shapes don't force a slab reallocation that invalidates earlier cached graphs.
        hint_io = max(io_need, 32 << 20) if grow_io and io_need > 0 else io_need
        hint_z = z_max
        if grow_z and static_zeros:
            z_stor = max((feed[n].untyped_storage().nbytes() for n in static_zeros), default=0)
            hint_z = max(z_max, min(z_stor, 64 << 20))
        new_io = max(old_io, hint_io)
        new_z = max(old_z, hint_z)
        try:
            avail = common.free(dev, trim=False)
            min_need = (max(old_io, io_need) + max(old_z, z_max) - old_io - old_z if (grow_io or grow_z) else 0) + (128 << 20)
            if avail < min_need and common.pooled():
                common.trim()
                avail = common.free(dev, trim=False)
            if grow_io or grow_z:
                if avail + old_io + old_z < new_io + new_z + (128 << 20):
                    new_io, new_z = max(old_io, io_need), max(old_z, z_max)
                    if avail + old_io + old_z < new_io + new_z + (128 << 20):
                        return None
            elif avail < (128 << 20):
                return None
        except Exception:
            return None
        sin = sout = g = None
        try:
            caller_s = torch.cuda.current_stream(dev)
            # Graphs on one Engine run sequentially, so all cached shapes share one aligned I/O slab and one zero slab.
            # Cached slabs and views must not be inference tensors; inference_mode(False) keeps them writable under no_grad().
            with torch.inference_mode(False), torch.no_grad():
                if grow_io or grow_z:
                    self._graphs.clear()
                    if grow_io:
                        self._graph_io_slab = None
                    if grow_z:
                        self._graph_zero_slab = None
                    for trimmed in (False, True):
                        try:
                            if grow_io and self._graph_io_slab is None:
                                self._graph_io_slab = torch.empty((new_io,), dtype=torch.uint8, device=dev)
                            if grow_z and self._graph_zero_slab is None:
                                self._graph_zero_slab = torch.zeros((new_z,), dtype=torch.uint8, device=dev)
                            break
                        except torch.cuda.OutOfMemoryError:
                            if trimmed or not common.pooled():
                                raise
                            common.trim()
                io_slab = self._graph_io_slab
                zslab = self._graph_zero_slab
                sin, sout, off = {}, {}, 0
                for name, dtype in self._inputs:
                    nbytes = math.prod(shapes[name]) * dtype.itemsize
                    if not nbytes:
                        sin[name] = torch.empty(shapes[name], dtype=dtype, device=dev)
                    elif name in static_zeros and zslab is not None:
                        sin[name] = zslab[:nbytes].view(dtype).view(shapes[name])
                    else:
                        sin[name] = io_slab[off : off + nbytes].view(dtype).view(shapes[name])
                        off += _align_graph(nbytes)
                for name, dtype in self._outputs:
                    nbytes = math.prod(out_shapes[name]) * dtype.itemsize
                    if not nbytes:
                        sout[name] = torch.empty(out_shapes[name], dtype=dtype, device=dev)
                    else:
                        sout[name] = io_slab[off : off + nbytes].view(dtype).view(out_shapes[name])
                        off += _align_graph(nbytes)
            for name, _ in self._inputs:
                if sin[name].numel() and name not in static_zeros:
                    sin[name].copy_(feed[name])
                ptr = self._tensor_ptr(sin[name], dev)
                ctx.set_tensor_address(name, ptr)
                self._bound_ptrs[name] = ptr
            for name, _ in self._outputs:
                ptr = self._tensor_ptr(sout[name], dev)
                ctx.set_tensor_address(name, ptr)
                self._bound_ptrs[name] = ptr
            LOGGER.clear()
            g = torch.cuda.CUDAGraph()
            streams = set()
            with _non_default_stream(dev, stream) as run_stream:
                exec_s = torch.cuda.current_stream(dev)
                self._record_graph_streams((caller_s, exec_s), streams)
                if need_warmup:
                    # After set_input_shape() on dynamic engines, TRT 11.5 Myelin calls cuStreamSynchronize() on the
                    # first execute_async_v3(). Running that once outside capture warms Myelin and populates sout directly.
                    if not ctx.execute_async_v3(run_stream):
                        raise RuntimeError(LOGGER.errors[-1] if LOGGER.errors else "execute_async_v3 returned False during graph warmup")
                    self._ctx_warm_key = skey
                capturing = False
                try:
                    g.capture_begin(capture_error_mode="thread_local")
                    capturing = True
                    ran = ctx.execute_async_v3(run_stream)
                finally:
                    if capturing:
                        g.capture_end()
                if not ran:
                    raise RuntimeError(LOGGER.errors[-1] if LOGGER.errors else "execute_async_v3 returned False during capture")
                if not need_warmup:
                    g.replay()
            if len(self._graphs) >= self.MAX_GRAPHS and skey not in self._graphs:
                self._graphs.pop(next(iter(self._graphs)))
            entry = _GraphEntry(g, sin, sout, dict(out_shapes), static_zeros, streams)
            self._graphs[skey] = entry
            self._graphs_arena_version = self.arena.version
            return self._copy_graph_outputs(entry, dev, into)
        except Exception as e:
            g = sin = sout = None
            gpu.clear_cuda_error(dev)
            if len(self._graph_failed) >= 16:
                self._graph_failed.clear()
            self._graph_failed.add(skey)
            if grow_io or grow_z or not self._graphs:
                self._drop_graph()
            logger.debug(f"CUDA graph capture skipped for {os.path.basename(self.plan_path)} ({e}); using eager execution.")
            return None

    def _infer_prepared(self, feed: dict, shapes: dict, skey, profile: int, stream: int, into, dev, *, can_graph: bool = None) -> dict:
        if can_graph is None:
            can_graph = self._can_graph(shapes, skey, stream, dev)
        if can_graph and self._graphs and self._graphs_arena_version == self.arena.version and self.arena.memory is not None:
            entry = self._graphs.get(skey)
            if entry is not None:
                if len(self._graphs) > 1:
                    self._graphs[skey] = self._graphs.pop(skey)
                caller_s = torch.cuda.current_stream(dev)
                sz, sin = entry.static_zeros, entry.sin
                for name, _ in self._inputs:
                    if name not in sz and feed[name].numel():
                        sin[name].copy_(feed[name])
                with _non_default_stream(dev, stream):
                    exec_s = torch.cuda.current_stream(dev)
                    if int(caller_s.cuda_stream) not in entry.streams or int(exec_s.cuda_stream) not in entry.streams:
                        self._record_graph_streams((caller_s, exec_s), entry.streams)
                    entry.graph.replay()
                return self._copy_graph_outputs(entry, dev, into)

        # Context creation and optimization-profile switches run on the execution stream; arena/output allocations
        # then run on PyTorch's current stream before the ready event so cudaMallocAsync orders them ahead of side.
        if self.context is None or profile != self.profile:
            with _non_default_stream(dev, stream) as run_stream:
                self._set_shapes(profile, shapes, run_stream)
        else:
            self._set_shapes(profile, shapes, stream)
        if not self.memory_bound or self.bound_version != self.arena.version or self.arena.memory is None:
            memory = self.arena.get(self.activation_bytes())
            self.context.set_device_memory(memory.data_ptr(), memory.numel())
            self.memory_bound, self.bound_version = True, self.arena.version
        self._active_key = skey
        if self._graphs and self._graphs_arena_version != self.arena.version:
            self._drop_graph()

        if can_graph and self.ran and skey in self._graph_seen and not _bg_cuda_busy():
            captured = self._try_capture_graph(feed, shapes, skey, stream, into, dev, need_warmup=(self._ctx_warm_key != skey))
            if captured is not None:
                return captured

        ctx = self.context
        bound = self._bound_ptrs
        for name, _ in self._inputs:
            ptr = self._tensor_ptr(feed[name], dev)
            if bound.get(name) != ptr:
                ctx.set_tensor_address(name, ptr)
                bound[name] = ptr
        outputs = {}
        out_shapes = self._out_shapes
        for name, dtype in self._outputs:
            shape = out_shapes.get(name)
            if shape is None:
                shape = out_shapes[name] = tuple(ctx.get_tensor_shape(name))
            t = outputs[name] = self._alloc_output(name, dtype, shape, dev, into)
            ptr = self._tensor_ptr(t, dev)
            if bound.get(name) != ptr:
                ctx.set_tensor_address(name, ptr)
                bound[name] = ptr
        if not stream and dev.type == "cuda":
            side = _exec_entry(dev)[0]
            self._record_streams((side,), (*(feed[n] for n, _ in self._inputs), *outputs.values(), self._zero_buf, self.arena.memory))
        LOGGER.clear()
        with _non_default_stream(dev, stream) as run_stream, (
            contextlib.nullcontext() if self.ran else self._taking("as it first ran")
        ):
            ran = ctx.execute_async_v3(run_stream)
        if not ran:
            raise RuntimeError("TensorRT inference failed" + (f": {LOGGER.errors[-1]}" if LOGGER.errors else ""))
        self._ctx_warm_key = skey
        if not self.ran:
            self.ran = True
            gpu.proven()
        if can_graph:
            if len(self._graph_seen) >= 32:
                self._graph_seen.clear()
            self._graph_seen.add(skey)
        if PROFILE:
            torch.cuda.current_stream(dev).synchronize()
            with contextlib.suppress(Exception):
                ctx.report_to_profiler()
        return outputs

    def infer(self, feed: dict, profile: int, stream: int, into: dict = None) -> dict:
        dev = common.device()
        with common.on_device(dev):
            shapes = {}
            zmask = []
            for name, dtype in self._inputs:
                t = feed[name]
                is_zero = bool(getattr(t, "_trt_static_zero", False))
                if t.dtype != dtype or t.device != dev or not t.is_contiguous():
                    t = feed[name] = t.to(device=dev, dtype=dtype, copy=True, memory_format=torch.contiguous_format)
                    if is_zero:
                        t._trt_static_zero = True
                if is_zero:
                    zmask.append(name)
                shapes[name] = tuple(t.shape)
            shapes_key = tuple((name, shapes[name]) for name, _ in self._inputs)
            skey = (profile, shapes_key, tuple(zmask)) if zmask else (profile, shapes_key)
            can_graph = self._can_graph(shapes, skey, stream, dev)

            # Captured multi-shape graphs run directly on this Engine; only use the lazy twin IExecutionContext for
            # alternating shapes that cannot use CUDA graphs (e.g. MOSS ref_kv, PROFILE=1, CUDA_GRAPH=0).
            if not self._is_twin and self.context is not None and self.ran and not can_graph:
                if skey == self._active_key:
                    self._calls_on_key += 1
                else:
                    alternating = skey == self._last_evicted_key and self._calls_on_key <= 4
                    if self._alt is not None and (self._alt._active_key == skey or alternating):
                        failures = gpu.failures()
                        try:
                            return self._alt._infer_prepared(feed, shapes, skey, profile, stream, into, dev, can_graph=False)
                        except Exception as e:
                            if not is_oom(e, failures):
                                raise
                            common.clear_traceback(e)
                            self._drop_alt()
                    elif alternating and self._alt is None:
                        has_room = False
                        with contextlib.suppress(Exception):
                            has_room = common.free(dev, at_least=256 << 20) >= (256 << 20)
                        if has_room:
                            alt = self.twin()
                            try:
                                out = alt._infer_prepared(feed, shapes, skey, profile, stream, into, dev, can_graph=False)
                                self._alt = alt
                                return out
                            except Exception:
                                alt.unload()
                    self._last_evicted_key = self._active_key
                    self._calls_on_key = 1

            return self._infer_prepared(feed, shapes, skey, profile, stream, into, dev, can_graph=can_graph)

    def release_activations(self):
        if self._alt is not None:
            self._alt.memory_bound = False
        self._last_evicted_key = None
        self._calls_on_key = 0
        self.arena.release()
        self.memory_bound = False


class _RefitSession:
    BATCH_LIMIT = 32 * 2**20  # bounds extra VRAM when spilling GPU weights to HOST on tight VRAM

    def __init__(self, engine: Engine, names: list, tensor_for):
        self.engine = engine
        self.tensor_for = tensor_for
        self.dev = common.device()
        self.source = getattr(tensor_for, "__self__", None)
        has_methods = lambda *ms: self.source is not None and all(callable(getattr(self.source, m, None)) for m in ms)
        self.can_pipe = has_methods("needs_gpu", "base", "apply_on_gpu")
        self.has_fast_lora = self.can_pipe and has_methods("fast_lora", "apply_fast_lora")
        self.has_quant_api = self.can_pipe and has_methods("quantize_on_gpu")
        self.weight_set = set(engine.weight_names)
        if self.can_pipe and len(names) < len(engine.weight_names):
            want_bases = {quant.base_weight_name(n) for n in names if quant.is_weight_scale_weight(n)}
            if want_bases:
                seen = set(names)
                has_fn = getattr(self.source, "has", None)
                extra = [
                    w for w in engine.weight_names
                    if w not in seen and not quant.is_act_scale_weight(w) and quant.base_weight_name(w) in want_bases and (has_fn is None or has_fn(w))
                ]
                if extra:
                    names = list(names) + extra
        self.names = names
        self.names_set = set(names)
        self.quant_bases = {quant.weight_name_of_scale(n) for n in engine.weight_names if quant.is_weight_scale_weight(n)}
        self.done = set()
        self.refitter = None
        self.bound = set()
        self.keep, self.gpu_batch = [], []
        self.gpu_bytes = self.device_bytes = 0
        self.has_device = False
        self.seen_in_chunk = set()

    def _plan_staging(self):
        try:
            free_b = max(0, common.free(self.dev, trim=False))
            if self.can_pipe and common.pooled():
                cached_b = 0
                with contextlib.suppress(Exception):
                    cached_b = torch.cuda.memory_reserved(self.dev) - torch.cuda.memory_allocated(self.dev)
                if free_b < (768 << 20) or (free_b < (12 << 30) and cached_b >= (256 << 20)):
                    common.trim()
                    free_b = max(0, common.free(self.dev, trim=False))
        except Exception:
            free_b = 0
        self.device_budget = max(0, (free_b - (512 << 20)) // 2)
        self.dma_budget = min(self.device_budget, 8 << 30)
        self.use_device = self.device_budget >= (128 << 20)
        self._chunk_budget, self._chunk_use_device = self.device_budget, self.use_device
        self.fast_map, gpu_buf_size, pin_size, self.use_dma, self._dma_no_split = {}, 0, 0, False, False
        if not self.can_pipe:
            return staging.WeightStager(self.dev, 0, 0, dual_gpu=True)
        stage_dt = next((dt for _, dt in getattr(self.engine, "_outputs", ()) if dt in (torch.float16, torch.bfloat16)), None)
        gpu_stage_sizes, pin_stage_sizes, dma_pin_sizes = [], [], []
        dma_count = conv4d_count = 0
        for n in self.names:
            if quant.is_any_scale_weight(n):
                continue
            if self.source.needs_gpu(n, stage_dt) or (self.has_quant_api and n in self.quant_bases):
                items = self.source.fast_lora(n) if self.has_fast_lora else None
                if items is not None:
                    self.fast_map[n] = items
                plan = staging.staging_plan(self.source.base(n))
                if plan is not None:
                    parts = list(plan[0]) + ([t for u, d, _ in items for t in (u, d)] if items is not None else [])
                    packed = staging.plan_pack(parts, self.dev, dry=True)
                    if packed is not None:
                        gpu_stage_sizes.append(packed[1])
                        if packed[2] > 0:
                            pin_stage_sizes.append(packed[2])
            elif DMA_REFIT and self.use_device and self.dev.type == "cuda":
                base = self.source.base(n)
                if isinstance(base, torch.Tensor) and not base.is_cuda:
                    nb = base.numel() * base.element_size()
                    if base.ndim == 4 and nb >= (1 << 20):
                        conv4d_count += 1
                    if nb >= (1 << 20):
                        if base.is_pinned():
                            dma_count += 1
                        elif nb <= staging._PIN_POOL_CAP:
                            dma_count += 1
                            dma_pin_sizes.append(nb)
        if len(gpu_stage_sizes) >= 2:
            vram_cap = max(0, free_b - (256 << 20)) // (6 if self.quant_bases else 8)
            max_cap = 160 << 20 if self.quant_bases else (128 << 20)
            if vram_cap >= (4 << 20):
                gpu_buf_size = min(max_cap, max(gpu_stage_sizes), vram_cap)
                pin_size = min(gpu_buf_size, max(pin_stage_sizes)) if pin_stage_sizes else 0
        # GEMM-dominated DiTs gain across chunks from pinned-DMA DEVICE refit; Conv2d UNets (SDXL) gain on TRT 11.5
        # without extra refit passes by spilling any per-chunk overflow beyond dma_budget to HOST.
        self._dma_no_split = conv4d_count >= 4
        self.use_dma = (
            DMA_REFIT
            and self.use_device
            and self.dev.type == "cuda"
            and dma_count >= 2
            and (not self._dma_no_split or self.dma_budget >= (512 << 20))
        )
        if self.use_dma and dma_pin_sizes:
            pin_size = max(pin_size, min(staging._PIN_POOL_CAP, max(dma_pin_sizes)))
        return staging.WeightStager(self.dev, gpu_buf_size, pin_size, dual_gpu=True, dma=self.use_dma)

    def _bind(self, name, proto, t, loc, *, count_budget: bool = True):
        if not t.is_contiguous():
            t = t.contiguous()
        if _is_packed_4bit(proto.dtype):
            expected = (int(proto.size) + 1) // 2
            if t.dtype != torch.uint8 or t.numel() != expected:
                raise RuntimeError(
                    f"Packed 4-bit weight {name} has {t.numel()} bytes ({t.dtype}), "
                    f"expected {expected} uint8 bytes for {proto.size} elements"
                )
            count = int(proto.size)
        else:
            if t.numel() != proto.size:
                raise RuntimeError(f"Weight {name} has {t.numel()} values, the engine expects {proto.size}")
            count = t.numel()
        self.keep.append(t)
        if not self.refitter.set_named_weights(name, trt.Weights(proto.dtype, t.data_ptr(), count), loc):
            raise RuntimeError(f"TensorRT rejected weight {name}")
        self.bound.add(name)
        if loc == trt.TensorLocation.DEVICE:
            if count_budget:
                self.device_bytes += t.numel() * t.element_size()
            self.has_device = True

    def _flush(self):
        if not self.gpu_batch:
            return
        if len(self.gpu_batch) == 1:
            name, proto, t = self.gpu_batch.pop(0)
            self._bind(name, proto, t.to("cpu", memory_format=torch.contiguous_format), trt.TensorLocation.HOST)
            self.gpu_bytes = 0
            return
        by_dt = {}
        for name, proto, t in self.gpu_batch:
            t_c = t.contiguous()
            by_dt.setdefault(t_c.dtype, []).append((name, proto, t_c.reshape(-1), t_c.shape))
        self.gpu_batch.clear()
        self.gpu_bytes = 0
        for dt, items in by_dt.items():
            if len(items) == 1:
                name, proto, flat, shape = items[0]
                self._bind(name, proto, flat.to("cpu").reshape(shape), trt.TensorLocation.HOST)
                continue
            try:
                joined = staging.cat_raw([flat for _, _, flat, _ in items]).to("cpu")
            except (torch.cuda.OutOfMemoryError, RuntimeError):
                while items:
                    name, proto, flat, shape = items.pop(0)
                    self._bind(name, proto, flat.to("cpu").reshape(shape), trt.TensorLocation.HOST)
            else:
                off = 0
                for name, proto, flat, shape in items:
                    n = flat.numel()
                    self._bind(name, proto, joined[off : off + n].reshape(shape), trt.TensorLocation.HOST)
                    off += n

    def _bind_tensor(self, name, proto, t, allow_device: bool = True):
        if t.is_cuda:
            nb = t.numel() * t.element_size()
            if allow_device and self._chunk_use_device and self.device_bytes + nb <= self._chunk_budget:
                self._bind(name, proto, t, trt.TensorLocation.DEVICE)
            else:
                if self.gpu_batch and self.gpu_bytes + nb > self.BATCH_LIMIT:
                    self._flush()
                if nb >= self.BATCH_LIMIT:
                    self._bind(name, proto, t.to("cpu", memory_format=torch.contiguous_format), trt.TensorLocation.HOST)
                else:
                    self.gpu_batch.append((name, proto, t))
                    self.gpu_bytes += nb
        else:
            self._bind(name, proto, t, trt.TensorLocation.HOST)

    def _act_scale_kind(self, name):
        if quant.is_fmha_scale_weight(name):
            return quant.FP8
        w_name = quant.base_weight_name(name)
        return (_quant_kind(self.refitter.get_weights_prototype(w_name).dtype) if w_name in self.weight_set else None) or quant.FP8

    def _proto_info(self, name, override=None):
        if override is not None and override[0] == name and override[1] is not None:
            p, dt_ = override[1], override[2]
        else:
            p, dt_ = self.refitter.get_weights_prototype(name), None
        return (name, p, dt_ if dt_ is not None else torch_dtype(p.dtype))

    def _quant_info(self, w_name, w_proto=None, override=None):
        if w_proto is None:
            w_proto = self.refitter.get_weights_prototype(w_name)
        if _quant_kind(w_proto.dtype) is None:
            return w_proto, None, None, None
        s_name = quant.scale_weight_name(w_name)
        has_s = (override is not None and override[0] == s_name) or s_name in self.weight_set
        s_info = self._proto_info(s_name, override) if has_s else None
        qkind = _quant_kind(w_proto.dtype, s_info[1].dtype if s_info is not None else None)
        gs_name = quant.gscale_weight_name(w_name) if qkind == quant.FP4 else None
        gs_info = self._proto_info(gs_name, override) if gs_name and gs_name in self.weight_set else None
        return w_proto, qkind, s_info, gs_info

    def _put_quant(self, w_name, w_proto, qkind, s_info, gs_info=None, *, bind_w=True, bind_s=True, bind_gs=True, gpu_base=None, gpu_lora=None, slot=None):
        if not self.has_quant_api:
            raise RuntimeError(f"Quantized weight {w_name} requires EffectiveWeights")
        staged_slot = slot if gpu_base is not None else None
        if gpu_base is None:
            gpu_base = staging.move_weight(self.source.base(w_name), self.dev)
        else:
            self.stager.wait_ready(staged_slot)
        s_dt = (
            s_info[2]
            if s_info is not None
            else (torch.float8_e4m3fn if qkind == quant.FP4 else (torch.uint8 if qkind == quant.MXFP8 else torch.float32))
        )
        res = self.source.quantize_on_gpu(
            w_name, gpu_base, qkind, s_dt, gpu_lora=gpu_lora,
            gscale_dtype=gs_info[2] if gs_info is not None else None, device=self.dev,
        )
        self.stager.mark_used(staged_slot)
        q_w, scale, gscale = res if qkind == quant.FP4 else (*res, None)
        if bind_w:
            self._bind_tensor(w_name, w_proto, q_w)
        if bind_s and s_info is not None:
            self._bind_tensor(s_info[0], s_info[1], scale)
        if bind_gs and gs_info is not None and gscale is not None:
            self._bind_tensor(gs_info[0], gs_info[1], gscale, allow_device=False)

    def _put(self, name, proto=None, dt=None, missing_set=None):
        if quant.is_act_scale_weight(name):
            _, proto, dt = self._proto_info(name, (name, proto, dt))
            raw = (
                self.source.act_scale(name, dt, kind=self._act_scale_kind(name))
                if self.can_pipe and callable(getattr(self.source, "act_scale", None))
                else self.tensor_for(name, None)
            )
            self._bind(name, proto, raw.to(device="cpu", dtype=dt), trt.TensorLocation.HOST)
            return
        is_scale = quant.is_weight_scale_weight(name)
        if is_scale:
            w_name = quant.weight_name_of_scale(name)
            w_proto, qkind, s_info, gs_info = self._quant_info(w_name, override=(name, proto, dt))
            if qkind is None:
                raise RuntimeError(f"Scale {name} has non-quantized base weight {w_name}")
        else:
            if proto is None:
                proto = self.refitter.get_weights_prototype(name)
            w_name = name
            w_proto, qkind, s_info, gs_info = self._quant_info(name, proto)
        if qkind is not None:
            def _should_bind(info):
                if info is None:
                    return False
                n = info[0]
                if is_scale:
                    return n == name or (n not in self.seen_in_chunk and missing_set is not None and n in missing_set)
                return n not in self.seen_in_chunk and (n not in self.done or (missing_set is not None and n in missing_set))

            bind_s, bind_gs = _should_bind(s_info), _should_bind(gs_info)
            self._put_quant(w_name, w_proto, qkind, s_info, gs_info, bind_w=not is_scale, bind_s=bind_s, bind_gs=bind_gs)
            if bind_s:
                self.seen_in_chunk.add(s_info[0])
            if bind_gs:
                self.seen_in_chunk.add(gs_info[0])
            return
        if dt is None:
            dt = torch_dtype(proto.dtype)
        if self.can_pipe and not self.source.needs_gpu(name, dt):
            b = self.source.base(name)
            if type(b) is torch.Tensor and b.is_cuda and b.device == self.dev and b.dtype == dt and b.is_contiguous():
                # Resident on this GPU in target dtype/layout: zero extra VRAM, so count_budget=False.
                self._bind(name, proto, b, trt.TensorLocation.DEVICE, count_budget=False)
                return
        raw = self.source.tensor(name, None, dt) if self.can_pipe else self.tensor_for(name, None)
        if raw.dtype != dt:
            raw = raw.to(dtype=dt)
        self._bind_tensor(name, proto, raw)

    def _run_chunk(self, pos: int, max_weights: int) -> int:
        self.keep, self.gpu_batch, self.bound = [], [], set()
        self.gpu_bytes = self.device_bytes = 0
        self.has_device = False
        self.seen_in_chunk = set()
        self.refitter = self.engine.refitter()
        ok = False
        try:
            LOGGER.clear()
            host_items, dma_items, gpu_items = [], [], []
            est_device = 0
            chunk_budget, dma_budget = self.device_budget, self.dma_budget
            if self.use_device and pos > 0:
                with contextlib.suppress(Exception):
                    free_b = max(0, common.free(self.dev, trim=False))
                    if free_b < (768 << 20) and common.pooled():
                        common.trim()
                        free_b = max(0, common.free(self.dev, trim=False))
                    chunk_budget = min(chunk_budget, max(0, (free_b - (512 << 20)) // 2))
                    dma_budget = min(dma_budget, chunk_budget, max(0, (free_b - (768 << 20)) // 2))
            self._chunk_budget = chunk_budget
            self._chunk_use_device = self.use_device and chunk_budget >= (128 << 20)
            chunk_use_dma = self.use_dma and dma_budget >= (128 << 20)

            def _take_device(nb: int) -> bool:
                nonlocal est_device
                if not self._chunk_use_device:
                    return True
                if est_device > 0 and est_device + nb > self._chunk_budget:
                    return False
                est_device += nb
                return True

            last_base = None
            while pos < len(self.names):
                name = self.names[pos]
                if name in self.done or name in self.seen_in_chunk:
                    pos += 1
                    continue
                base_key = quant.base_weight_name(name)
                if len(self.seen_in_chunk) >= max_weights and base_key != last_base:
                    break
                last_base = base_key
                if quant.is_act_scale_weight(name):
                    s_proto = self.refitter.get_weights_prototype(name)
                    host_items.append((name, s_proto, torch_dtype(s_proto.dtype)))
                    self.seen_in_chunk.add(name)
                    pos += 1
                    continue
                if quant.is_weight_scale_weight(name):
                    w_name = quant.weight_name_of_scale(name)
                    if w_name in self.weight_set and w_name in self.names_set and w_name not in self.done and w_name not in self.seen_in_chunk:
                        name = w_name  # process quantized weight + scale (+ gscale) together as one group
                    else:
                        s_proto = self.refitter.get_weights_prototype(name)
                        if not quant.is_gscale_weight(name) and not _take_device(_proto_nbytes(s_proto)):
                            break
                        gpu_items.append((name, s_proto, torch_dtype(s_proto.dtype), None, None))
                        self.seen_in_chunk.add(name)
                        pos += 1
                        continue
                proto, qkind, s_info, gs_info = self._quant_info(name)
                if qkind is not None:
                    bind_scale = s_info is not None and s_info[0] not in self.done and s_info[0] not in self.seen_in_chunk
                    bind_gscale = gs_info is not None and gs_info[0] not in self.done and gs_info[0] not in self.seen_in_chunk
                    if not _take_device(_proto_nbytes(proto) + (_proto_nbytes(s_info[1]) if bind_scale else 0)):
                        break
                    gpu_items.append((name, proto, None, qkind, (s_info, bind_scale, gs_info, bind_gscale)))
                    self.seen_in_chunk.add(name)
                    if bind_scale:
                        self.seen_in_chunk.add(s_info[0])
                    if bind_gscale:
                        self.seen_in_chunk.add(gs_info[0])
                    pos += 1
                    continue
                dt = torch_dtype(proto.dtype)
                nb = proto.size * dt.itemsize
                if self.can_pipe and self.source.needs_gpu(name, dt):
                    if not _take_device(nb):
                        break
                    gpu_items.append((name, proto, dt, None, None))
                elif (
                    chunk_use_dma
                    and self.can_pipe
                    and (1 << 20) <= nb <= dma_budget
                    and isinstance(b := self.source.base(name), torch.Tensor)
                    and not b.is_cuda
                    and b.dtype == dt
                    and (self.stager.pin_nb >= nb or b.is_pinned())
                ):
                    if est_device > 0 and est_device + nb > dma_budget:
                        if self._dma_no_split:
                            host_items.append((name, proto, dt))
                        else:
                            break
                    else:
                        est_device += nb
                        dma_items.append((name, proto, b))
                else:
                    host_items.append((name, proto, dt))
                self.seen_in_chunk.add(name)
                pos += 1

            for name, proto, dt in host_items:
                self._put(name, proto, dt)
            has_dma = False
            for name, proto, raw in dma_items:
                g = self.stager.copy_to_gpu(raw)
                if g is not None:
                    self._bind(name, proto, g, trt.TensorLocation.DEVICE)
                    has_dma = True
                    continue
                self._bind_tensor(name, proto, raw)
            if gpu_items:
                stage = lambda n: (None, None, None) if quant.is_any_scale_weight(n) else self.stager.stage(self.source.base(n), self.fast_map.get(n))
                staged = stage(gpu_items[0][0])
                for idx, (name, proto, dt, qkind, qpair) in enumerate(gpu_items):
                    slot, gpu_base, gpu_lora = staged
                    if idx + 1 < len(gpu_items):
                        staged = stage(gpu_items[idx + 1][0])
                    if qkind is not None:
                        s_info, bind_scale, gs_info, bind_gscale = qpair
                        self._put_quant(
                            name, proto, qkind, s_info, gs_info,
                            bind_w=True, bind_s=bind_scale, bind_gs=bind_gscale,
                            gpu_base=gpu_base, gpu_lora=gpu_lora, slot=slot,
                        )
                        continue
                    if gpu_base is None:
                        self._put(name, proto, dt)
                        continue
                    self.stager.wait_ready(slot)
                    w = (
                        self.source.apply_fast_lora(gpu_base, gpu_lora, dt)
                        if gpu_lora is not None
                        else self.source.apply_on_gpu(name, gpu_base, dt)
                    )
                    self.stager.mark_used(slot)
                    self._bind_tensor(name, proto, w)
                if not self.has_device:
                    self.stager.sync_copy()
            self._flush()
            while True:
                missing = [n for n in self.refitter.get_missing_weights() if n not in self.seen_in_chunk]
                if not missing:
                    break
                missing_set = set(missing)
                for name in missing:
                    if name in self.seen_in_chunk:
                        continue
                    if quant.is_weight_scale_weight(name):
                        w_name = quant.weight_name_of_scale(name)
                        if w_name in missing_set and w_name not in self.seen_in_chunk:
                            self._put(w_name, missing_set=missing_set)
                            self.seen_in_chunk.add(w_name)
                            continue
                    self._put(name, missing_set=missing_set)
                    self.seen_in_chunk.add(name)
                self._flush()
            use_async = (
                ASYNC_REFIT
                and self.dev.type == "cuda"
                and callable(getattr(self.refitter, "refit_cuda_engine_async", None))
            )
            if use_async:
                try:
                    if has_dma and self.stager.copy_stream is not None:
                        torch.cuda.current_stream(self.dev).wait_stream(self.stager.copy_stream)
                    with _non_default_stream(self.dev, 0) as run_stream:
                        try:
                            ok = self.refitter.refit_cuda_engine_async(run_stream)
                        finally:
                            torch.cuda.current_stream(self.dev).synchronize()
                finally:
                    if self.has_device:
                        self.stager.sync_copy()
                    self.refitter.release_refit_resources()  # otherwise the refit's scratch VRAM stays allocated for the engine's lifetime
            else:
                if self.has_device:
                    torch.cuda.synchronize(self.dev)  # TensorRT reads DEVICE weights on its own stream
                    self.stager.clear_pinned()
                try:
                    ok = self.refitter.refit_cuda_engine()
                finally:
                    self.refitter.release_refit_resources()
        finally:
            keep_refitter = False
            try:
                if ok and self.refitter is self.engine._refitter:
                    keep_refitter = all(self.refitter.unset_named_weights(name) for name in self.bound)
            except Exception:
                keep_refitter = False
            finally:
                if not keep_refitter:
                    self.engine._refitter = None
                self.refitter = None  # py::keep_alive pins self.engine if left in an exception traceback
                self.bound.clear()
                self.gpu_batch.clear()
                self.keep.clear()  # an exception's traceback holds this frame, and with it GBs of weights
        if not ok:
            raise RefitFailed("Refitting the engine failed" + (f": {LOGGER.errors[-1]}" if LOGGER.errors else ""))
        self.done.update(self.seen_in_chunk)
        return pos

    @staticmethod
    def _order_chunk_weights(names: list) -> list:
        # Keep each layer's weight + quant/act scales adjacent and co-locate shared-input conditioning projections
        # (fused into one TRT Myelin subgraph across blocks) so chunked refit avoids cross-chunk missing-weight pulls.
        by_base = {}
        for n in names:
            by_base.setdefault(quant.base_weight_name(n), []).append(n)
        clusters = {}
        for b, ws in by_base.items():
            raw = b[len(quant.FUSED_PREFIX):].split(quant.FUSED_SEP)[0] if b.startswith(quant.FUSED_PREFIX) else b
            if ".emb_layers.1." in raw:
                ck = "__shared_emb__"
            elif ".attn2.to_k." in raw or ".attn2.to_v." in raw:
                ck = "__shared_attn2_kv__"
            elif ".cross_attn.k_proj." in raw or ".cross_attn.v_proj." in raw:
                ck = "__shared_cross_kv__"
            elif ".adaln_modulation" in raw.lower():
                ck = "__shared_adaln__"
            else:
                parts = raw.split(".")
                ck = ".".join(parts[:5]) if len(parts) >= 5 else ".".join(parts[:3])
            clusters.setdefault(ck, []).extend(ws)
        return [n for ws in clusters.values() for n in ws]

    def run(self) -> float:
        with common.on_device(self.dev):
            with gpu.synced_free(self.dev):
                for other in list(Engine.instances):
                    if other.engine is self.engine.engine:
                        other._drop_context()
            start = time.perf_counter()
            self.stager = self._plan_staging()
            if gpu.backend() == "cudaMallocAsync" and len(self.names) > self.engine.ASYNC_REFIT_CHUNK:
                self.names = self._order_chunk_weights(self.names)
                n_chunks = math.ceil(len(self.names) / self.engine.ASYNC_REFIT_CHUNK)
                max_weights = math.ceil(len(self.names) / n_chunks)
            else:
                max_weights = len(self.names)
            pos = 0
            try:
                with self.engine._taking(), gpu.refit_pool():
                    while pos < len(self.names):
                        while pos < len(self.names) and self.names[pos] in self.done:
                            pos += 1
                        if pos >= len(self.names):
                            break
                        pos = self._run_chunk(pos, max_weights)
                        if pos < len(self.names):
                            gpu.promote_pool()
            finally:
                self.stager.release()
        return time.perf_counter() - start


_exec_streams = {}  # device index -> (Stream, ready Event, done Event)


def _exec_entry(dev):
    index = common.device_index(dev)
    entry = _exec_streams.get(index)
    if entry is None:
        entry = _exec_streams[index] = (torch.cuda.Stream(device=dev), torch.cuda.Event(), torch.cuda.Event())
    return entry


@contextlib.contextmanager
def _non_default_stream(dev, stream: int):
    # TensorRT 11 inserts host cudaStreamSynchronize() calls on multi-stream engines given the default stream (0).
    # When PyTorch is on stream 0, run TensorRT (and any TorchAllocator allocations it triggers) on a cached
    # non-blocking stream ordered against stream 0 by GPU events.
    if stream:
        yield stream
        return
    side, ready, done = _exec_entry(dev)
    current = torch.cuda.current_stream(dev)
    ready.record(current)
    side.wait_event(ready)
    try:
        with torch.cuda.stream(side):
            yield side.cuda_stream
    finally:
        done.record(side)
        current.wait_event(done)
