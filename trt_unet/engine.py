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

from . import common, compat, gpu, quant
from .common import gib, logger

# The refitter prepares host weights on one CPU thread by default, and scans every weight for NaN/Inf. The weights are
# PyTorch's own FP16 tensors and each pass checks the engine's first output for NaN/Inf, so the scan is skipped.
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
    vr = sys.modules.get(__package__ + ".vae_run") if __package__ else None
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
    (_TRT_FP8, getattr(torch, "float8_e4m3fn", None)),
    (_TRT_UINT8, torch.uint8),
    (_TRT_E8M0, torch.uint8),
):
    if _trt_dt is not None and _torch_dt is not None:
        _DTYPES[_trt_dt] = _torch_dt


def torch_dtype(dtype):
    if dtype not in _DTYPES:
        raise TypeError(f"Unsupported TensorRT dtype {dtype}")
    return _DTYPES[dtype]


def _is_packed_4bit(trt_dtype) -> bool:
    return trt_dtype is not None and trt_dtype in (_TRT_INT4, _TRT_FP4)


def _quant_kind(trt_dtype, scale_dtype=None):
    if trt_dtype is None:
        return None
    if trt_dtype == _TRT_FP8:
        return quant.MXFP8 if scale_dtype is not None and scale_dtype in (_TRT_E8M0, _TRT_UINT8) else quant.FP8
    return {_TRT_INT8: quant.INT8, _TRT_INT4: quant.INT4, _TRT_FP4: quant.FP4}.get(trt_dtype)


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


@atexit.register
def _unload_all():  # engines free through PyTorch's allocator, which must happen before interpreter shutdown tears it down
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


def _plan_stat(path: str):
    try:
        st = os.stat(path)
        return st.st_ino, st.st_mtime_ns, st.st_size
    except OSError:
        return None


class Engine:
    instances = weakref.WeakSet()

    def __init__(self, plan_path: str, arena: Arena = None, owner=None, *, use_cuda_graph: bool = False):
        self.plan_path = plan_path
        self.arena = arena or Arena()
        self.owner = owner
        self.use_cuda_graph = bool(use_cuda_graph)
        self.engine = self.context = None
        self.extra = 0  # VRAM TensorRT took after load (context creation, first run), added to the owner's gpu._held
        self._inputs = ()
        self._outputs = ()
        self._is_twin = False
        self._alt = None
        self._last_evicted_key = None
        self._calls_on_key = 0
        self._graph = self._graph_key = self._graph_arena_version = None
        self._graph_in = self._graph_out = None
        self._graph_warmup_key = None
        self._graph_streams = set()
        self._graph_failed = set()
        self._graph_static_zeros = frozenset()
        self._graph_zero_slab = None
        self._bound_ptrs = {}
        self._zero_buf = None
        self._active_key = None
        self._reset_context_state()
        Engine.instances.add(self)

    def _drop_graph(self):
        self._graph = self._graph_key = self._graph_arena_version = None
        self._graph_in = self._graph_out = None
        self._graph_warmup_key = None
        self._graph_streams.clear()
        self._graph_static_zeros = frozenset()
        self._graph_zero_slab = None
        self._bound_ptrs.clear()

    def _drop_alt(self):
        alt, self._alt = self._alt, None
        if alt is not None:
            alt._drop_context()
            alt.engine = None
            if alt.extra:
                gpu.unloaded(alt.owner, alt.extra)
                alt.extra = 0

    def _reset_context_state(self):
        self._drop_graph()
        self.profile = None
        self.shapes = {}
        self._out_shapes = {}
        self.memory_bound = False
        self.bound_version = None
        self.size = None
        self.size_is_most = False  # TensorRT gave no figure for these shapes: `size` is the profile's maximum
        self.ran = False
        self._active_key = None

    def twin(self):  # another execution context on the same engine and weights, so callers alternating shapes don't thrash one
        other = Engine(self.plan_path, self.arena, self.owner, use_cuda_graph=self.use_cuda_graph)
        other._is_twin = True
        other.engine, other.weight_names = self.engine, self.weight_names
        other._inputs, other._outputs = self._inputs, self._outputs
        return other

    @property
    def loaded(self) -> bool:
        return self.engine is not None

    def load(self, serialized=None) -> float:
        start = time.perf_counter()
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
            version = _plan_stat(self.plan_path)
            cached = _weight_names_cache.get(self.plan_path) if version is not None else None
            if cached is not None and cached[0] == version:
                self.weight_names = list(cached[1])
            else:
                with gpu.owner(self.owner):
                    self.weight_names = list(trt.Refitter(self.engine, LOGGER).get_all_weights())
                if version is not None:
                    _weight_names_cache[self.plan_path] = (version, tuple(self.weight_names))
        self._drop_alt()
        self.context = None  # created on first use, after the weights are refitted in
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

    def _context(self):
        if self.context is None:
            LOGGER.clear()
            try:
                with common.on_device(), self._taking():
                    self.context = self.engine.create_execution_context(trt.ExecutionContextAllocationStrategy.USER_MANAGED)
            except Exception:
                self.context = None
            if self.context is None:
                said = f": {LOGGER.errors[-1]}" if LOGGER.errors else ""
                raise RuntimeError(f"Could not create a TensorRT execution context{said}")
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
        if self._alt is not None or self.context is not None or self.engine is not None:
            dev = common.device()
            with common.on_device(dev), gpu.owner(self.owner), gpu.synced_free(dev):
                self._drop_alt()
                self.context = None  # before the engine it belongs to
                self.engine = None
        self._reset_context_state()
        self._zero_buf = None
        self.arena.release()
        if self.extra:
            gpu.unloaded(self.owner, self.extra)
            self.extra = 0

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

    # Under --cuda-malloc, TensorRT's ~Refitter() teardown scales super-linearly with the number of weights refitted in
    # a single Refitter instance (~4.0s at 1,680 SDXL weights vs ~1.2s across 2 balanced chunks). Chunking large refits
    # (with get_missing_weights() companion closure per chunk) + gpu.refit_pool() cuts --cuda-malloc refits >3x.
    ASYNC_REFIT_CHUNK = 850

    def refit(self, names, tensor_for) -> float:
        dev = common.device()
        names = list(names)
        if not names:
            return 0.0
        with common.on_device(dev):
            torch.cuda.synchronize(dev)
            for other in list(Engine.instances):
                if other.engine is self.engine:
                    other._drop_context()
            start = time.perf_counter()
            batch_limit = 32 * 2**20  # bounds extra VRAM when spilling GPU weights to HOST on tight VRAM
            if gpu.backend() == "cudaMallocAsync" and len(names) > self.ASYNC_REFIT_CHUNK:
                n_chunks = math.ceil(len(names) / self.ASYNC_REFIT_CHUNK)
                max_weights = math.ceil(len(names) / n_chunks)
            else:
                max_weights = len(names)
            source = getattr(tensor_for, "__self__", None)
            has_methods = lambda *ms: source is not None and all(callable(getattr(source, m, None)) for m in ms)
            can_pipe = has_methods("needs_gpu", "base", "apply_on_gpu")
            try:
                free_b = max(0, common.free(dev, trim=False))
                if can_pipe and common.pooled() and free_b < (768 << 20):
                    common.trim()
                    free_b = max(0, common.free(dev, trim=False))
            except Exception:
                free_b = 0
            device_budget = max(0, (free_b - (512 << 20)) // 2)
            use_device = device_budget >= (128 << 20)

            has_fast_lora = can_pipe and has_methods("fast_lora", "apply_fast_lora")
            has_quant_api = can_pipe and has_methods("quantize_on_gpu")
            weight_set = set(self.weight_names)
            names_set = set(names)
            quant_bases = {quant.weight_name_of_scale(n) for n in self.weight_names if quant.is_weight_scale_weight(n)}
            fast_map, gpu_buf_size, pin_size, use_dma = {}, 0, 0, False
            if can_pipe:
                stage_dt = torch.float16 if any(dt == torch.float16 for _, dt in getattr(self, "_outputs", ())) else None
                gpu_stage_sizes, pin_stage_sizes, dma_pin_sizes = [], [], []
                conv4d_count = 0
                for n in names:
                    if quant.is_any_scale_weight(n):
                        continue
                    if source.needs_gpu(n, stage_dt) or (has_quant_api and n in quant_bases):
                        items = source.fast_lora(n) if has_fast_lora else None
                        if items is not None:
                            fast_map[n] = items
                        plan = compat.staging_plan(source.base(n))
                        if plan is not None:
                            parts = list(plan[0]) + ([t for u, d, _ in items for t in (u, d)] if items is not None else [])
                            packed = compat.plan_pack(parts, dev, dry=True)
                            if packed is not None:
                                gpu_stage_sizes.append(packed[1])
                                if packed[2] > 0:
                                    pin_stage_sizes.append(packed[2])
                    elif DMA_REFIT and use_device and dev.type == "cuda":
                        base = source.base(n)
                        if isinstance(base, torch.Tensor) and not base.is_cuda:
                            nb = base.numel() * base.element_size()
                            if base.ndim == 4 and nb >= (1 << 20):
                                conv4d_count += 1
                            if (1 << 20) <= nb <= compat._PIN_POOL_CAP:
                                dma_pin_sizes.append(nb)
                        elif isinstance(base, compat.FusedBase) and all(
                            isinstance(p, torch.Tensor) and not p.is_cuda for p in base.parts
                        ):
                            nb = sum(p.numel() * p.element_size() for p in base.parts)
                            if (1 << 20) <= nb <= compat._PIN_POOL_CAP:
                                dma_pin_sizes.append(nb)
                if len(gpu_stage_sizes) >= 2:
                    vram_cap = max(0, free_b - (256 << 20)) // (6 if quant_bases else 8)
                    max_cap = 160 << 20 if quant_bases else (128 << 20)
                    if vram_cap >= (4 << 20):
                        gpu_buf_size = min(max_cap, max(gpu_stage_sizes), vram_cap)
                        pin_size = min(gpu_buf_size, max(pin_stage_sizes)) if pin_stage_sizes else 0
                # Conv2d UNets (SDXL/SD1.5) reformat 4D kernels on CPU in TensorRT, where single-pass HOST_async refit
                # beats DEVICE refit; GEMM-dominated DiTs (Anima/MOSS/Flux) gain 1.4-1.6x from pinned-DMA DEVICE refit.
                use_dma = DMA_REFIT and use_device and dev.type == "cuda" and conv4d_count < 4 and len(dma_pin_sizes) >= 2
                if use_dma:
                    pin_size = max(pin_size, min(compat._PIN_POOL_CAP, max(dma_pin_sizes)))

            stager = compat.WeightStager(dev, gpu_buf_size, pin_size, dual_gpu=True)
            done, pos = set(), 0
            try:
                with self._taking(), gpu.refit_pool():
                    while pos < len(names):
                        while pos < len(names) and names[pos] in done:
                            pos += 1
                        if pos >= len(names):
                            break
                        keep, gpu_batch, gpu_bytes = [], [], 0
                        device_bytes, has_device = 0, False
                        refitter = trt.Refitter(self.engine, LOGGER)
                        try:
                            for setting, value in REFITTER_SETTINGS.items():
                                try:
                                    setattr(refitter, setting, value)
                                except (AttributeError, TypeError) as e:
                                    if setting not in _unsettable:
                                        _unsettable.add(setting)
                                        logger.debug(f"Couldn't set the refitter's {setting}: {e}")

                            def bind(name, proto, t, loc):
                                nonlocal device_bytes, has_device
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
                                keep.append(t)
                                if not refitter.set_named_weights(name, trt.Weights(proto.dtype, t.data_ptr(), count), loc):
                                    raise RuntimeError(f"TensorRT rejected weight {name}")
                                if loc == trt.TensorLocation.DEVICE:
                                    device_bytes += t.numel() * t.element_size()
                                    has_device = True

                            def flush():
                                nonlocal gpu_bytes
                                if not gpu_batch:
                                    return
                                if len(gpu_batch) == 1:
                                    name, proto, t = gpu_batch.pop(0)
                                    bind(name, proto, t.to("cpu").contiguous(), trt.TensorLocation.HOST)
                                    gpu_bytes = 0
                                    return
                                by_dt = {}
                                for name, proto, t in gpu_batch:
                                    t_c = t.contiguous()
                                    by_dt.setdefault(t_c.dtype, []).append((name, proto, t_c.reshape(-1), t_c.shape))
                                gpu_batch.clear()
                                gpu_bytes = 0
                                for dt, items in by_dt.items():
                                    if len(items) == 1:
                                        name, proto, flat, shape = items[0]
                                        bind(name, proto, flat.to("cpu").reshape(shape), trt.TensorLocation.HOST)
                                        continue
                                    try:
                                        if dt.itemsize == 1 and dt != torch.uint8:
                                            joined = torch.cat([flat.view(torch.uint8) for _, _, flat, _ in items]).to("cpu").view(dt)
                                        else:
                                            joined = torch.cat([flat for _, _, flat, _ in items]).to("cpu")
                                    except (torch.cuda.OutOfMemoryError, RuntimeError):
                                        while items:
                                            name, proto, flat, shape = items.pop(0)
                                            bind(name, proto, flat.to("cpu").reshape(shape), trt.TensorLocation.HOST)
                                    else:
                                        off = 0
                                        for name, proto, flat, shape in items:
                                            n = flat.numel()
                                            bind(name, proto, joined[off : off + n].reshape(shape), trt.TensorLocation.HOST)
                                            off += n

                            def bind_tensor(name, proto, t, allow_device: bool = True):
                                nonlocal gpu_bytes
                                if t.is_cuda:
                                    nb = t.numel() * t.element_size()
                                    if allow_device and use_device and device_bytes + nb <= device_budget:
                                        bind(name, proto, t, trt.TensorLocation.DEVICE)
                                    else:
                                        gpu_batch.append((name, proto, t))
                                        gpu_bytes += nb
                                        if gpu_bytes >= batch_limit:
                                            flush()
                                else:
                                    bind(name, proto, t.contiguous(), trt.TensorLocation.HOST)

                            def _act_scale_kind(name):
                                w_name = quant.base_weight_name(name)
                                if w_name not in weight_set:
                                    t_name = quant.transposed_weight_name(w_name)
                                    if t_name not in weight_set:
                                        return quant.INT8
                                    w_name = t_name
                                return _quant_kind(refitter.get_weights_prototype(w_name).dtype) or quant.INT8

                            def _proto_info(name, override=None):
                                if override is not None and override[0] == name and override[1] is not None:
                                    p, dt_ = override[1], override[2]
                                else:
                                    p, dt_ = refitter.get_weights_prototype(name), None
                                return (name, p, dt_ if dt_ is not None else torch_dtype(p.dtype))

                            def _quant_info(w_name, w_proto=None, override=None):
                                if w_proto is None:
                                    w_proto = refitter.get_weights_prototype(w_name)
                                if _quant_kind(w_proto.dtype) is None:
                                    return w_proto, None, None, None
                                s_name = quant.scale_weight_name(w_name)
                                has_s = (override is not None and override[0] == s_name) or s_name in weight_set
                                s_info = _proto_info(s_name, override) if has_s else None
                                qkind = _quant_kind(w_proto.dtype, s_info[1].dtype if s_info is not None else None)
                                gs_name = quant.gscale_weight_name(w_name) if qkind == quant.FP4 else None
                                gs_info = _proto_info(gs_name, override) if gs_name and gs_name in weight_set else None
                                return w_proto, qkind, s_info, gs_info

                            def put_quant(
                                w_name,
                                w_proto,
                                qkind,
                                s_info,
                                gs_info=None,
                                *,
                                bind_w: bool = True,
                                bind_s: bool = True,
                                bind_gs: bool = True,
                                gpu_base=None,
                                gpu_lora=None,
                                slot=None,
                            ):
                                if not has_quant_api:
                                    raise RuntimeError(f"Quantized weight {w_name} requires EffectiveWeights")
                                staged_slot = slot if gpu_base is not None else None
                                if gpu_base is None:
                                    gpu_base = compat.move_weight(source.base(w_name), dev)
                                else:
                                    stager.wait_ready(staged_slot)
                                s_dt = (
                                    s_info[2]
                                    if s_info is not None
                                    else (torch.float8_e4m3fn if qkind == quant.FP4 else (torch.uint8 if qkind == quant.MXFP8 else torch.float32))
                                )
                                res = source.quantize_on_gpu(
                                    w_name,
                                    gpu_base,
                                    qkind,
                                    s_dt,
                                    gpu_lora=gpu_lora,
                                    gscale_dtype=gs_info[2] if gs_info is not None else None,
                                    device=dev,
                                )
                                stager.mark_used(staged_slot)
                                q_w, scale, gscale = res if qkind == quant.FP4 else (*res, None)
                                if bind_w:
                                    bind_tensor(w_name, w_proto, q_w)
                                if bind_s and s_info is not None:
                                    bind_tensor(s_info[0], s_info[1], scale)
                                if bind_gs and gs_info is not None and gscale is not None:
                                    bind_tensor(gs_info[0], gs_info[1], gscale, allow_device=False)

                            def put(name, proto=None, dt=None, missing_set=None):
                                if quant.is_act_scale_weight(name):
                                    _, proto, dt = _proto_info(name, (name, proto, dt))
                                    raw = (
                                        source.act_scale(name, dt, kind=_act_scale_kind(name))
                                        if can_pipe and callable(getattr(source, "act_scale", None))
                                        else tensor_for(name, None)
                                    )
                                    bind(name, proto, raw.to(device="cpu", dtype=dt).contiguous(), trt.TensorLocation.HOST)
                                    return
                                is_scale = quant.is_weight_scale_weight(name)
                                if is_scale:
                                    w_name = quant.weight_name_of_scale(name)
                                    w_proto, qkind, s_info, gs_info = _quant_info(w_name, override=(name, proto, dt))
                                    if qkind is None:
                                        raise RuntimeError(f"Scale {name} has non-quantized base weight {w_name}")
                                else:
                                    if proto is None:
                                        proto = refitter.get_weights_prototype(name)
                                    w_name = name
                                    w_proto, qkind, s_info, gs_info = _quant_info(name, proto)
                                if qkind is not None:
                                    def _should_bind(info):
                                        if info is None:
                                            return False
                                        n = info[0]
                                        if is_scale:
                                            return n == name or (n not in seen_in_chunk and missing_set is not None and n in missing_set)
                                        return n not in seen_in_chunk and (n not in done or (missing_set is not None and n in missing_set))

                                    bind_s, bind_gs = _should_bind(s_info), _should_bind(gs_info)
                                    put_quant(w_name, w_proto, qkind, s_info, gs_info, bind_w=not is_scale, bind_s=bind_s, bind_gs=bind_gs)
                                    if bind_s:
                                        seen_in_chunk.add(s_info[0])
                                    if bind_gs:
                                        seen_in_chunk.add(gs_info[0])
                                    return
                                if dt is None:
                                    dt = torch_dtype(proto.dtype)
                                raw = source.tensor(name, None, dt) if can_pipe else tensor_for(name, None)
                                bind_tensor(name, proto, raw.to(dtype=dt).contiguous())

                            LOGGER.clear()
                            seen_in_chunk = set()
                            host_items, dma_items, gpu_items = [], [], []
                            est_device = 0
                            dma_budget = min(device_budget, 4 << 30)

                            def _take_device(nb: int) -> bool:
                                nonlocal est_device
                                if not use_device:
                                    return True
                                if est_device > 0 and est_device + nb > device_budget:
                                    return False
                                est_device += nb
                                return True

                            while pos < len(names) and len(seen_in_chunk) < max_weights:
                                name = names[pos]
                                if name in done or name in seen_in_chunk:
                                    pos += 1
                                    continue
                                if quant.is_act_scale_weight(name):
                                    s_proto = refitter.get_weights_prototype(name)
                                    host_items.append((name, s_proto, torch_dtype(s_proto.dtype)))
                                    seen_in_chunk.add(name)
                                    pos += 1
                                    continue
                                if quant.is_weight_scale_weight(name):
                                    w_name = quant.weight_name_of_scale(name)
                                    if w_name in weight_set and w_name in names_set and w_name not in done and w_name not in seen_in_chunk:
                                        name = w_name  # process quantized weight + scale (+ gscale) together as one group
                                    else:
                                        s_proto = refitter.get_weights_prototype(name)
                                        if not quant.is_gscale_weight(name) and not _take_device(_proto_nbytes(s_proto)):
                                            break
                                        gpu_items.append((name, s_proto, torch_dtype(s_proto.dtype), None, None))
                                        seen_in_chunk.add(name)
                                        pos += 1
                                        continue
                                proto, qkind, s_info, gs_info = _quant_info(name)
                                if qkind is not None:
                                    bind_scale = s_info is not None and s_info[0] not in done and s_info[0] not in seen_in_chunk
                                    bind_gscale = gs_info is not None and gs_info[0] not in done and gs_info[0] not in seen_in_chunk
                                    if not _take_device(_proto_nbytes(proto) + (_proto_nbytes(s_info[1]) if bind_scale else 0)):
                                        break
                                    gpu_items.append((name, proto, None, qkind, (s_info, bind_scale, gs_info, bind_gscale)))
                                    seen_in_chunk.add(name)
                                    if bind_scale:
                                        seen_in_chunk.add(s_info[0])
                                    if bind_gscale:
                                        seen_in_chunk.add(gs_info[0])
                                    pos += 1
                                    continue
                                dt = torch_dtype(proto.dtype)
                                nb = proto.size * dt.itemsize
                                if can_pipe and source.needs_gpu(name, dt):
                                    if not _take_device(nb):
                                        break
                                    gpu_items.append((name, proto, dt, None, None))
                                elif (
                                    use_dma
                                    and can_pipe
                                    and stager.pin_nb >= nb >= (1 << 20)
                                    and nb <= dma_budget
                                ):
                                    if est_device > 0 and est_device + nb > dma_budget:
                                        break
                                    est_device += nb
                                    dma_items.append((name, proto, dt))
                                else:
                                    host_items.append((name, proto, dt))
                                seen_in_chunk.add(name)
                                pos += 1

                            for name, proto, dt in host_items:
                                put(name, proto, dt)
                            has_dma = False
                            for name, proto, dt in dma_items:
                                raw = source.tensor(name, None, dt)
                                if raw.dtype != dt:
                                    raw = raw.to(dtype=dt)
                                if not raw.is_cuda:
                                    g = stager.copy_to_gpu(raw)
                                    if g is not None:
                                        bind(name, proto, g, trt.TensorLocation.DEVICE)
                                        has_dma = True
                                        continue
                                bind_tensor(name, proto, raw.contiguous())
                            if gpu_items:
                                stage = lambda n: (None, None, None) if quant.is_any_scale_weight(n) else stager.stage(source.base(n), fast_map.get(n))
                                staged = stage(gpu_items[0][0])
                                for idx, (name, proto, dt, qkind, qpair) in enumerate(gpu_items):
                                    slot, gpu_base, gpu_lora = staged
                                    if idx + 1 < len(gpu_items):
                                        staged = stage(gpu_items[idx + 1][0])
                                    if qkind is not None:
                                        s_info, bind_scale, gs_info, bind_gscale = qpair
                                        put_quant(
                                            name,
                                            proto,
                                            qkind,
                                            s_info,
                                            gs_info,
                                            bind_w=True,
                                            bind_s=bind_scale,
                                            bind_gs=bind_gscale,
                                            gpu_base=gpu_base,
                                            gpu_lora=gpu_lora,
                                            slot=slot,
                                        )
                                        continue
                                    if gpu_base is None:
                                        put(name, proto, dt)
                                        continue
                                    stager.wait_ready(slot)
                                    w = (
                                        source.apply_fast_lora(gpu_base, gpu_lora, dt)
                                        if gpu_lora is not None
                                        else source.apply_on_gpu(name, gpu_base, dt)
                                    ).contiguous()
                                    stager.mark_used(slot)
                                    bind_tensor(name, proto, w)
                                if not has_device:
                                    stager.sync_copy()
                            flush()
                            while True:
                                missing = [n for n in refitter.get_missing_weights() if n not in seen_in_chunk]
                                if not missing:
                                    break
                                missing_set = set(missing)
                                for name in missing:
                                    if name in seen_in_chunk:
                                        continue
                                    if quant.is_weight_scale_weight(name):
                                        w_name = quant.weight_name_of_scale(name)
                                        if w_name in missing_set and w_name not in seen_in_chunk:
                                            put(w_name, missing_set=missing_set)
                                            seen_in_chunk.add(w_name)
                                            continue
                                    put(name, missing_set=missing_set)
                                    seen_in_chunk.add(name)
                                flush()
                            done.update(seen_in_chunk)
                            use_async = ASYNC_REFIT and dev.type == "cuda" and callable(getattr(refitter, "refit_cuda_engine_async", None))
                            if use_async:
                                try:
                                    if has_dma and stager.copy_stream is not None:
                                        torch.cuda.current_stream(dev).wait_stream(stager.copy_stream)
                                    with _non_default_stream(dev, 0) as run_stream:
                                        try:
                                            ok = refitter.refit_cuda_engine_async(run_stream)
                                        finally:
                                            torch.cuda.current_stream(dev).synchronize()
                                finally:
                                    if has_device:
                                        stager.sync_copy()
                                    refitter.release_refit_resources()  # otherwise the refit's scratch VRAM stays allocated for the engine's lifetime
                            else:
                                if has_device:
                                    torch.cuda.synchronize(dev)  # TensorRT reads DEVICE weights on its own stream
                                    stager.clear_pinned()
                                try:
                                    ok = refitter.refit_cuda_engine()
                                finally:
                                    refitter.release_refit_resources()  # otherwise the refit's scratch VRAM stays allocated for the engine's lifetime
                        finally:
                            refitter = None  # py::keep_alive pins self.engine if left in an exception traceback
                            gpu_batch.clear()
                            keep.clear()  # an exception's traceback holds this frame, and with it GBs of weights
                        if not ok:
                            raise RuntimeError("Refitting the engine failed" + (f": {LOGGER.errors[-1]}" if LOGGER.errors else ""))
                        if pos < len(names):
                            gpu.promote_pool()
            finally:
                stager.release()
        return time.perf_counter() - start

    def _set_shapes(self, profile: int, shapes: dict, stream: int):
        self._context()
        if profile != self.profile:
            self._drop_graph()
            self.profile, self.shapes, self._out_shapes, self.memory_bound, self.size = None, {}, {}, False, None
            self._active_key = None
            if not self.context.set_optimization_profile_async(profile, stream):
                raise RuntimeError(f"Could not select optimization profile {profile}")
            self.profile = profile
        for name, shape in shapes.items():
            if self.shapes.get(name) != shape:
                self._drop_graph()
                self.shapes.pop(name, None)
                self._out_shapes.clear()
                self.memory_bound, self.size = False, None
                self._active_key = None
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

    def _copy_graph_outputs(self, dev, into):
        outputs = {}
        out_shapes = self._out_shapes
        for name, dtype in self._outputs:
            shape = out_shapes[name]
            given = into.get(name) if into is not None else None
            if given is not None and tuple(given.shape) == shape and given.dtype == dtype and given.device == dev and given.is_contiguous():
                t = outputs[name] = given
            else:
                t = outputs[name] = torch.empty(shape, dtype=dtype, device=dev)
            if t.numel():
                t.copy_(self._graph_out[name])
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

    def _try_capture_graph(self, feed: dict, shapes: dict, skey, stream: int, into, dev):
        ctx = self.context
        out_shapes = self._out_shapes
        for name, _ in self._outputs:
            if name not in out_shapes:
                out_shapes[name] = tuple(ctx.get_tensor_shape(name))
        static_zeros = frozenset(name for name, _ in self._inputs if getattr(feed[name], "_trt_static_zero", False))
        z_max = max((math.prod(shapes[n]) * dt.itemsize for n, dt in self._inputs if n in static_zeros), default=0)
        io_need = (
            sum(math.prod(shapes[n]) * dt.itemsize for n, dt in self._inputs if n not in static_zeros)
            + z_max
            + sum(math.prod(out_shapes[n]) * dt.itemsize for n, dt in self._outputs)
        )
        try:
            if common.free(dev, trim=False) < io_need + (128 << 20):
                return None
        except Exception:
            return None
        sin = sout = zslab = g = None
        try:
            if static_zeros and z_max > 0:
                zslab = torch.zeros((z_max,), dtype=torch.uint8, device=dev)
            sin = {}
            for name, dtype in self._inputs:
                if name in static_zeros and zslab is not None:
                    nbytes = math.prod(shapes[name]) * dtype.itemsize
                    sin[name] = zslab[:nbytes].view(dtype).view(shapes[name]) if nbytes else torch.empty(shapes[name], dtype=dtype, device=dev)
                else:
                    sin[name] = torch.empty(shapes[name], dtype=dtype, device=dev)
            sout = {name: torch.empty(out_shapes[name], dtype=dtype, device=dev) for name, dtype in self._outputs}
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
            self._graph_streams.clear()
            caller_s = torch.cuda.current_stream(dev)
            with _non_default_stream(dev, stream) as run_stream:
                exec_s = torch.cuda.current_stream(dev)
                for s_obj in (caller_s, exec_s):
                    sid = int(s_obj.cuda_stream)
                    if sid not in self._graph_streams:
                        self._graph_streams.add(sid)
                        for t in sin.values():
                            if t.is_cuda:
                                t.record_stream(s_obj)
                        for t in sout.values():
                            if t.is_cuda:
                                t.record_stream(s_obj)
                        if zslab is not None and zslab.is_cuda:
                            zslab.record_stream(s_obj)
                        if self._zero_buf is not None and self._zero_buf.is_cuda:
                            self._zero_buf.record_stream(s_obj)
                        if self.arena.memory is not None and self.arena.memory.is_cuda:
                            self.arena.memory.record_stream(s_obj)
                capturing = False
                try:
                    try:
                        g.capture_begin(capture_error_mode="thread_local")
                    except TypeError:
                        g.capture_begin()
                    capturing = True
                    ran = ctx.execute_async_v3(run_stream)
                finally:
                    if capturing:
                        g.capture_end()
                if not ran:
                    raise RuntimeError(LOGGER.errors[-1] if LOGGER.errors else "execute_async_v3 returned False during capture")
                g.replay()
            self._graph, self._graph_key, self._graph_arena_version = g, skey, self.arena.version
            self._graph_in, self._graph_out = sin, sout
            self._graph_static_zeros = static_zeros
            self._graph_zero_slab = zslab
            return self._copy_graph_outputs(dev, into)
        except Exception as e:
            g = sin = sout = zslab = None
            if len(self._graph_failed) >= 16:
                self._graph_failed.clear()
            self._graph_failed.add(skey)
            self._drop_graph()
            logger.debug(f"CUDA graph capture skipped for {os.path.basename(self.plan_path)} ({e}); using eager execution.")
            return None

    def _infer_prepared(self, feed: dict, shapes: dict, skey, profile: int, stream: int, into, dev) -> dict:
        has_ref_kv = "ref_kv" in shapes and len(shapes["ref_kv"]) >= 4 and shapes["ref_kv"][3] > 0
        can_graph = (
            self.use_cuda_graph
            and CUDA_GRAPH
            and not PROFILE
            and not has_ref_kv
            and dev.type == "cuda"
            and skey not in self._graph_failed
            and (stream == 0 or torch.cuda.current_stream(dev).cuda_stream == stream)
        )
        if (
            can_graph
            and self._graph is not None
            and self._graph_key == skey
            and self._graph_arena_version == self.arena.version
            and self.arena.memory is not None
        ):
            caller_s = torch.cuda.current_stream(dev)
            sz = self._graph_static_zeros
            for name, _ in self._inputs:
                if name in sz:
                    continue
                t = feed[name]
                if t.numel():
                    self._graph_in[name].copy_(t)
            with _non_default_stream(dev, stream):
                exec_s = torch.cuda.current_stream(dev)
                for s_obj in (caller_s, exec_s):
                    sid = int(s_obj.cuda_stream)
                    if sid not in self._graph_streams:
                        self._graph_streams.add(sid)
                        for t in self._graph_in.values():
                            if t.is_cuda:
                                t.record_stream(s_obj)
                        for t in self._graph_out.values():
                            if t.is_cuda:
                                t.record_stream(s_obj)
                        if self._graph_zero_slab is not None and self._graph_zero_slab.is_cuda:
                            self._graph_zero_slab.record_stream(s_obj)
                        if self._zero_buf is not None and self._zero_buf.is_cuda:
                            self._zero_buf.record_stream(s_obj)
                        if self.arena.memory is not None and self.arena.memory.is_cuda:
                            self.arena.memory.record_stream(s_obj)
                self._graph.replay()
            return self._copy_graph_outputs(dev, into)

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
        if self._graph is not None and (self._graph_key != skey or self._graph_arena_version != self.arena.version):
            self._drop_graph()

        if can_graph and self.ran and self._graph is None and self._graph_warmup_key == skey and not _bg_cuda_busy():
            captured = self._try_capture_graph(feed, shapes, skey, stream, into, dev)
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
            given = into.get(name) if into is not None else None
            if given is not None and tuple(given.shape) == shape and given.dtype == dtype and given.device == dev and given.is_contiguous():
                t = outputs[name] = given
            else:
                t = outputs[name] = torch.empty(shape, dtype=dtype, device=dev)
            ptr = self._tensor_ptr(t, dev)
            if bound.get(name) != ptr:
                ctx.set_tensor_address(name, ptr)
                bound[name] = ptr
        if not stream and dev.type == "cuda":
            side = _exec_entry(dev)[0]
            for t in feed.values():
                if t.is_cuda:
                    t.record_stream(side)
            for t in outputs.values():
                if t.is_cuda:
                    t.record_stream(side)
            if self._zero_buf is not None and self._zero_buf.is_cuda:
                self._zero_buf.record_stream(side)
            if self.arena.memory is not None and self.arena.memory.is_cuda:
                self.arena.memory.record_stream(side)
        LOGGER.clear()
        with _non_default_stream(dev, stream) as run_stream, (
            contextlib.nullcontext() if self.ran else self._taking("as it first ran")
        ):
            ran = ctx.execute_async_v3(run_stream)
        if not ran:
            raise RuntimeError("TensorRT inference failed" + (f": {LOGGER.errors[-1]}" if LOGGER.errors else ""))
        if not self.ran:
            self.ran = True
            gpu.proven()
        if can_graph:
            self._graph_warmup_key = skey
        if PROFILE:
            torch.cuda.current_stream(dev).synchronize()
            with contextlib.suppress(Exception):
                ctx.report_to_profiler()
        return outputs

    def infer(self, feed: dict, profile: int, stream: int, into: dict = None) -> dict:
        dev = common.device()
        with common.on_device(dev):
            side = None if stream else _exec_entry(dev)[0]
            shapes = {}
            zmask = []
            for name, dtype in self._inputs:
                t = feed[name]
                is_zero = bool(getattr(t, "_trt_static_zero", False))
                if t.dtype != dtype or t.device != dev or not t.is_contiguous():
                    t = feed[name] = t.to(device=dev, dtype=dtype).contiguous()
                    if is_zero:
                        t._trt_static_zero = True
                    if side is not None:
                        t.record_stream(side)
                if is_zero:
                    zmask.append(name)
                shapes[name] = tuple(t.shape)
            shapes_key = tuple((name, shapes[name]) for name, _ in self._inputs)
            skey = (profile, shapes_key, tuple(zmask)) if zmask else (profile, shapes_key)

            # Lazy twin IExecutionContext for rapid alternating shape pairs (A -> B -> A within a pass) such as MOSS
            # unequal-length CFG or batched B=2 <-> B=1 CFG shortcuts, without spawning across separate Hires. fix passes.
            if not self._is_twin and self.context is not None and self.ran:
                if skey == self._active_key:
                    self._calls_on_key += 1
                else:
                    if self._alt is not None and self._alt._active_key == skey:
                        try:
                            return self._alt._infer_prepared(feed, shapes, skey, profile, stream, into, dev)
                        except torch.cuda.OutOfMemoryError:
                            self._drop_alt()
                    elif skey == self._last_evicted_key and self._calls_on_key <= 4:
                        if self._alt is not None:
                            try:
                                return self._alt._infer_prepared(feed, shapes, skey, profile, stream, into, dev)
                            except torch.cuda.OutOfMemoryError:
                                self._drop_alt()
                        else:
                            has_room = False
                            with contextlib.suppress(Exception):
                                has_room = common.free(dev, trim=False) >= (256 << 20)
                            if has_room:
                                alt = self.twin()
                                try:
                                    out = alt._infer_prepared(feed, shapes, skey, profile, stream, into, dev)
                                    self._alt = alt
                                    return out
                                except Exception:
                                    alt._drop_context()
                                    alt.engine = None
                                    if alt.extra:
                                        gpu.unloaded(alt.owner, alt.extra)
                                        alt.extra = 0
                    self._last_evicted_key = self._active_key
                    self._calls_on_key = 1

            return self._infer_prepared(feed, shapes, skey, profile, stream, into, dev)

    def release_activations(self):
        self._drop_graph()
        if self._alt is not None:
            self._alt._drop_graph()
            self._alt.memory_bound = False
        self._last_evicted_key = None
        self._calls_on_key = 0
        self.arena.release()
        self.memory_bound = False


_exec_streams = {}  # device index -> (Stream, ready Event, done Event)


def _device_index(dev) -> int:
    return dev.index if dev.index is not None else torch.cuda.current_device()


def _exec_entry(dev):
    index = _device_index(dev)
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
