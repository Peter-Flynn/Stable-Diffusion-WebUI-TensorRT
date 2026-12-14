# Routes TensorRT VRAM allocations through PyTorch's caching allocator so both share free memory and reForge sees TRT
# usage (and avoids --cuda-malloc driver-pool in-use drift). Disabled by TRT_EXTENSION_TORCH_ALLOCATOR=0 or own_allocator.
import bisect
import contextlib
import ctypes
import os
import threading

import torch

from .. import common
from ..common import gib, logger

_lock = threading.RLock()
_pool_sync_lock = threading.Lock()  # lock order is strictly _pool_sync_lock -> _lock (never inverted)
_live = {}  # address given to TensorRT -> (base, bytes, owner, device, raw)
_ledger = {}  # owner -> bytes TensorRT currently holds through PyTorch's allocator
_loading = set()
_held = {}  # owner -> VRAM held across loads (counts any allocator)
_owners = []
_failures = 0
_allocator = None
_retired = []  # allocators of runtimes replaced by retire(): TensorRT may still call them

# Bounded two-stage scratch pool for Engine.refit() so freed transient buffers reuse via batched sync instead of per-free stalls.
POOL_BUDGET = 512 * 2**20
POOL_MIN_BUDGET = 32 * 2**20
_pool_depth = 0
_pool_budget = POOL_BUDGET
_pool_promote = POOL_BUDGET // 2
_pool_ready = {}  # dev_idx -> {cap: [(base, cap, owner, dev, raw), ...]} verified idle on all streams
_pool_caps = {}  # dev_idx -> sorted list of non-empty caps in _pool_ready[dev_idx]
_pool_pending = []  # [(base, cap, owner, dev, raw), ...] freed by TensorRT, awaiting synchronize
_pool_ready_bytes = 0
_pool_pending_bytes = 0

_CAPSULE_GET_PTR = ctypes.pythonapi.PyCapsule_GetPointer
_CAPSULE_GET_PTR.restype = ctypes.c_void_p
_CAPSULE_GET_PTR.argtypes = [ctypes.py_object, ctypes.c_char_p]


def _pointer(memory) -> int:
    if memory is None:
        return 0
    if isinstance(memory, int):
        return memory
    return int(_CAPSULE_GET_PTR(memory, None) or 0)


def _sub_locked(mapping: dict, key, size: int):
    left = mapping.get(key, 0) - size
    if left > 0:
        mapping[key] = left
    else:
        mapping.pop(key, None)


def _ledger_add_locked(owner, size: int):
    _ledger[owner] = _ledger.get(owner, 0) + size


def _sync_device(dev) -> bool:
    for again in (False, True):
        try:
            torch.cuda.synchronize(dev)
            return True
        except Exception as e:
            if again:
                logger.warning(f"Couldn't synchronize {dev} before freeing TensorRT's VRAM: {e}")
                return False


_cudart_api = None  # None: unprobed, False: unavailable, (lib, malloc_fn, free_fn, get_err_fn): ready


def _cudart_candidates():
    import glob

    major = (getattr(torch.version, "cuda", None) or "").split(".")[0]
    torch_dir = os.path.dirname(torch.__file__)
    majors = [m for m in (major, "13", "12") if m]
    seen = set()

    def _emit(items):
        for x in items:
            if x not in seen:
                seen.add(x)
                yield x

    if os.name == "nt":
        # Windows NVIDIA wheels place DLLs in nvidia/*/bin/ or nvidia/*/bin/x86_64/ (lib/ holds import .lib files).
        nv_dirs = [os.path.join(torch_dir, "..", "nvidia", "*", d) for d in ("bin", os.path.join("bin", "*"), "lib")]
        pats = ([f"cudart64_{major}.dll"] if major else []) + ["cudart64_*.dll"]
        names = [f"cudart64_{m}.dll" for m in majors]
    else:
        yield None
        nv_dirs = [os.path.join(torch_dir, "..", "nvidia", "*", "lib")]
        pats = ([f"libcudart.so.{major}*"] if major else []) + ["libcudart.so*"]
        names = [*(f"libcudart.so.{m}" for m in majors), "libcudart.so"]
    dirs = [os.path.join(torch_dir, "lib"), *nv_dirs]
    yield from _emit(p for d in dirs for p in glob.glob(os.path.join(d, pats[0])))
    yield from _emit(names)
    if len(pats) > 1:
        yield from _emit(p for d in dirs for p in glob.glob(os.path.join(d, pats[1])))


def _cudart():
    global _cudart_api
    if _cudart_api is not None:
        return _cudart_api or None
    with _lock:
        if _cudart_api is not None:
            return _cudart_api or None
        for cand in _cudart_candidates():
            try:
                lib = ctypes.CDLL(cand)
                malloc_fn, free_fn, err_fn = lib.cudaMalloc, lib.cudaFree, lib.cudaGetLastError
                malloc_fn.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
                malloc_fn.restype = ctypes.c_int
                free_fn.argtypes = [ctypes.c_void_p]
                free_fn.restype = ctypes.c_int
                err_fn.argtypes = []
                err_fn.restype = ctypes.c_int
                _cudart_api = (lib, malloc_fn, free_fn, err_fn)
                return _cudart_api
            except (OSError, AttributeError):
                continue
        _cudart_api = False
        return None


def clear_cuda_error(dev=None):
    api = _cudart()
    if api is None:
        return
    with common.on_device(dev if dev is not None else common.device()):
        api[3]()


def _raw_alloc(req: int, dev):
    api = _cudart()
    if api is None:
        return None
    _, malloc_fn, _, err_fn = api
    ptr = ctypes.c_void_p()
    with common.on_device(dev):
        rc = int(malloc_fn(ctypes.byref(ptr), ctypes.c_size_t(req)))
        if rc != 0:
            err_fn()
            return 0
    return int(ptr.value or 0)


def _raw_free(base: int, dev) -> bool:
    api = _cudart()
    if api is None:
        return False
    _, _, free_fn, err_fn = api
    with common.on_device(dev):
        rc = int(free_fn(ctypes.c_void_p(int(base))))
        if rc != 0:
            err_fn()
            return False
    return True


def _delete_one(base, size: int, dev, *, sync: bool = False, warn: bool = True, raw: bool = False) -> bool:
    for again in (False, True):
        try:
            if sync and dev is not None:
                torch.cuda.synchronize(dev)  # TensorRT may still use it on its own stream
            if raw:
                if _raw_free(base, dev if dev is not None else common.device()):
                    return True
                if again and warn:
                    logger.warning(f"Couldn't free {gib(size)} of TensorRT's VRAM via cudaFree")
                continue
            torch.cuda.caching_allocator_delete(base)
            return True
        except Exception as e:  # stale CUDA error on first call clears it; retry once
            if again and warn:
                logger.warning(f"Couldn't free {gib(size)} of TensorRT's VRAM: {e}")
    return False


def _delete_blocks(blocks):
    freed = [(owner, size) for base, size, owner, d, raw in blocks if _delete_one(base, size, d, raw=raw)]
    if freed:
        with _lock:
            for owner, size in freed:
                _sub_locked(_ledger, owner, size)


def _drain_ready_locked() -> list:
    global _pool_ready_bytes
    items = [item for buckets in _pool_ready.values() for lst in buckets.values() for item in lst]
    _pool_ready.clear()
    _pool_caps.clear()
    _pool_ready_bytes = 0
    return items


def _put_ready_locked(item):
    global _pool_ready_bytes
    cap = item[1]
    d_idx = common.device_index(item[3])
    buckets = _pool_ready.get(d_idx)
    if buckets is None:
        _pool_ready[d_idx] = {cap: [item]}
        _pool_caps[d_idx] = [cap]
    else:
        lst = buckets.get(cap)
        if lst is None:
            buckets[cap] = [item]
            bisect.insort(_pool_caps[d_idx], cap)
        else:
            lst.append(item)
    _pool_ready_bytes += cap


def _pop_ready_bucket_locked(d_idx: int, cap: int, idx: int = None, pos: int = -1):
    global _pool_ready_bytes
    buckets = _pool_ready[d_idx]
    lst = buckets[cap]
    item = lst.pop(pos)
    if not lst:
        del buckets[cap]
        caps = _pool_caps[d_idx]
        caps.pop(bisect.bisect_left(caps, cap) if idx is None else idx)
        if not caps:
            del _pool_caps[d_idx]
            del _pool_ready[d_idx]
    _pool_ready_bytes -= item[1]
    return item


def promote_pool(trim_to: int = None, flush: bool = False):
    global _pool_pending_bytes
    with _pool_sync_lock:
        with _lock:
            rbatch = _drain_ready_locked() if flush else []
            pbatch = list(_pool_pending)
            _pool_pending.clear()
            _pool_pending_bytes = 0
        if flush and not rbatch and not pbatch:
            return
        synced, failed, ok_by_dev = [], [], {}
        for entry in pbatch:
            d = entry[3]
            d_idx = common.device_index(d)
            if d_idx not in ok_by_dev:
                ok_by_dev[d_idx] = _sync_device(d)
            (synced if ok_by_dev[d_idx] else failed).append(entry)
        evict = rbatch
        with _lock:
            if failed:
                _pool_pending.extend(failed)
                _pool_pending_bytes += sum(e[1] for e in failed)
            if flush or _pool_depth == 0:
                evict.extend(synced)
                if not flush:
                    evict.extend(_drain_ready_locked())
            else:
                cap_limit = _pool_budget if trim_to is None else trim_to
                for item in synced:
                    if item[1] > cap_limit:
                        evict.append(item)
                    else:
                        _put_ready_locked(item)
                while _pool_ready_bytes > cap_limit and _pool_caps:
                    d_idx = max(_pool_caps, key=lambda k: _pool_caps[k][-1])
                    caps = _pool_caps[d_idx]
                    evict.append(_pop_ready_bucket_locked(d_idx, caps[-1], len(caps) - 1))
        if evict:
            _delete_blocks(evict)


@contextlib.contextmanager
def refit_pool(budget: int = None):
    global _pool_depth, _pool_budget, _pool_promote
    est = None
    if budget is None and _pool_depth == 0:
        try:
            free_b = common.free(common.device(), trim=False)
            est = min(POOL_BUDGET, max(POOL_MIN_BUDGET, free_b // 8))
        except Exception:
            est = POOL_BUDGET
    with _lock:
        if _pool_depth == 0:
            b = POOL_BUDGET if (budget is None and est is None) else (est if budget is None else budget)
            _pool_budget = max(POOL_MIN_BUDGET, int(b))
            _pool_promote = _pool_budget // 2
        _pool_depth += 1
    try:
        yield
    finally:
        with _lock:
            _pool_depth -= 1
            done = _pool_depth == 0
        if done:
            promote_pool(flush=True)


def _align(base: int, alignment: int) -> int:
    return (base + alignment - 1) // alignment * alignment


def _take_ready_locked(size: int, alignment: int, dev_idx: int):
    buckets = _pool_ready.get(dev_idx)
    if not buckets:
        return None
    exact = buckets.get(size)
    if exact and exact[-1][0] % alignment == 0:
        return _pop_ready_bucket_locked(dev_idx, size)
    caps = _pool_caps[dev_idx]
    max_cap = max(size * 2, size + 256 * 1024)
    idx = bisect.bisect_left(caps, size)
    while idx < len(caps):
        cap = caps[idx]
        if cap > max_cap:
            break
        lst = buckets[cap]
        if cap >= size + alignment - 1 or lst[-1][0] % alignment == 0:
            return _pop_ready_bucket_locked(dev_idx, cap, idx)
        for i in range(len(lst) - 1, -1, -1):
            base = lst[i][0]
            if base + cap >= _align(base, alignment) + size:
                return _pop_ready_bucket_locked(dev_idx, cap, idx, pos=i)
        idx += 1
    return None


def _allocate(size: int, alignment: int) -> int:
    global _failures
    if size <= 0:
        return 0
    alignment = max(int(alignment or 1), 1)
    dev = common.device()
    dev_idx = common.device_index(dev)
    with _lock:
        in_pool = _pool_depth > 0
        if in_pool and _pool_ready:
            reused = _take_ready_locked(size, alignment, dev_idx)
            if reused is not None:
                base, cap, old_owner, _, raw = reused
                addr = _align(base, alignment)
                owner = _owners[-1] if _owners else None
                _live[addr] = (base, cap, owner, dev, raw)
                if owner != old_owner:
                    _sub_locked(_ledger, old_owner, cap)
                    _ledger_add_locked(owner, cap)
                return addr
    # Native allocator aligns to 512B and cudaMallocAsync/cudaMalloc to 256B; exact size avoids bucket rounding.
    extra = 0 if alignment <= 256 else alignment - 1
    req = size + extra
    base, raw = None, False
    # Under --cuda-malloc, PyTorch's caching_allocator_alloc invokes cudaMallocAsync on a stream-0-poisoned mempool,
    # stalling across TRT Refitter's blocking streams (~1.2s on SDXL FP8); pooled cudaMalloc bypasses that mempool.
    if in_pool and dev.type == "cuda" and backend() == "cudaMallocAsync":
        for retried in (False, True):
            got = _raw_alloc(req, dev)
            if got is None:
                break
            if got:
                if not extra and got % alignment:
                    _raw_free(got, dev)
                    extra, req = alignment - 1, size + alignment - 1
                    got = _raw_alloc(req, dev) or 0
                if got:
                    base, raw = got, True
                    break
            if retried:
                break
            promote_pool(flush=True)
            common.trim()
    if base is None:
        for flushed in (False, True):
            oom = False
            for again in (False, True):
                try:
                    base = torch.cuda.caching_allocator_alloc(req, dev_idx)
                    if not extra and base % alignment:
                        torch.cuda.caching_allocator_delete(base)
                        base, extra, req = None, alignment - 1, size + alignment - 1
                        base = torch.cuda.caching_allocator_alloc(req, dev_idx)
                    break
                except torch.cuda.OutOfMemoryError:
                    oom = True
                    break
                except Exception as e:
                    # Under --cuda-malloc, PyTorch first surfaces any prior thread CUDA error and clears it; retry once.
                    if again:
                        logger.debug(f"PyTorch's allocator refused TensorRT {gib(size)}: {e}")
            if base is not None or flushed or not oom:
                break
            with _lock:
                has_pool = _pool_depth > 0 and bool(_pool_ready or _pool_pending)
            if not has_pool:
                break
            promote_pool(flush=True)
            common.trim()
    if base is None:
        with _lock:
            _failures += 1
        return 0
    address = _align(base, alignment)
    with _lock:
        owner = _owners[-1] if _owners else None
        _live[address] = (base, req, owner, dev, raw)
        _ledger_add_locked(owner, req)
    return address


# Per-thread dev_index -> refcount when the caller synchronized dev before bulk TRT teardown.
_synced_free_tls = threading.local()


def _synced_free_map() -> dict:
    depths = getattr(_synced_free_tls, "depths", None)
    if depths is None:
        depths = _synced_free_tls.depths = {}
    return depths


@contextlib.contextmanager
def synced_free(dev=None):
    dev = common.device() if dev is None else torch.device(dev)
    if dev.type != "cuda":
        yield
        return
    key = common.device_index(dev)
    depths = _synced_free_map()
    nested = depths.get(key, 0) > 0
    if not nested and not _sync_device(dev):
        yield
        return
    depths[key] = depths.get(key, 0) + 1
    try:
        yield
    finally:
        left = depths.get(key, 0) - 1
        if left > 0:
            depths[key] = left
        else:
            depths.pop(key, None)


def _free(memory) -> bool:
    global _pool_pending_bytes
    address = _pointer(memory)
    if not address:
        return True
    depths = getattr(_synced_free_tls, "depths", None)
    with _lock:
        entry = _live.pop(address, None)
        if entry is None:
            return False
        if _pool_depth > 0 and entry[1] <= _pool_budget:
            _pool_pending.append(entry)
            _pool_pending_bytes += entry[1]
            over_budget = _pool_ready_bytes + _pool_pending_bytes > _pool_budget
            need_promote = _pool_pending_bytes >= _pool_promote or over_budget
            trim_to = _pool_budget // 2 if over_budget else _pool_budget
            skip_sync = False
        else:
            need_promote = None
            skip_sync = bool(depths) and depths.get(common.device_index(entry[3]), 0) > 0
    if need_promote is not None:
        if need_promote:
            promote_pool(trim_to)
        return True
    base, size, owner, dev, raw = entry
    if not _delete_one(base, size, dev, sync=not skip_sync, raw=raw):
        with _lock:
            _live[address] = entry
        return False
    with _lock:
        _sub_locked(_ledger, owner, size)
    return True


def _make_allocator():
    import tensorrt as trt

    class TorchAllocator(trt.IGpuAllocator):
        # TRT bindings expect a plain int (not a capsule) and nothing may raise back into C++.
        def __init__(self):
            trt.IGpuAllocator.__init__(self)

        def allocate(self, size, alignment, flags):
            try:
                return _allocate(size, alignment)
            except Exception:
                return 0

        def deallocate(self, memory):
            try:
                return _free(memory)
            except Exception:
                return False

        def allocate_async(self, size, alignment, flags, stream):
            return self.allocate(size, alignment, flags)

        def deallocate_async(self, memory, stream):
            return self.deallocate(memory)

        def reallocate(self, address, alignment, new_size):
            return 0

    return TorchAllocator()


def backend() -> str:
    try:
        return torch.cuda.get_allocator_backend()
    except Exception:
        return "native"


def attach(runtime) -> bool:
    global _allocator
    if os.environ.get("TRT_EXTENSION_TORCH_ALLOCATOR", "").lower() in ("0", "false", "no"):
        logger.info("TensorRT manages its own VRAM (TRT_EXTENSION_TORCH_ALLOCATOR is off).")
        return False
    try:
        allocator = _make_allocator()
        runtime.gpu_allocator = allocator
        with _lock:
            _allocator = allocator  # TensorRT doesn't keep the Python object alive
        return True
    except Exception as e:
        logger.warning(f"Couldn't give TensorRT PyTorch's allocator, so TensorRT manages its own VRAM: {e}")
        return False


def attached() -> bool:
    return _allocator is not None


_proven = False


def proven():
    global _proven
    _proven = True


def failures() -> int:
    with _lock:
        return _failures


def suspect(failures_before: int, name=None) -> bool:
    with _lock:
        others = any(n for o, n in _ledger.items() if o != name)
        return _allocator is not None and not _proven and _failures == failures_before and not others


def retire():
    global _allocator
    promote_pool(flush=True)
    with _lock:
        entries = list(_live.values())
        _live.clear()
        _ledger.clear()
        if _allocator is not None:
            _retired.append(_allocator)
            _allocator = None
    for d in {common.device_index(e[3]): e[3] for e in entries}.values():
        _sync_device(d)
    for base, size, _, dev, raw in entries:
        _delete_one(base, size, dev, warn=False, raw=raw)


# Global stack, not per-thread: TRT allocates on internal threads and loads run sequentially.
@contextlib.contextmanager
def owner(name):
    with _lock:
        _owners.append(name)
    try:
        yield
    finally:
        with _lock:
            _owners.pop()


def held(name) -> int:
    with _lock:
        return _held.get(name, 0)


def ledger(name) -> int:
    with _lock:
        return _ledger.get(name, 0)


def in_use() -> int:
    dev = common.device()
    free, total = torch.cuda.mem_get_info(dev)
    stats = torch.cuda.memory_stats(dev)
    return total - free - int(stats.get("reserved_bytes.all.current", 0)) + int(stats.get("allocated_bytes.all.current", 0))


@contextlib.contextmanager
def loading(name):
    result = {}
    try:
        before = in_use()
    except Exception:
        before = None
    with _lock:
        entered = _ledger.get(name, 0)
        _loading.add(name)
        failed = _failures
    try:
        with owner(name):
            yield result
    finally:
        try:
            grew = max(0, in_use() - before) if before is not None else 0
        except Exception:
            grew = 0
        with _lock:
            _loading.discard(name)
            grew = max(grew, _ledger.get(name, 0) - entered)
            base = _held.get(name, 0)
            _held[name] = base + grew
            result.update(grew=grew, held=base + grew, failures=_failures - failed)


def counting(name) -> bool:
    with _lock:
        return name in _loading


def grew(name, nbytes: int):
    if nbytes > 0:
        with _lock:
            _held[name] = _held.get(name, 0) + nbytes


def unloaded(name, nbytes: int):
    with _lock:
        _sub_locked(_held, name, nbytes)


def forget(name):
    with _lock:
        _held.pop(name, None)


def by_owner() -> list:
    with _lock:
        return [(o or "unattributed", n) for o, n in sorted(_ledger.items(), key=lambda kv: -kv[1]) if n]
