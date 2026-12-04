# Routes TensorRT VRAM allocations through PyTorch's caching allocator so both share free memory and reForge sees TRT
# usage (and avoids --cuda-malloc driver-pool in-use drift). Disabled by TRT_EXTENSION_TORCH_ALLOCATOR=0 or own_allocator.
import contextlib
import ctypes
import os
import threading

import torch

from .. import common
from ..common import gib, logger

_lock = threading.RLock()
_pool_sync_lock = threading.Lock()  # lock order is strictly _pool_sync_lock -> _lock (never inverted)
_live = {}  # address given to TensorRT -> (base allocated by PyTorch, bytes, owner, device)
_ledger = {}  # owner -> bytes TensorRT currently holds through PyTorch's allocator
_peaks = {}
_held = {}  # owner -> VRAM held across loads (counts any allocator)
_owners = []
_failures = 0
_allocator = None
_retired = []  # allocators of runtimes replaced by retire(): TensorRT may still call them

# Bounded two-stage scratch pool for Engine.refit() so freed transient buffers reuse via batched sync instead of per-free stalls.
POOL_BUDGET = 128 * 2**20
POOL_MIN_BUDGET = 32 * 2**20
_pool_depth = 0
_pool_budget = POOL_BUDGET
_pool_promote = POOL_BUDGET // 2
_pool_ready = []  # [(base, cap, owner, dev), ...] verified idle on all streams
_pool_pending = []  # [(base, cap, owner, dev), ...] freed by TensorRT, awaiting synchronize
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
    if owner in _peaks:
        _peaks[owner] = max(_peaks[owner], _ledger[owner])


def _sync_device(dev) -> bool:
    for again in (False, True):
        try:
            torch.cuda.synchronize(dev)
            return True
        except Exception as e:
            if again:
                logger.warning(f"Couldn't synchronize {dev} before freeing TensorRT's VRAM: {e}")
                return False


def _delete_one(base, size: int, dev=None, warn: bool = True) -> bool:
    for again in (False, True):
        try:
            if dev is not None:
                torch.cuda.synchronize(dev)  # TensorRT may still use it on its own stream
            torch.cuda.caching_allocator_delete(base)
            return True
        except Exception as e:  # stale CUDA error on first call clears it; retry once
            if again and warn:
                logger.warning(f"Couldn't free {gib(size)} of TensorRT's VRAM: {e}")
    return False


def _delete_blocks(blocks):
    freed = [(owner, size) for base, size, owner, _ in blocks if _delete_one(base, size)]
    if freed:
        with _lock:
            for owner, size in freed:
                _sub_locked(_ledger, owner, size)


def promote_pool(trim_to: int = None, flush: bool = False):
    global _pool_ready_bytes, _pool_pending_bytes
    with _pool_sync_lock:
        with _lock:
            rbatch = list(_pool_ready) if flush else []
            if flush:
                _pool_ready.clear()
                _pool_ready_bytes = 0
            pbatch = list(_pool_pending)
            _pool_pending.clear()
            _pool_pending_bytes = 0
        if flush and not rbatch and not pbatch:
            return
        synced, failed, ok_by_dev = [], [], {}
        for entry in pbatch:
            d = entry[3]
            if d not in ok_by_dev:
                ok_by_dev[d] = _sync_device(d)
            (synced if ok_by_dev[d] else failed).append(entry)
        evict = rbatch
        with _lock:
            if failed:
                _pool_pending.extend(failed)
                _pool_pending_bytes += sum(e[1] for e in failed)
            if flush or _pool_depth == 0:
                evict.extend(synced)
                if not flush:
                    evict.extend(_pool_ready)
                    _pool_ready.clear()
                    _pool_ready_bytes = 0
            else:
                if synced:
                    _pool_ready.extend(synced)
                    _pool_ready_bytes += sum(e[1] for e in synced)
                cap_limit = _pool_budget if trim_to is None else trim_to
                while _pool_ready_bytes > cap_limit and _pool_ready:
                    item = _pool_ready.pop(0)
                    _pool_ready_bytes -= item[1]
                    evict.append(item)
        if evict:
            _delete_blocks(evict)


@contextlib.contextmanager
def refit_pool(budget: int = None):
    global _pool_depth, _pool_budget, _pool_promote
    with _lock:
        if _pool_depth == 0:
            if budget is None:
                try:
                    free_b, _ = torch.cuda.mem_get_info(common.device())
                    budget = min(POOL_BUDGET, max(POOL_MIN_BUDGET, free_b // 16))
                except Exception:
                    budget = POOL_BUDGET
            _pool_budget = max(POOL_MIN_BUDGET, int(budget))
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


def _take_ready_locked(size: int, alignment: int, dev):
    global _pool_ready_bytes
    best_i, best_cap = -1, None
    max_cap = max(size * 2, size + 256 * 1024)
    for i, (base, cap, _, bd) in enumerate(_pool_ready):
        if bd != dev or cap > max_cap:
            continue
        addr = _align(base, alignment)
        if base + cap >= addr + size and (best_cap is None or cap < best_cap):
            best_i, best_cap = i, cap
            if cap == size:
                break
    if best_i >= 0:
        item = _pool_ready.pop(best_i)
        _pool_ready_bytes -= item[1]
        return item
    return None


def _allocate(size: int, alignment: int) -> int:
    global _failures
    if size <= 0:
        return 0
    alignment = max(int(alignment or 1), 1)
    dev = common.device()
    with _lock:
        if _pool_depth > 0 and _pool_ready:
            reused = _take_ready_locked(size, alignment, dev)
            if reused is not None:
                base, cap, old_owner, _ = reused
                addr = _align(base, alignment)
                owner = _owners[-1] if _owners else None
                _live[addr] = (base, cap, owner, dev)
                if owner != old_owner:
                    _sub_locked(_ledger, old_owner, cap)
                    _ledger_add_locked(owner, cap)
                return addr
    # Native allocator aligns to 512B and cudaMallocAsync to 256B; exact size avoids pushing power-of-2 buffers across buckets.
    extra = 0 if alignment <= 256 else alignment - 1
    req = size + extra
    base = None
    for flushed in (False, True):
        oom = False
        for again in (False, True):
            try:
                base = torch.cuda.caching_allocator_alloc(req, dev.index)
                if not extra and base % alignment:
                    torch.cuda.caching_allocator_delete(base)
                    base, extra, req = None, alignment - 1, size + alignment - 1
                    base = torch.cuda.caching_allocator_alloc(req, dev.index)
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
    if base is None:
        with _lock:
            _failures += 1
        return 0
    address = _align(base, alignment)
    with _lock:
        owner = _owners[-1] if _owners else None
        _live[address] = (base, req, owner, dev)
        _ledger_add_locked(owner, req)
    return address


_synced_free_depth = {}  # dev_index -> refcount when caller already synchronized dev before bulk TRT teardown


@contextlib.contextmanager
def synced_free(dev=None):
    """Synchronizes `dev` once so bulk TRT teardown skips redundant per-block cudaDeviceSynchronize calls."""
    if dev is None:
        dev = common.device()
    if not isinstance(dev, torch.device) or dev.type != "cuda":
        yield
        return
    key = common.device_index(dev)
    with _lock:
        nested = _synced_free_depth.get(key, 0) > 0
        if nested:
            _synced_free_depth[key] += 1
    if not nested:
        if not _sync_device(dev):
            yield
            return
        with _lock:
            _synced_free_depth[key] = _synced_free_depth.get(key, 0) + 1
    try:
        yield
    finally:
        with _lock:
            left = _synced_free_depth.get(key, 1) - 1
            if left > 0:
                _synced_free_depth[key] = left
            else:
                _synced_free_depth.pop(key, None)


def _free(memory) -> bool:
    global _pool_pending_bytes
    address = _pointer(memory)
    if not address:
        return True
    with _lock:
        entry = _live.pop(address, None)
        if entry is None:
            return False
        if _pool_depth > 0:
            _pool_pending.append(entry)
            _pool_pending_bytes += entry[1]
            over_budget = _pool_ready_bytes + _pool_pending_bytes > _pool_budget
            need_promote = _pool_pending_bytes >= _pool_promote or over_budget
            trim_to = _pool_budget // 2 if over_budget else _pool_budget
            skip_sync = False
        else:
            need_promote = None
            skip_sync = _synced_free_depth.get(common.device_index(entry[3]), 0) > 0
    if need_promote is not None:
        if need_promote:
            promote_pool(trim_to)
        return True
    base, size, owner, dev = entry
    if not _delete_one(base, size, None if skip_sync else dev):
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
    for base, size, _, dev in entries:
        _delete_one(base, size, dev, warn=False)


@contextlib.contextmanager
def owner(name):  # global stack, not per-thread: TRT allocates on internal threads and loads run sequentially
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
        _peaks[name] = entered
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
            through = _ledger.get(name, 0) - entered
            most = _peaks.pop(name, entered) - entered
            grew = max(grew, through)
            base = _held.get(name, 0)
            _held[name] = base + grew
            result.update(grew=grew, held=base + grew, peak=base + max(grew, most + max(0, grew - max(through, 0))), failures=_failures - failed)


def counting(name) -> bool:
    with _lock:
        return name in _peaks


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
