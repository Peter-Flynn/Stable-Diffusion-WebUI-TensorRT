# Keeps serialized engines (with weights) in OS-reclaimable RAM so reloads skip refitting.
# Linux 4.12+: private mmap released with MADV_FREE; two-word page markers detect kernel reclamation before use.
# Windows 8.1+: VirtualAlloc with OfferVirtualMemory / ReclaimVirtualMemory.
# Where allocations count against a commit limit (Windows, Linux overcommit_memory=2), a watcher thread drops LRU
# entries whenever available commit falls under FLOOR of the limit.
import concurrent.futures
import contextlib
import ctypes
import functools
import mmap
import os
import re
import sys
import threading
import time
from dataclasses import dataclass

import numpy as np

from .common import gib, logger

FLOOR = 0.05
READS = 5  # retries reading OS memory counts before keeping anyway
INTERVAL = 2.0  # seconds between commit-limit checks while engines are kept
PAGE = mmap.PAGESIZE
CHUNK = 64 << 20  # Linux releases each CHUNK via MADV_FREE as it's copied
_FILL_SUB = 8 << 20  # L3-friendly sub-chunk for parallel memcpy + page-marking
_TAKE_STEP = 512  # 512 pages = 32 KiB of first cachelines (fits in L1d)
_MADV_DONTNEED, _MADV_FREE, _MADV_DONTFORK, _MADV_HUGEPAGE = 4, 8, 10, 14
_MARKS = (0x5452545245464954, 0x4B45505452414D53)  # nonzero words; kernel-reclaimed pages read as zeros
_OFFER_PRIORITY = 2  # VmOfferPriorityLow: Windows discards lower priorities first


def _fill_workers() -> int:
    return min(8, max(1, os.cpu_count() or 2))


_WORK_POOL = None
_WORK_POOL_LOCK = threading.Lock()


def _work_pool():
    global _WORK_POOL
    if _WORK_POOL is None:
        with _WORK_POOL_LOCK:
            if _WORK_POOL is None:
                _WORK_POOL = concurrent.futures.ThreadPoolExecutor(
                    max_workers=_fill_workers(), thread_name_prefix="trt-refit-work"
                )
    return _WORK_POOL


class _Memory:
    def __init__(self, nbytes: int):
        self.nbytes = nbytes
        self.size = -(-nbytes // PAGE) * PAGE
        self._state = threading.Lock()
        self._open = self._doomed = self._freed = False
        self._fill_done = threading.Event()
        self._fill_done.set()
        self._give_done = threading.Event()
        self._give_done.set()
        self._fill_error = None

    def _can_async_give(self) -> bool:
        return False

    def start_fill(self):
        with self._state:
            self._fill_error = None
            self._fill_done.clear()

    def _end_fill(self, error=None) -> bool:
        # Records fill result and releases failed/doomed memory while keeping _fill_done unset so waiters wait until
        # on_error and _pending_fills cleanup finish. Returns True iff on_error should be notified.
        with self._state:
            self._fill_error = error
            report = error is not None and not self._doomed
            if error is not None or self._doomed:
                self._release()
            return report

    def _complete_fill(self):
        # Holds _state across the final _doomed check and _fill_done.set() so free() cannot miss _release().
        with self._state:
            if self._fill_error is not None or self._doomed:
                self._release()
            self._fill_done.set()

    def wait_fill(self):
        self._fill_done.wait()
        self._give_done.wait()

    def _fill_chunks(self, total: int, copy_span, after_chunk=None) -> bool:
        workers = _fill_workers() if total >= (16 << 20) else 1
        pool = _work_pool() if workers > 1 else None
        for start in range(0, total, CHUNK):
            if self._doomed:
                return False
            end = min(start + CHUNK, total)
            if pool is None:
                copy_span((start, end))
            else:
                fs = []
                try:
                    for s in range(start, end, _FILL_SUB):
                        fs.append(pool.submit(copy_span, (s, min(s + _FILL_SUB, end))))
                    for f in fs:
                        f.result()
                finally:
                    if fs:
                        concurrent.futures.wait(fs)
            if after_chunk is not None:
                after_chunk(start, end)
        return not self._doomed

    @contextlib.contextmanager
    def open(self):
        while True:
            self._fill_done.wait()
            self._give_done.wait()
            with self._state:
                if not self._fill_done.is_set() or not self._give_done.is_set():
                    continue
                try:
                    whole = not self._freed and not self._doomed and self._fill_error is None and self._take()
                except Exception as e:
                    logger.warning(f"Couldn't check a kept engine's memory: {e}")
                    whole = False
                if not whole:
                    self._release()
                self._open = whole
                break
        if not whole:
            yield None
            return
        full = self._view()
        data = full[: self.nbytes]
        try:
            yield data
        finally:
            data.release()
            full.release()
            run_async = False
            with self._state:
                self._open = False
                if self._doomed:
                    self._release()
                elif self._can_async_give():
                    self._give_done.clear()
                    run_async = True
                elif not self._give():
                    self._release()
            if run_async:
                _schedule_give(self)

    def free(self):
        # Memory that's open, filling, or giving is freed when that operation exits.
        with self._state:
            if self._open or not self._fill_done.is_set() or not self._give_done.is_set():
                self._doomed = True
            else:
                self._release()

    @property
    def freed(self) -> bool:
        return self._freed or self._doomed

    def resident(self) -> int:
        return 0 if self.freed or not self._fill_done.is_set() else self.size

    def intact(self) -> bool:
        self._fill_done.wait()
        self._give_done.wait()
        return not self.freed and self._fill_error is None and self.resident() == self.size


class _LinuxMemory(_Memory):
    pagemap = True  # whether /proc/self/pagemap shows which pages are in RAM; _supported() probes

    def __init__(self, nbytes: int):
        super().__init__(nbytes)
        self._map = mmap.mmap(-1, self.size, flags=mmap.MAP_PRIVATE, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        # MADV_DONTFORK keeps forked children from sharing pages (MADV_FREE skips shared pages); MADV_HUGEPAGE speeds copy/check.
        for advice in (_MADV_DONTFORK, _MADV_HUGEPAGE):
            with contextlib.suppress(OSError):
                self._map.madvise(advice)
        view = np.frombuffer(self._map, dtype=np.uint8)
        self._address = view.ctypes.data
        del view
        self._saved = np.empty((self.size // PAGE, 2), dtype=np.uint64)

    def _can_async_give(self) -> bool:
        return self.size >= (16 << 20)

    def _words(self):
        return np.frombuffer(self._map, dtype=np.uint64).reshape(-1, PAGE // 8)

    def fill(self, source, consume: bool = False):
        # consume: return source's copied whole pages to the kernel (MADV_DONTNEED) so peak RAM stays ~1x engine size.
        data = np.frombuffer(source, dtype=np.uint8)
        target = np.frombuffer(self._map, dtype=np.uint8)
        words, saved = self._words(), self._saved
        address = data.ctypes.data
        returned = -(-address // PAGE) * PAGE

        def copy_mark(span):
            s, e = span
            if s < self.nbytes:
                target[s : min(e, self.nbytes)] = data[s : min(e, self.nbytes)]
            ps = slice(s // PAGE, e // PAGE)
            saved[ps] = words[ps, :2]
            words[ps, 0] = _MARKS[0]
            words[ps, 1] = _MARKS[1]

        def release_chunk(start, end):
            nonlocal returned
            self._map.madvise(_MADV_FREE, start, end - start)
            copied = (address + min(end, self.nbytes)) // PAGE * PAGE
            if consume and copied > returned:
                _libc().madvise(returned, copied - returned, _MADV_DONTNEED)
                returned = copied

        try:
            self._fill_chunks(self.size, copy_mark, release_chunk)
        finally:
            del words, target, data, saved

    def _take(self) -> bool:
        words, saved = self._words(), self._saved
        n_pages = self.size // PAGE
        workers = _fill_workers() if n_pages >= 4096 else 1
        try:
            if workers <= 1:
                for s in range(0, n_pages, _TAKE_STEP):
                    e = min(s + _TAKE_STEP, n_pages)
                    w, sv = words[s:e], saved[s:e]
                    # Check & restore word 0 (takes page back from kernel), then word 1 (catches reclaim between check & write).
                    if not (w[:, 0] == _MARKS[0]).all():
                        return False
                    w[:, 0] = sv[:, 0]
                    if not (w[:, 1] == _MARKS[1]).all():
                        return False
                    w[:, 1] = sv[:, 1]
                return True
            aborted = [False]
            chunk = (n_pages + workers - 1) // workers
            spans = [(a, min(a + chunk, n_pages)) for a in range(0, n_pages, chunk)]

            def take_span(span) -> bool:
                a, b = span
                for s in range(a, b, _TAKE_STEP):
                    if aborted[0]:
                        return False
                    e = min(s + _TAKE_STEP, b)
                    w, sv = words[s:e], saved[s:e]
                    if not (w[:, 0] == _MARKS[0]).all():
                        aborted[0] = True
                        return False
                    w[:, 0] = sv[:, 0]
                    if not (w[:, 1] == _MARKS[1]).all():
                        aborted[0] = True
                        return False
                    w[:, 1] = sv[:, 1]
                return True

            fs = []
            try:
                for span in spans:
                    fs.append(_work_pool().submit(take_span, span))
                return all(f.result() for f in fs)
            finally:
                aborted[0] = True
                if fs:
                    concurrent.futures.wait(fs)
        finally:
            del words, saved

    def _give(self) -> bool:
        words = self._words()
        n_pages = self.size // PAGE
        workers = _fill_workers() if n_pages >= 4096 else 1
        try:
            if self._doomed:
                return False
            if workers > 1:
                chunk = (n_pages + workers - 1) // workers
                spans = [(a, min(a + chunk, n_pages)) for a in range(0, n_pages, chunk)]

                def mark(span) -> bool:
                    a, b = span
                    for s in range(a, b, _TAKE_STEP):
                        if self._doomed:
                            return False
                        w = words[s : min(s + _TAKE_STEP, b)]
                        w[:, 0] = _MARKS[0]
                        w[:, 1] = _MARKS[1]
                    return True

                fs = []
                try:
                    for span in spans:
                        fs.append(_work_pool().submit(mark, span))
                    ok = all(f.result() for f in fs)
                finally:
                    if fs:
                        concurrent.futures.wait(fs)
                if not ok:
                    return False
            else:
                words[:, 0], words[:, 1] = _MARKS
            if self._doomed:
                return False
            self._map.madvise(_MADV_FREE)
            return True
        except OSError:
            return False
        finally:
            del words

    def _view(self):
        return memoryview(self._map)

    def _release(self):
        if self._freed:
            return
        self._freed = True
        self._saved = None
        try:
            self._map.close()
        except BufferError:  # a view is still referenced: return pages now, unmapped once gone
            self._map.madvise(_MADV_DONTNEED)

    def _pagemap_present(self):
        want = self.size // PAGE * 8
        buf = bytearray(want)
        mv = memoryview(buf)
        try:
            with open("/proc/self/pagemap", "rb", buffering=0) as f:
                f.seek(self._address // PAGE * 8)
                got = 0
                while got < want:
                    n = f.readinto(mv[got:])
                    if not n:
                        return None
                    got += n
        except OSError:
            return None
        finally:
            mv.release()
        return int(np.count_nonzero(np.frombuffer(buf, dtype=np.uint64) >> np.uint64(63))) * PAGE  # bit 63: present

    def resident(self) -> int:
        if self.freed or self._open or not self._fill_done.is_set() or not self._give_done.is_set() or not self.pagemap:
            return super().resident()
        present = self._pagemap_present()
        if present is None:
            _LinuxMemory.pagemap = False
            return self.size
        return present


class _MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
        (name, ctypes.c_ulonglong) for name in ("phys", "phys_free", "commit_limit", "commit_free", "virtual", "virtual_free", "extended")
    ]


@functools.lru_cache(maxsize=1)
def _kernel32():
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.VirtualAlloc.restype = ctypes.c_void_p
    k32.VirtualAlloc.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong)
    k32.VirtualFree.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong)
    k32.OfferVirtualMemory.restype = ctypes.c_ulong
    k32.OfferVirtualMemory.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    k32.ReclaimVirtualMemory.restype = ctypes.c_ulong
    k32.ReclaimVirtualMemory.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    k32.GlobalMemoryStatusEx.argtypes = (ctypes.POINTER(_MemoryStatus),)
    return k32


def _commit():
    if os.name == "nt":
        status = _MemoryStatus()
        status.length = ctypes.sizeof(status)
        if not _kernel32().GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError(f"GlobalMemoryStatusEx failed (error {ctypes.get_last_error()})")
        return int(status.commit_free), int(status.commit_limit)
    try:
        with open("/proc/sys/vm/overcommit_memory") as f:
            if f.read().strip() != "2":
                return None
    except OSError:
        return None
    m = _meminfo()
    return m["CommitLimit"] - m["Committed_AS"], m["CommitLimit"]


class _WindowsMemory(_Memory):
    def __init__(self, nbytes: int):
        super().__init__(nbytes)
        self._address = _kernel32().VirtualAlloc(None, self.size, 0x3000, 0x04)  # MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE
        if not self._address:
            raise MemoryError(f"Windows couldn't commit {gib(self.size)} (error {ctypes.get_last_error()})")

    def _view(self):
        return memoryview((ctypes.c_ubyte * self.size).from_address(self._address))

    def fill(self, source, consume: bool = False):
        data = np.frombuffer(source, dtype=np.uint8)
        target = np.frombuffer((ctypes.c_ubyte * self.size).from_address(self._address), dtype=np.uint8)

        def copy_span(span):
            s, e = span
            target[s:e] = data[s:e]

        try:
            completed = self._fill_chunks(self.nbytes, copy_span)
        finally:
            del target, data
        if not completed:
            return
        rc = _kernel32().OfferVirtualMemory(self._address, self.size, _OFFER_PRIORITY)
        if rc != 0:
            raise OSError(f"OfferVirtualMemory failed (error {rc})")

    def _take(self) -> bool:
        return _kernel32().ReclaimVirtualMemory(self._address, self.size) == 0  # ERROR_BUSY (170): some was discarded

    def _give(self) -> bool:
        return _kernel32().OfferVirtualMemory(self._address, self.size, _OFFER_PRIORITY) == 0

    def _release(self):
        if not self._freed:
            self._freed = True
            if getattr(self, "_address", None):
                _kernel32().VirtualFree(self._address, 0, 0x8000)  # MEM_RELEASE

    def __del__(self):
        with contextlib.suppress(Exception):
            self._release()


@functools.lru_cache(maxsize=1)
def _libc():
    libc = ctypes.CDLL(None)
    libc.madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    return libc


@functools.lru_cache(maxsize=1)
def _supported() -> tuple:
    if sys.platform.startswith("linux"):
        release = os.uname().release
        version = re.match(r"(\d+)\.(\d+)", release)
        if not version or tuple(map(int, version.groups())) < (4, 12):
            return None, f"Linux {release} can't take memory back only when it needs it (Linux 4.12 on can)"
        try:
            memory = _LinuxMemory(2 * PAGE)
            try:
                memory.fill(np.ones(2 * PAGE, dtype=np.uint8))
                _LinuxMemory.pagemap = memory._pagemap_present() == memory.size
            finally:
                memory.free()
        except (OSError, ValueError) as e:
            return None, f"this system won't let memory be taken back when it's needed (MADV_FREE: {e})"
        return _LinuxMemory, ""
    if os.name == "nt":
        try:
            _kernel32()
        except (OSError, AttributeError) as e:
            return None, f"this Windows can't take memory back when it needs it (OfferVirtualMemory, Windows 8.1 Update on: {e})"
        return _WindowsMemory, ""
    return None, "this system can't take memory back when it needs it"


@dataclass
class Kept:
    signatures: dict
    blobs: dict  # role ("unet", "shallow") -> _Memory holding the serialized engine
    label: str
    source: object = None

    @property
    def nbytes(self) -> int:
        return sum(memory.nbytes for memory in self.blobs.values())

    def resident(self) -> int:
        return sum(memory.resident() for memory in self.blobs.values())

    def free(self, wait: bool = False):
        for memory in self.blobs.values():
            memory.free()
        if wait:
            for memory in self.blobs.values():
                if hasattr(memory, "wait_fill"):
                    memory.wait_fill()

    @property
    def orphaned(self) -> bool:
        return self.source is not None and self.source() is None

    def without(self, roles) -> "Kept":
        return Kept(
            {k: v for k, v in self.signatures.items() if k not in roles},
            {k: v for k, v in self.blobs.items() if k not in roles},
            self.label,
            self.source,
        )


_kept = {}
_uses = {}  # engine key -> (load count at previous load, load count at latest load); see _may_go
_count = 0
_lock = threading.RLock()
_watcher = None
_fill_exec = None
_pending_fills = set()
_last = {}


def _meminfo() -> dict:
    with open("/proc/meminfo") as f:
        return {line.split(":")[0]: int(line.split()[1]) * 1024 for line in f if line.split()[1:]}


def _read() -> tuple:
    if sys.platform.startswith("linux"):
        # htop-style supply (avoids MemAvailable=0 bug on some systems); MADV_FREE pages aren't included.
        m = _meminfo()
        supply = m["MemFree"] + m.get("Buffers", 0) + m.get("Cached", 0) + m.get("SReclaimable", 0) - m.get("Shmem", 0)
        if m["MemTotal"] <= 0 or supply <= 0:
            raise RuntimeError("the kernel's memory counts came back empty")
        return supply, m.get("SwapFree", 0), m["MemTotal"]
    import warnings

    import psutil

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # psutil warns instead of raising on invalid available memory
        ram = psutil.virtual_memory()
    if ram.total <= 0 or ram.available <= 0:
        raise RuntimeError("the system's memory counts came back empty")
    try:
        swap = int(psutil.swap_memory().free)
    except Exception:
        swap = 0
    return int(ram.available), swap, int(ram.total)


def _measure(reads: int = 1) -> tuple:
    for attempt in range(reads):
        try:
            return _read()
        except Exception:
            if attempt == reads - 1:
                raise
            time.sleep(0.2)


def memory() -> tuple:
    supply, swap, total = _measure()
    if sys.platform.startswith("linux"):
        supply += resident()
    return supply, swap, total


def explain() -> str:
    if "unsupported" in _last:
        return _last["unsupported"]
    if not _last:
        return "nothing weighed"
    floor = f", and {gib(_last['floor'])} must stay free" if _last["floor"] else ""
    others = f"; engines kept that could make way hold {gib(_last['others'])}" if _last["others"] else ""
    commit = ""
    if "commit" in _last:
        available, limit = _last["commit"]
        commit = f"; {gib(available)} of the commit limit ({gib(limit)}) is left, and {gib(FLOOR * limit)} must stay so"
    return f"keeping it takes {gib(_last['need'])} for a while, {gib(_last['supply'])} is free{floor}{others}{commit}"


def _give_back():
    # Return freed memory to the OS immediately (tcmalloc preloaded by webui.sh otherwise caches it).
    if os.name == "nt":
        return
    with contextlib.suppress(Exception):
        libc = _libc()
        if hasattr(libc, "MallocExtension_ReleaseFreeMemory"):
            libc.MallocExtension_ReleaseFreeMemory()
        elif hasattr(libc, "malloc_trim"):
            libc.malloc_trim(0)


def _wait_pending():
    with _lock:
        pending = list(_pending_fills)
    for m in pending:
        m.wait_fill()


def _get_fill_exec():
    global _fill_exec
    if _fill_exec is None:
        _fill_exec = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="trt-refit-fill")
    return _fill_exec


def _schedule_give(memory: _Memory):
    with _lock:
        executor = _get_fill_exec()
        _pending_fills.add(memory)

    def _run():
        ok = False
        try:
            if not memory._doomed and not memory._freed:
                ok = memory._give()
        except Exception:
            ok = False
        finally:
            with _lock:
                _pending_fills.discard(memory)
            with memory._state:
                if memory._doomed or not ok:
                    memory._release()
                memory._give_done.set()

    try:
        executor.submit(_run)
    except BaseException:
        with _lock:
            _pending_fills.discard(memory)
        ok = False
        try:
            if not memory._doomed and not memory._freed:
                ok = memory._give()
        except Exception:
            ok = False
        with memory._state:
            if memory._doomed or not ok:
                memory._release()
            memory._give_done.set()


def store_async(source, on_error=None):
    # Copies serialized buffer on a single-worker background thread so engine.unload() / next load can overlap.
    try:
        kind, why = _supported()
        if kind is None:
            raise RuntimeError(why)
        memory = kind(memoryview(source).nbytes)
    except BaseException:
        del source
        _give_back()
        raise
    memory.start_fill()
    with _lock:
        executor = _get_fill_exec()
        _pending_fills.add(memory)

    def _run():
        nonlocal source
        err = None
        try:
            if not memory._doomed:
                memory.fill(source, consume=True)
        except BaseException as e:
            err = e
        finally:
            source = None
            _give_back()
            report = memory._end_fill(err)
            try:
                if report and on_error is not None:
                    with contextlib.suppress(Exception):
                        on_error(err, memory)
            finally:
                with _lock:
                    _pending_fills.discard(memory)
                memory._complete_fill()

    try:
        executor.submit(_run)
    except BaseException:
        with _lock:
            _pending_fills.discard(memory)
        source = None
        _give_back()
        memory._end_fill(RuntimeError("couldn't schedule background RAM fill"))
        memory._complete_fill()
        raise
    return memory


def get(key: str):
    with _lock:
        entry = _kept.pop(key, None)
        if entry is not None:
            _kept[key] = entry
        return entry


def drop(key: str, role: str = None, blob=None):
    with _lock:
        entry = _kept.get(key)
        if entry is None or (blob is not None and entry.blobs.get(role) is not blob):
            return
        if role in (None, "unet"):
            del _kept[key]
            gone = list(entry.blobs.values())
        elif role in entry.blobs or role in entry.signatures:
            gone = [entry.blobs[role]] if role in entry.blobs else []
            _kept[key] = entry.without({role})
        else:
            gone = []
    for memory in gone:
        memory.free()


def clear():
    with _lock:
        entries = list(_kept.values())
        _kept.clear()
        _uses.clear()
    for entry in entries:
        entry.free(wait=True)
    _wait_pending()


def held() -> tuple:
    with _lock:
        return len(_kept), sum(entry.nbytes for entry in _kept.values())


def resident() -> int:
    with _lock:
        blobs = [m for entry in _kept.values() for m in entry.blobs.values()]
    return sum(m.resident() for m in blobs)


def snapshot() -> dict:
    with _lock:
        items = [(k, entry.label, entry.nbytes, list(entry.blobs.values())) for k, entry in _kept.items()]
        pending = len(_pending_fills)
    entries = []
    logical_total = resident_total = 0
    for k, lbl, nb, blobs in items:
        res = sum(m.resident() for m in blobs)
        logical_total += nb
        resident_total += res
        entries.append({"key": k, "label": lbl, "logical_bytes": nb, "resident_bytes": res})
    return {
        "count": len(entries),
        "logical_bytes": logical_total,
        "resident_bytes": resident_total,
        "pending_fills": pending,
        "entries": entries,
    }


def used(key: str):
    global _count
    with _lock:
        _count += 1
        _uses[key] = (_uses.get(key, (None, None))[1], _count)


def _may_go(k: str, key: str) -> bool:
    # Only drop `k` if not loaded since `key`'s previous load (avoids two alternating profiles evicting each other).
    before = _uses.get(key, (None, None))[0]
    return before is not None and (_uses.get(k, (None, None))[1] or 0) < before


def room(nbytes: int, key: str = None) -> bool:
    _wait_pending()
    _last.clear()
    kind, why = _supported()
    if kind is None:
        _last["unsupported"] = why
        return False
    try:
        supply, _, total = _measure(READS)
        commit = _commit()
    except Exception:
        return True
    floor = int(FLOOR * total)
    need = nbytes + (CHUNK if kind is _LinuxMemory else nbytes)

    def fits(ram: int, commit) -> bool:
        return ram - need >= floor and (commit is None or commit[0] - 2 * nbytes >= FLOOR * commit[1])

    dropped = []
    with _lock:
        if kind is _WindowsMemory:
            supply -= sum(entry.nbytes for entry in _kept.values())  # Windows can count offered memory as available
        if fits(supply, commit):
            _last.update(need=need, supply=supply, floor=floor, others=0)
            if commit is not None:
                _last["commit"] = commit
            return True
        others = [k for k in _kept if k != key and _may_go(k, key)]
        gains = {k: (_kept[k].resident() if kind is _LinuxMemory else _kept[k].nbytes, _kept[k].nbytes) for k in others}
        _last.update(need=need, supply=supply, floor=floor, others=sum(ram for ram, _ in gains.values()))
        if commit is not None:
            _last["commit"] = commit
        everything = (commit[0] + sum(c for _, c in gains.values()), commit[1]) if commit is not None else None
        if not fits(supply + _last["others"], everything):
            return False
        while not fits(supply, commit) and others:
            k = others.pop(0)
            ram, committed = gains[k]
            supply += ram
            if commit is not None:
                commit = (commit[0] + committed, commit[1])
            dropped.append(_kept.pop(k))
    for entry in dropped:
        logger.info(f"Dropped the {entry.label} from RAM ({gib(entry.nbytes)}) to make room for another.")
        entry.free(wait=True)
    return fits(supply, commit)


def put(key: str, entry: Kept, expected: Kept = None) -> bool:
    global _watcher
    with _lock:
        if expected is not None and _kept.get(key) is not expected:
            return False  # _trim_commit() or another caller dropped expected while new roles were serializing
        bad = [r for r, m in entry.blobs.items() if getattr(m, "_fill_error", None) is not None or m.freed]
        if bad:
            if "unet" in bad or len(bad) == len(entry.blobs):
                return False
            entry = entry.without(set(bad))
        old = _kept.pop(key, None)
        _kept[key] = entry
        if _watcher is None and _commit_limited():
            _watcher = threading.Thread(target=_watch, name="trt-refits", daemon=True)
            _watcher.start()
    if old is not None:
        for memory in old.blobs.values():
            if not any(memory is kept for kept in entry.blobs.values()):
                memory.free()
    return True


def _commit_limited() -> bool:
    try:
        return _commit() is not None
    except Exception:
        return False


def _trim_commit() -> int:
    commit = _commit()
    if commit is None:
        return 0
    available, limit = commit
    dropped = 0
    while available < FLOOR * limit:
        with _lock:
            if not _kept:
                break
            entry = _kept.pop(next(iter(_kept)))
        logger.info(f"Dropped the {entry.label} from RAM ({gib(entry.nbytes)}): {gib(available)} of the commit limit ({gib(limit)}) was left.")
        entry.free()
        available += entry.nbytes
        dropped += 1
    return dropped


def trim() -> int:
    with _lock:
        gone = [_kept.pop(key) for key, entry in list(_kept.items()) if entry.orphaned]
    for entry in gone:
        logger.info(f"Dropped the {entry.label} from RAM ({gib(entry.nbytes)}): its checkpoint isn't loaded anymore.")
        entry.free()
    dropped = len(gone)
    with contextlib.suppress(Exception):
        dropped += _trim_commit()
    return dropped


def _watch():
    global _watcher
    failed = False
    while True:
        time.sleep(INTERVAL)
        with _lock:
            if not _kept:
                _watcher = None
                return
        try:
            _trim_commit()
        except Exception as e:
            if not failed:
                failed = True
                logger.warning(f"Couldn't check whether the system needs the commit that engines kept in RAM hold: {e}")
