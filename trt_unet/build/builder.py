# Builds engines in a subprocess (one-shot or persistent --worker mode) so builder VRAM returns to the driver on exit.
# Talks to export.py over stdout (PROGRESS, LOG, RESULT lines) and draws a progress bar on stderr. Must not import torch.
import contextlib
import functools
import json
import os
import signal
import sys
import threading
import time
import traceback

import tensorrt as trt
from tqdm import tqdm

PROGRESS = "@@trt-progress "
LOG = "@@trt-log "
RESULT = "@@trt-result "
_MEMORY_HINTS = ("insufficient memory", "memory is insufficient", "could not be allocated", "out of memory")
# TensorRT 11 reports kernels it skips for lack of VRAM as errors ("Error Code 2: OutOfMemory (Requested size was
# ...)"), though the build continues. Counted, not logged: a build can produce thousands.
_ALLOCATION_FAILED = ("outofmemory (requested size",)


_SEND_LOCK = threading.Lock()


def log(level: str, message: str):
    _send(LOG, {"level": level, "message": message})


class Logger(trt.ILogger):
    def __init__(self):
        trt.ILogger.__init__(self)
        self._lock = threading.Lock()
        self.errors, self._seen = [], set()
        self.memory_warnings, self.memory_example = 0, None

    def reset(self, *, clear_seen: bool = False, clear_warnings: bool = False):
        with self._lock:
            self.errors.clear()
            self.memory_example = None
            if clear_seen:
                self._seen.clear()
            if clear_warnings:
                self.memory_warnings = 0

    def last_error(self):
        with self._lock:
            return self.errors[-1] if self.errors else self.memory_example

    def errors_text(self) -> str:
        with self._lock:
            return " ".join(self.errors)

    def mem_warnings(self) -> int:
        with self._lock:
            return self.memory_warnings

    def log(self, severity, msg):
        level = int(severity)
        if level > int(trt.ILogger.Severity.WARNING):
            return
        lower = msg.lower()
        skipped = any(h in lower for h in _MEMORY_HINTS) and level == int(trt.ILogger.Severity.WARNING)
        emit = None
        with self._lock:
            if skipped or any(h in lower for h in _ALLOCATION_FAILED):
                self.memory_warnings += 1
                self.memory_example = self.memory_example or msg
            elif level <= int(trt.ILogger.Severity.ERROR):
                self.errors.append(msg)
                emit = f"Builder error: {msg}"
            elif msg not in self._seen:
                self._seen.add(msg)
                emit = f"Builder warning: {msg}"
        if emit is not None:
            with contextlib.suppress(BrokenPipeError, OSError):
                log("DEBUG", emit)


# TensorRT 11 spends ~95% of build time inside subphases of "Building engine from subgraph" (total=1) without advancing
# its parent step counter between sibling phases, causing top-level step fractions to latch and stall during timing.
_TRT11_RANGES = {
    "Cloning network graph": (0.00, 0.02),
    "Preparing graph for optimization": (0.02, 0.05),
    "Optimizing graph": (0.05, 0.12),
    "Timing graph nodes": (0.12, 0.72),
    "Timing tensor reformats": (0.72, 0.92),
    "Determining refit engines": (0.92, 0.98),
}


class Progress(trt.IProgressMonitor):
    def __init__(self, callback, max_depth=1, quiet: bool = False):
        trt.IProgressMonitor.__init__(self)
        self._lock = threading.Lock()
        self.callback, self.max_depth, self.quiet = callback, max_depth, quiet
        self.phases, self.top, self.fraction, self.cancel, self._trt11 = {}, None, 0.0, False, False

    def _close(self, name):
        phase = self.phases.pop(name, None)
        if phase and phase["bar"] is not None:
            with contextlib.suppress(BrokenPipeError, OSError):
                phase["bar"].close()

    def _progress_of(self, name) -> float:
        phase = self.phases[name]
        done = phase["n"]
        child = next((k for k, p in self.phases.items() if p["parent"] == name), None)
        if child is not None and done < phase["total"]:
            done += self._progress_of(child)
        return min(done / phase["total"], 1.0)

    def _report(self):
        if self.top not in self.phases:
            return
        deepest = max(self.phases.items(), key=lambda kv: kv[1]["depth"])[0]
        text = f"{self.top}: {deepest}" if deepest != self.top else self.top
        if self._trt11:
            top = self.phases[self.top]
            if top["n"] >= top["total"]:
                frac = 1.0
            else:
                frac = self.fraction
                for name, (lo, hi) in _TRT11_RANGES.items():
                    if name in self.phases:
                        frac = lo + (hi - lo) * self._progress_of(name)
                        break
        else:
            frac = self._progress_of(self.top)
        self.fraction = max(self.fraction, frac)
        self.callback(self.fraction, text)

    def phase_start(self, phase_name, parent_phase, num_steps):
        try:
            with self._lock:
                if parent_phase is None:
                    for name in list(self.phases):
                        self._close(name)
                    depth, self.top, self._trt11 = 0, phase_name, False
                else:
                    self._close(phase_name)
                    depth = self.phases.get(parent_phase, {}).get("depth", self.max_depth) + 1
                    if phase_name in _TRT11_RANGES:
                        self._trt11 = True
                total = max(int(num_steps), 1)
                bar = tqdm(total=total, desc=phase_name, leave=False, position=depth, dynamic_ncols=True) if (not self.quiet and depth < self.max_depth) else None
                self.phases[phase_name] = {"bar": bar, "depth": depth, "parent": parent_phase, "total": total, "n": 0}
                self._report()
        except (KeyboardInterrupt, BrokenPipeError, OSError):
            self.cancel = True

    def step_complete(self, phase_name, step):
        try:
            with self._lock:
                phase = self.phases.get(phase_name)
                if phase is not None:
                    n = max(0, min(int(step), phase["total"]))
                    if phase["bar"] is not None:
                        phase["bar"].update(max(0, n - phase["bar"].n))
                    phase["n"] = n
                    self._report()
                return not self.cancel
        except (KeyboardInterrupt, BrokenPipeError, OSError):
            self.cancel = True
            return False

    def phase_finish(self, phase_name):
        try:
            with self._lock:
                phase = self.phases.get(phase_name)
                if phase is not None:
                    if phase["bar"] is not None:
                        phase["bar"].update(max(0, phase["total"] - phase["bar"].n))
                    phase["n"] = phase["total"]
                    if phase_name == self.top or (self._trt11 and phase_name in _TRT11_RANGES):
                        self._report()
                self._close(phase_name)
        except (KeyboardInterrupt, BrokenPipeError, OSError):
            self.cancel = True

    def close(self):
        with self._lock:
            for name in list(self.phases):
                self._close(name)


_PROTO = None


def _isolate_protocol_stdout():
    global _PROTO
    if _PROTO is not None:
        return
    try:
        proto_fd = os.dup(1)
        os.dup2(2, 1)
        _PROTO = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)
    except OSError:
        _PROTO = None


def _send(prefix, payload):
    line = prefix + json.dumps(payload) + "\n"
    out = _PROTO if _PROTO is not None else sys.stdout
    with _SEND_LOCK:
        out.write(line)
        out.flush()


def _progress_sender(min_interval=0.5):
    lock = threading.Lock()
    last = {"time": 0.0, "text": None, "fraction": -1.0}

    def send(fraction, text):
        with lock:
            now = time.monotonic()
            done_now = fraction >= 1.0 and last["fraction"] < 1.0
            if text == last["text"] and not done_now and now - last["time"] < min_interval:
                return
            last.update(time=now, text=text, fraction=float(fraction))
        _send(PROGRESS, {"fraction": float(fraction), "text": str(text)})

    return send


class NoEngine(RuntimeError):
    pass


def _load_timing_cache(builder, cache_path, logger):
    config = builder.create_builder_config()
    try:
        data = b""
        if cache_path and os.path.isfile(cache_path):
            with open(cache_path, "rb") as f:
                data = f.read()
        cache = config.create_timing_cache(data)
        if cache is None:
            raise ValueError("TensorRT rejected the timing cache")
        return cache
    except Exception as e:
        log("WARNING", f"The timing cache couldn't be read, so this build starts without it: {e}")
        logger.reset()
        return config.create_timing_cache(b"")


def _save_timing_cache(cache, cache_path):
    if not cache_path or cache is None:
        return
    tmp = cache_path + ".tmp"
    try:
        serialized = cache.serialize()
        if serialized is not None:
            with open(tmp, "wb") as f:
                f.write(memoryview(serialized))
            os.replace(tmp, cache_path)
    except Exception as e:
        with contextlib.suppress(OSError):
            os.remove(tmp)
        log("DEBUG", f"Couldn't save the timing cache: {e}")


@functools.lru_cache(maxsize=1)
def _cu_mem_get_info():
    try:
        import ctypes

        lib = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
        fn = getattr(lib, "cuMemGetInfo_v2", None) or getattr(lib, "cuMemGetInfo", None)
        if fn is None:
            return None
        fn.argtypes = (ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t))
        fn.restype = ctypes.c_int
        return (fn, ctypes)
    except Exception:
        return None


def _free_vram_bytes() -> int:
    # Query free VRAM through the CUDA driver library so builder.py stays torch-free.
    cached = _cu_mem_get_info()
    if cached is None:
        return 0
    fn, ctypes = cached
    try:
        free_b, total_b = ctypes.c_size_t(0), ctypes.c_size_t(0)
        if fn(ctypes.byref(free_b), ctypes.byref(total_b)) == 0:
            return int(free_b.value)
    except Exception:
        pass
    return 0


def _build_one(builder, cache, job, logger, progress, strip=True):
    network = builder.create_network(0)  # strongly typed: layer precisions come from the ONNX graph
    parser = trt.OnnxParser(network, logger)
    # The ONNX parser opens files through narrow (ANSI) paths on Windows, which fail on e.g. a Japanese user folder name:
    # parse from the file's folder by a relative name.
    cwd, (folder, name) = os.getcwd(), os.path.split(os.path.abspath(job["onnx"]))
    os.chdir(folder)
    try:
        parsed = parser.parse_from_file(name)
    finally:
        os.chdir(cwd)
    if not parsed:
        raise RuntimeError("TensorRT could not parse the ONNX model: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))

    unmarked = [name for name in job["weights"] if not network.mark_weights_refittable(name)]
    if unmarked:
        raise RuntimeError(f"{len(unmarked)} of the model's weights aren't in the TensorRT network (e.g. {unmarked[0]})")

    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.REFIT_INDIVIDUAL)
    if strip:
        config.set_flag(trt.BuilderFlag.STRIP_PLAN)
    if job.get("exact_fp32"):
        # fresh.py's FP32 layers: TF32's 10-bit mantissa breaks its Gram-Schmidt fit. FP16 layers aren't affected.
        config.clear_flag(trt.BuilderFlag.TF32)
    opt_level = job.get("optimization_level")
    if opt_level is None and (env_opt := os.environ.get("TRT_EXTENSION_OPT_LEVEL", "").strip()):
        with contextlib.suppress(ValueError):
            opt_level = max(0, min(5, int(env_opt)))
    if opt_level is not None:
        config.builder_optimization_level = max(0, min(5, int(opt_level)))
    if os.environ.get("TRT_EXTENSION_NO_JIT_CONV", "").strip().lower() in ("1", "true", "yes"):
        with contextlib.suppress(Exception):
            config.set_tactic_sources(config.get_tactic_sources() & ~(1 << int(trt.TacticSource.JIT_CONVOLUTIONS)))
    dist = job.get("distributive")
    if dist is None:
        dist = os.environ.get("TRT_EXTENSION_DISTRIBUTIVE", "").strip().lower() in ("1", "true", "yes")
    if dist and len(job["profiles"]) <= 1:
        with contextlib.suppress(Exception):
            config.set_flag(trt.BuilderFlag.DISTRIBUTIVE_INDEPENDENCE)
    free_b = _free_vram_bytes()
    if free_b > (512 << 20):
        with contextlib.suppress(Exception):
            ws_limit = max(256 << 20, int(free_b * 0.90))
            cur_limit = config.get_memory_pool_limit(trt.MemoryPoolType.WORKSPACE)
            if cur_limit <= 0 or ws_limit < cur_limit:
                config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, ws_limit)
    if any(lo != hi for shapes in job["profiles"] for lo, _, hi in shapes.values()):
        config.set_preview_feature(trt.PreviewFeature.RUNTIME_ACTIVATION_RESIZE_10_10, True)
    config.progress_monitor = progress
    if cache is not None:
        config.set_timing_cache(cache, ignore_mismatch=True)

    # SDXL's shallow UNet has no prompt input. Inputs without dynamic dims (e.g. MOSS-Image's "skip") take no profile shape.
    inputs = [network.get_input(i) for i in range(network.num_inputs)]
    dynamic = {t.name for t in inputs if any(d < 0 for d in t.shape)}
    if dynamic:
        for shapes in job["profiles"]:
            profile = builder.create_optimization_profile()
            for name, (lo, opt, hi) in shapes.items():
                if name in dynamic:
                    profile.set_shape(name, min=lo, opt=opt, max=hi)
            config.add_optimization_profile(profile)

    try:
        plan = builder.build_serialized_network(network, config)
    finally:
        progress.close()
    if plan is None:
        said = logger.last_error()
        raise NoEngine("TensorRT returned no engine" + (f": {said}" if said else ""))
    with open(job["plan"], "wb") as f:
        f.write(memoryview(plan))
    del plan, config, parser, network


def _fail(e: Exception, logger, strip: bool) -> dict:
    if not isinstance(e, RuntimeError):
        log("DEBUG", f"The build failed:\n{traceback.format_exc().rstrip()}")
    retry = strip and isinstance(e, NoEngine) and any(w in logger.errors_text().lower() for w in ("refit", "strip", "weight"))
    return {"ok": False, "error": str(e) or type(e).__name__, "retry_without_strip": retry}


def _run_with_builder(builder, cache, job, logger, send_progress) -> tuple:
    is_batch = "jobs" in job
    items = job["jobs"] if is_batch else [job]
    default_strip = job.get("strip", True)
    default_opt = job.get("optimization_level")
    quiet = bool(job.get("quiet_progress"))
    results, n, timed = [], max(1, len(items)), False
    for i, sub in enumerate(items):
        sub_strip = default_strip if sub.get("strip") is None else sub["strip"]
        sub_opt = default_opt if sub.get("optimization_level") is None else sub["optimization_level"]
        sub_job = {**sub, "optimization_level": sub_opt}
        log("DEBUG", f"Building {os.path.basename(sub['plan'])} with TensorRT {trt.__version__}.")
        logger.reset()
        if is_batch:
            label = sub.get("label") or os.path.basename(sub["plan"])
            cb = lambda f, t, i=i, label=label: send_progress((i + f) / n, f"{label}: {t}")
        else:
            cb = send_progress
        try:
            _build_one(builder, cache, sub_job, logger, Progress(cb, quiet=quiet), strip=sub_strip)
            timed = True
            if is_batch:
                results.append({"key": sub["key"], "ok": True, "stripped": sub_strip})
        except Exception as e:
            if isinstance(e, NoEngine):
                timed = True
            err = _fail(e, logger, sub_strip)
            if is_batch:
                err.update(failed_key=sub["key"], results=results)
            return err, timed
    return ({"ok": True, "error": None, "results": results} if is_batch else {"ok": True, "error": None}), timed


def build_jobs(job, logger, send_progress) -> dict:
    builder = trt.Builder(logger)
    cache_path = job.get("timing_cache")
    cache = _load_timing_cache(builder, cache_path, logger)
    timed = False
    try:
        result, timed = _run_with_builder(builder, cache, job, logger, send_progress)
        return result
    finally:
        if timed and job.get("save_timing_cache", True):
            _save_timing_cache(cache, cache_path)


def _exit_with_parent():
    # The parent holds this process's stdin open and never writes to it, so EOF means the parent died. Kills the whole
    # process group too (export.py starts this process as a group leader on POSIX).
    def watch():
        try:
            while sys.stdin.read(4096):
                pass
        except Exception:
            pass
        if os.name != "nt" and os.getpgid(0) == os.getpid():
            with contextlib.suppress(OSError):
                os.killpg(0, signal.SIGKILL)
        os._exit(3)

    threading.Thread(target=watch, daemon=True).start()


def _watch_parent_death():
    if sys.platform.startswith("linux"):
        with contextlib.suppress(Exception):
            import ctypes

            libc = ctypes.CDLL(None)
            libc.prctl.argtypes = (ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong)
            libc.prctl.restype = ctypes.c_int
            libc.prctl(1, signal.SIGKILL, 0, 0, 0)  # PR_SET_PDEATHSIG
            ppid = int(os.environ.get("TRT_BUILDER_PARENT_PID") or 0)
            if ppid and os.getppid() != ppid:
                os._exit(3)
    elif os.name == "nt":
        # Worker mode reads stdin synchronously per job, so watch the WebUI PID directly (os.getppid() may be venvlauncher.exe).
        with contextlib.suppress(Exception):
            import ctypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenProcess.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32)
            k32.OpenProcess.restype = ctypes.c_void_p
            k32.WaitForSingleObject.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
            k32.WaitForSingleObject.restype = ctypes.c_uint32
            k32.CloseHandle.argtypes = (ctypes.c_void_p,)
            ppid = int(os.environ.get("TRT_BUILDER_PARENT_PID") or 0) or os.getppid()
            handle = k32.OpenProcess(0x00100000, False, ppid)  # SYNCHRONIZE
            if not handle:
                if ctypes.get_last_error() == 87:  # ERROR_INVALID_PARAMETER: parent already exited
                    os._exit(3)
                return

            def _wait_parent():
                try:
                    if k32.WaitForSingleObject(handle, 0xFFFFFFFF) == 0:
                        os._exit(3)
                finally:
                    with contextlib.suppress(Exception):
                        k32.CloseHandle(handle)

            threading.Thread(target=_wait_parent, daemon=True).start()


def worker_main(cache_path: str = None):
    _isolate_protocol_stdout()
    _watch_parent_death()
    logger = Logger()
    builder = trt.Builder(logger)
    # Always keep an in-memory ITimingCache so parallel shards reuse timings across jobs even when save_timing_cache=False.
    cache = _load_timing_cache(builder, cache_path, logger)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            job = json.loads(line)
        except Exception as e:
            result = _fail(e, logger, False)
            result["memory_warnings"] = 0
            _send(RESULT, result)
            continue
        if job.get("cmd") == "quit":
            break
        req_cache = job.get("timing_cache")
        if req_cache != cache_path:
            cache_path = req_cache
            cache = _load_timing_cache(builder, cache_path, logger)
        logger.reset(clear_seen=True, clear_warnings=True)
        did_time = False
        try:
            result, did_time = _run_with_builder(builder, cache, job, logger, _progress_sender())
        except Exception as e:
            result = _fail(e, logger, bool(job.get("strip", True)))
        result["memory_warnings"] = logger.mem_warnings()
        if did_time and job.get("save_timing_cache", True):
            _save_timing_cache(cache, cache_path)
        _send(RESULT, result)
    return 0


def main(job_path):
    _isolate_protocol_stdout()
    _exit_with_parent()
    logger = Logger()
    job = None
    try:
        with open(job_path, encoding="utf-8") as f:
            job = json.load(f)
        result = build_jobs(job, logger, _progress_sender())
    except Exception as e:
        result = _fail(e, logger, bool(job.get("strip", True)) if isinstance(job, dict) else False)
    result["memory_warnings"] = logger.mem_warnings()
    _send(RESULT, result)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--worker":
        sys.exit(worker_main(sys.argv[2] if len(sys.argv) >= 3 and sys.argv[2] else None))
    sys.exit(main(sys.argv[1]))
