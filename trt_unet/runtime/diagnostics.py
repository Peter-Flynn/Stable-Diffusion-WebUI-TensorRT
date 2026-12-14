# WebUI settings, Speed Hacks SdUnet registration, generation/pass diagnostics, and infotext tracking.
import copy
import re
import threading
import weakref

from modules import sd_unet

from ..build import quant
from ..speed import unet as speed

AUTOMATIC, SPEED_HACKS = "Automatic", "Speed Hacks"

FULL_START, FULL_END, QUALITY = "trt_speed_hacks_full_start", "trt_speed_hacks_full_end", "trt_speed_hacks_quality"
# Their names in infotext: written for a generation that ran Speed Hacks, and read back by reForge's paste as overrides
INFOTEXT = {FULL_START: "Speed Hacks full start", FULL_END: "Speed Hacks full end", QUALITY: "Speed Hacks quality"}
TRT_INFOTEXT_KEYS = (
    "TensorRT",
    "TensorRT precision",
    "TensorRT VAE",
    "TensorRT fallback",
    INFOTEXT[FULL_START],
    INFOTEXT[FULL_END],
    INFOTEXT[QUALITY],
)

_diag_lock = threading.Lock()
_gen_counter = 0
_pass_index = 0
_last_run = {"generation_id": 0, "passes": [], "vae": {}}
_generation = None
_generation_thread = None


def setting() -> str:
    try:
        from modules import shared

        return str(shared.opts.sd_unet)
    except Exception:
        return AUTOMATIC


def speed_settings() -> tuple:
    from modules import shared

    def fraction(key, default, scale=1.0, hi=1.0):
        try:
            return min(max(float(getattr(shared.opts, key)) / scale, 0.0), hi)
        except Exception:
            return default

    return (
        fraction(FULL_START, speed.WARMUP, 100),
        fraction(FULL_END, speed.TAIL, 100),
        fraction(QUALITY, speed.QUALITY, hi=speed.QUALITY_MAX),
    )


class SpeedHacksOption(sd_unet.SdUnetOption):
    label = SPEED_HACKS
    model_name = None  # so "Automatic" never selects it

    def create_unet(self):
        return TrtUnet(self)


class TrtUnet(getattr(sd_unet, "SdUnet", object)):
    def __init__(self, option: SpeedHacksOption):
        super().__init__()
        self.option = option

    def activate(self):
        pass

    def deactivate(self):
        pass

    def forward(self, *args, **kwargs):
        raise RuntimeError("TensorRT engines run through the UNet's own forward")


_SPEED_HACKS_OPTION = SpeedHacksOption()  # one instance: reForge compares options by identity when re-listing them


def list_unets(options: list):
    options.append(_SPEED_HACKS_OPTION)


def set_generation(p=None):
    global _generation, _generation_thread
    _generation = weakref.ref(p) if p is not None else None
    _generation_thread = threading.get_ident()


def set_generation_thread():
    global _generation_thread
    _generation_thread = threading.get_ident()


def is_generation_thread() -> bool:
    return _generation_thread is not None and threading.get_ident() == _generation_thread


def current_proc():
    return _generation() if _generation is not None else None


def _sanitize_infotext(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r'[,:"\r\n]+', " ", str(text))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:120]


def _gen_params(proc=None):
    p = proc if proc is not None else current_proc()
    params = getattr(p, "extra_generation_params", None) if p is not None else None
    return params if isinstance(params, dict) else None


def precision_override():
    proc = current_proc()
    if proc is None:
        return None
    ov = getattr(proc, "_trt_precision_override", None)
    return ov if ov in quant.ALL_PRECISIONS else None


def _pass_label(index: int) -> str:
    proc = current_proc()
    if proc is not None and getattr(proc, "is_hr_pass", False):
        return "Hires. fix"
    if index <= 0:
        return "Base"
    return "Refiner" if index == 1 else f"Pass {index + 1}"


def reset_diagnostics():
    global _gen_counter, _pass_index, _last_run
    with _diag_lock:
        _gen_counter += 1
        _pass_index = 0
        _last_run = {"generation_id": _gen_counter, "passes": [], "vae": {}}


def reset_batch():
    global _pass_index
    had_passes = False
    with _diag_lock:
        if _last_run["passes"]:
            had_passes = True
            _last_run["passes"].clear()
            _last_run["vae"].pop("decode", None)
            _pass_index = 0
    if had_passes:
        detach_and_clear_infotext(current_proc())


def new_pass_diag(
    arch,
    x,
    *,
    backend: str = "tensorrt",
    engine: str = "",
    precision: str = "",
    speed_hacks: str = "off",
    fallback_stage: str = "",
    fallback_category: str = "",
    fallback_reason: str = "",
) -> dict:
    global _pass_index
    res = ""
    batch = 1
    if x is not None and hasattr(x, "shape"):
        try:
            if arch is not None:
                b, _, h, w = arch.spatial(x.shape)
                ds = arch.downscale
                batch = int(b)
                res = f"{w * ds}x{h * ds}"
            elif len(x.shape) >= 4:
                batch = int(x.shape[0])
                res = f"{int(x.shape[-1]) * 8}x{int(x.shape[-2]) * 8}"
        except Exception:
            pass
    with _diag_lock:
        name = _pass_label(_pass_index)
        _pass_index += 1
        entry = {
            "pass_name": name,
            "arch": arch.name if arch is not None else "",
            "resolution": res,
            "batch": batch,
            "backend": backend,
            "engine": engine,
            "precision": precision,
            "speed_hacks": speed_hacks,
            "calls_trt": 0,
            "calls_torch": 0,
            "fallback_stage": fallback_stage,
            "fallback_category": fallback_category,
            "fallback_reason": fallback_reason,
        }
        _last_run["passes"].append(entry)
    return entry


def update_pass_diag(entry: dict, **fields):
    if entry is None:
        return
    with _diag_lock:
        entry.update(fields)


_MODE_RANK = {"PyTorch fallback": 0, AUTOMATIC: 1, SPEED_HACKS: 2}


def write_infotext_pass(*, mode: str = None, precision: str = None, fallback: str = None):
    if not is_generation_thread():
        return
    params = _gen_params()
    if params is None:
        return
    if mode is not None:
        cur = params.get("TensorRT")
        # Keep the highest-tier TRT mode seen across passes (Speed Hacks > Automatic > PyTorch fallback).
        if _MODE_RANK.get(mode, 1) >= _MODE_RANK.get(cur, -1):
            params["TensorRT"] = _sanitize_infotext(mode)
    if precision:
        params["TensorRT precision"] = _sanitize_infotext(quant.LABELS.get(precision, precision))
    if fallback:
        params["TensorRT fallback"] = _sanitize_infotext(fallback)


def record_fallback(
    stage: str,
    category: str,
    reason: str,
    *,
    entry: dict = None,
    arch=None,
    x=None,
    calls_trt: int = None,
    calls_torch: int = None,
    create: bool = False,
):
    backend = "mixed" if (calls_trt and calls_trt > 0) else "pytorch"
    if entry is None:
        if create:
            new_pass_diag(
                arch,
                x,
                backend=backend,
                fallback_stage=stage,
                fallback_category=category,
                fallback_reason=reason,
            )
    else:
        fields = {
            "backend": backend,
            "fallback_stage": stage,
            "fallback_category": category,
            "fallback_reason": reason,
        }
        if calls_trt is not None:
            fields["calls_trt"] = calls_trt
        if calls_torch is not None:
            fields["calls_torch"] = calls_torch
        update_pass_diag(entry, **fields)
    write_infotext_pass(mode="PyTorch fallback", fallback=reason)


def record_vae_event(
    op: str,
    mode: str,
    *,
    precision: str = None,
    evicted_unet: bool = False,
    seconds: float = None,
    reason: str = None,
    size: str = None,
):
    if not is_generation_thread():
        return
    entry = {
        "mode": str(mode),
        "precision": str(precision or ""),
        "evicted_unet": bool(evicted_unet),
        "seconds": round(float(seconds), 3) if seconds is not None else None,
        "fallback_reason": str(reason or ""),
        "size": str(size or ""),
    }
    with _diag_lock:
        _last_run["vae"][str(op)] = entry
    params = _gen_params()
    if params is not None and (op == "decode" or "TensorRT VAE" not in params):
        if mode in ("whole", "strips"):
            prec = _sanitize_infotext(precision or "")
            params["TensorRT VAE"] = f"{mode} ({prec})" if prec else str(mode)
        else:
            why = _sanitize_infotext(reason or "")
            params["TensorRT VAE"] = f"PyTorch ({why})" if why else "PyTorch"


def last_run_snapshot() -> dict:
    with _diag_lock:
        return copy.deepcopy(_last_run)


def detach_and_clear_infotext(p):
    params = _gen_params(p)
    if params is not None:
        # Detach shallow copy (e.g. xyz_grid.py copy(p)) so Cell 1's TRT infotext never leaks into Cell 2.
        params = dict(params)
        for k in TRT_INFOTEXT_KEYS:
            params.pop(k, None)
        p.extra_generation_params = params


def note_speed_hacks(schedule):
    if not is_generation_thread():
        return
    params = _gen_params()
    if params is not None:
        params["TensorRT"] = SPEED_HACKS
        params[INFOTEXT[FULL_START]] = round(schedule.warmup * 100)
        params[INFOTEXT[FULL_END]] = round(schedule.tail * 100)
        params[INFOTEXT[QUALITY]] = round(schedule.quality, 4)
