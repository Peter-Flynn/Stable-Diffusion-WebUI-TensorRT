import base64
import contextlib
import hmac
import json
import re
import threading
import time

import gradio as gr

from modules import shared
from modules.ui_common import refresh_symbol
from modules.ui_components import ToolButton

from . import arch as arch_mod
from . import common, compat, quant, store
from . import vae as vae_mod
from .profiles import FIELDS, PRESETS, Profile, default_profiles, presets_for

JS = "js" if int(gr.__version__.split(".")[0]) >= 4 else "_js"
NEW = "New profile"
FIELD_LABELS = {"width": "Width", "height": "Height", "batch": "Batch size", "tokens": "Prompt tokens"}
LEVEL_LABELS = {"min": "min", "opt": "optimal", "max": "max"}
BUILDING = threading.Event()
_BUILD_LOCK = threading.Lock()
_BUILD_STATE_LOCK = threading.Lock()
_build_state = {
    "building": False,
    "cancelling": False,
    "fraction": 0.0,
    "stage": "",
    "started_at": None,
    "finished_at": None,
    "last_result": None,
    "vae_only": False,
    "force": False,
}
# Per process: each WebUI start with no engines asks for the mode again, even if one was saved before.
SETTLED = threading.Event()
MODE_LABELS = {store.PER_PROFILE: "Per-profile engines", store.MERGED: "Merged engine"}
MERGED_VRAM, MERGED_RAM = 24, 64
HELP = """
**Engines** are built per architecture, rather than per checkpoint. They hold no weights – those of the loaded checkpoint, and LoRAs are loaded into them, so every checkpoint of the same architecture (fine-tunes, merges, v-prediction models, and quantized checkpoints such as FP8, MXFP8, INT8, NVFP4, or GGUF) uses the same engines.

**Profiles** set the resolutions, batch sizes, and prompt lengths the engines are built for. Each is tuned for its optimal values, and accepts anything from min to max – narrower ranges build faster, and can run slightly faster. UNet engines support ControlNet and T2I-Adapter directly in the same engine; anything unsupported (Control-LoRA, DiT ControlNet, model patches like FreeU, unsupported custom sampler hooks, or sizes outside every profile) is run on PyTorch instead, with a notice.

**Engine precision** (in **Advanced**, for DiTs and for UNets on Ada/Hopper/Blackwell GPUs) chooses the execution precision. `Auto` matches dedicated `NVFP4`, `MXFP8` (Blackwell), and `FP8` (Ada/Hopper/Blackwell) checkpoints natively for zero re-quantization loss, and otherwise picks the highest-quality precision supported by your GPU that fits VRAM (`FP16` / `BF16`, `MXFP8` / `NVFP4` on Blackwell, `FP8`, `INT8`, `INT4`). On UNets, `FP8` / `MXFP8` quantizes SpatialTransformer Linear layers only (keeping Conv2d layers in 16-bit). Pre-quantized `NVFP4`, `GGUF NVFP4`, `MXFP8`, `FP8`, and standard `INT8` weights (and calibrated `input_scale`s) pass straight through into matching engines without re-quantizing; GPUs without hardware support for a checkpoint's format upcast automatically. **Keep engines for other precisions** retains previously built precisions on disk so you can switch between them without rebuilding; uncheck it to remove other precisions on the next build.

**Engine modes** are chosen on first build, and can only be changed while no engines exist:
- *Per-profile engines* – one engine per profile, loaded as needed. Only one is loaded at a time, using about as much VRAM as the checkpoint's model. Each batch starts on the engine that fits it best, and stays on it for any later pass (ex. Hires. fix) it covers.
- *Merged engine* – every profile in one engine, which never needs swapping, but holds every profile's share of TensorRT's memory at once.

Swapped-out engines are kept in RAM (with their weights) when there's room to spare, making them quick to bring back. The system takes that RAM back whenever it needs it.

**Build engines** builds an engine for each profile without one, and deletes those of removed profiles. A merged engine is rebuilt whenever the profiles change.

**SD Unet** (in **Settings → Stable Diffusion**) chooses what runs the model: `Automatic` (the default) uses the engines, `Speed Hacks` uses them with Speed Hacks, and `None` returns to PyTorch. It's also an axis of the X/Y/Z plot script.

**The VAE**'s encoder and decoder get engines too (for SD 1.x / SD 2.x / SDXL / Mugen, 16-ch Flux / Chroma / Lumina2 / Z-Image, Flux.2 / MOSS-Image, and single-frame Wan / Qwen2D / Qwen2.1 VAEs for Anima, Qwen-Image, and Krea 2), built alongside the UNet/DiT's for the sizes its profiles cover. Whole images run in the precision the WebUI uses for the VAE (BF16, or FP16/FP32 on GPUs without it). Large decodes (ex. Hires. fix) are split into exact strips to save VRAM, with identical results – scaled down between normalizations in FP16 so nothing overflows. Each decode and encode takes the first of these with room: whole, in strips, then either with the model engine unloaded – otherwise, it runs on PyTorch.

**Speed Hacks** accelerate denoising steps with adaptive closed-loop error control:
- On **UNets** (SD 1.x / SD 2.x / SDXL / Mugen), they implement [DeepCache](https://github.com/horseee/DeepCache) – about half of the steps run on a small engine of the outermost blocks using cached deep features, with fresh noise separated out for ancestral/SDE samplers.
- On **DiTs** (Flux.1, Flux.2, Chroma, Lumina2 / Z-Image, Anima, MOSS-Image, Qwen-Image, Krea 2), they combine quality-tiered trajectory forecasting (self-selecting between VDE and FreqCa in clean-image $\\hat{x}_0$-space with Wiener/guidance-aware error checks) and late/mid-pass CFG acceleration, with zero extra engine or VRAM overhead while keeping ancestral/SDE samplers fresh-noise safe.

The first 15%, and last 5% of steps are always computed in full, as they determine composition, and fine detail. In between, **quality** sets how long a full step may wait while the measured error stays within tolerance. All three are adjustable in **Settings → Stable Diffusion → TensorRT**, and in the X/Y/Z plot script.
"""


def _set_build_state(**kwargs):
    with _BUILD_STATE_LOCK:
        _build_state.update(kwargs)


def build_state_snapshot() -> dict:
    with _BUILD_STATE_LOCK:
        return dict(_build_state)


def _span(values) -> str:
    lo, opt, hi = values
    return f"{opt}" if lo == hi else f"{lo}-{hi} ({opt})"


def _n(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def _mode_help(selected: str) -> str:
    vram, ram = vae_mod.gpu_vram(), None
    with contextlib.suppress(Exception):
        from . import refits

        ram = refits.memory()[2]
    have = " and ".join(f"{common.gib(n)} of {what}" for n, what in ((vram, "VRAM"), (ram, "RAM")) if n)
    short = [what for n, what, need in ((vram, "VRAM", MERGED_VRAM), (ram, "RAM", MERGED_RAM)) if n and n < need * 10**9]
    machine = f"This machine has {have}" + (f", less {' and '.join(short)} than a merged engine needs." if short else ".") if have else ""
    if short and selected == store.MERGED:
        machine = f"**{machine}** Building or loading a merged engine is likely to run out of memory here."
    return "\n\n".join(line for line in (
        "**Per-profile engines**: an engine for each profile, built one at a time, and only the one a generation's sizes need is "
        "loaded. They need about the VRAM and RAM of one profile. A pass in sizes the loaded engine doesn't cover loads the "
        "engine of a profile that does, which takes a few seconds.",
        f"**Merged engine**: one engine holding every profile of an architecture, so passes in any of their sizes run without "
        f"loading another engine. It holds every profile's share of TensorRT's memory at once, and its build takes them all "
        f"at once: **it needs at least {MERGED_VRAM} GB of VRAM and {MERGED_RAM} GB of RAM.**",
        machine,
        "The mode is for every engine, and can only change while there are none.",
    ) if line)


def _mode_of(label) -> str:
    return next((m for m, text in MODE_LABELS.items() if text == label), store.PER_PROFILE)


def _prec_label(p) -> str:
    return quant.LABELS.get(p, p) if p else ""


def _canonical_precision(value) -> str:
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    low = s.lower()
    if low == "auto" or low.startswith("auto ("):
        return quant.AUTO
    for p, lbl in quant.LABELS.items():
        if low == p.lower() or low == lbl.lower():
            return p
    return None


def _precision_visible(arch) -> bool:
    return bool(arch is not None and arch.supports_precision and len(quant.supported_precisions_for(arch)) > 1)


def _precision_choices(arch, patcher=None) -> tuple:
    if not _precision_visible(arch):
        return ["Auto"], "Auto"
    auto_label = f"Auto ({_prec_label(store.active_precision(arch, patcher, requested=quant.AUTO))})"
    supported = quant.supported_precisions_for(arch)
    choices = [auto_label] + [quant.LABELS[p] for p in supported]
    saved = store.saved_precision(arch.id)
    return choices, (auto_label if saved == quant.AUTO or saved not in supported else quant.LABELS[saved])


def _precision_of(label) -> str:
    return _canonical_precision(label) or quant.AUTO


def _mode_outputs(selected=None):
    have = bool(store.records())
    if have:
        SETTLED.set()
    mode = store.mode()
    asking = not SETTLED.is_set()
    shown = _mode_of(selected) if selected and not have else mode
    if asking:
        title = "### Choose an engine mode\nThere are no engines yet. Choose how they're built:"
    elif have:
        title = f"**Engine mode:** {MODE_LABELS[mode]} · to change it, delete every engine first (in the Engines panel)."
    else:
        title = f"**Engine mode:** {MODE_LABELS[mode]} · there are no engines, so it can still change."
    return (
        title,
        gr.update(value=MODE_LABELS[shown], visible=not have, interactive=not BUILDING.is_set()),
        gr.update(value=_mode_help(shown), visible=not have),
        gr.update(visible=asking),
        gr.update(visible=not asking),
    )


def _flat(p) -> list:
    return [v for f in FIELDS for v in (p[f] if isinstance(p, dict) else getattr(p, f))]


def _preset_values():
    return {name: _flat(p) for presets in PRESETS.values() for name, p in presets.items()}


def _current():
    sd_model = arch_mod.loaded_model()
    patcher = arch_mod.unet_patcher(sd_model)
    arch = arch_mod.detect(patcher) if patcher is not None else None
    precision = store.active_precision(arch, patcher) if (arch is not None and arch.supports_precision) else None
    records = []
    if arch is not None:
        with contextlib.suppress(Exception):
            records = store.engines(arch.id, precision=precision)
    return sd_model, patcher, arch, records, precision


def _stale(arch) -> list:
    if arch is None:
        return []
    try:
        others = [r for r in store.records() if r.arch.id == arch.id and not r.loadable]
        return [r for r in others if r.group == others[0].group]
    except Exception:
        return []


def _other_precision_count(arch, precision) -> int:
    if arch is None or not arch.supports_precision or not precision or store.keep_precisions():
        return 0
    try:
        return sum(1 for r in store.engines(arch.id) if r.precision != precision)
    except Exception:
        return 0


def _keys(profiles: list, precision=None) -> list:
    prefix = f"{precision}-" if precision else ""
    return [prefix + store.profile_key(p) for p in profiles]


def _plan(profiles: list, records, mode, precision=None, *, force: bool = False):
    keys = _keys(profiles, precision)
    wanted = store.wanted_keys(profiles, mode, precision=precision) if profiles else set()
    if force:
        todo = list(range(len(profiles))) if profiles else []
    else:
        built = {r.engine_key for r in records if not r.retry_speed_hacks and not r.stale_graph}
        if mode == store.MERGED:
            todo = list(range(len(profiles))) if profiles and not wanted <= built else []
        else:
            todo = [i for i, k in enumerate(keys) if k not in built and k not in keys[:i]]
    return todo, sum(1 for r in records if r.engine_key not in wanted)


def _pending_neo_checkpoint():
    # Forge Neo updates forge_loading_parameters on checkpoint selection, deferring forge_model_reload() until generation.
    if not compat.is_neo():
        return None
    with contextlib.suppress(Exception):
        from modules import sd_models

        md = getattr(sd_models, "model_data", None)
        params = getattr(md, "forge_loading_parameters", None) or {}
        info = params.get("checkpoint_info")
        if info is not None and callable(getattr(sd_models, "forge_model_reload", None)):
            if not compat.is_loaded_sd_model(getattr(md, "sd_model", None)) or getattr(md, "forge_hash", "") != str(params):
                return info
    return None


def _requant_tip(ckpt_info, prec_label: str, supported: tuple, *, markdown: bool = False) -> str:
    src = ckpt_info.dominant_label or "a non-TRT quantized format"
    q = (lambda s: f"`{s}`") if markdown else (lambda s: s)
    for fmt, lbl, hw_kind, vram_note in ((quant.FP4, "NVFP4", "4-bit", ""), (quant.MXFP8, "MXFP8", "MXFP8", " when VRAM allows")):
        if ckpt_info.is_native_passthrough(fmt) or ckpt_info.dominant == fmt:
            if fmt in supported:
                lead = f"Your checkpoint uses {q(src)}, which supports lossless native {q(lbl)} pass-through on this GPU{vram_note}"
                if markdown:
                    tail = "if VRAM allows, or run on PyTorch (`SD Unet: None`)." if vram_note else f"instead of building {q(prec_label)} engines."
                    return f"{lead} — switch **Engine precision** to `Auto` or {q(lbl)} in **Advanced** {tail}"
                action = (
                    f"Open the TensorRT tab to build {lbl} engines if VRAM allows, or set SD Unet to None in Settings to run it on PyTorch."
                    if vram_note
                    else f"Open the TensorRT tab, select Auto (or {lbl} in Advanced), and build {lbl} engines."
                )
                return f"{lead}, but TensorRT is currently running {prec_label} engines and re-quantizing its weights. {action}"
            lead = f"Your checkpoint uses {q(src)}, which requires an RTX 50-series (Blackwell) GPU for native {hw_kind} TensorRT pass-through"
            if markdown:
                return (
                    f"{lead}. Building {q(prec_label)} engines will re-quantize its weights and degrade quality — "
                    "consider running on PyTorch (`SD Unet: None`) or a higher-precision engine if VRAM allows."
                )
            return (
                f"{lead}, so {prec_label} is re-quantizing its weights and degrading quality. "
                "Set SD Unet to None in Settings to run it on PyTorch, or build a higher-precision engine if VRAM allows."
            )
    lead = f"Your checkpoint uses {q(src)}, which TensorRT cannot execute natively in 4-bit"
    if markdown:
        return (
            f"{lead}. Building {q(prec_label)} engines will re-quantize its weights and degrade quality further — "
            "consider running it on PyTorch (`SD Unet: None`) or downloading a dedicated `NVFP4` checkpoint (RTX 50-series)."
        )
    return (
        f"{lead}, so TensorRT is re-quantizing its weights onto {prec_label} and degrading image quality. Set SD Unet to None in Settings to run this "
        "checkpoint natively on PyTorch, or download a dedicated NVFP4 checkpoint on RTX 50-series for lossless TensorRT pass-through."
    )


def quant_warning_state(*, sm: tuple = None, total_vram: int = None) -> dict:
    # State for GET /trt/quant-warning (global top-of-UI banner, visible only for active on-the-fly 4-bit execution).
    hidden = {"visible": False, "title": "", "tooltip": "", "reason": ""}
    try:
        from . import runtime

        if runtime.setting() not in (runtime.AUTOMATIC, runtime.SPEED_HACKS):
            return hidden
        sd_model = arch_mod.loaded_model()
        if sd_model is None:
            return hidden
        patcher = arch_mod.unet_patcher(sd_model)
        arch = arch_mod.detect(patcher) if patcher is not None else None
        if arch is None or not arch.supports_precision:
            return hidden
        records, saved, target, effective = store.resolve_runtime_engines(arch, patcher, sm=sm, total_vram=total_vram)
        if not records or effective not in (quant.INT4, quant.FP4):
            return hidden
        ckpt_info = quant.checkpoint_quant_info(patcher, arch=arch)
        if ckpt_info.is_native_passthrough(effective):
            return hidden
        prec_label = _prec_label(effective)
        if ckpt_info.is_non_native_quantized_for(effective):
            tag, reason = "Re-Quantization", "requant_checkpoint"
            tip = _requant_tip(ckpt_info, prec_label, quant.supported_precisions_for(arch, sm))
        elif saved != quant.AUTO:
            tag, reason = "Quant Selected", "manual_selected"
            tip = (
                f"Engine precision is manually set to {prec_label} in the TensorRT tab (Advanced), which quantizes "
                f"{arch.name} on the fly and noticeably degrades image quality. Switch Engine precision back to Auto "
                "(or BF16/FP8) if your GPU has enough VRAM, or download a dedicated quantized checkpoint."
            )
        elif target not in (quant.INT4, quant.FP4):
            target_label = _prec_label(target)
            tag, reason = "Quant Active", "fallback_built_4bit"
            tip = (
                f"Your GPU has enough VRAM to run {arch.name} in {target_label}, but only {prec_label} engines are "
                f"built, so TensorRT is quantizing weights on the fly to 4-bit. Open the TensorRT tab to build "
                f"{target_label} engines, or use a dedicated quantized checkpoint."
            )
        else:
            tag, reason = "Quant Required", "vram_required"
            tip = (
                f"{arch.name} doesn't fit in VRAM at 16-bit or 8-bit, so TensorRT is quantizing it on the fly to "
                f"{prec_label}, which noticeably degrades image quality. For better quality, download a dedicated "
                "quantized checkpoint (a native NVFP4 checkpoint on RTX 50-series for lossless TensorRT pass-through, "
                "or a GGUF quant such as Q4_K_M / Q6_K and set SD Unet to None)."
            )
        return {"visible": True, "title": f"Low-Quality 4-Bit {tag} ({prec_label})", "tooltip": tip, "reason": reason}
    except Exception:
        return hidden


def _timing_cache_bytes() -> int:
    fn = getattr(store, "timing_cache_bytes", None)
    if callable(fn):
        with contextlib.suppress(Exception):
            return int(fn())
    try:
        import os

        p = store.timing_cache_path()
        return int(os.path.getsize(p)) if os.path.isfile(p) else 0
    except Exception:
        return 0


def _clear_timing_cache_files() -> int:
    fn = getattr(store, "clear_timing_cache", None)
    if callable(fn):
        return int(fn())
    import os

    freed = 0
    base = store.timing_cache_path()
    for p in (base, base + ".tmp"):
        if os.path.isfile(p):
            with contextlib.suppress(OSError):
                freed += int(os.path.getsize(p))
                os.remove(p)
    return freed


def _runtime_memory_snapshot() -> dict:
    from . import runtime

    fn = getattr(runtime, "memory_snapshot", None)
    if callable(fn):
        with contextlib.suppress(Exception):
            return fn()
    return {
        "unet_engines": [],
        "vae_engines": [],
        "vram_engines_bytes": 0,
        "vram_arena_bytes": 0,
        "vram_free_bytes": 0,
        "vram_total_bytes": 0,
        "ram_cache": {"count": 0, "logical_bytes": 0, "resident_bytes": 0, "pending_fills": 0, "entries": []},
        "pinned_host_bytes": 0,
    }


def _runtime_last_run() -> dict:
    from . import runtime

    fn = getattr(runtime, "last_run_snapshot", None)
    if callable(fn):
        with contextlib.suppress(Exception):
            return fn()
    return {}


def _last_run_line() -> str:
    snap = _runtime_last_run()
    if not snap:
        return ""
    parts = []
    for p in snap.get("passes") or ():
        tag = p.get("pass_name") or "Pass"
        res = p.get("resolution") or ""
        head = f"{tag} {res}".strip()
        backend = p.get("backend") or "pytorch"
        if backend == "tensorrt":
            meta = []
            if p.get("precision"):
                meta.append(_prec_label(p["precision"]))
            if p.get("speed_hacks") == "active":
                meta.append("Speed Hacks")
            calls_t = p.get("calls_trt")
            if calls_t:
                meta.append(f"{calls_t} steps")
            parts.append(f"{head} → TensorRT" + (f" ({', '.join(meta)})" if meta else ""))
        elif backend == "mixed":
            reason = p.get("fallback_reason") or "partial fallback"
            parts.append(f"{head} → Mixed TRT/PyTorch ({p.get('calls_trt', 0)}/{p.get('calls_trt', 0) + p.get('calls_torch', 0)} TRT; {reason})")
        else:
            reason = p.get("fallback_reason") or "PyTorch"
            parts.append(f"{head} → PyTorch ({reason})")
    vae_info = snap.get("vae") or {}
    for verb in ("decode", "encode"):
        ev = vae_info.get(verb)
        if not ev:
            continue
        mode = ev.get("mode") or "pytorch"
        if mode in ("whole", "strips"):
            bits = [mode]
            if ev.get("precision"):
                bits.append(ev["precision"])
            if ev.get("seconds") is not None:
                bits.append(f"{ev['seconds']:.2f}s")
            if ev.get("evicted_unet"):
                bits.append("evicted UNet")
            parts.append(f"VAE {verb}: {', '.join(bits)}")
        else:
            reason = ev.get("fallback_reason") or ev.get("reason") or "fallback"
            parts.append(f"VAE {verb}: PyTorch ({reason})")
    return f"**Last run:** {' · '.join(parts)}" if parts else ""


def _memory_view() -> str:
    mem = _runtime_memory_snapshot()
    unets = mem.get("unet_engines") or []
    vaes = mem.get("vae_engines") or []
    ram = mem.get("ram_cache") or {}
    lines = ["#### Memory & Cache"]
    if unets:
        u_desc = ", ".join(f"{e.get('label', 'engine')} ({common.gib(e.get('bytes', 0))})" for e in unets)
    else:
        u_desc = "none loaded"
    if vaes:
        v_desc = ", ".join(f"{e.get('label', 'VAE')} ({common.gib(e.get('bytes', 0))})" for e in vaes)
    else:
        v_desc = "none loaded"
    arena_b = mem.get("vram_arena_bytes", 0)
    lines.append(f"- **VRAM engines:** UNet/DiT: {u_desc} · VAE: {v_desc}" + (f" · arena {common.gib(arena_b)}" if arena_b else ""))
    vf, vt = mem.get("vram_free_bytes", 0), mem.get("vram_total_bytes", 0)
    if vt:
        lines.append(f"- **GPU VRAM:** {common.gib(vf)} free / {common.gib(vt)} total")
    rc_n = ram.get("count", 0)
    if rc_n:
        pend = f", {ram['pending_fills']} filling" if ram.get("pending_fills") else ""
        lines.append(
            f"- **RAM refit cache:** {_n(rc_n, 'engine')} "
            f"({common.gib(ram.get('resident_bytes', 0))} resident / {common.gib(ram.get('logical_bytes', 0))} logical{pend})"
        )
    else:
        lines.append("- **RAM refit cache:** empty")
    pin_b = mem.get("pinned_host_bytes", 0)
    if pin_b:
        lines.append(f"- **Pinned host buffers:** {common.gib(pin_b)}")
    return "\n".join(lines)


def unload_memory(*, clear_ram_cache: bool = True) -> dict:
    """Lock-safely unloads loaded TRT engines, arenas, pinned buffers, and optionally the RAM refit cache."""
    from modules.call_queue import queue_lock

    from . import runtime

    if BUILDING.is_set() or _BUILD_LOCK.locked():
        return {"ok": False, "busy": True, "error": "A TensorRT build is currently running."}
    # Forge/reForge FIFOLock supports acquire(blocking=False) but NOT .locked() or timeout=.
    if not queue_lock.acquire(blocking=False):
        return {"ok": False, "busy": True, "error": "A generation or model operation is currently running."}
    try:
        if BUILDING.is_set():
            return {"ok": False, "busy": True, "error": "A TensorRT build is currently running."}
        before = _runtime_memory_snapshot()
        try:
            runtime.release_all(clear_ram_cache=clear_ram_cache)
        except TypeError:
            runtime.release_all()
        after = _runtime_memory_snapshot()
        freed_vram = max(0, int(after.get("vram_free_bytes", 0)) - int(before.get("vram_free_bytes", 0)))
        freed_ram = max(
            0,
            int((before.get("ram_cache") or {}).get("resident_bytes", 0)) - int((after.get("ram_cache") or {}).get("resident_bytes", 0)),
        )
        return {
            "ok": True,
            "busy": False,
            "clear_ram_cache": bool(clear_ram_cache),
            "freed_vram_bytes": freed_vram,
            "freed_ram_bytes": freed_ram,
            "memory": after,
        }
    finally:
        queue_lock.release()


def status_snapshot() -> dict:
    """Lock-free JSON status snapshot for GET /trt/status."""
    from . import runtime

    sd_model, patcher, arch, records, precision = _current()
    trt_ver = None
    with contextlib.suppress(Exception):
        trt_ver = common.trt_version()
    gpu_name = None
    with contextlib.suppress(Exception):
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(common.device())
    disk_engines = []
    with contextlib.suppress(Exception):
        for r in store.records():
            disk_engines.append({
                "key": r.key,
                "arch_id": r.arch.id,
                "arch_name": r.arch.name,
                "precision": r.precision,
                "merged": bool(r.merged),
                "loadable": bool(r.loadable),
                "stale_graph": bool(r.stale_graph),
                "disk_bytes": int(r.disk_bytes),
                "weight_bytes": int(r.weight_bytes),
                "created": r.meta.get("created"),
            })
    return {
        "trt_version": trt_ver,
        "gpu_name": gpu_name,
        "gpu_sm": list(quant.gpu_sm()),
        "sd_unet": runtime.setting(),
        "mode": store.mode(),
        "checkpoint": getattr(getattr(sd_model, "sd_checkpoint_info", None), "model_name", None) if compat.is_loaded_sd_model(sd_model) else None,
        "arch": {
            "id": arch.id,
            "name": arch.name,
            "label": arch.label,
            "kind": arch.kind,
            "is_dit": bool(arch.is_dit),
            "supports_precision": bool(arch.supports_precision),
            "supported_precisions": list(quant.supported_precisions_for(arch)),
        } if arch is not None else None,
        "precision": {
            "saved": store.saved_precision(arch.id) if arch is not None else None,
            "active": precision,
            "keep_other_precisions": bool(store.keep_precisions()),
        },
        "active_engines_count": len(records),
        "disk_engines": disk_engines,
        "timing_cache_bytes": _timing_cache_bytes(),
        "memory": _runtime_memory_snapshot(),
        "build": build_state_snapshot(),
        "last_run": _runtime_last_run(),
    }


def _check_api_auth(request):
    """Honors WebUI --api-auth (HTTP Basic user:pass[,user2:pass2]) on mutating /trt/* POST endpoints when configured."""
    raw_auth = getattr(getattr(shared, "cmd_opts", None), "api_auth", None)
    if not raw_auth:
        return None
    creds = {}
    for pair in str(raw_auth).split(","):
        if ":" in pair:
            u, pw = pair.split(":", 1)
            creds[u] = pw
    if not creds:
        return None
    hdr = request.headers.get("authorization") or "" if request is not None else ""
    if hdr.lower().startswith("basic "):
        try:
            decoded = base64.b64decode(hdr[6:].strip()).decode("utf-8")
            u, pw = decoded.split(":", 1)
            expected = creds.get(u)
            if expected is not None and hmac.compare_digest(pw.encode("utf-8"), expected.encode("utf-8")):
                return None
        except Exception:
            pass
    from starlette.responses import JSONResponse

    return JSONResponse(
        {"detail": "Incorrect username or password"},
        status_code=401,
        headers={"WWW-Authenticate": "Basic"},
    )


def on_app_started(demo, app):
    if app is None:
        return
    existing = {getattr(r, "path", None) for r in getattr(app, "routes", ())}
    if "/trt/quant-warning" not in existing:
        # Zero-arg wrapper keeps FastAPI from exposing quant_warning_state's test-only kwargs as query params.
        app.add_api_route("/trt/quant-warning", lambda: quant_warning_state(), methods=["GET"])
    try:
        from fastapi import Body, Request
        from starlette.responses import JSONResponse
    except ImportError:
        return

    if "/trt/status" not in existing:
        def _api_status():
            return JSONResponse(status_snapshot())

        app.add_api_route("/trt/status", _api_status, methods=["GET"])

    if "/trt/unload" not in existing:
        def _api_unload(request: Request, payload: dict = Body(default=None)):
            denied = _check_api_auth(request)
            if denied is not None:
                return denied
            data = payload if isinstance(payload, dict) else {}
            res = unload_memory(clear_ram_cache=bool(data.get("clear_ram_cache", True)))
            return JSONResponse(res, status_code=409 if res.get("busy") else 200)

        app.add_api_route("/trt/unload", _api_unload, methods=["POST"])

    if "/trt/build" not in existing:
        def _api_build(request: Request, payload: dict = Body(default=None)):
            denied = _check_api_auth(request)
            if denied is not None:
                return denied
            data = payload if isinstance(payload, dict) else {}
            res, code = start_api_build(data)
            return JSONResponse(res, status_code=code)

        app.add_api_route("/trt/build", _api_build, methods=["POST"])

    if "/trt/build/cancel" not in existing:
        def _api_build_cancel(request: Request):
            denied = _check_api_auth(request)
            if denied is not None:
                return denied
            cancel_build()
            return JSONResponse({"ok": True, "build": build_state_snapshot()})

        app.add_api_route("/trt/build/cancel", _api_build_cancel, methods=["POST"])

    if "/trt/timing-cache/clear" not in existing:
        def _api_clear_timing_cache(request: Request):
            denied = _check_api_auth(request)
            if denied is not None:
                return denied
            if BUILDING.is_set() or not _BUILD_LOCK.acquire(blocking=False):
                return JSONResponse({"ok": False, "busy": True, "error": "Cannot clear timing cache while a build is running."}, status_code=409)
            try:
                freed = _clear_timing_cache_files()
                remaining = _timing_cache_bytes()
            finally:
                _BUILD_LOCK.release()
            return JSONResponse({"ok": True, "freed_bytes": freed, "timing_cache_bytes": remaining})

        app.add_api_route("/trt/timing-cache/clear", _api_clear_timing_cache, methods=["POST"])


_UNSET = object()


def _status(sd_model, arch, records, precision=None, asking=False, patcher=None, pending=_UNSET) -> str:
    try:
        version = common.trt_version()
    except Exception as e:
        return f"### TensorRT isn't available\n`{e}`\n\nRestart the WebUI: the extension installs or updates it."
    if pending is _UNSET:
        pending = _pending_neo_checkpoint()
    if not compat.is_loaded_sd_model(sd_model):
        if pending is not None:
            return f"Checkpoint `{pending.model_name}` is selected, but Forge Neo hasn't loaded it yet. Click **Load selected checkpoint** (or generate an image first), then build engines."
        return "No checkpoint is loaded. Load one, then refresh this tab."
    name = sd_model.sd_checkpoint_info.model_name
    pending_note = (
        f"*Selected checkpoint `{pending.model_name}` isn't loaded yet — click **Load selected checkpoint** to switch before building.*"
        if pending is not None else ""
    )
    if arch is None:
        base = f"`{name}` isn't a model TensorRT engines can run (SD 1.x, SD 2.x, SDXL, Mugen, Flux.1, Flux.2, Chroma, Lumina2 / Z-Image, Anima, MOSS-Image, Qwen-Image, Krea 2, and PixelDiT architectures are supported)."
        return f"{base}\n\n{pending_note}" if pending_note else base
    ckpt_info = quant.checkpoint_quant_info(patcher, arch=arch) if (arch.supports_precision and patcher is not None) else quant.CheckpointQuantInfo()
    native_pt = bool(arch.supports_precision and precision and ckpt_info.is_native_passthrough(precision))
    prec_label = _prec_label(precision)
    prec_badge = f" · **Precision:** {prec_label}" + (" (native pass-through)" if native_pt else "") if arch.supports_precision and precision else ""
    lines = [f"**Checkpoint:** `{name}` · **Architecture:** {arch.label}{prec_badge} · **TensorRT** {version}"]
    if pending_note:
        lines.append(pending_note)
    if not records:
        other_precs = []
        if arch.supports_precision:
            with contextlib.suppress(Exception):
                other_precs = sorted({_prec_label(r.precision) for r in store.engines(arch.id)})
        if other_precs:
            lines.append(
                f"There are no {prec_label} engines for this architecture yet "
                f"(built precisions: {', '.join(other_precs)}). Build them below, or pick a built precision in **Advanced**."
            )
        else:
            stale = _stale(arch)
            if stale:
                if _same_env(stale[0]):
                    lines.append(
                        f"**The engines for this architecture were built for an older incompatible {arch.name} graph format, "
                        "so they can't load here.** Build them again; their profiles are below."
                    )
                else:
                    lines.append(
                        f"**The engines for this architecture were built for {stale[0].meta['gpu_name']} with TensorRT {stale[0].meta['trt']}, "
                        "so they can't load here.** Build them again; their profiles are below."
                    )
            else:
                lines.append(
                    "There are no engines for this architecture yet. "
                    + ("Choose the engine mode below, then build them." if asking else "The profiles below cover every common size: build them.")
                )
        if arch.supports_precision and precision in (quant.INT4, quant.FP4) and not native_pt:
            if ckpt_info.is_non_native_quantized_for(precision):
                tip = _requant_tip(ckpt_info, prec_label, quant.supported_precisions_for(arch), markdown=True)
                lines.append(f"**Warning (Low-Quality 4-Bit Re-Quantization):** {tip}")
            else:
                lines.append(
                    f"**Warning (Low-Quality 4-Bit Quant):** Building `{prec_label}` engines quantizes weights on the fly "
                    f"to 4-bit, which noticeably degrades image quality. For better quality, consider downloading a dedicated "
                    f"quantized checkpoint (a native `NVFP4` checkpoint on RTX 50-series for lossless TensorRT pass-through, "
                    f"or a GGUF quant such as `Q4_K_M` / `Q6_K` on PyTorch with `SD Unet: None`)."
                )
        last_line = _last_run_line()
        if last_line:
            lines.append(last_line)
        return "\n\n".join(lines)
    held, created = len(store.slots(records)), max(r.meta["created"] for r in records)
    if records[0].merged:
        lines.append(f"**Engine:** merged, {_n(held, 'profile')}, built {created}; it takes at least {common.gib(records[0].weight_bytes)} of VRAM.")
    else:
        lines.append(f"**Engines:** {_n(held, 'profile')}, last built {created}; the one in use takes about {common.gib(records[0].weight_bytes)} of VRAM.")
    setting = getattr(shared.opts, "sd_unet", "Automatic")
    if setting in ("Automatic", "Speed Hacks"):
        extra = " `Speed Hacks` runs them faster, a little less precisely." if setting == "Automatic" else ""
        suffix = ", with Speed Hacks" if setting == "Speed Hacks" else ""
        lines.append(f"`SD Unet` is `{setting}`, so every {arch.name} checkpoint runs on them{suffix}.{extra}")
    else:
        lines.append(f"**`SD Unet` is `{setting}`, so generations don't use these engines.** Set it to `Automatic` or `Speed Hacks` in Settings, Stable Diffusion.")
    vae_engines = _vae_status(arch)
    if vae_engines:
        lines.append(vae_engines)
    old_graph = [r for r in records if r.stale_graph]
    if old_graph:
        n = len(old_graph)
        if arch.is_dit:
            what = f"{arch.name} graph.**"
        elif any(not common.is_int(g := (r.meta or {}).get("graph", 0)) or g < 3 for r in old_graph):
            what = "UNet graph** (fixes TensorRT 11 GroupNorm artifacts and adds ControlNet/T2I-Adapter support)."
        else:
            what = "UNet graph** (adds ControlNet/T2I-Adapter support)."
        lines.append(f"**{_n(n, 'engine')} {'needs' if n == 1 else 'need'} rebuilding for an updated {what} Building again updates {'it' if n == 1 else 'them'}.")
    stale = [r for r in records if r.stale_speed_hacks]
    if stale:
        lines.append(f"Speed Hacks are off for {_n(len(stale), 'engine')}: their Speed Hacks part is from another version of this extension. Building again rebuilds them.")
    failed = [r for r in records if not r.supports_speed_hacks and not r.stale_speed_hacks]
    if failed:
        retry = "building again retries once" if any(r.retry_speed_hacks for r in failed) else "to try again, delete them and build again"
        reason = failed[0].meta.get("speed_hacks_error") or "not built"
        lines.append(f"Speed Hacks couldn't be built for {_n(len(failed), 'engine')} (`{reason}`), so they run without them; {retry}.")
    last_line = _last_run_line()
    if last_line:
        lines.append(last_line)
    return "\n\n".join(lines)


def _reach_phrase(verb: str, reach: str) -> str:
    return f"{verb} {reach}" if reach == "no sizes" else f"{verb} up to {reach}"


def _vae_status(arch) -> str:
    try:
        vae = vae_mod.loaded_vae()
        record = vae_mod.record_for(arch.id, vae, ignore_circular=True) if vae is not None and not vae_mod.unsupported(vae) else None
        if record is None:
            return ""
        text = f"**VAE engines:** {vae_mod.precisions(record.dtype, record.strips_dtype)}; {_reach_phrase('decodes', record.reach())}"
        if record.encoder is not None:
            text += f"; {_reach_phrase('encodes', record.encode_reach())}"
        return text + "."
    except Exception as e:
        common.notify(f"Couldn't describe the VAE engines: {e}")
        return ""


def _vae_part(profiles: list, arch=None, *, force: bool = False) -> str:
    try:
        return vae_mod.needs_build(arch if arch is not None else arch_mod.detect(), profiles, force=force)
    except TypeError:
        return vae_mod.needs_build(arch if arch is not None else arch_mod.detect(), profiles)


def _vae_line(part: str, arch=None) -> str:
    if not vae_mod.available():
        return ""
    if getattr(arch, "kind", None) == "pid":
        return "*PixelDiT decodes in pixel space (no VAE engines needed).*"
    if part:
        return f"**Building also builds the engines for {part}.**"
    vae = vae_mod.loaded_vae()
    reason = "no VAE is loaded" if vae is None else vae_mod.unsupported(vae)
    return f"*The VAE runs on PyTorch: {reason}.*" if reason else "*The VAE's engines are built for these sizes.*"


def _draft_view(profiles: list, records, mode, vae_part: str = "", precision=None, prune_other: int = 0, plan=None, force: bool = False, arch=None) -> str:
    if not profiles:
        return "*No profiles. Add at least one to build an engine.*"
    todo, extra = plan if plan is not None else _plan(profiles, records, mode, precision=precision, force=force)
    by_key = {r.engine_key: r for r in records}
    merged_key = next(iter(store.wanted_keys(profiles, mode, precision=precision))) if mode == store.MERGED else None
    rows = ["| # | Width | Height | Batch size | Prompt tokens | Engine |", "|:-:|:-:|:-:|:-:|:-:|:-:|"]
    for i, (p, key) in enumerate(zip(profiles, _keys(profiles, precision))):
        rec = by_key.get(merged_key or key)
        if i in todo:
            if force and rec is not None and not rec.stale_graph and not rec.retry_speed_hacks:
                why = "forced"
            else:
                why = "graph update" if rec is not None and rec.stale_graph else "Speed Hacks"
            state = f"**to rebuild** ({why})" if rec is not None else "**to build**"
        else:
            state = "built"
        rows.append(f"| {i + 1} | {_span(p.width)} | {_span(p.height)} | {_span(p.batch)} | {_span(p.tokens)} | {state} |")
    rows.append("\n*Ranges show min-max (optimal).*")
    if mode == store.MERGED:
        rows.append("*One merged engine holds every profile: changing them builds it again.*")
        if extra and todo:
            rows.append("**Building replaces the merged engine built for other profiles.**")
        elif extra:
            rows.append(f"**Building deletes the {_n(extra, 'engine')} these profiles don't use.**")
    elif extra:
        rows.append(f"**Building also deletes the {_n(extra, 'engine')} of profiles no longer listed.**")
    if prune_other:
        rows.append(f"**Building also deletes the {_n(prune_other, 'engine')} of other precisions.**")
    rows.append(_vae_line(vae_part, arch=arch))
    return "\n".join(rows)


def _label(i: int, p: Profile) -> str:
    return f"#{i + 1}: {_span(p.width)} x {_span(p.height)}"


def _index(choice):
    match = re.match(r"#(\d+):", choice or "")
    return int(match.group(1)) - 1 if match else None


def _draft_outputs(draft, records, select=None, arch=None, precision=None, sync_arch=None, force_rebuild: bool = False):
    mode = store.mode()
    profiles = [Profile.from_dict(d) for d in draft]
    choices = [NEW] + [_label(i, p) for i, p in enumerate(profiles)]
    selected = choices[select + 1] if select is not None and select < len(profiles) else NEW
    todo, extra = _plan(profiles, records, mode, precision=precision, force=bool(force_rebuild))
    prune_other = _other_precision_count(arch, precision)
    vae_part = _vae_part(profiles, arch, force=bool(force_rebuild)) if profiles else ""
    has_changes = bool(todo or extra or prune_other or vae_part)
    if sync_arch is not None and arch is not None and arch.id == sync_arch and store.load_draft(arch.id) is not None:
        if not profiles or not has_changes:
            store.clear_draft(arch.id)
        else:
            store.save_draft(arch.id, profiles)
    if todo:
        verb = "Rebuild" if force_rebuild else "Build"
        build_label = f"{verb} the merged engine" if mode == store.MERGED else f"{verb} {_n(len(todo), 'engine')}"
    elif vae_part:
        build_label = "Rebuild the VAE's engines" if force_rebuild else "Build the VAE's engines"
    else:
        build_label = "Update engines" if (extra or prune_other) else "Engines up to date"
    return (
        _draft_view(profiles, records, mode, vae_part, precision=precision, prune_other=prune_other, plan=(todo, extra), force=bool(force_rebuild), arch=arch),
        gr.update(choices=choices, value=selected),
        gr.update(value=build_label, interactive=bool(profiles) and has_changes and not BUILDING.is_set()),
    )


def _group_parts(r) -> tuple:
    label = f"{r.arch.label} [{_prec_label(r.precision)}]" if (r.arch.supports_precision and r.precision) else r.arch.label
    return label, f"{r.meta['gpu_name']}, TensorRT {r.meta['trt']}"


def _groups() -> dict:
    by_group = {}
    for r in store.records():
        by_group.setdefault(r.group, []).append(r)
    return {" · ".join(_group_parts(rs[-1])): rs for rs in by_group.values()}


def _same_env(r) -> bool:
    try:
        return r.meta["gpu"] == common.gpu_tag() and common.trt_tag(r.meta["trt"]) == common.trt_tag()
    except Exception:
        return False


def _engines_view(arch, precision=None, groups=None) -> str:
    groups = _groups() if groups is None else groups
    if not groups:
        return "*No engines yet.*"
    rows = ["| Architecture | Profiles | VRAM | Built for |", "|---|:-:|:-:|---|"]
    for group in groups.values():
        r = group[0]
        label, built_for = _group_parts(r)
        any_loadable = any(e.loadable for e in group)
        all_loadable = all(e.loadable for e in group)
        is_current = any_loadable and arch is not None and r.arch.id == arch.id and (not arch.supports_precision or r.precision == precision)
        name = f"**{label}** · current" if is_current else label
        if all_loadable:
            built = built_for
        elif any_loadable:
            built = built_for + " · **needs rebuild (partial)**"
        else:
            built = built_for + (" · **older graph, rebuild**" if _same_env(r) else " · **can't load here**")
        held = f"{len(store.slots(group))}" + (" (merged)" if any(e.merged for e in group) else "")
        rows.append(f"| {name} | {held} | {common.gib(r.weight_bytes)} | {built} |")
    return "\n".join(rows)


def _baseline_draft(arch, records):
    saved = store.load_draft(arch.id)
    if saved is not None:
        return [p.to_dict() for p in saved]
    other_built = store.engines(arch.id) if arch.supports_precision and not records else []
    if other_built:
        other_built = [r for r in other_built if r.group == other_built[0].group]
    source = records or other_built or _stale(arch)
    return [p.to_dict() for p in (store.profiles_of(source) if source else default_profiles(arch))]


def _can_rebuild_vae(arch, draft) -> bool:
    if arch is None or getattr(arch, "kind", None) == "pid" or not draft or not vae_mod.available():
        return False
    vae = vae_mod.loaded_vae()
    return vae is not None and not vae_mod.unsupported(vae)


def refresh(draft=None, draft_arch=None, selected=None, *, force_rebuild: bool = False):
    sd_model, patcher, arch, records, precision = _current()
    form = [gr.update()] * (len(FIELDS) * 3)
    if arch is not None and (draft is None or draft_arch != arch.id):
        draft = _baseline_draft(arch, records)
        form = _flat(default_profiles(arch)[0])
    elif arch is None:
        draft = []
    groups = _groups()
    engines = list(groups)
    mode_outputs = _mode_outputs(selected)
    pending = _pending_neo_checkpoint()
    prec_vis = _precision_visible(arch)
    prec_choices, prec_value = _precision_choices(arch, patcher)
    preset_choices = list(_preset_values()) if arch is None else list(presets_for(arch))
    tc_bytes = _timing_cache_bytes()
    tc_label = f"Clear timing cache ({common.gib(tc_bytes)})" if tc_bytes else "Clear timing cache (empty)"
    busy = BUILDING.is_set()
    return (
        _status(sd_model, arch, records, precision=precision, asking=not SETTLED.is_set(), patcher=patcher, pending=pending),
        arch.id if arch else None,
        draft,
        *_draft_outputs(draft, records, arch=arch, precision=precision, force_rebuild=force_rebuild),
        *form,
        gr.update(choices=preset_choices, value=None),
        _engines_view(arch, precision=precision, groups=groups),
        gr.update(choices=engines, value=None, visible=bool(engines)),
        gr.update(visible=bool(engines)),
        gr.update(visible=busy),
        *mode_outputs,
        gr.update(visible=pending is not None and not busy),
        gr.update(choices=prec_choices, value=prec_value, visible=prec_vis, interactive=not busy),
        gr.update(value=store.keep_precisions(), visible=prec_vis, interactive=not busy),
        _memory_view(),
        gr.update(interactive=not busy),
        gr.update(value=bool(force_rebuild), interactive=not busy),
        gr.update(interactive=_can_rebuild_vae(arch, draft) and not busy),
        gr.update(value=tc_label, interactive=bool(tc_bytes) and not busy),
    )


def toggle_force_rebuild(force_rebuild, draft, draft_arch):
    return refresh(draft, draft_arch, force_rebuild=bool(force_rebuild))


def load_checkpoint(draft=None, draft_arch=None):
    if compat.is_neo() and not BUILDING.is_set():
        from modules import sd_models
        from modules.call_queue import queue_lock

        reload_fn = getattr(sd_models, "forge_model_reload", None)
        if callable(reload_fn):
            try:
                with queue_lock:
                    reload_fn()
            except Exception as e:
                common.notify(f"Couldn't load the selected checkpoint: {e}", e)
    return refresh(draft, draft_arch)


def _set_mode(label, draft, draft_arch, settle: bool):
    if not settle and not SETTLED.is_set():
        return refresh(draft, draft_arch, selected=label)
    mode = _mode_of(label)
    if settle or (mode != store.mode() and not BUILDING.is_set()):
        try:
            store.set_mode(mode)
            if settle:
                SETTLED.set()
        except Exception as e:
            common.logger.warning(f"Couldn't {'set' if settle else 'change'} the engine mode: {e}")
    return refresh(draft, draft_arch)


def choose_mode(label, draft, draft_arch):
    return _set_mode(label, draft, draft_arch, settle=True)


def change_mode(label, draft, draft_arch):
    return _set_mode(label, draft, draft_arch, settle=False)


def change_precision(label, draft, draft_arch):
    if not BUILDING.is_set():
        _, _, arch, old_records, _ = _current()
        if arch is not None and arch.supports_precision:
            new_prec = _precision_of(label)
            saved = store.saved_precision(arch.id)
            supported = quant.supported_precisions_for(arch)
            if new_prec != saved and not (new_prec == quant.AUTO and saved not in supported):
                unmodified = draft is None or draft_arch != arch.id or draft == _baseline_draft(arch, old_records)
                try:
                    store.set_precision(arch.id, new_prec)
                except Exception as e:
                    common.logger.warning(f"Couldn't change the engine precision: {e}")
                else:
                    if unmodified and store.load_draft(arch.id) is None:
                        draft = draft_arch = None
    return refresh(draft, draft_arch)


def change_keep_precisions(keep, draft, draft_arch):
    if not BUILDING.is_set() and bool(keep) != store.keep_precisions():
        try:
            store.set_keep_precisions(bool(keep))
        except Exception as e:
            common.logger.warning(f"Couldn't save precision retention setting: {e}")
    return refresh(draft, draft_arch)


def _release_engines():
    from . import runtime

    runtime.release_all()


def select_profile(draft, choice):
    index = _index(choice)
    if index is None or index >= len(draft):
        return (*[gr.update()] * 12, gr.update(visible=False), gr.update(visible=False))
    return (*_flat(draft[index]), gr.update(visible=True, value=f"Save changes to #{index + 1}"), gr.update(visible=True, value=f"Remove #{index + 1}"))


def _read_profile(values, arch):
    try:
        numbers = [int(v) for v in values]
    except (TypeError, ValueError):
        return None, "Fill in every field with a whole number."
    if min(numbers) < 1:
        return None, "Every value must be at least 1."
    raw = Profile(*(tuple(numbers[i * 3:i * 3 + 3]) for i in range(len(FIELDS))))
    profile = raw.validated_for(arch)
    note = "" if profile == raw else f"Adjusted to sizes the model takes: {_span(profile.width)} x {_span(profile.height)}, batch {_span(profile.batch)}, {_span(profile.tokens)} tokens."
    return profile, note


def _same_as(draft, profile, skip=None):
    key = store.profile_key(profile)
    return next((i for i, d in enumerate(draft) if i != skip and store.profile_key(Profile.from_dict(d)) == key), None)


def _edit_profile(draft, draft_arch, choice=None, values=None, *, adding: bool = False, force_rebuild: bool = False):
    _, _, arch, records, precision = _current()
    index = None if adding else _index(choice)
    select, sync_arch, note = index, None, ""
    if values is None:
        if index is not None and index < len(draft):
            draft, sync_arch, select = [d for i, d in enumerate(draft) if i != index], draft_arch, None
    else:
        profile, note = _read_profile(values, arch)
        if profile is not None and (adding or (index is not None and index < len(draft))):
            same = _same_as(draft, profile, skip=index)
            if same is not None:
                select = same if adding else index
                note = f"That's profile #{same + 1} already" + ("." if adding else f"; #{index + 1} is unchanged.")
            else:
                draft, sync_arch = list(draft), draft_arch
                if adding:
                    draft.append(profile.to_dict())
                    select = len(draft) - 1
                else:
                    draft[index] = profile.to_dict()
    return (draft, *_draft_outputs(draft, records, select=select, arch=arch, precision=precision, sync_arch=sync_arch, force_rebuild=bool(force_rebuild)), note)


def add_profile(draft, draft_arch, force_rebuild, *values):
    return _edit_profile(draft, draft_arch, values=values, adding=True, force_rebuild=bool(force_rebuild))


def save_profile(draft, draft_arch, choice, force_rebuild, *values):
    return _edit_profile(draft, draft_arch, choice=choice, values=values, force_rebuild=bool(force_rebuild))


def remove_profile(draft, draft_arch, choice, force_rebuild=False):
    return _edit_profile(draft, draft_arch, choice=choice, force_rebuild=bool(force_rebuild))


def _outcome(arch, todo: int, deleted: int, result, mode, *, vae_only: bool = False) -> str:
    built, merged = len(result["records"]), mode == store.MERGED
    if result["ok"]:
        if vae_only:
            message = "### VAE engines updated" if result.get("vae") is not None else "### VAE build finished"
        else:
            if merged:
                head = "### Engine up to date\n" + (f"Built the merged engine, {_n(todo, 'profile')}" if built else "The merged engine holds these profiles")
                extra = f", and deleted {_n(deleted, 'engine')} it replaces" if deleted else ""
            else:
                head = "### Engines up to date\n" + (f"Built {_n(built, 'engine')}" if built else "The engines were up to date")
                extra = f", deleted {_n(deleted, 'engine')} no longer needed" if deleted else ""
            message = f"{head}{extra}. Every {arch.name} checkpoint runs on {'it' if merged else 'them'} with `SD Unet` set to `Automatic` or `Speed Hacks`."
            if any(r.meta.get("stripped") is False for r in result["records"]):
                message += " (TensorRT couldn't leave the weights out of some of them, so their files are as large as the model.)"
            if result.get("hack_errors"):
                retry = "Building again retries once." if any(r.retry_speed_hacks for r in result["records"]) else "That failed before too; to try again, delete the engines and build again."
                message += f"\n\nSpeed Hacks couldn't be built (`{result['hack_errors'][-1]}`), so these engines run without them. {retry} TensorRT's own output is logged with `--loglevel DEBUG`."
    else:
        done = "The engines are unchanged." if (merged or vae_only) else f"{_n(built, 'engine')} of {todo} built; the other engines are unchanged."
        if result.get("error") == "cancelled":
            message = f"### Build cancelled\n{done}"
        else:
            message = f"### The build failed\n`{result.get('error')}`\n\n{done} TensorRT's own output is logged with `--loglevel DEBUG`."
            if merged and not vae_only and "memory" in str(result.get("error")).lower():
                message += (
                    f" A merged engine's build needs at least {MERGED_RAM} GB of RAM; per-profile engines build one profile at a "
                    "time (to switch, delete every engine)."
                )
    if result.get("vae") is not None:
        vae_record = result["vae"]
        dec_reach = vae_record.reach()
        has_strips = (
            vae_mod.wan_has_strips(
                vae_record.meta["config"],
                vae_record.meta["shapes"][vae_mod.POST]["x"],
                vae_record.meta["shapes"][vae_mod.PRE]["latent"],
                encoding=False,
            )
            if vae_record.is_wan else bool(vae_record.strips)
        )
        if dec_reach == "no sizes":
            tail = "no sizes fit both decoder engines, so decodes run on PyTorch."
        elif dec_reach.endswith(" in strips"):
            tail = (
                "decodes run on them in overlapping strips."
                if vae_record.is_wan
                else "decodes run on them in strips, with what doesn't fit held in RAM."
            )
        elif has_strips:
            tail = (
                "decodes run on them whole whenever there can be room, else in overlapping strips."
                if vae_record.is_wan
                else "decodes run on them whole whenever there can be room, else in strips, with what doesn't fit held in RAM."
            )
        else:
            tail = "decodes run on them whenever there can be room."
        dec_desc = "covering no sizes" if dec_reach == "no sizes" else f"for decodes up to {dec_reach}"
        message += f"\n\nBuilt the VAE's engines, in {vae_mod.precisions(vae_record.dtype, vae_record.strips_dtype)}, {dec_desc}: {tail}"
        if vae_record.meta.get("strips_error"):
            message += f" Its engines for decoding in strips couldn't be built (`{vae_record.meta['strips_error']}`), so larger decodes run on PyTorch."
        if vae_record.encoder is not None:
            enc_reach = vae_record.encode_reach()
            enc_desc = "cover no sizes" if enc_reach == "no sizes" else f"encode images up to {enc_reach}"
            message += f" Its encoder's engines {enc_desc}."
            if vae_record.encoder.get("strips_error"):
                message += f" Its engines for encoding in strips couldn't be built (`{vae_record.encoder['strips_error']}`), so larger encodes run on PyTorch."
        elif vae_record.meta.get("encoder_error"):
            message += f" Its encoder's engines couldn't be built (`{vae_record.meta['encoder_error']}`), so it encodes on PyTorch."
    elif result.get("vae_error") and result["vae_error"] != "cancelled" and not (vae_only and not result["ok"] and result.get("error") == result["vae_error"]):
        message += f"\n\nThe VAE's engines couldn't be built (`{result['vae_error']}`), so it runs on PyTorch. TensorRT's own output is logged with `--loglevel DEBUG`."
    if result.get("memory_warnings"):
        message += (
            f"\n\nTensorRT skipped {result['memory_warnings']} kernels that need more VRAM than is free at a profile's largest sizes, "
            "so those sizes may run a little slower. Narrower profiles avoid this."
        )
    return message


def _run_build_locked(
    draft,
    draft_arch,
    optimization_level: int,
    *,
    force_rebuild: bool = False,
    vae_only: bool = False,
    precision_override=None,
    progress_cb=None,
    check_arch: bool = True,
):
    """Core build implementation shared by UI build, Rebuild VAE only, and POST /trt/build. Caller holds _BUILD_LOCK."""
    from modules.call_queue import queue_lock

    from . import export

    cancelling = export.CANCEL.is_set()
    _set_build_state(
        building=True,
        cancelling=cancelling,
        fraction=0.0,
        stage="cancelling" if cancelling else "waiting for queue",
        started_at=time.time(),
        finished_at=None,
        vae_only=bool(vae_only),
        force=bool(force_rebuild),
    )

    def _on_progress(frac: float, stage: str):
        _set_build_state(
            fraction=round(float(frac), 4),
            stage="cancelling" if export.CANCEL.is_set() else str(stage),
        )
        if progress_cb is not None:
            progress_cb(frac, stage)

    arch = profile_list = None
    summary = {"ok": False, "error": None, "built_count": 0, "deleted_count": 0, "vae_built": False, "vae_error": None}
    try:
        with queue_lock:
            _, patcher, arch, records, prec = _current()
            if arch is None:
                raise RuntimeError("Load a checkpoint TensorRT engines can run first.")
            if precision_override is not None and arch.supports_precision:
                prec = store.active_precision(arch, patcher, requested=precision_override)
                records = store.engines(arch.id, precision=prec)
            if check_arch and arch.id != draft_arch:
                message, draft = "### Nothing built\nThe loaded checkpoint has another architecture now. Check its profiles, then build.", None
                summary.update(ok=False, error="architecture changed")
            else:
                if draft is None:
                    draft = _baseline_draft(arch, records)
                if not draft:
                    raise RuntimeError("Add at least one profile.")
                mode = store.mode()
                profile_list = [Profile.from_dict(d) if isinstance(d, dict) else d for d in draft]
                profile_list = [p.validated_for(arch) for p in profile_list]
                if vae_only:
                    todo = []
                    vae_part = _vae_part(profile_list, arch, force=bool(force_rebuild))
                else:
                    todo, _ = _plan(profile_list, records, mode, precision=prec, force=bool(force_rebuild))
                    vae_part = _vae_part(profile_list, arch, force=bool(force_rebuild))
                if export.CANCEL.is_set():
                    result = {"ok": False, "error": "cancelled", "records": []}
                else:
                    _release_engines()
                    result = {"ok": True, "records": []}
                    if todo or vae_part:
                        build_kwargs = {"profiles": profile_list, "precision": prec}
                        if force_rebuild or vae_only:
                            build_kwargs["force"] = bool(force_rebuild)
                            build_kwargs["vae_only"] = bool(vae_only)
                        result = export.build(
                            arch, patcher, [(i, profile_list[i]) for i in todo], int(optimization_level),
                            _on_progress, mode, **build_kwargs,
                        )
                deleted = 0
                if vae_only:
                    if result["ok"] and result.get("vae") is None and result.get("vae_error"):
                        result = {**result, "ok": False, "error": result["vae_error"]}
                    # Never clear unsaved drafts or prune UNet/DiT engines when rebuilding VAE only.
                elif result["ok"]:
                    store.clear_draft(arch.id)
                    deleted = store.keep_only(
                        arch.id, profile_list, mode, precision=prec, keep_other_precisions=store.keep_precisions(),
                    )
                else:
                    store.save_draft(arch.id, profile_list)
                message = _outcome(arch, len(todo), deleted, result, mode, vae_only=vae_only)
                summary.update(
                    ok=bool(result["ok"]),
                    error=result.get("error"),
                    built_count=len(result.get("records") or ()),
                    deleted_count=int(deleted),
                    vae_built=result.get("vae") is not None,
                    vae_error=result.get("vae_error"),
                    precision=prec,
                    mode=mode,
                )
    except Exception as e:
        if not vae_only and arch is not None and profile_list:
            with contextlib.suppress(OSError):
                store.save_draft(arch.id, profile_list)
        common.logger.error(f"The build failed: {e}", exc_info=True)
        message = f"### The build failed\n`{e}`"
        summary.update(ok=False, error=str(e))
    finally:
        BUILDING.clear()
        export.CANCEL.clear()
        _set_build_state(
            building=False,
            cancelling=False,
            fraction=1.0 if summary.get("ok") else build_state_snapshot().get("fraction", 0.0),
            stage="done" if summary.get("ok") else (summary.get("error") or "failed"),
            finished_at=time.time(),
            last_result=dict(summary),
        )
        _BUILD_LOCK.release()
    return message, draft, summary


def build(draft, draft_arch, optimization_level, force_rebuild=False, progress=gr.Progress()):
    opt_level = int(optimization_level)
    cb = (lambda f, t: progress(f, desc=t)) if progress is not None else None
    if not _BUILD_LOCK.acquire(blocking=False):
        return "### A build is already running\nWait for it to finish or cancel it.", draft
    BUILDING.set()
    msg, out_draft, _ = _run_build_locked(
        draft,
        draft_arch,
        opt_level,
        force_rebuild=bool(force_rebuild),
        vae_only=False,
        progress_cb=cb,
        check_arch=True,
    )
    return msg, out_draft


def rebuild_vae(draft, draft_arch, optimization_level, progress=gr.Progress()):
    opt_level = int(optimization_level)
    cb = (lambda f, t: progress(f, desc=t)) if progress is not None else None
    if not _BUILD_LOCK.acquire(blocking=False):
        return "### A build is already running\nWait for it to finish or cancel it.", draft
    BUILDING.set()
    msg, out_draft, _ = _run_build_locked(
        draft,
        draft_arch,
        opt_level,
        force_rebuild=True,
        vae_only=True,
        progress_cb=cb,
        check_arch=True,
    )
    return msg, out_draft


def start_api_build(data: dict) -> tuple:
    """Starts a TensorRT build via POST /trt/build. Never mutates saved UI precision."""
    from . import export

    opt_level = data.get("optimization_level", 3)
    try:
        opt_level = max(0, min(5, int(opt_level)))
    except (TypeError, ValueError):
        return {"ok": False, "error": "optimization_level must be an integer between 0 and 5."}, 400

    prec_override = None
    if data.get("precision") is not None:
        prec_override = _canonical_precision(data["precision"])
        if prec_override is None:
            return {"ok": False, "error": f"Unknown precision: {data['precision']!r}."}, 400
        _, _, arch, _, _ = _current()
        if prec_override != quant.AUTO:
            allowed = quant.supported_precisions_for(arch) if arch is not None else quant.supported_precisions()
            if prec_override not in allowed:
                return {"ok": False, "error": f"Precision {prec_override!r} is not supported on this GPU/architecture (supported: {list(allowed)})."}, 400

    raw_profiles = data.get("profiles")
    draft = None
    if raw_profiles is not None:
        if not isinstance(raw_profiles, list) or not raw_profiles:
            return {"ok": False, "error": "profiles must be a non-empty list of profile objects."}, 400
        try:
            draft = [Profile.from_dict(p).to_dict() for p in raw_profiles]
        except Exception as e:
            return {"ok": False, "error": f"Invalid profile entry: {e}"}, 400

    vae_only = bool(data.get("vae_only", False))
    force = bool(data.get("force", vae_only))
    wait = bool(data.get("wait", False))

    if not _BUILD_LOCK.acquire(blocking=False):
        return {"ok": False, "busy": True, "error": "A build is already running.", "build": build_state_snapshot()}, 409
    export.CANCEL.clear()
    BUILDING.set()
    _set_build_state(
        building=True,
        cancelling=False,
        fraction=0.0,
        stage="starting",
        started_at=time.time(),
        finished_at=None,
        vae_only=vae_only,
        force=force,
    )

    if wait:
        _, _, summary = _run_build_locked(
            draft,
            None,
            opt_level,
            force_rebuild=force,
            vae_only=vae_only,
            precision_override=prec_override,
            check_arch=False,
        )
        return {"ok": bool(summary.get("ok")), "result": summary, "build": build_state_snapshot()}, (200 if summary.get("ok") else 500)

    def _worker():
        _run_build_locked(
            draft,
            None,
            opt_level,
            force_rebuild=force,
            vae_only=vae_only,
            precision_override=prec_override,
            check_arch=False,
        )

    try:
        threading.Thread(target=_worker, name="trt-api-build", daemon=True).start()
    except BaseException:
        BUILDING.clear()
        export.CANCEL.clear()
        _set_build_state(building=False, cancelling=False, stage="failed", finished_at=time.time())
        _BUILD_LOCK.release()
        raise
    return {"ok": True, "accepted": True, "build": build_state_snapshot()}, 202


def _build_started():
    from . import export

    if not BUILDING.is_set() and not _BUILD_LOCK.locked():
        export.CANCEL.clear()
    return (gr.update(interactive=False), gr.update(visible=True), "", *(gr.update(interactive=False),) * 7)


def cancel_build():
    from . import export

    export.CANCEL.set()
    if BUILDING.is_set():
        _set_build_state(cancelling=True, stage="cancelling")
    common.logger.info("Cancelling the build.")


def clear_timing_cache_action(draft, draft_arch):
    if BUILDING.is_set() or not _BUILD_LOCK.acquire(blocking=False):
        note = "### Timing cache unchanged\nCannot clear the timing cache while a build is running."
    else:
        try:
            freed = _clear_timing_cache_files()
        finally:
            _BUILD_LOCK.release()
        note = f"### Timing cache cleared\nFreed {common.gib(freed)}." if freed else "### Timing cache\nTiming cache is already empty."
    return (note, *refresh(draft, draft_arch))


def unload_action(draft, draft_arch):
    res = unload_memory(clear_ram_cache=True)
    if res.get("ok"):
        parts = []
        if res.get("freed_vram_bytes"):
            parts.append(f"{common.gib(res['freed_vram_bytes'])} VRAM")
        if res.get("freed_ram_bytes"):
            parts.append(f"{common.gib(res['freed_ram_bytes'])} RAM cache")
        detail = f"Freed {' and '.join(parts)}." if parts else "All loaded TensorRT engines and caches were unloaded."
        note = f"### Memory freed\n{detail}"
    else:
        note = f"### Could not unload right now\n{res.get('error', 'Busy.')}"
    return (note, *refresh(draft, draft_arch))


def delete_engine(choice, draft, draft_arch):
    from modules.call_queue import queue_lock

    if choice:
        with queue_lock:
            group = _groups().get(choice)
            if group:
                _release_engines()
                dropped = {r.key for r in group}
                base_group = group[0].group[:3]
                if not any(r.group[:3] == base_group for r in store.records() if r.key not in dropped):
                    vae_mod.delete_for(group[0].meta["arch"]["id"], group[0].meta["gpu"], group[0].meta["trt"])
                store.delete(group)
                common.logger.info(f"Deleted {_n(len(group), 'engine')}: {choice}.")
    return refresh(draft, draft_arch)


def on_ui_settings():
    from . import runtime, speed

    section, pct = ("tensorrt", "TensorRT"), {"minimum": 0, "maximum": 100, "step": 1}
    for key, default, title, params, info in (
        (runtime.FULL_START, round(speed.WARMUP * 100), "Speed Hacks: share of steps at the start that run in full (%)", pct,
         "where composition and colors settle; more keeps images closer to running without Speed Hacks, less runs faster"),
        (runtime.FULL_END, round(speed.TAIL * 100), "Speed Hacks: share of steps at the end that run in full (%)", pct,
         "where fine detail settles; the last step always runs in full"),
        (runtime.QUALITY, speed.QUALITY, "Speed Hacks: quality", {"minimum": 0, "maximum": 1, "step": 0.01},
         "1 runs a full step every third step; 0.9 lets them wait where the image changes very slowly; lower runs faster and softer, down to no full steps between the shares above at 0"),
    ):
        shared.opts.add_option(
            key, shared.OptionInfo(default, title, gr.Slider, params, section=section, category_id="sd", infotext=runtime.INFOTEXT[key]).info(info),
        )


def add_xyz_axes():
    from modules import scripts, shared_items

    from . import runtime

    xyz = next((s.module for s in scripts.scripts_data if s.script_class.__module__ == "xyz_grid.py"), None)
    if xyz is None:
        return
    labels = {o.label for o in xyz.axis_options}
    for label, kind, key in (
        ("[TensorRT] Speed Hacks: full steps at the start (%)", int, runtime.FULL_START),
        ("[TensorRT] Speed Hacks: full steps at the end (%)", int, runtime.FULL_END),
        ("[TensorRT] Speed Hacks: quality", float, runtime.QUALITY),
    ):
        if label not in labels:
            xyz.axis_options.append(xyz.AxisOption(label, kind, xyz.apply_override(key)))
    if "[TensorRT] Engine precision" not in labels:
        def _prec_choices():
            return ["Auto"] + [quant.LABELS[p] for p in quant.supported_precisions()]

        def _prec_confirm(p, xs):
            supported = set(quant.supported_precisions())
            _, _, arch, _, _ = _current()
            built = {r.precision for r in store.engines(arch.id)} if arch is not None else None
            for x in xs:
                canon = _canonical_precision(x)
                if canon is None:
                    raise RuntimeError(f"Unknown TensorRT engine precision: {x!r}")
                if canon != quant.AUTO and canon not in supported:
                    raise RuntimeError(f"TensorRT engine precision {x!r} is not supported on this GPU.")
                if built is not None and canon != quant.AUTO and canon not in built:
                    common.logger.info(
                        f"XYZ Plot: {arch.name} has no built {_prec_label(canon)} engines yet; those cells will fall back to another built precision or PyTorch."
                    )

        def _prec_apply(p, x, xs):
            canon = _canonical_precision(x)
            p._trt_precision_override = canon if canon is not None else quant.AUTO

        xyz.axis_options.append(xyz.AxisOption(
            "[TensorRT] Engine precision", str, _prec_apply, confirm=_prec_confirm, cost=0.5, choices=_prec_choices,
        ))
    if "SD Unet" not in labels:
        def confirm(p, xs):
            known = shared_items.sd_unet_items()
            for x in xs:
                if x not in known:
                    raise RuntimeError(f"Unknown SD Unet: {x}")

        # cost 0.5 makes SD Unet an outer loop around free axes like Steps (switching UNet reloads weights).
        xyz.axis_options.append(xyz.AxisOption(
            "SD Unet", str, xyz.apply_override("sd_unet"), confirm=confirm, cost=0.5, choices=shared_items.sd_unet_items,
        ))


def on_ui_tabs():
    presets = _preset_values()
    first = _flat(default_profiles(2816)[0])
    with gr.Blocks(analytics_enabled=False) as tab:
        with gr.Row(equal_height=False):
            status = gr.Markdown(elem_id="trt_status")
            load_button = gr.Button("Load selected checkpoint", size="sm", visible=False, elem_id="trt_load_checkpoint")
            refresh_button = ToolButton(value=refresh_symbol, elem_id="trt_refresh")
        draft, draft_arch = gr.State([]), gr.State(None)
        with gr.Column(variant="panel", elem_id="trt_mode"):
            mode_title = gr.Markdown(elem_id="trt_mode_title")
            mode_radio = gr.Radio(list(MODE_LABELS.values()), value=MODE_LABELS[store.PER_PROFILE], show_label=False, elem_id="trt_mode_radio")
            mode_help = gr.Markdown(elem_id="trt_mode_help")
            mode_confirm = gr.Button("Start with this mode", variant="primary", visible=False, elem_id="trt_mode_confirm")
        with gr.Row(equal_height=False) as main:
            with gr.Column(scale=3, variant="panel"):
                gr.Markdown("### Profiles")
                table = gr.Markdown(elem_id="trt_profiles")
                with gr.Accordion("Edit profiles", open=False, elem_id="trt_editor"):
                    with gr.Row():
                        selector = gr.Dropdown(label="Profile", choices=[NEW], value=NEW, elem_id="trt_selector")
                        preset = gr.Dropdown(label="Fill in from a preset", choices=[], elem_id="trt_preset")
                    numbers = []
                    for f_index, field in enumerate(FIELDS):
                        with gr.Row():
                            for l_index, level in enumerate(LEVEL_LABELS):
                                numbers.append(
                                    gr.Number(label=f"{FIELD_LABELS[field]} {LEVEL_LABELS[level]}", value=first[f_index * 3 + l_index], precision=0, elem_id=f"trt_{field}_{level}")
                                )
                    with gr.Row():
                        add_button = gr.Button("Add as a new profile", elem_id="trt_add")
                        save_button = gr.Button("Save changes", visible=False, elem_id="trt_save")
                        remove_button = gr.Button("Remove", visible=False, elem_id="trt_remove")
                    note = gr.Markdown(elem_id="trt_note")
                with gr.Accordion("Advanced", open=False):
                    precision_dropdown = gr.Dropdown(
                        label="Engine precision",
                        choices=["Auto"],
                        value="Auto",
                        visible=False,
                        info="Auto matches native NVFP4/MXFP8/FP8 checkpoints on supported GPUs (zero re-quantization) and otherwise picks the highest-quality precision that fits VRAM.",
                        elem_id="trt_precision",
                    )
                    keep_precisions_cb = gr.Checkbox(
                        label="Keep engines for other precisions",
                        value=store.keep_precisions(),
                        visible=False,
                        info="Retain built engines when building another precision so you can switch without rebuilding. Uncheck to delete other precisions on build.",
                        elem_id="trt_keep_precisions",
                    )
                    level = gr.Slider(0, 5, value=3, step=1, label="Builder optimization level", info="Higher searches more kernels: much slower builds, sometimes slightly faster engines.")
                    force_rebuild_cb = gr.Checkbox(
                        label="Force rebuild existing engines",
                        value=False,
                        info="Rebuild already-built engines for these profiles on the next build instead of skipping them.",
                        elem_id="trt_force_rebuild",
                    )
                    with gr.Row():
                        rebuild_vae_button = gr.Button("Rebuild VAE only", size="sm", elem_id="trt_rebuild_vae")
                        clear_cache_button = gr.Button("Clear timing cache", size="sm", elem_id="trt_clear_timing_cache")
                with gr.Row():
                    build_button = gr.Button("Build engines", variant="primary", elem_id="trt_build")
                    cancel_button = gr.Button("Cancel build", visible=False, elem_id="trt_cancel")
                result = gr.Markdown(elem_id="trt_result")
            with gr.Column(scale=2, variant="panel"):
                gr.Markdown("### Engines")
                engines = gr.Markdown(elem_id="trt_engines")
                engine_choice = gr.Dropdown(label="Engines", choices=[], visible=False, elem_id="trt_engine_choice")
                delete_button = gr.Button("Delete engines", variant="stop", size="sm", visible=False, elem_id="trt_delete")
                memory_view = gr.Markdown(elem_id="trt_memory")
                unload_button = gr.Button("Unload engines / Free memory", size="sm", elem_id="trt_unload")
                with gr.Accordion("How it works", open=False):
                    gr.Markdown(HELP)
        for dynamic in (mode_radio, selector, preset, engine_choice, precision_dropdown, keep_precisions_cb, force_rebuild_cb):
            dynamic.do_not_save_to_config = True
        draft_outputs = [draft, table, selector, build_button]
        mode_outputs = [mode_title, mode_radio, mode_help, mode_confirm, main]
        outputs = [
            status, draft_arch, *draft_outputs, *numbers, preset, engines, engine_choice, delete_button, cancel_button,
            *mode_outputs, load_button, precision_dropdown, keep_precisions_cb,
            memory_view, unload_button, force_rebuild_cb, rebuild_vae_button, clear_cache_button,
        ]
        # Outputs null to the preset menu last, emptying it, so picking the same preset again still fires .change.
        preset.change(
            None, [preset, *numbers], [*numbers, preset],
            **{JS: f"(name, ...current) => [...(({json.dumps(presets)})[name] || current.slice(0, {len(numbers)})), null]"},
        )
        quiet = {"show_progress": "hidden"}
        # javascript/tensorrt.js clicks this button whenever the tab is opened: the loaded checkpoint may have changed.
        refresh_button.click(refresh, [draft, draft_arch], outputs, **quiet)
        load_button.click(load_checkpoint, [draft, draft_arch], outputs)
        tab.load(refresh, None, outputs, **quiet)
        mode_confirm.click(choose_mode, [mode_radio, draft, draft_arch], outputs, **quiet)
        mode_radio.change(change_mode, [mode_radio, draft, draft_arch], outputs, **quiet)
        precision_dropdown.change(change_precision, [precision_dropdown, draft, draft_arch], outputs, **quiet)
        keep_precisions_cb.change(change_keep_precisions, [keep_precisions_cb, draft, draft_arch], outputs, **quiet)
        force_rebuild_cb.change(toggle_force_rebuild, [force_rebuild_cb, draft, draft_arch], outputs, **quiet)
        selector.change(select_profile, [draft, selector], [*numbers, save_button, remove_button], **quiet)
        add_button.click(add_profile, [draft, draft_arch, force_rebuild_cb, *numbers], [*draft_outputs, note], **quiet)
        save_button.click(save_profile, [draft, draft_arch, selector, force_rebuild_cb, *numbers], [*draft_outputs, note], **quiet)
        remove_button.click(remove_profile, [draft, draft_arch, selector, force_rebuild_cb], [*draft_outputs, note], **quiet)
        build_started_outputs = [
            build_button, cancel_button, result, mode_radio, precision_dropdown, keep_precisions_cb,
            force_rebuild_cb, rebuild_vae_button, clear_cache_button, unload_button,
        ]
        build_button.click(
            _build_started, None, build_started_outputs, queue=False, **quiet,
        ).then(
            build, [draft, draft_arch, level, force_rebuild_cb], [result, draft]
        ).then(refresh, [draft, draft_arch], outputs, **quiet)
        rebuild_vae_button.click(
            _build_started, None, build_started_outputs, queue=False, **quiet,
        ).then(
            rebuild_vae, [draft, draft_arch, level], [result, draft]
        ).then(refresh, [draft, draft_arch], outputs, **quiet)
        clear_cache_button.click(clear_timing_cache_action, [draft, draft_arch], [result, *outputs], **quiet)
        unload_button.click(unload_action, [draft, draft_arch], [result, *outputs], **quiet)
        cancel_button.click(cancel_build, None, None, queue=False)
        delete_button.click(
            delete_engine, [engine_choice, draft, draft_arch], outputs, **quiet,
            **{JS: "(choice, ...rest) => [choice && confirm('Delete the engines of ' + choice + '? Building them again takes a while.') ? choice : null, ...rest.slice(0, 2)]"},
        )
    return [(tab, "TensorRT", "tensorrt")]
