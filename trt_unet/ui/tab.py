# Gradio TensorRT tab UI, WebUI Speed Hacks settings, and X/Y/Z plot axes.
# Non-Gradio state/build orchestration and FastAPI /trt/* endpoints live in api.py.
import contextlib
import json
import re
import threading

import gradio as gr

from modules import shared
from modules.ui_common import refresh_symbol
from modules.ui_components import ToolButton

from . import api
from .. import arch as arch_mod, common, compat, store
from ..build import quant
from ..vae import records as vae_mod
from ..profiles import FIELDS, PRESETS, Profile, default_profiles, presets_for

JS = "js" if int(gr.__version__.split(".")[0]) >= 4 else "_js"
NEW = "New profile"
FIELD_LABELS = {"width": "Width", "height": "Height", "batch": "Batch size", "tokens": "Prompt tokens"}
LEVEL_LABELS = {"min": "min", "opt": "optimal", "max": "max"}
# Per process: each WebUI start with no engines asks for the mode again, even if one was saved before.
SETTLED = threading.Event()
MODE_LABELS = {store.PER_PROFILE: "Per-profile engines", store.MERGED: "Merged engine"}
HELP = """
**Engines** are built per architecture, rather than per checkpoint. They hold no weights – those of the loaded checkpoint, and LoRAs are loaded into them, so every checkpoint of the same architecture (fine-tunes, merges, v-prediction models, and quantized checkpoints such as FP8, MXFP8, INT8, NVFP4, or GGUF) uses the same engines.

**Profiles** set the resolutions, batch sizes, and prompt lengths the engines are built for. Each is tuned for its optimal values, and accepts anything from min to max – narrower ranges build faster, and can run slightly faster. UNet engines support ControlNet and T2I-Adapter directly in the same engine; anything unsupported (Control-LoRA, DiT ControlNet, model patches like FreeU, unsupported custom sampler hooks, or sizes outside every profile) is run on PyTorch instead, with a notice.

**Engine precision** (in **Advanced**, for DiTs and for UNets on Ada/Hopper/Blackwell GPUs) chooses the execution precision. `Auto` matches dedicated `NVFP4`, `MXFP8` (Blackwell), `FP8` (Ada/Hopper/Blackwell), and ConvRot `INT8` checkpoints natively for zero re-quantization loss, and otherwise picks the highest-quality precision supported by your GPU that fits VRAM (`FP16` / `BF16`, `MXFP8` / `NVFP4` on Blackwell, `FP8`, `INT8`, `INT4`). Pre-quantized `NVFP4`, `GGUF NVFP4`, `MXFP8`, `FP8`, and ConvRot `INT8` weights (and calibrated `input_scale`s) pass straight through into matching engines without re-quantizing. `INT8` engines are ConvRot W8A8 (Hadamard-rotated, with per-token activation scales), so other INT8 checkpoints are rotated and re-quantized; GPUs without hardware support for a checkpoint's format upcast automatically. **Keep engines for other precisions** retains previously built precisions on disk so you can switch between them without rebuilding; uncheck it to remove other precisions on the next build.

**Engine modes** are chosen on first build, and can only be changed while no engines exist:
- *Per-profile engines* – one engine per profile, loaded as needed. Only one is loaded at a time, using about as much VRAM as the checkpoint's model. Each batch starts on the engine that fits it best, and stays on it for any later pass (ex. Hires. fix) it covers.
- *Merged engine* – every profile in one engine, which never needs swapping, but holds every profile's share of TensorRT's memory at once.

Swapped-out engines are kept in RAM (with their weights) when there's room to spare, making them quick to bring back. The system takes that RAM back whenever it needs it.

**Build engines** builds an engine for each profile without one, and deletes those of removed profiles. A merged engine is rebuilt whenever the profiles change.

**SD Unet** (in **Settings → Stable Diffusion**) chooses what runs the model: `Automatic` (the default) uses the engines, `Speed Hacks` uses them with Speed Hacks, and `None` returns to PyTorch. It's also an axis of the X/Y/Z plot script.

**The VAE**'s encoder and decoder get engines too (for SD 1.x / SD 2.x / SDXL / Mugen, 16-ch Flux / Chroma / Lumina2 / Z-Image, Flux.2 / MOSS-Image, and single-frame Wan / Qwen2D / Qwen2.1 VAEs for Anima, Qwen-Image, and Krea 2), built alongside the UNet/DiT's for the sizes its profiles cover. Whole images run in the precision the WebUI uses for the VAE (BF16, or FP16/FP32 on GPUs without it). Large decodes (ex. Hires. fix) are split into exact strips to save VRAM, with identical results – scaled down between normalizations in FP16 so nothing overflows. Each decode and encode takes the first of these with room: whole, in strips, then either with the model engine unloaded – otherwise, it runs on PyTorch.

**Speed Hacks** accelerate denoising without changing your step count, across a **quality** scale from `0.0` to `1.2`:
- On **UNets** (SD 1.x / SD 2.x / SDXL / Mugen), quality `≤ 1.0` uses [DeepCache](https://github.com/horseee/DeepCache) with a shallow outer-block engine (keeping ancestral/SDE fresh noise exact) and Stein-pure spectral detail restoration (`SSSI-Stein`) below `1.0`.
- On **DiTs** (Flux.1, Flux.2, Chroma, Lumina2 / Z-Image, Anima, MOSS-Image, Qwen-Image, Krea 2), quality `< 1.0` uses a Split-Depth shallow engine (reusing deep core-block residuals while recomputing early and late blocks, plus trajectory/CFG shortcuts at low quality) paired with `SSSI-Stein`; quality `1.0` switches to bidirectional CFG control-variate smoothing (`BCV-RTS`).
- Above `1.0` (up to `1.2`), both UNets and DiTs use `BCV-RTS` + `SSSI-Stein` (with targeted 2nd-order correctors where beneficial) to push visual detail beyond `Automatic` while still running faster than `Automatic`.

`1.0` targets visual identity with `Automatic`, `0.8` is the default speed/quality balance, and `0.0` is the maximum-speed floor. The first 15% and last 5% of steps default to running in full (adjustable down to 0%). All three controls are in **Settings → Stable Diffusion → TensorRT**, and in the X/Y/Z plot script.
"""


def _span(values) -> str:
    lo, opt, hi = values
    return f"{opt}" if lo == hi else f"{lo}-{hi} ({opt})"


def _mode_help(selected: str) -> str:
    vram, ram = common.gpu_vram() or None, None
    with contextlib.suppress(Exception):
        from ..engine import refits

        ram = refits.memory()[2]
    have = " and ".join(f"{common.gib(n)} of {what}" for n, what in ((vram, "VRAM"), (ram, "RAM")) if n)
    short = [what for n, what, need in ((vram, "VRAM", api.MERGED_VRAM), (ram, "RAM", api.MERGED_RAM)) if n and n < need * 10**9]
    machine = f"This machine has {have}" + (f", less {' and '.join(short)} than a merged engine needs." if short else ".") if have else ""
    if short and selected == store.MERGED:
        machine = f"**{machine}** Building or loading a merged engine is likely to run out of memory here."
    return "\n\n".join(line for line in (
        "**Per-profile engines**: an engine for each profile, built one at a time, and only the one a generation's sizes need is "
        "loaded. They need about the VRAM and RAM of one profile. A pass in sizes the loaded engine doesn't cover loads the "
        "engine of a profile that does, which takes a few seconds.",
        f"**Merged engine**: one engine holding every profile of an architecture, so passes in any of their sizes run without "
        f"loading another engine. It holds every profile's share of TensorRT's memory at once, and its build takes them all "
        f"at once: **it needs at least {api.MERGED_VRAM} GB of VRAM and {api.MERGED_RAM} GB of RAM.**",
        machine,
        "The mode is for every engine, and can only change while there are none.",
    ) if line)


def _mode_of(label) -> str:
    return next((m for m, text in MODE_LABELS.items() if text == label), store.PER_PROFILE)


def _mode_outputs(selected=None, *, have=None, mode=None):
    have = bool(store.records()) if have is None else bool(have)
    if have:
        SETTLED.set()
    mode = store.mode() if mode is None else mode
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
        gr.update(value=MODE_LABELS[shown], visible=not have, interactive=not api.is_busy()),
        gr.update(value=_mode_help(shown), visible=not have),
        gr.update(visible=asking),
        gr.update(visible=not asking),
    )


def _flat(p) -> list:
    return [v for f in FIELDS for v in (p[f] if isinstance(p, dict) else getattr(p, f))]


_PRESET_VALUES = {name: _flat(p) for presets in PRESETS.values() for name, p in presets.items()}
_NUMBER_FIELDS = tuple(f"{f}_{l}" for f in FIELDS for l in LEVEL_LABELS)
_REFRESH_FIELDS = (
    "status", "draft_arch", "draft", "table", "selector", "build_button",
    *_NUMBER_FIELDS,
    "preset", "engines", "engine_choice", "delete_button", "cancel_button",
    "mode_title", "mode_radio", "mode_help", "mode_confirm", "main",
    "load_button", "precision_dropdown", "keep_precisions_cb",
    "memory_view", "unload_button", "force_rebuild_cb", "rebuild_vae_button", "clear_cache_button",
    "add_button", "save_button", "remove_button",
)
_BUILD_DISABLE_KEYS = (
    "mode_radio", "precision_dropdown", "keep_precisions_cb", "force_rebuild_cb",
    "rebuild_vae_button", "clear_cache_button", "unload_button", "delete_button",
    "add_button", "save_button", "remove_button",
)


def _no_refresh():
    return (gr.update(),) * len(_REFRESH_FIELDS)


def _last_run_line() -> str:
    from ..runtime import hooks as runtime

    snap = runtime.last_run_snapshot()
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
                meta.append(api.prec_label(p["precision"]))
            if p.get("speed_hacks") == "active":
                meta.append("Speed Hacks")
            if (calls_t := p.get("calls_trt")):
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
            reason = ev.get("fallback_reason") or "fallback"
            parts.append(f"VAE {verb}: PyTorch ({reason})")
    return f"**Last run:** {' · '.join(parts)}" if parts else ""


def _memory_view() -> str:
    from ..runtime import hooks as runtime

    mem = runtime.memory_snapshot()
    unets = mem.get("unet_engines") or []
    vaes = mem.get("vae_engines") or []
    ram = mem.get("ram_cache") or {}
    lines = ["#### Memory & Cache"]
    u_desc = ", ".join(f"{e.get('label', 'engine')} ({common.gib(e.get('bytes', 0))})" for e in unets) or "none loaded"
    v_desc = ", ".join(f"{e.get('label', 'VAE')} ({common.gib(e.get('bytes', 0))})" for e in vaes) or "none loaded"
    arena_b = mem.get("vram_arena_bytes", 0)
    lines.append(f"- **VRAM engines:** UNet/DiT: {u_desc} · VAE: {v_desc}" + (f" · arena {common.gib(arena_b)}" if arena_b else ""))
    vf, vt = mem.get("vram_free_bytes", 0), mem.get("vram_total_bytes", 0)
    if vt:
        lines.append(f"- **GPU VRAM:** {common.gib(vf)} free / {common.gib(vt)} total")
    rc_n = ram.get("count", 0)
    if rc_n:
        pend = f", {ram['pending_fills']} filling" if ram.get("pending_fills") else ""
        lines.append(
            f"- **RAM refit cache:** {api.plural(rc_n, 'engine')} "
            f"({common.gib(ram.get('resident_bytes', 0))} resident / {common.gib(ram.get('logical_bytes', 0))} logical{pend})"
        )
    else:
        lines.append("- **RAM refit cache:** empty")
    pin_b = mem.get("pinned_host_bytes", 0)
    if pin_b:
        lines.append(f"- **Pinned host buffers:** {common.gib(pin_b)}")
    return "\n".join(lines)


_UNSET = object()


def _status(
    sd_model, arch, records, precision=None, asking=False, patcher=None, pending=_UNSET,
    *, ckpt_info=None, arch_records=None, vae=_UNSET, vae_records=None,
) -> str:
    try:
        version = common.trt_version()
    except Exception as e:
        return f"### TensorRT isn't available\n`{e}`\n\nRestart the WebUI: the extension installs or updates it."
    if pending is _UNSET:
        pending = api.pending_neo_checkpoint()
    if not compat.is_loaded_sd_model(sd_model):
        if pending is not None:
            return f"Checkpoint `{pending.model_name}` is selected, but Forge Neo hasn't loaded it yet. Click **Load selected checkpoint** (or generate an image first), then build engines."
        return "No checkpoint is loaded. Load one, then refresh this tab."
    name = getattr(sd_model.sd_checkpoint_info, "model_name", "unknown")
    pending_note = (
        f"*Selected checkpoint `{pending.model_name}` isn't loaded yet — click **Load selected checkpoint** to switch before building.*"
        if pending is not None else ""
    )
    if arch is None:
        base = f"`{name}` isn't a model TensorRT engines can run (SD 1.x, SD 2.x, SDXL, Mugen, Flux.1, Flux.2, Chroma, Lumina2 / Z-Image, Anima, MOSS-Image, Qwen-Image, Krea 2, and PixelDiT architectures are supported)."
        return f"{base}\n\n{pending_note}" if pending_note else base
    if ckpt_info is None:
        ckpt_info = quant.checkpoint_quant_info(patcher, arch=arch) if patcher is not None else quant.CheckpointQuantInfo()
    native_pt = bool(precision and ckpt_info.is_native_passthrough(precision))
    label = api.prec_label(precision)
    prec_badge = f" · **Precision:** {label}" + (" (native pass-through)" if native_pt else "") if precision else ""
    lines = [f"**Checkpoint:** `{name}` · **Architecture:** {arch.label}{prec_badge} · **TensorRT** {version}"]
    if pending_note:
        lines.append(pending_note)
    if not records:
        other_precs = []
        with contextlib.suppress(Exception):
            loadable = store.engines(arch.id) if arch_records is None else [r for r in arch_records if r.loadable]
            other_precs = sorted({api.prec_label(r.precision) for r in loadable})
        if other_precs:
            lines.append(
                f"There are no {label} engines for this architecture yet "
                f"(built precisions: {', '.join(other_precs)}). Build them below, or pick a built precision in **Advanced**."
            )
        else:
            stale = api.stale(arch, arch_records=arch_records)
            if stale:
                if stale[0].same_env:
                    lines.append(
                        f"**The engines for this architecture are outdated for the current {arch.name} format and must be rebuilt.** "
                        "Build them again; their profiles are below."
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
        if precision in (quant.INT4, quant.FP4) and not native_pt:
            if ckpt_info.is_non_native_quantized_for(precision):
                tip = api.requant_tip(ckpt_info, label, quant.supported_precisions_for(arch), markdown=True)
                lines.append(f"**Warning (Low-Quality 4-Bit Re-Quantization):** {tip}")
            else:
                lines.append(
                    f"**Warning (Low-Quality 4-Bit Quant):** Building `{label}` engines quantizes weights on the fly "
                    f"to 4-bit, which noticeably degrades image quality. For better quality, consider downloading a dedicated "
                    f"quantized checkpoint ({api.fourbit_ckpt_advice(markdown=True)}"
                )
        if (vae_engines := _vae_status(arch, vae=vae, vae_records=vae_records)):
            lines.append(vae_engines)
        if (last_line := _last_run_line()):
            lines.append(last_line)
        return "\n\n".join(lines)
    held, created = len(store.slots(records)), max(r.meta["created"] for r in records)
    if records[0].merged:
        lines.append(f"**Engine:** merged, {api.plural(held, 'profile')}, built {created}; it takes at least {common.gib(records[0].weight_bytes)} of VRAM.")
    else:
        lines.append(f"**Engines:** {api.plural(held, 'profile')}, last built {created}; the one in use takes about {common.gib(records[0].weight_bytes)} of VRAM.")
    from ..runtime import diagnostics

    setting = diagnostics.setting()
    if setting in (diagnostics.AUTOMATIC, diagnostics.SPEED_HACKS):
        extra = " `Speed Hacks` runs them faster." if setting == diagnostics.AUTOMATIC else ""
        suffix = ", with Speed Hacks" if setting == diagnostics.SPEED_HACKS else ""
        lines.append(f"`SD Unet` is `{setting}`, so every {arch.name} checkpoint runs on them{suffix}.{extra}")
    else:
        lines.append(f"**`SD Unet` is `{setting}`, so generations don't use these engines.** Set it to `Automatic` or `Speed Hacks` in Settings, Stable Diffusion.")
    if (vae_engines := _vae_status(arch, vae=vae, vae_records=vae_records)):
        lines.append(vae_engines)
    failed = [r for r in records if not r.supports_speed_hacks]
    if failed:
        retry = "building again retries once" if any(r.retry_speed_hacks for r in failed) else "to try again, delete them and build again"
        reason = failed[0].meta.get("speed_hacks_error") or "not built"
        lines.append(f"Speed Hacks couldn't be built for {api.plural(len(failed), 'engine')} (`{reason}`), so they run without them; {retry}.")
    if (last_line := _last_run_line()):
        lines.append(last_line)
    return "\n\n".join(lines)


def _reach_phrase(verb: str, reach: str) -> str:
    return f"{verb} {reach}" if reach == "no sizes" else f"{verb} up to {reach}"


def _vae_status(arch, *, vae=_UNSET, vae_records=None) -> str:
    try:
        v = vae_mod.loaded_vae() if vae is _UNSET else vae
        record = vae_mod.record_for(arch.id, v, ignore_circular=True, vae_records=vae_records) if v is not None and not vae_mod.unsupported(v) else None
        if record is None:
            return ""
        text = f"**VAE engines:** {vae_mod.precision_label(record.dtype)}; {_reach_phrase('decodes', record.reach())}"
        if record.encoder is not None:
            text += f"; {_reach_phrase('encodes', record.encode_reach())}"
        return text + "."
    except Exception as e:
        common.notify(f"Couldn't describe the VAE engines: {e}")
        return ""


def _vae_line(part: str, arch=None, *, vae=None) -> str:
    if not vae_mod.available():
        return ""
    if part:
        return f"**Building also builds the engines for {part}.**"
    reason = vae_mod.unavailable_reason(arch, vae=vae)
    if getattr(arch, "kind", None) == "pid":
        return f"*{reason}.*"
    return f"*The VAE runs on PyTorch: {reason}.*" if reason else "*The VAE's engines are built for these sizes.*"


def _draft_view(profiles: list, records, mode, vae_part: str = "", precision=None, prune_other: int = 0, plan=None, force: bool = False, arch=None, *, vae=None) -> str:
    if not profiles:
        return "*No profiles. Add at least one to build an engine.*"
    todo, extra = plan if plan is not None else api.plan(profiles, records, mode, precision=precision, force=force)
    by_key = {r.engine_key: r for r in records}
    merged_key = next(iter(store.wanted_keys(profiles, mode, precision=precision))) if mode == store.MERGED else None
    rows = ["| # | Width | Height | Batch size | Prompt tokens | Engine |", "|:-:|:-:|:-:|:-:|:-:|:-:|"]
    for i, (p, key) in enumerate(zip(profiles, api.keys(profiles, precision))):
        rec = by_key.get(merged_key or key)
        if i in todo:
            why = "forced" if (force and rec is not None and not rec.retry_speed_hacks) else "Speed Hacks"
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
            rows.append(f"**Building deletes the {api.plural(extra, 'engine')} these profiles don't use.**")
    elif extra:
        rows.append(f"**Building also deletes the {api.plural(extra, 'engine')} of profiles no longer listed.**")
    if prune_other:
        rows.append(f"**Building also deletes the {api.plural(prune_other, 'engine')} of other precisions.**")
    rows.append(_vae_line(vae_part, arch=arch, vae=vae))
    return "\n".join(rows)


def _label(i: int, p: Profile) -> str:
    return f"#{i + 1}: {_span(p.width)} x {_span(p.height)}"


def _index(choice):
    match = re.match(r"#(\d+):", choice or "")
    return int(match.group(1)) - 1 if match else None


def _draft_outputs(
    draft, records, select=None, arch=None, precision=None, sync_arch=None, force_rebuild: bool = False,
    *, mode=None, arch_records=None, vae=None, vae_records=None,
):
    mode = store.mode() if mode is None else mode
    profiles = [Profile.from_dict(d) for d in draft]
    choices = [NEW] + [_label(i, p) for i, p in enumerate(profiles)]
    selected = choices[select + 1] if select is not None and select < len(profiles) else NEW
    todo, extra = api.plan(profiles, records, mode, precision=precision, force=bool(force_rebuild))
    prune_other = api.other_precision_count(arch, precision, arch_records=arch_records)
    vpart = api.vae_part(profiles, arch, force=bool(force_rebuild), vae=vae, vae_records=vae_records) if profiles else ""
    has_changes = bool(todo or extra or prune_other or vpart)
    if sync_arch is not None and arch is not None and arch.id == sync_arch and store.load_draft(arch.id) is not None:
        if not profiles:
            store.clear_draft(arch.id)
        else:
            if force_rebuild:
                u_todo, u_extra = api.plan(profiles, records, mode, precision=precision, force=False)
                unforced_changes = bool(u_todo or u_extra or prune_other or api.vae_part(profiles, arch, force=False, vae=vae, vae_records=vae_records))
            else:
                unforced_changes = has_changes
            if not unforced_changes:
                store.clear_draft(arch.id)
            else:
                store.save_draft(arch.id, profiles)
    if todo:
        verb = "Rebuild" if force_rebuild else "Build"
        build_label = f"{verb} the merged engine" if mode == store.MERGED else f"{verb} {api.plural(len(todo), 'engine')}"
    elif vpart:
        build_label = "Rebuild the VAE's engines" if force_rebuild else "Build the VAE's engines"
    else:
        build_label = "Update engines" if (extra or prune_other) else "Engines up to date"
    return (
        _draft_view(profiles, records, mode, vpart, precision=precision, prune_other=prune_other, plan=(todo, extra), force=bool(force_rebuild), arch=arch, vae=vae),
        gr.update(choices=choices, value=selected),
        gr.update(value=build_label, interactive=bool(profiles) and has_changes and not api.is_busy()),
    )


def _group_parts(r) -> tuple:
    label = f"{r.arch.label} [{api.prec_label(r.precision)}]" if r.precision else r.arch.label
    return label, f"{r.meta['gpu_name']}, TensorRT {r.meta['trt']}"


def _groups(all_records=None) -> dict:
    by_group = {}
    for r in (store.records() if all_records is None else all_records):
        by_group.setdefault(r.group, []).append(r)
    return {" · ".join(_group_parts(rs[-1])): rs for rs in by_group.values()}


def _engines_view(arch, precision=None, groups=None) -> str:
    groups = _groups() if groups is None else groups
    if not groups:
        return "*No engines yet.*"
    rows = ["| Architecture | Profiles | VRAM | Built for |", "|---|:-:|:-:|---|"]
    for group in groups.values():
        r = group[-1]
        label, built_for = _group_parts(r)
        any_loadable = any(e.loadable for e in group)
        all_loadable = all(e.loadable for e in group)
        is_current = any_loadable and arch is not None and r.arch.id == arch.id and r.precision == precision
        name = f"**{label}** · current" if is_current else label
        if all_loadable:
            built = built_for
        elif any_loadable:
            built = built_for + " · **needs rebuild (partial)**"
        else:
            built = built_for + (" · **outdated, rebuild**" if r.same_env else " · **can't load here**")
        held = f"{len(store.slots(group))}" + (" (merged)" if any(e.merged for e in group) else "")
        rows.append(f"| {name} | {held} | {common.gib(r.weight_bytes)} | {built} |")
    return "\n".join(rows)


def _can_rebuild_vae(arch, draft, *, vae=None) -> bool:
    return arch is not None and bool(draft) and not vae_mod.unavailable_reason(arch, vae=vae)


def refresh(draft=None, draft_arch=None, force_rebuild: bool = False, selected=None, *, reset_force: bool = False):
    sd_model = arch_mod.loaded_model()
    patcher = arch_mod.unet_patcher(sd_model)
    arch = arch_mod.detect(patcher) if patcher is not None else None
    all_records = store.records()
    arch_records = [r for r in all_records if r.arch.id == arch.id] if arch is not None else []
    ckpt_info = quant.checkpoint_quant_info(patcher, arch=arch) if (arch is not None and patcher is not None) else quant.CheckpointQuantInfo()
    precision = store.active_precision(arch, patcher, ckpt_info=ckpt_info) if arch is not None else None
    records = [r for r in arch_records if r.loadable and r.precision == precision] if arch is not None else []
    vae = vae_mod.loaded_vae() if arch is not None else None
    vae_records = vae_mod.records(arch.id) if (arch is not None and vae is not None) else []
    form = [gr.update()] * len(_NUMBER_FIELDS)
    arch_switched = draft_arch is not None and (arch is None or draft_arch != arch.id)
    if arch is not None and (draft is None or draft_arch != arch.id):
        draft = api.baseline_draft(arch, records, arch_records=arch_records)
        form = _flat(default_profiles(arch)[0])
    elif arch is None:
        draft = []
    mode = store.mode(all_records)
    groups = _groups(all_records)
    engines = list(groups)
    m_title, m_radio, m_help, m_confirm, m_main = _mode_outputs(selected, have=bool(all_records), mode=mode)
    pending = api.pending_neo_checkpoint()
    prec_vis = api.precision_visible(arch)
    prec_choices, prec_value = api.precision_choices(arch, patcher, ckpt_info=ckpt_info)
    preset_choices = list(_PRESET_VALUES) if arch is None else list(presets_for(arch))
    tc_bytes = store.timing_cache_bytes()
    tc_label = f"Clear timing cache ({common.gib(tc_bytes)})" if tc_bytes else "Clear timing cache (empty)"
    busy = api.is_busy()
    btn_upd = gr.update(interactive=not busy)
    hide_btn = gr.update(visible=False, interactive=not busy)
    reset_f = reset_force or arch_switched
    force_eff = False if reset_f else bool(force_rebuild)
    force_upd = gr.update(value=False, interactive=not busy) if reset_f else btn_upd
    table_v, sel_v, build_v = _draft_outputs(
        draft, records, arch=arch, precision=precision, force_rebuild=force_eff,
        mode=mode, arch_records=arch_records, vae=vae, vae_records=vae_records,
    )
    vals = {
        "status": _status(
            sd_model, arch, records, precision=precision, asking=not SETTLED.is_set(),
            patcher=patcher, pending=pending, ckpt_info=ckpt_info, arch_records=arch_records,
            vae=vae, vae_records=vae_records,
        ),
        "draft_arch": arch.id if arch else None,
        "draft": draft,
        "table": table_v,
        "selector": sel_v,
        "build_button": build_v,
        **dict(zip(_NUMBER_FIELDS, form)),
        "preset": gr.update(choices=preset_choices, value=None),
        "engines": _engines_view(arch, precision=precision, groups=groups),
        "engine_choice": gr.update(choices=engines, value=None, visible=bool(engines)),
        "delete_button": gr.update(visible=bool(engines), interactive=not busy),
        "cancel_button": gr.update(visible=busy),
        "mode_title": m_title,
        "mode_radio": m_radio,
        "mode_help": m_help,
        "mode_confirm": m_confirm,
        "main": m_main,
        "load_button": gr.update(visible=pending is not None and not busy),
        "precision_dropdown": gr.update(choices=prec_choices, value=prec_value, visible=prec_vis, interactive=not busy),
        "keep_precisions_cb": gr.update(value=store.keep_precisions(), visible=prec_vis, interactive=not busy),
        "memory_view": _memory_view(),
        "unload_button": btn_upd,
        "force_rebuild_cb": force_upd,
        "rebuild_vae_button": gr.update(interactive=_can_rebuild_vae(arch, draft, vae=vae) and not busy),
        "clear_cache_button": gr.update(value=tc_label, interactive=bool(tc_bytes) and not busy),
        "add_button": btn_upd,
        "save_button": hide_btn,
        "remove_button": hide_btn,
    }
    return tuple(vals[k] for k in _REFRESH_FIELDS)


def load_checkpoint(draft=None, draft_arch=None):
    if compat.is_neo() and not api.is_busy():
        from modules import sd_models
        from modules.call_queue import queue_lock

        reload_fn = getattr(sd_models, "forge_model_reload", None)
        if callable(reload_fn):
            try:
                with queue_lock:
                    reload_fn()
            except Exception as e:
                common.notify(f"Couldn't load the selected checkpoint: {e}", e)
    return refresh(draft, draft_arch, reset_force=True)


def _set_mode(label, draft, draft_arch, force_rebuild, settle: bool):
    if not settle and not SETTLED.is_set():
        return refresh(draft, draft_arch, force_rebuild=bool(force_rebuild), selected=label)
    mode = _mode_of(label)
    if not settle and (api.is_busy() or mode == store.mode()):
        return _no_refresh()
    if not api.is_busy() and (settle or mode != store.mode()):
        try:
            store.set_mode(mode)
            if settle:
                SETTLED.set()
        except Exception as e:
            common.logger.warning(f"Couldn't {'set' if settle else 'change'} the engine mode: {e}")
    return refresh(draft, draft_arch, force_rebuild=bool(force_rebuild))


def change_precision(label, draft, draft_arch, force_rebuild=False):
    new_prec = api.canonical_precision(label)
    if api.is_busy() or new_prec is None:
        return _no_refresh()
    patcher = arch_mod.unet_patcher()
    arch = arch_mod.detect(patcher) if patcher is not None else None
    if arch is None:
        return _no_refresh()
    saved = store.saved_precision(arch.id)
    supported = quant.supported_precisions_for(arch)
    if (new_prec != quant.AUTO and new_prec not in supported) or new_prec == saved or (new_prec == quant.AUTO and saved not in supported):
        return _no_refresh()
    old_prec = store.active_precision(arch, patcher)
    old_records = store.engines(arch.id, precision=old_prec)
    unmodified = draft is None or draft_arch != arch.id or draft == api.baseline_draft(arch, old_records)
    try:
        store.set_precision(arch.id, new_prec)
        api.bump_ui_epoch()
    except Exception as e:
        common.logger.warning(f"Couldn't change the engine precision: {e}")
    else:
        if unmodified and store.load_draft(arch.id) is None:
            draft = draft_arch = None
    return refresh(draft, draft_arch, force_rebuild=bool(force_rebuild))


def change_keep_precisions(keep, draft, draft_arch, force_rebuild=False):
    if api.is_busy() or bool(keep) == store.keep_precisions():
        return _no_refresh()
    try:
        store.set_keep_precisions(bool(keep))
    except Exception as e:
        common.logger.warning(f"Couldn't save precision retention setting: {e}")
    return refresh(draft, draft_arch, force_rebuild=bool(force_rebuild))


def _toggle_force_rebuild(force_rebuild, draft, draft_arch):
    if api.is_busy():
        return gr.update(), gr.update()
    _, _, arch, records, precision = api.current()
    if arch is None or (draft_arch is not None and arch.id != draft_arch):
        return gr.update(), gr.update()
    table_v, _, build_v = _draft_outputs(draft or [], records, arch=arch, precision=precision, force_rebuild=bool(force_rebuild))
    return table_v, build_v


def select_profile(draft, choice):
    index = _index(choice)
    if index is None or index >= len(draft):
        return (*[gr.update()] * 12, gr.update(visible=False), gr.update(visible=False))
    return (*_flat(draft[index]), gr.update(visible=True, value=f"Save changes to #{index + 1}"), gr.update(visible=True, value=f"Remove #{index + 1}"))


def _read_profile(values, arch):
    try:
        numbers = [int(v) for v in values]
    except (TypeError, ValueError, OverflowError):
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
    if api.is_busy():
        return (draft, gr.update(), gr.update(), gr.update(), "Wait for the current build to finish.", gr.update())
    _, _, arch, records, precision = api.current()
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
    return (
        draft,
        *_draft_outputs(draft, records, select=select, arch=arch, precision=precision, sync_arch=sync_arch, force_rebuild=bool(force_rebuild)),
        note,
        gr.update(interactive=_can_rebuild_vae(arch, draft) and not api.is_busy()),
    )


def build(draft, draft_arch, optimization_level, force_rebuild=False, progress=gr.Progress()):
    cb = (lambda f, t: progress(f, desc=t)) if progress is not None else None
    return api.run_ui_build(draft, draft_arch, optimization_level, force_rebuild=bool(force_rebuild), vae_only=False, progress_cb=cb)


def rebuild_vae(draft, draft_arch, optimization_level, progress=gr.Progress()):
    cb = (lambda f, t: progress(f, desc=t)) if progress is not None else None
    return api.run_ui_build(draft, draft_arch, optimization_level, force_rebuild=True, vae_only=True, progress_cb=cb)


def _build_started():
    api.mark_pending_build()
    return (gr.update(interactive=False), gr.update(visible=True), "", gr.update(visible=False), *(gr.update(interactive=False),) * len(_BUILD_DISABLE_KEYS))


def clear_timing_cache_action(draft, draft_arch, force_rebuild=False):
    res = api.clear_timing_cache()
    if not res.get("ok"):
        note = f"### Timing cache unchanged\n{res.get('error', 'Busy.')}"
    elif res.get("freed_bytes"):
        note = f"### Timing cache cleared\nFreed {common.gib(res['freed_bytes'])}."
    else:
        note = "### Timing cache\nTiming cache is already empty."
    return (note, *refresh(draft, draft_arch, force_rebuild=bool(force_rebuild)))


def unload_action(draft, draft_arch, force_rebuild=False):
    res = api.unload_memory(clear_ram_cache=True)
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
    return (note, *refresh(draft, draft_arch, force_rebuild=bool(force_rebuild)))


def delete_engine(choice, draft, draft_arch, force_rebuild=False):
    note = gr.update()
    if choice:
        res = api.delete_engine_group(choice, _groups)
        if not res.get("ok"):
            note = f"### Could not delete right now\n{res.get('error', 'Busy.')}"
        elif res.get("deleted"):
            note = f"### Engines deleted\nDeleted {api.plural(res['deleted'], 'engine')}: `{choice}`."
    return (note, *refresh(draft, draft_arch, force_rebuild=bool(force_rebuild)))


def on_ui_settings():
    from ..runtime import hooks as runtime
    from ..speed import unet as speed

    section, pct = ("tensorrt", "TensorRT"), {"minimum": 0, "maximum": 100, "step": 1}
    for key, default, title, params, info in (
        (runtime.FULL_START, round(speed.WARMUP * 100), "Speed Hacks: share of steps at the start that run in full (%)", pct,
         "where composition and colors settle; more keeps images closer to running without Speed Hacks, less runs faster"),
        (runtime.FULL_END, round(speed.TAIL * 100), "Speed Hacks: share of steps at the end that run in full (%)", pct,
         "where fine detail settles; the last step always runs in full"),
        (runtime.QUALITY, speed.QUALITY, "Speed Hacks: quality", {"minimum": 0, "maximum": speed.QUALITY_MAX, "step": 0.01},
         f"1.2 maximizes visual quality while staying faster than Automatic; 1.0 targets visual identity with Automatic; {speed.QUALITY:g} is the default balance; lower values skip progressively more work down to maximum speed at 0.0"),
    ):
        shared.opts.add_option(
            key, shared.OptionInfo(default, title, gr.Slider, params, section=section, category_id="sd", infotext=runtime.INFOTEXT[key]).info(info),
        )


def add_xyz_axes():
    from modules import scripts, shared_items

    from ..runtime import hooks as runtime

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
            arch = arch_mod.detect()
            precs = quant.supported_precisions_for(arch) if arch is not None else quant.supported_precisions()
            return ["Auto"] + [quant.LABELS[p] for p in precs]

        def _prec_confirm(p, xs):
            arch = arch_mod.detect()
            # Validate against GPU-wide precisions so cross-architecture Checkpoint x Precision plots aren't rejected.
            supported = set(quant.supported_precisions())
            built = {r.precision for r in store.engines(arch.id)} if arch is not None else None
            for x in xs:
                canon = api.canonical_precision(x)
                if canon is None:
                    raise RuntimeError(f"Unknown TensorRT engine precision: {x!r}")
                if canon != quant.AUTO and canon not in supported:
                    raise RuntimeError(f"TensorRT engine precision {x!r} is not supported on this GPU.")
                if built is not None and canon != quant.AUTO and canon not in built:
                    common.logger.info(
                        f"XYZ Plot: {arch.name} has no built {api.prec_label(canon)} engines yet; those cells will fall back to PyTorch."
                    )

        def _prec_apply(p, x, xs):
            canon = api.canonical_precision(x)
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
        comp = {
            "status": status, "draft_arch": draft_arch, "draft": draft, "table": table,
            "selector": selector, "build_button": build_button, **dict(zip(_NUMBER_FIELDS, numbers)),
            "preset": preset, "engines": engines, "engine_choice": engine_choice,
            "delete_button": delete_button, "cancel_button": cancel_button,
            "mode_title": mode_title, "mode_radio": mode_radio, "mode_help": mode_help,
            "mode_confirm": mode_confirm, "main": main, "load_button": load_button,
            "precision_dropdown": precision_dropdown, "keep_precisions_cb": keep_precisions_cb,
            "memory_view": memory_view, "unload_button": unload_button,
            "force_rebuild_cb": force_rebuild_cb, "rebuild_vae_button": rebuild_vae_button,
            "clear_cache_button": clear_cache_button,
            "add_button": add_button, "save_button": save_button, "remove_button": remove_button,
        }
        outputs = [comp[k] for k in _REFRESH_FIELDS]
        edit_outputs = [draft, table, selector, build_button, note, rebuild_vae_button]
        # Outputs null to the preset menu last, emptying it, so picking the same preset again still fires .change.
        preset.change(
            None, [preset, *numbers], [*numbers, preset],
            **{JS: f"(name, ...current) => [...(({json.dumps(_PRESET_VALUES)})[name] || current.slice(0, {len(numbers)})), null]"},
        )
        quiet = {"show_progress": "hidden"}
        # javascript/tensorrt.js clicks this button whenever the tab is opened: the loaded checkpoint may have changed.
        refresh_button.click(refresh, [draft, draft_arch, force_rebuild_cb], outputs, **quiet)
        load_button.click(load_checkpoint, [draft, draft_arch], outputs)
        tab.load(refresh, None, outputs, **quiet)
        mode_confirm.click(lambda lbl, d, da, fr=False: _set_mode(lbl, d, da, fr, settle=True), [mode_radio, draft, draft_arch, force_rebuild_cb], outputs, **quiet)
        mode_radio.change(lambda lbl, d, da, fr=False: _set_mode(lbl, d, da, fr, settle=False), [mode_radio, draft, draft_arch, force_rebuild_cb], outputs, **quiet)
        precision_dropdown.change(change_precision, [precision_dropdown, draft, draft_arch, force_rebuild_cb], outputs, **quiet)
        keep_precisions_cb.change(change_keep_precisions, [keep_precisions_cb, draft, draft_arch, force_rebuild_cb], outputs, **quiet)
        force_rebuild_cb.change(_toggle_force_rebuild, [force_rebuild_cb, draft, draft_arch], [table, build_button], **quiet)
        selector.change(select_profile, [draft, selector], [*numbers, save_button, remove_button], **quiet)
        add_button.click(lambda d, da, fr, *vals: _edit_profile(d, da, values=vals, adding=True, force_rebuild=bool(fr)), [draft, draft_arch, force_rebuild_cb, *numbers], edit_outputs, **quiet)
        save_button.click(lambda d, da, c, fr, *vals: _edit_profile(d, da, choice=c, values=vals, force_rebuild=bool(fr)), [draft, draft_arch, selector, force_rebuild_cb, *numbers], edit_outputs, **quiet)
        remove_button.click(lambda d, da, c, fr=False: _edit_profile(d, da, choice=c, force_rebuild=bool(fr)), [draft, draft_arch, selector, force_rebuild_cb], edit_outputs, **quiet)
        build_started_outputs = [build_button, cancel_button, result, load_button, *(comp[k] for k in _BUILD_DISABLE_KEYS)]
        build_button.click(
            _build_started, None, build_started_outputs, queue=False, **quiet,
        ).then(
            build, [draft, draft_arch, level, force_rebuild_cb], [result, draft]
        ).then(lambda d, da: refresh(d, da, reset_force=True), [draft, draft_arch], outputs, **quiet)
        rebuild_vae_button.click(
            _build_started, None, build_started_outputs, queue=False, **quiet,
        ).then(
            rebuild_vae, [draft, draft_arch, level], [result, draft]
        ).then(refresh, [draft, draft_arch, force_rebuild_cb], outputs, **quiet)
        clear_cache_button.click(clear_timing_cache_action, [draft, draft_arch, force_rebuild_cb], [result, *outputs], **quiet)
        unload_button.click(unload_action, [draft, draft_arch, force_rebuild_cb], [result, *outputs], **quiet)
        cancel_button.click(api.cancel_build, None, None, queue=False)
        delete_button.click(
            delete_engine, [engine_choice, draft, draft_arch, force_rebuild_cb], [result, *outputs], **quiet,
            **{JS: "(choice, ...rest) => [choice && confirm('Delete the engines of ' + choice + '? Building them again takes a while.') ? choice : null, ...rest.slice(0, 3)]"},
        )
    return [(tab, "TensorRT", "tensorrt")]
