# Non-Gradio backend for TensorRT UI & REST API: engine/VAE build orchestration, quant-warning state machine,
# memory unload, JSON status snapshots, and FastAPI /trt/* endpoints.
import base64
import contextlib
import hmac
import json
import threading
import time

from modules import shared

from .. import arch as arch_mod
from .. import common, compat, store
from ..build import quant
from ..vae import records as vae_mod
from ..profiles import Profile, default_profiles

BUILDING = threading.Event()
BUILD_LOCK = threading.Lock()
_BUILD_STATE_LOCK = threading.Lock()
_PENDING_TTL = 15.0
_pending_until = 0.0
_ui_epoch = 0
_quant_warn_cache = (None, None)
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
MERGED_VRAM, MERGED_RAM = 24, 64


def bump_ui_epoch():
    global _ui_epoch, _quant_warn_cache
    _ui_epoch += 1
    _quant_warn_cache = (None, None)


def _pending_active() -> bool:
    global _pending_until
    with _BUILD_STATE_LOCK:
        until = _pending_until
    if until <= 0.0:
        return False
    now = time.monotonic()
    if now < until:
        return True
    # Pending click expired: probe queue_lock outside _BUILD_STATE_LOCK to distinguish a dropped Gradio .then()
    # from a UI build still legitimately queued behind a long generation.
    queue_busy = False
    try:
        from modules.call_queue import queue_lock

        if queue_lock.acquire(blocking=False):
            queue_lock.release()
        else:
            queue_busy = True
    except Exception:
        pass
    with _BUILD_STATE_LOCK:
        if _pending_until == until:
            if queue_busy:
                _pending_until = time.monotonic() + _PENDING_TTL
            else:
                _pending_until = 0.0
                if not BUILDING.is_set() and _build_state.get("cancelling"):
                    _build_state.update(cancelling=False, stage="cancelled")
        return _pending_until > time.monotonic()


def _acquire_build(*, stage: str, vae_only: bool, force: bool, clear_cancel: bool, allow_pending: bool) -> tuple:
    global _pending_until
    from ..build import export

    if (not allow_pending and is_busy()) or not BUILD_LOCK.acquire(blocking=False):
        if allow_pending:
            with _BUILD_STATE_LOCK:
                _pending_until = 0.0
        return False, build_state_snapshot()
    busy_now = False
    with _BUILD_STATE_LOCK:
        if BUILDING.is_set() or (not allow_pending and _pending_until > time.monotonic()):
            busy_now = True
        else:
            if clear_cancel:
                export.CANCEL.clear()
            BUILDING.set()
            _pending_until = 0.0
            cancelling = export.CANCEL.is_set()
            _build_state.update(
                building=True,
                cancelling=cancelling,
                fraction=0.0,
                stage="cancelling" if cancelling else stage,
                started_at=time.time(),
                finished_at=None,
                vae_only=bool(vae_only),
                force=bool(force),
            )
            snap = dict(_build_state)
            snap["pending"] = False
    if busy_now:
        BUILD_LOCK.release()
        return False, build_state_snapshot()
    return True, snap


def _finish_build_state(export_mod=None, **updates):
    global _pending_until
    with _BUILD_STATE_LOCK:
        if export_mod is not None:
            export_mod.CANCEL.clear()
        BUILDING.clear()
        _pending_until = 0.0
        _build_state.update(building=False, cancelling=False, finished_at=time.time(), **updates)


def build_state_snapshot() -> dict:
    _pending_active()
    with _BUILD_STATE_LOCK:
        snap = dict(_build_state)
        is_pending = _pending_until > time.monotonic() and not BUILDING.is_set()
        snap["pending"] = is_pending
        if is_pending and not snap["building"] and not snap.get("cancelling"):
            snap["stage"] = "starting"
        return snap


def plural(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def prec_label(p) -> str:
    return quant.LABELS.get(p, p) if p else ""


def canonical_precision(value) -> str:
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


def precision_visible(arch) -> bool:
    return bool(arch is not None and len(quant.supported_precisions_for(arch)) > 1)


def mark_pending_build() -> bool:
    global _pending_until
    from ..build import export

    if is_busy():
        return False
    with _BUILD_STATE_LOCK:
        if BUILDING.is_set() or BUILD_LOCK.locked() or _pending_until > time.monotonic():
            return False
        export.CANCEL.clear()
        _pending_until = time.monotonic() + _PENDING_TTL
        return True


def is_busy() -> bool:
    return BUILDING.is_set() or _pending_active()


@contextlib.contextmanager
def _try_exclusive(*, need_queue: bool = True, busy_build: str = "A TensorRT build is currently running."):
    if is_busy() or not BUILD_LOCK.acquire(blocking=False):
        yield busy_build
        return
    try:
        if is_busy():
            yield busy_build
            return
        if need_queue:
            from modules.call_queue import queue_lock

            # Forge/reForge FIFOLock supports acquire(blocking=False) but NOT .locked() or timeout=.
            if not queue_lock.acquire(blocking=False):
                yield "A generation or model operation is currently running."
                return
            try:
                yield None
            finally:
                queue_lock.release()
        else:
            yield None
    finally:
        BUILD_LOCK.release()


def precision_choices(arch, patcher=None, *, ckpt_info=None) -> tuple:
    if not precision_visible(arch):
        return ["Auto"], "Auto"
    auto_label = f"Auto ({prec_label(store.active_precision(arch, patcher, requested=quant.AUTO, ckpt_info=ckpt_info))})"
    supported = quant.supported_precisions_for(arch)
    choices = [auto_label] + [quant.LABELS[p] for p in supported]
    saved = store.saved_precision(arch.id)
    return choices, (auto_label if saved == quant.AUTO or saved not in supported else quant.LABELS[saved])


def current():
    sd_model, patcher, arch = arch_mod.current()
    precision = store.active_precision(arch, patcher) if arch is not None else None
    records = []
    if arch is not None:
        with contextlib.suppress(Exception):
            records = store.engines(arch.id, precision=precision)
    return sd_model, patcher, arch, records, precision


def stale(arch, arch_records=None) -> list:
    if arch is None:
        return []
    try:
        recs = store.records(arch.id) if arch_records is None else arch_records
        others = [r for r in recs if not r.loadable]
        return [r for r in others if r.group == others[0].group] if others else []
    except Exception:
        return []


def other_precision_count(arch, precision, arch_records=None) -> int:
    if arch is None or not precision or store.keep_precisions():
        return 0
    try:
        loadable = store.engines(arch.id) if arch_records is None else [r for r in arch_records if r.loadable]
        return sum(1 for r in loadable if r.precision != precision)
    except Exception:
        return 0


def keys(profiles: list, precision=None) -> list:
    prefix = f"{precision}-" if precision else ""
    return [prefix + store.profile_key(p) for p in profiles]


def plan(profiles: list, records, mode, precision=None, *, force: bool = False):
    pkeys = keys(profiles, precision)
    wanted = store.wanted_keys(profiles, mode, precision=precision)
    if force:
        todo = list(range(len(profiles))) if profiles else []
    else:
        built = {r.engine_key for r in records if not r.retry_speed_hacks}
        if mode == store.MERGED:
            todo = list(range(len(profiles))) if profiles and not wanted <= built else []
        else:
            todo = [i for i, k in enumerate(pkeys) if k not in built and k not in pkeys[:i]]
    return todo, sum(1 for r in records if r.engine_key not in wanted)


def baseline_draft(arch, records, arch_records=None):
    saved = store.load_draft(arch.id)
    if saved is not None:
        return [p.to_dict() for p in saved]
    if records:
        other_built = []
    elif arch_records is not None:
        other_built = [r for r in arch_records if r.loadable]
    else:
        other_built = store.engines(arch.id)
    if other_built:
        other_built = [r for r in other_built if r.group == other_built[0].group]
    source = records or other_built or stale(arch, arch_records=arch_records)
    return [p.to_dict() for p in (store.profiles_of(source) if source else default_profiles(arch))]


def vae_part(profiles: list, arch=None, *, force: bool = False, vae=None, vae_records: list = None) -> str:
    return vae_mod.needs_build(arch if arch is not None else arch_mod.detect(), profiles, vae=vae, force=force, vae_records=vae_records)


def release_engines():
    from ..runtime import hooks as runtime

    runtime.release_all()


def pending_neo_checkpoint():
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


def requant_tip(ckpt_info, label: str, supported: tuple, *, markdown: bool = False) -> str:
    src = ckpt_info.dominant_label or "a non-TRT quantized format"
    q = (lambda s: f"`{s}`") if markdown else (lambda s: s)
    native_specs = (
        (quant.FP4, "NVFP4", "4-bit", "an RTX 50-series (Blackwell) GPU", False),
        (quant.MXFP8, "MXFP8", "MXFP8", "an RTX 50-series (Blackwell) GPU", True),
        (quant.FP8, "FP8", "FP8", "an RTX 40-series (Ada) or newer GPU", True),
        (quant.INT8, "INT8", "INT8", None, True),
    )
    for fmt, lbl, hw_kind, req_gpu, needs_vram in native_specs:
        if ckpt_info.is_native_passthrough(fmt) or (fmt != quant.INT8 and ckpt_info.dominant == fmt):
            if fmt in supported:
                lead = f"Your checkpoint uses {q(src)}, which supports lossless native {q(lbl)} pass-through on this GPU"
                if markdown:
                    tail = "if VRAM allows, or run on PyTorch (`SD Unet: None`)." if needs_vram else f"instead of building {q(label)} engines."
                    return f"{lead} — switch **Engine precision** to `Auto` or {q(lbl)} in **Advanced** {tail}"
                action = (
                    f"Open the TensorRT tab to build {lbl} engines if VRAM allows, or set SD Unet to None in Settings to run it on PyTorch."
                    if needs_vram
                    else f"Open the TensorRT tab, select Auto (or {lbl} in Advanced), and build {lbl} engines."
                )
                return f"{lead}, but TensorRT is currently running {label} engines and re-quantizing its weights. {action}"
            if req_gpu is not None:
                lead = f"Your checkpoint uses {q(src)}, which requires {req_gpu} for native {hw_kind} TensorRT pass-through"
                if markdown:
                    return (
                        f"{lead}. Building {q(label)} engines will re-quantize its weights and degrade quality — "
                        "consider running on PyTorch (`SD Unet: None`) or a higher-precision engine if VRAM allows."
                    )
                return (
                    f"{lead}, so {label} is re-quantizing its weights and degrading quality. "
                    "Set SD Unet to None in Settings to run on PyTorch, or build a higher-precision engine if VRAM allows."
                )
    lead = f"Your checkpoint uses {q(src)}, which TensorRT cannot execute natively in 4-bit"
    if markdown:
        return (
            f"{lead}. Building {q(label)} engines will re-quantize its weights and degrade quality further — "
            "consider running it on PyTorch (`SD Unet: None`) or downloading a dedicated `NVFP4` checkpoint (RTX 50-series)."
        )
    return (
        f"{lead}, so TensorRT is re-quantizing its weights onto {label} and degrading image quality. Set SD Unet to None in Settings to run this "
        "checkpoint natively on PyTorch, or download a dedicated NVFP4 checkpoint on RTX 50-series for lossless TensorRT pass-through."
    )


def fourbit_ckpt_advice(*, markdown: bool = False) -> str:
    q = (lambda s: f"`{s}`") if markdown else (lambda s: s)
    end = f"on PyTorch with {q('SD Unet: None')})." if markdown else "and set SD Unet to None)."
    return (
        f"(a native {q('NVFP4')} checkpoint on RTX 50-series for lossless TensorRT pass-through, "
        f"or a GGUF quant such as {q('Q4_K_M')} / {q('Q6_K')} {end}"
    )


def quant_warning_state(*, sm: tuple = None, total_vram: int = None) -> dict:
    global _quant_warn_cache
    hidden = {"visible": False, "title": "", "tooltip": "", "reason": ""}
    try:
        from ..runtime import hooks as runtime

        setting = runtime.setting()
        if setting not in (runtime.AUTOMATIC, runtime.SPEED_HACKS):
            return hidden
        sd_model, patcher, arch = arch_mod.current()
        if sd_model is None or arch is None:
            return hidden
        cache_key = None
        if sm is None and total_vram is None:
            dm = getattr(getattr(patcher, "model", None), "diffusion_model", None)
            ckpt_title = getattr(getattr(sd_model, "sd_checkpoint_info", None), "title", None)
            cache_key = (setting, common.generation, arch.id, ckpt_title, id(dm), id(patcher), len(getattr(patcher, "backup", None) or ()), store.saved_precision(arch.id), _ui_epoch)
            cached_key, cached_val = _quant_warn_cache
            if cached_key == cache_key and cached_val is not None:
                return dict(cached_val)
        records, saved, target, effective = store.resolve_runtime_engines(arch, patcher, sm=sm, total_vram=total_vram)
        result = hidden
        if records and effective in (quant.INT4, quant.FP4):
            ckpt_info = quant.checkpoint_quant_info(patcher, arch=arch)
            if not ckpt_info.is_native_passthrough(effective):
                label = prec_label(effective)
                if ckpt_info.is_non_native_quantized_for(effective):
                    tag, reason = "Re-Quantization", "requant_checkpoint"
                    tip = requant_tip(ckpt_info, label, quant.supported_precisions_for(arch, sm))
                elif saved != quant.AUTO:
                    tag, reason = "Quant Selected", "manual_selected"
                    tip = (
                        f"Engine precision is manually set to {label} in the TensorRT tab (Advanced), which quantizes "
                        f"{arch.name} on the fly and noticeably degrades image quality. Switch Engine precision back to Auto "
                        "(or BF16/FP8) if your GPU has enough VRAM, or download a dedicated quantized checkpoint."
                    )
                elif target not in (quant.INT4, quant.FP4):
                    target_label = prec_label(target)
                    tag, reason = "Quant Active", "fallback_built_4bit"
                    tip = (
                        f"Your GPU has enough VRAM to run {arch.name} in {target_label}, but only {label} engines are "
                        f"built, so TensorRT is quantizing weights on the fly to 4-bit. Open the TensorRT tab to build "
                        f"{target_label} engines, or use a dedicated quantized checkpoint."
                    )
                else:
                    tag, reason = "Quant Required", "vram_required"
                    tip = (
                        f"{arch.name} doesn't fit in VRAM at 16-bit or 8-bit, so TensorRT is quantizing it on the fly to "
                        f"{label}, which noticeably degrades image quality. For better quality, download a dedicated "
                        f"quantized checkpoint {fourbit_ckpt_advice()}"
                    )
                result = {"visible": True, "title": f"Low-Quality 4-Bit {tag} ({label})", "tooltip": tip, "reason": reason}
        if cache_key is not None:
            _quant_warn_cache = (cache_key, result)
        return dict(result)
    except Exception:
        return hidden


def unload_memory(*, clear_ram_cache: bool = True) -> dict:
    from ..runtime import hooks as runtime

    with _try_exclusive(need_queue=True) as busy:
        if busy is not None:
            return {"ok": False, "busy": True, "error": busy}
        before = runtime.memory_snapshot()
        runtime.release_all(clear_ram_cache=clear_ram_cache)
        after = runtime.memory_snapshot()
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


def delete_engine_group(choice: str, groups_fn) -> dict:
    with _try_exclusive(need_queue=True) as busy:
        if busy is not None:
            return {"ok": False, "busy": True, "error": busy}
        all_records = store.records()
        group = groups_fn(all_records).get(choice)
        if not group:
            return {"ok": True, "deleted": 0}
        release_engines()
        dropped = {r.key for r in group}
        base_group = group[0].group[:3]
        if not any(r.group[:3] == base_group for r in all_records if r.key not in dropped):
            vae_mod.delete_for(group[0].meta["arch"]["id"], group[0].meta["gpu"], group[0].meta["trt"])
        store.delete(group)
        bump_ui_epoch()
        common.logger.info(f"Deleted {plural(len(group), 'engine')}: {choice}.")
        return {"ok": True, "deleted": len(group)}


def status_snapshot() -> dict:
    from ..runtime import hooks as runtime

    sd_model, patcher, arch = arch_mod.current()
    precision = store.active_precision(arch, patcher) if arch is not None else None
    trt_ver = None
    with contextlib.suppress(Exception):
        trt_ver = common.trt_version()
    gpu_name = None
    with contextlib.suppress(Exception):
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(common.device())
    all_records = []
    with contextlib.suppress(Exception):
        all_records = store.records()
    disk_engines = [
        {
            "key": r.key,
            "arch_id": r.arch.id,
            "arch_name": r.arch.name,
            "precision": r.precision,
            "merged": bool(r.merged),
            "loadable": bool(r.loadable),
            "outdated": bool(r.outdated),
            "disk_bytes": int(r.disk_bytes),
            "weight_bytes": int(r.weight_bytes),
            "created": r.meta.get("created"),
        }
        for r in all_records
    ]
    active_count = sum(1 for r in all_records if r.loadable and r.arch.id == arch.id and r.precision == precision) if arch is not None else 0
    return {
        "trt_version": trt_ver,
        "gpu_name": gpu_name,
        "gpu_sm": list(common.gpu_sm()),
        "sd_unet": runtime.setting(),
        "mode": store.mode(all_records),
        "checkpoint": getattr(getattr(sd_model, "sd_checkpoint_info", None), "model_name", None) if sd_model is not None else None,
        "arch": {
            "id": arch.id,
            "name": arch.name,
            "label": arch.label,
            "kind": arch.kind,
            "is_dit": bool(arch.is_dit),
            "supported_precisions": list(quant.supported_precisions_for(arch)),
        } if arch is not None else None,
        "precision": {
            "saved": store.saved_precision(arch.id) if arch is not None else None,
            "active": precision,
            "keep_other_precisions": bool(store.keep_precisions()),
        },
        "active_engines_count": active_count,
        "disk_engines": disk_engines,
        "timing_cache_bytes": store.timing_cache_bytes(),
        "memory": runtime.memory_snapshot(),
        "build": build_state_snapshot(),
        "last_run": runtime.last_run_snapshot(),
    }


def outcome(arch, todo: int, deleted: int, result, mode, *, vae_only: bool = False) -> str:
    built, merged = len(result["records"]), mode == store.MERGED
    if result["ok"]:
        if vae_only:
            message = "### VAE engines updated" if result.get("vae") is not None else "### VAE build finished"
        else:
            if merged:
                head = "### Engine up to date\n" + (f"Built the merged engine, {plural(todo, 'profile')}" if built else "The merged engine holds these profiles")
                extra = f", and deleted {plural(deleted, 'engine')} it replaces" if deleted else ""
            else:
                head = "### Engines up to date\n" + (f"Built {plural(built, 'engine')}" if built else "The engines were up to date")
                extra = f", deleted {plural(deleted, 'engine')} no longer needed" if deleted else ""
            message = f"{head}{extra}. Every {arch.name} checkpoint runs on {'it' if merged else 'them'} with `SD Unet` set to `Automatic` or `Speed Hacks`."
            if any(r.meta.get("stripped") is False for r in result["records"]):
                message += " (TensorRT couldn't leave the weights out of some of them, so their files are as large as the model.)"
            if result.get("hack_errors"):
                retry = "Building again retries once." if any(r.retry_speed_hacks for r in result["records"]) else "That failed before too; to try again, delete the engines and build again."
                if arch.is_dit:
                    message += f"\n\nSplit-Depth Speed Hacks couldn't be built (`{result['hack_errors'][-1]}`), so these engines run without Split-Depth shallow acceleration. {retry} TensorRT's own output is logged with `--loglevel DEBUG`."
                else:
                    message += f"\n\nSpeed Hacks couldn't be built (`{result['hack_errors'][-1]}`), so these engines run without them. {retry} TensorRT's own output is logged with `--loglevel DEBUG`."
    else:
        done = "The engines are unchanged." if (merged or vae_only) else f"{plural(built, 'engine')} of {todo} built; the other engines are unchanged."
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
        if dec_reach == "no sizes":
            tail = "no sizes fit both decoder engines, so decodes run on PyTorch."
        elif dec_reach.endswith(" in strips"):
            tail = (
                "decodes run on them in overlapping strips."
                if vae_record.is_wan
                else "decodes run on them in strips, with what doesn't fit held in RAM."
            )
        elif vae_record.has_decode_strips:
            tail = (
                "decodes run on them whole whenever there can be room, else in overlapping strips."
                if vae_record.is_wan
                else "decodes run on them whole whenever there can be room, else in strips, with what doesn't fit held in RAM."
            )
        else:
            tail = "decodes run on them whenever there can be room."
        dec_desc = "covering no sizes" if dec_reach == "no sizes" else f"for decodes up to {dec_reach}"
        message += f"\n\nBuilt the VAE's engines, in {vae_mod.precision_label(vae_record.dtype)}, {dec_desc}: {tail}"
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


def run_build_locked(
    draft,
    draft_arch,
    optimization_level,
    *,
    force_rebuild: bool = False,
    vae_only: bool = False,
    precision_override=None,
    progress_cb=None,
    check_arch: bool = True,
):
    export = arch = profile_list = None
    summary = {"ok": False, "error": None, "built_count": 0, "deleted_count": 0, "vae_built": False, "vae_error": None}
    try:
        from modules.call_queue import queue_lock

        from ..build import export

        opt_level = int(optimization_level)
        cancelling = export.CANCEL.is_set()
        with _BUILD_STATE_LOCK:
            _build_state.update(cancelling=cancelling, stage="cancelling" if cancelling else "waiting for queue")

        def _on_progress(frac: float, stage: str):
            with _BUILD_STATE_LOCK:
                canc = export.CANCEL.is_set()
                _build_state.update(
                    fraction=round(float(frac), 4),
                    cancelling=canc,
                    stage="cancelling" if canc else str(stage),
                )
            if progress_cb is not None:
                progress_cb(frac, stage)

        if cancelling:
            message = "### Build cancelled\nThe engines are unchanged."
            summary.update(ok=False, error="cancelled")
        else:
            with queue_lock:
                if export.CANCEL.is_set():
                    message = "### Build cancelled\nThe engines are unchanged."
                    summary.update(ok=False, error="cancelled")
                else:
                    _, patcher, arch, records, prec = current()
                    if arch is None:
                        raise RuntimeError("Load a checkpoint TensorRT engines can run first.")
                    if precision_override is not None:
                        if precision_override != quant.AUTO and precision_override not in quant.supported_precisions_for(arch):
                            raise RuntimeError(f"Precision {precision_override!r} is not supported for {arch.label} on this GPU.")
                        prec = store.active_precision(arch, patcher, requested=precision_override)
                        records = store.engines(arch.id, precision=prec)
                    if check_arch and arch.id != draft_arch:
                        message, draft = "### Nothing built\nThe loaded checkpoint has another architecture now. Check its profiles, then build.", None
                        summary.update(ok=False, error="architecture changed")
                    else:
                        if draft is None:
                            draft = baseline_draft(arch, records)
                        if not draft:
                            raise RuntimeError("Add at least one profile.")
                        mode = store.mode()
                        raw_validated = [(Profile.from_dict(d) if isinstance(d, dict) else d).validated_for(arch) for d in draft]
                        profile_list = list({store.profile_key(p): p for p in raw_validated}.values())
                        draft = [p.to_dict() for p in profile_list]
                        todo, extra = ([], 0) if vae_only else plan(profile_list, records, mode, precision=prec, force=bool(force_rebuild))
                        prune_other = 0 if vae_only else other_precision_count(arch, prec)
                        vpart = vae_part(profile_list, arch, force=bool(force_rebuild))
                        if export.CANCEL.is_set():
                            result = {"ok": False, "error": "cancelled", "records": []}
                        elif vae_only and not vpart:
                            why = vae_mod.unavailable_reason(arch)
                            result = {"ok": False, "error": f"{why[0].upper()}{why[1:]}.", "records": []} if why else {"ok": True, "records": []}
                        else:
                            result = {"ok": True, "records": []}
                            if todo or vpart:
                                release_engines()
                                result = export.build(
                                    arch, patcher, [(i, profile_list[i]) for i in todo], opt_level,
                                    _on_progress, mode, profiles=profile_list, precision=prec,
                                    force=bool(force_rebuild), vae_only=bool(vae_only),
                                )
                            elif extra or prune_other:
                                release_engines()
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
                        message = outcome(arch, len(todo), deleted, result, mode, vae_only=vae_only)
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
        bump_ui_epoch()
        _finish_build_state(
            export,
            stage="done" if summary.get("ok") else (summary.get("error") or "failed"),
            last_result=dict(summary),
            **({"fraction": 1.0} if summary.get("ok") else {}),
        )
        BUILD_LOCK.release()
    return message, draft, summary


def run_ui_build(draft, draft_arch, optimization_level, *, force_rebuild: bool, vae_only: bool, progress_cb=None):
    acquired, _ = _acquire_build(stage="waiting for queue", vae_only=vae_only, force=force_rebuild, clear_cancel=False, allow_pending=True)
    if not acquired:
        return "### A build is already running\nWait for it to finish or cancel it.", draft
    msg, out_draft, _ = run_build_locked(
        draft, draft_arch, optimization_level, force_rebuild=force_rebuild, vae_only=vae_only, progress_cb=progress_cb, check_arch=True,
    )
    return msg, out_draft


def start_api_build(data: dict) -> tuple:
    from ..build import export

    raw_opt = data.get("optimization_level")
    if raw_opt is None:
        opt_level = 3
    elif isinstance(raw_opt, bool):
        return {"ok": False, "error": "optimization_level must be an integer between 0 and 5."}, 400
    else:
        try:
            opt_level = max(0, min(5, int(raw_opt)))
        except (TypeError, ValueError):
            return {"ok": False, "error": "optimization_level must be an integer between 0 and 5."}, 400

    prec_override = None
    if data.get("precision") is not None:
        prec_override = canonical_precision(data["precision"])
        if prec_override is None:
            return {"ok": False, "error": f"Unknown precision: {data['precision']!r}."}, 400
        arch = arch_mod.detect()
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
    force = vae_only if data.get("force") is None else bool(data["force"])
    wait = bool(data.get("wait", False))

    acquired, snap = _acquire_build(stage="starting", vae_only=vae_only, force=force, clear_cancel=True, allow_pending=False)
    if not acquired:
        return {"ok": False, "busy": True, "error": "A build is already running.", "build": snap}, 409
    handed_off = False
    try:
        kwargs = dict(force_rebuild=force, vae_only=vae_only, precision_override=prec_override, check_arch=False)
        if wait:
            handed_off = True
            _, _, summary = run_build_locked(draft, None, opt_level, **kwargs)
            return {"ok": bool(summary.get("ok")), "result": summary, "build": build_state_snapshot()}, (200 if summary.get("ok") else 500)
        threading.Thread(target=run_build_locked, args=(draft, None, opt_level), kwargs=kwargs, name="trt-api-build", daemon=True).start()
        handed_off = True
        return {"ok": True, "accepted": True, "build": build_state_snapshot()}, 202
    finally:
        if not handed_off:
            _finish_build_state(export, stage="failed")
            BUILD_LOCK.release()


def cancel_build():
    from ..build import export

    _pending_active()
    with _BUILD_STATE_LOCK:
        if not (BUILDING.is_set() or _pending_until > time.monotonic()):
            return
        export.CANCEL.set()
        _build_state.update(cancelling=True, stage="cancelling")
    common.logger.info("Cancelling the build.")


def clear_timing_cache() -> dict:
    with _try_exclusive(need_queue=False, busy_build="Cannot clear the timing cache while a build is running.") as busy:
        if busy is not None:
            return {"ok": False, "busy": True, "error": busy}
        freed = store.clear_timing_cache()
        remaining = store.timing_cache_bytes()
    return {"ok": True, "freed_bytes": freed, "timing_cache_bytes": remaining}


def _check_api_auth(request):
    opts = getattr(shared, "cmd_opts", None)
    raw_auth = getattr(opts, "api_auth", None) or getattr(opts, "gradio_auth", None)
    if not raw_auth:
        return None
    creds = {}
    for pair in str(raw_auth).split(","):
        if ":" in pair:
            u, pw = pair.split(":", 1)
            creds[u.strip()] = pw.strip()
    if not creds:
        return None
    hdr = request.headers.get("authorization") or "" if request is not None else ""
    if hdr.lower().startswith("basic "):
        with contextlib.suppress(Exception):
            u, pw = base64.b64decode(hdr[6:].strip()).decode("utf-8").split(":", 1)
            expected = creds.get(u)
            if expected is not None and hmac.compare_digest(pw.encode("utf-8"), expected.encode("utf-8")):
                return None
    from starlette.responses import JSONResponse

    return JSONResponse({"detail": "Incorrect username or password"}, status_code=401, headers={"WWW-Authenticate": "Basic"})


def on_app_started(demo, app):
    if app is None:
        return
    existing = {getattr(r, "path", None) for r in getattr(app, "routes", ())}
    if "/trt/quant-warning" not in existing:
        # Zero-arg wrapper keeps FastAPI from exposing quant_warning_state's test-only kwargs as query params.
        # Intentionally unauthenticated so the browser UI banner works when --api-auth is set without --gradio-auth.
        app.add_api_route("/trt/quant-warning", lambda: quant_warning_state(), methods=["GET"])
    try:
        from fastapi import Request
        from starlette.concurrency import run_in_threadpool
        from starlette.responses import JSONResponse
    except ImportError:
        return

    def _add_route(method: str, path: str, handler, *, with_payload: bool = False):
        if path in existing:
            return

        async def _ep(request: Request):
            # Auth runs before reading/parsing the body so unauthenticated malformed POSTs get 401, not 400/422.
            denied = _check_api_auth(request)
            if denied is not None:
                return denied
            if with_payload:
                raw = await request.body()
                if raw:
                    try:
                        data = json.loads(raw)
                    except ValueError:
                        return JSONResponse({"detail": "Invalid JSON body"}, status_code=400)
                    if data is not None and not isinstance(data, dict):
                        return JSONResponse({"detail": "JSON body must be an object"}, status_code=400)
                else:
                    data = None
                res = await run_in_threadpool(handler, data or {})
            else:
                res = await run_in_threadpool(handler)
            body, code = res if isinstance(res, tuple) else (res, 409 if res.get("busy") else 200)
            return JSONResponse(body, status_code=code)

        app.add_api_route(path, _ep, methods=[method])

    _add_route("GET", "/trt/status", status_snapshot)
    _add_route("POST", "/trt/unload", lambda d: unload_memory(clear_ram_cache=bool(d.get("clear_ram_cache", True))), with_payload=True)
    _add_route("POST", "/trt/build", start_api_build, with_payload=True)
    _add_route("POST", "/trt/build/cancel", lambda: (cancel_build(), {"ok": True, "build": build_state_snapshot()})[1])
    _add_route("POST", "/trt/timing-cache/clear", clear_timing_cache)
