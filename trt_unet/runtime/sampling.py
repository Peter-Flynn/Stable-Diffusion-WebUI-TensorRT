# Sampling-pass orchestration (Pass), VRAM activation sizing/preflight checks, and PyTorch side-call routing.
import contextlib
import inspect
import math

import torch

from .. import arch as arch_mod
from . import diagnostics, feeds, guards, torch_fallback, trt_model
from .. import common, compat, profiles, store
from ..build import quant
from ..dit import models as dit, specs as dit_specs
from ..engine import gpu, refits, working
from ..speed import bcv, dit_math, dit as dit_speed, fresh, unet as speed
from ..common import logger, notify
from .torch_fallback import unexpected
from .trt_model import DoesNotFit, TrtModel
from ..engine.weights import EffectiveWeights


class Fallback(Exception):
    pass


def sizes(x, arch) -> str:
    b, _, h, w = arch.spatial(x.shape)
    ds = arch.downscale
    return f"{w * ds}x{h * ds}" + (f", batch size {b}" if b > 1 else "")


def _select_batch_profile(arch, held, b: int, h: int, w: int, unet_batch: int = None, *, prefer=(), edit_kw: dict = None):
    rep = arch.allow_context_repeat
    kw = edit_kw or {}
    if unet_batch is not None:
        return profiles.select(held, unet_batch, h, w, None, prefer, allow_context_repeat=rep, **kw)
    return (
        profiles.select(held, 2 * b, h, w, None, prefer, allow_context_repeat=rep, **kw)
        or profiles.select(held, b, h, w, None, prefer, allow_context_repeat=rep, **kw)
    )


def took_key(model: TrtModel, x, unet_batch: int = None, *, has_control: bool = False) -> tuple:
    arch = model.record.arch
    shape = x.shape if hasattr(x, "shape") else x
    b, _, h, w = arch.spatial(shape)
    h, w = guards.padded_hw(arch, h, w)
    refs = guards.get_edit_context()[0] if arch.is_dit else ()
    edit_kw = guards.edit_dims_for(arch, h, w, refs)
    choice = _select_batch_profile(arch, model.record.profile_shapes, b, h, w, unet_batch, edit_kw=edit_kw)
    batch = choice[1] if choice is not None else (unet_batch if unet_batch is not None else 2 * b)
    if refs:
        area = sum(
            (max(1, int(r.shape[2])) if (arch.kind == "anima" and r.ndim == 5) else 1) * int(r.shape[-2]) * int(r.shape[-1])
            for r in refs
        )
        return (batch, h, w, area)
    if has_control and not arch.is_dit:
        return (batch, h, w, "ctrl")
    return (batch, h, w)


def call_vram(model: TrtModel, patcher, x, unet_batch: int = None, *, with_took: bool = True) -> int:
    arch = model.record.arch
    has_ctrl = not arch.is_dit and getattr(patcher, "controlnet_linked_list", None) is not None
    key = took_key(model, x, unet_batch=unet_batch, has_control=has_ctrl)
    batch, h, w = key[:3]
    cb = working.call_bytes(arch, patcher, batch, w * arch.downscale, h * arch.downscale, precision=model.record.precision)
    if len(key) > 3 and isinstance(key[3], int) and h * w > 0:
        cb = int(cb * (h * w + key[3]) / (h * w))
    return max(cb, model.took.get(key, 0)) if with_took else cb


def extra_call_vram(arch, patcher, module, dtype, refs=None) -> int:
    if arch.is_dit:
        if arch.kind != "moss_image":
            return 0
        r = guards.get_edit_context()[0] if refs is None else refs
        return guards.moss_ref_kv_bytes(arch, module, r, dtype) if r else 0
    return guards.controlnet_infer_bytes(patcher)


def call_shapes(model: TrtModel, x, unet_batch: int = None, *, refs=None):
    arch = model.record.arch
    b, _, h, w = arch.spatial(x.shape if hasattr(x, "shape") else x)
    h, w = guards.padded_hw(arch, h, w)
    held = model.record.profile_shapes
    spec = dit_specs.spec_for(arch.kind) if arch.is_dit else None
    if refs is None:
        refs = guards.get_edit_context()[0] if arch.is_dit else ()
    edit_kw = dit_specs.edit_dims(spec, h, w, refs) if (spec is not None and spec.edit_mode) else {}
    choice = _select_batch_profile(arch, held, b, h, w, unet_batch, edit_kw=edit_kw)
    if choice is None:
        return None
    profile, padded, _ = choice
    s = held[profile]
    ctx_opt = s["encoder_hidden_states"][1][1]
    ctx_tail = tuple(s["encoder_hidden_states"][0][2:])
    if "img_tokens" in edit_kw:
        sample_shape = (padded, edit_kw["img_tokens"], s["sample"][0][2])
    else:
        sample_shape = arch.latent_shape(padded, h, w)
    shapes = {
        "sample": sample_shape,
        "timesteps": (padded,),
        "encoder_hidden_states": (padded, ctx_opt, *ctx_tail),
    }
    if "y" in s:
        shapes["y"] = (padded, s["y"][0][1])
    if "guidance" in s:
        shapes["guidance"] = (padded,)
    if not arch.is_dit:
        for cname, _, _, ch, sc in model.record.ctrl_slots:
            if cname not in s:
                continue
            bounds = s[cname]
            th = max(bounds[0][2], min(bounds[2][2], max(1, math.ceil(h / sc))))
            tw = max(bounds[0][3], min(bounds[2][3], max(1, math.ceil(w / sc))))
            shapes[cname] = (max(bounds[0][0], min(bounds[2][0], padded)), ch, th, tw)
    if arch.is_dit and spec is not None and spec.call_extra_shapes is not None:
        dm = getattr(getattr(model, "weights", None), "module", None)
        shapes.update(spec.call_extra_shapes(s, h, w, ctx_opt, dm, arch=arch, batch=padded, **edit_kw))
    return profile, shapes


def call_bytes(model: TrtModel, x, unet_batch: int = None, *, has_control: bool = False, refs=None) -> int:
    found = call_shapes(model, x, unet_batch=unet_batch, refs=refs)
    if found is None:
        return 0
    profile, shapes = found
    cache = getattr(model, "_call_bytes_cache", None)
    key = (profile, tuple(sorted(shapes.items())), bool(has_control))
    if cache is not None and key in cache:
        return cache[key]
    act = model.engine.estimate_activation_bytes(profile, shapes, torch.cuda.current_stream(model.load_device).cuda_stream)
    io = model.engine.io_bytes()
    # ref_kv is already accounted for in extra_call_vram() via moss_ref_kv_bytes.
    if has_control:
        io_total = sum(v for k, v in io.items() if k != "ref_kv")
    else:
        ctrl_io = [v for k, v in io.items() if k.startswith("ctrl_")]
        io_total = sum(v for k, v in io.items() if k != "ref_kv" and not k.startswith("ctrl_")) + max(ctrl_io, default=0)
    total = act + io_total
    if cache is not None:
        if len(cache) >= 32:
            cache.clear()
        cache[key] = total
    return total


def _drop_shallow_for_vram(model: TrtModel, p: "Pass" = None):
    model._drop_shallow(account=True, mark_failed=False)
    common.mm().soft_empty_cache(force=True)
    if p is not None:
        p._disable_shallow(model.record.key)
        if p.dit_speed is not None:
            p.dit_speed.set_has_shallow(False)


def fits(model: TrtModel, p: "Pass", x, unet_batch: int = None):
    arch = model.record.arch
    calls = call_vram(model, p.patcher, x, unet_batch=unet_batch) + extra_call_vram(arch, p.patcher, p.module, model.model_dtype())
    held = model.loaded_size()
    want_shallow = p._wants_shallow(model)
    load_need = trt_model.load_bytes(model, want_shallow, p.weights)
    engine = held + load_need
    need = held + common.padded(load_need + calls)  # margin only on what isn't in VRAM yet
    room = common.obtainable(model.load_device, keep=[model, *p._cnet_models], at_least=need - held) + held
    logger.info(
        f"The {model.name} at {sizes(x, arch)} needs {common.gib(need)} of VRAM ({common.gib(engine)} for the engine, {common.gib(calls)} "
        f"to run it, {common.gib(need - engine - calls)} margin); {common.gib(room)} can be freed."
    )
    if need > room:
        if want_shallow and not model.shallow_loaded:
            full_load = trt_model.load_bytes(model, False, p.weights)
            need_full = held + common.padded(full_load + calls)
            if need_full <= room:
                p._disable_shallow(model.record.key)
                logger.info(
                    f"Skipping the Speed Hacks shallow engine for the {model.name} at {sizes(x, arch)} to fit VRAM "
                    f"({common.gib(need_full)} full vs {common.gib(room)} available)."
                )
                return
        elif model.loaded and model.shallow_loaded:
            shallow_est = model._serialized_size("shallow") + (model.shallow.total_extra if model.shallow is not None else 0)
            if max(0, held - shallow_est) + common.padded(calls) <= room:
                _drop_shallow_for_vram(model, p)
                held = model.loaded_size()
                need = held + common.padded(calls)
                room = common.obtainable(model.load_device, keep=[model, *p._cnet_models], at_least=need - held) + held
                if need <= room:
                    logger.info(
                        f"Unloaded the Speed Hacks shallow engine for the {model.name} at {sizes(x, arch)} to fit VRAM "
                        f"({common.gib(need)} full vs {common.gib(room)} available)."
                    )
                    return
        raise DoesNotFit(f"it needs {common.gib(need)} of VRAM at {sizes(x, arch)}, and at most {common.gib(room)} can be freed")


def make_room_for_activations(model: TrtModel, patcher, x, unet_batch: int = None, *, p: "Pass" = None):
    arch = model.record.arch
    has_ctrl = not arch.is_dit and getattr(patcher, "controlnet_linked_list", None) is not None
    refs = guards.get_edit_context()[0] if arch.is_dit else ()
    try:
        takes = call_bytes(model, x, unet_batch=unet_batch, has_control=has_ctrl, refs=refs)
    except Exception as e:
        logger.debug(f"Couldn't ask TensorRT what running the {model.name} takes: {e}")
        return
    if not takes:
        return
    counted = call_vram(model, patcher, x, unet_batch=unet_batch, with_took=False)
    if takes > counted:
        most = " (the most for any size its profile takes: it gave no figure for this one)" if model.engine.size_is_most else ""
        logger.debug(f"TensorRT takes {common.gib(takes)} to run the {model.name} at {sizes(x, arch)}{most}, more than the {common.gib(counted)} estimated.")
    dm = getattr(getattr(patcher, "model", None), "diffusion_model", None)
    extra = extra_call_vram(arch, patcher, dm, model.model_dtype(), refs=refs)
    need = common.padded(max(takes, counted) + extra)
    cnet_models = guards.controlnet_models(patcher) if not arch.is_dit else []
    keep = trt_model.loaded_entries(model, patcher, *cnet_models)
    with p._hold_only(model, patcher, *cnet_models) if p is not None else contextlib.nullcontext():
        free = trt_model.make_room_evicting(need, model.load_device, keep)
        if free < need and model.shallow_loaded:
            _drop_shallow_for_vram(model, p)
            free = trt_model.make_room_evicting(need, model.load_device, keep)
            if free >= need:
                logger.info(
                    f"Unloaded the Speed Hacks shallow engine for the {model.name} at {sizes(x, arch)} to fit activations "
                    f"({common.gib(need)} needed, {common.gib(free)} available)."
                )
    if free < need:
        model.took[took_key(model, x, unet_batch=unet_batch, has_control=has_ctrl)] = takes  # so fits rejects these sizes before loading next time
        raise RuntimeError(f"running it at {sizes(x, arch)} needs {common.gib(need)} of VRAM besides the engine, and only {common.gib(free)} could be freed")


def engine_records(patcher, x, *, sigmas=None):
    chosen = diagnostics.setting()
    if chosen not in (diagnostics.AUTOMATIC, diagnostics.SPEED_HACKS):
        return None, False
    arch = arch_mod.detect(patcher)

    def _fallback(category: str, why: str, msg: str = None):
        if msg:
            notify(msg)
        diagnostics.record_fallback("preflight", category, why, arch=arch, x=x, create=True)
        return None, False

    records = []
    prec_note = ""
    if arch is not None:
        records, saved, prec, _ = store.resolve_runtime_engines(arch, patcher, precision_override=diagnostics.precision_override())
        if not records and saved != quant.AUTO:
            prec_note = f" ({quant.LABELS.get(prec, prec)})"
    # Under "Automatic", missing engines are normal (e.g. a refiner of another architecture), so suppress warnings.
    if not records:
        if arch is None:
            return _fallback(
                "no_engine", "unsupported architecture",
                "TensorRT engines can't run this model, so it runs on PyTorch." if chosen == diagnostics.SPEED_HACKS else None,
            )
        if any(r.same_env and r.outdated for r in store.records(arch.id)):
            return _fallback(
                "outdated_engine", f"{arch.name} engines are from an older version",
                f"Your {arch.name} engines are from an older version and can't be loaded — rebuild them in the TensorRT tab.",
            )
        why = f"no {arch.name}{prec_note} engines built"
        msg = f"There are no {arch.name}{prec_note} engines yet, so it runs on PyTorch. Build them in the TensorRT tab." if (chosen == diagnostics.SPEED_HACKS or prec_note) else None
        return _fallback("no_engine", why, msg)
    reason = guards.unsupported(patcher, arch, records, x=x, sigmas=sigmas)
    if reason:
        return _fallback("unsupported", reason, f"TensorRT engines can't apply {reason}, so this pass runs on PyTorch.")
    if arch.is_dit and arch.latent_ndim == 5 and (x.ndim != 5 or x.shape[2] != 1):
        return _fallback("unsupported", f"multi-frame {arch.name} latents", f"TensorRT engines only support single-frame {arch.name} latents, so this pass runs on PyTorch.")
    b, _, h, w = arch.spatial(x.shape)
    ph, pw = guards.padded_hw(arch, h, w)
    ds = arch.downscale
    refs = guards.get_edit_context()[0] if arch.is_dit else ()
    edit_kw = guards.edit_dims_for(arch, ph, pw, refs)
    if not guards.wraps_unet(patcher, x) and not profiles.covers_size([s for r in records for s in r.profile_shapes], ph, pw, b, **edit_kw):
        ref_note = f" with {len(refs)} reference image(s)" if refs else ""
        return _fallback(
            "profile_miss",
            f"no profile covers {w * ds}x{h * ds} at batch {b}{ref_note}",
            f"No {arch.name} profile covers {w * ds}x{h * ds} at batch size {b}{ref_note}, so this pass runs on PyTorch. Add one in the TensorRT tab.",
        )
    hacks = chosen == diagnostics.SPEED_HACKS and any(r.supports_speed_hacks for r in records)
    if chosen == diagnostics.SPEED_HACKS and (failed := sum(not r.supports_speed_hacks for r in records)):
        retry = " Building them again in the TensorRT tab retries once." if any(r.retry_speed_hacks for r in records) else ""
        notify(f"Speed Hacks couldn't be built for {failed} of the {arch.name} engines, so they run without them.{retry}")
    return records, hacks


def note_torch_call(p: "Pass", x, out, cond_or_uncond):
    if p.tracker is not None and p.tracker.current is not None and p.schedule is not None and not p.schedule.done:
        with p._speed_hacks():
            entry = p.tracker.call(x, x.shape[0])
            if entry is not None:
                p.tracker.after_call(entry, out[:x.shape[0]], cond_or_uncond)
    if p.dit_speed is not None and not p._torch_mode:
        with p._speed_hacks():
            p.dit_speed.note_side_call()


def run_torch_side_call(p: "Pass", call, x, cond_or_uncond):
    def _done(out):
        p._calls_torch += 1
        if p._diag_entry is not None:
            diagnostics.update_pass_diag(
                p._diag_entry,
                calls_torch=p._calls_torch,
                backend="mixed" if p._calls_trt > 0 else "pytorch",
            )
        note_torch_call(p, x, out, cond_or_uncond)
        return out

    try:
        return _done(call())
    except torch.cuda.OutOfMemoryError as e:
        common.clear_traceback(e)
        if not p._torch_mode and p._drop_coexist_torch():
            try:
                if p._cur_eval_shapes:
                    shape = p._cur_eval_shapes[-1]
                else:
                    sb, _, sh, sw = p.arch.spatial(x.shape)
                    shape = (sb, sh, sw, 0)
                p._enter_torch_mode("PyTorch side call ran out of VRAM", shape)
                return _done(call())
            except Fallback:
                return None
            except torch.cuda.OutOfMemoryError as e2:
                common.clear_traceback(e2)
        with contextlib.suppress(Fallback):
            p.fall_back("Running a side call on PyTorch ran out of VRAM")
    return None


class Pass(torch_fallback.TorchFallbackMixin):
    def __init__(self, records: list, patcher, x, hacks: bool = False):
        self.patcher = patcher
        model = patcher.model
        arch = records[0].arch
        self.arch = arch
        self.arch_id = arch.id
        self.schedule = self.tracker = self.dit_speed = None
        self._select_cache = {}
        self._lock = None  # record.key of sole-resident engine covering a multi-size eval (kept across batches)
        self._apply_sigma = None
        if hacks and (blocked := guards.hacks_blocked_reason(arch, patcher, x)):
            logger.debug(f"Disabled TensorRT Speed Hacks while {blocked} is active.")
            hacks = False
        if hacks:
            try:
                if arch.is_dit:
                    if (arch.out_channels or arch.in_channels) == arch.in_channels:
                        self.dit_speed = dit_speed.DiTSchedule(compat.model_sampling(model), *diagnostics.speed_settings())
                    else:
                        logger.debug(f"Disabled TensorRT Speed Hacks for {arch.name} (in_channels != out_channels).")
                        hacks = False
                else:
                    sched = speed.Schedule(*diagnostics.speed_settings())
                    self.schedule = sched
                    if not bcv.wants_bcv_rts(False, sched.quality):
                        self.tracker = fresh.Tracker(compat.model_sampling(model), common.device(), model.diffusion_model.out_channels)
            except Exception as e:
                notify(f"Speed Hacks failed ({e}), so this pass runs without them.", e)
                self.tracker = self.schedule = self.dit_speed = None
                hacks = False
        self.slots = store.slots(records)
        self.model = None
        self.weights = EffectiveWeights(patcher)
        self._weights_fresh = True
        self._sched_lora_handles = compat.scheduled_lora_handles(patcher)
        self._sched_lora_strengths = tuple(float(e[0]) for e in self._sched_lora_handles) if self._sched_lora_handles else ()
        self._lora_synced = set()
        self._lora_transitioned = False
        self.module = patcher.model.diffusion_model
        self.shapes = [r.profile_shapes[j] for r, j in self.slots]
        self._dit_spec = dit_specs.spec_for(arch.kind) if arch.is_dit else None
        self._feeds = feeds.FeedBuilder(arch, self.module, self._dit_spec, records[0])
        self.takes_y = self._feeds.takes_y
        self.skip_count = self._feeds.skip_count
        self._ctrl_slots = self._feeds.ctrl_slots
        self._cnet_models = guards.controlnet_models(patcher) if not arch.is_dit else []
        self.channels, self.context_dim = arch.in_channels, arch.context_dim
        self._x_shape = tuple(x.shape)
        self.shape = (x.shape[0] * 2, *x.shape[1:])
        self.fallback = None
        self.checked = set()
        self.shallow_checked = set()
        self._keep = None
        options = getattr(patcher, "model_options", None) or {}
        self._deferred = guards.wraps_unet(patcher, x)
        self._deferred_seen = False
        self._eval_id = 0
        self._remaining_steps = None
        self._last_step = None
        self._step_evals = 0
        self._evals_per_step = 1
        self._cur_eval_id = -1
        self._cur_eval_shapes = []
        self._anchor = None  # (b, h, w, context_len, b * h * w) of the heaviest shape self.model has run
        self._last_anchor_eval = -1
        self._engine_eval = {}  # record.key -> last _eval_id it ran on
        self._evicts_anchor = set()  # record keys proven to evict the anchor engine when loaded mid-pass
        self._synced = {}  # record.key -> (patches_uuid, shallow_loaded) synced in this pass
        self._torch_partial = False
        self._torch_fast_loaded = False
        self._no_coexist = False
        self._torch_snap = None
        self._torch_mode = False
        self._torch_joint_key = None
        self._torch_stable_evals = 0
        self._torch_resumes = 0
        self._torch_logged = False
        self._calls_trt = 0
        self._calls_torch = 0
        self._diag_entry = None
        self._infotext_noted = False
        self._no_shallow = set()
        self.bcv_owns = False
        self.bcv_shslg_needed = False
        self._bcv_stats = [0, 0, 0, 0]
        self._bcv_shslg_w = 0.0
        self._bcv_shslg_calls = 0
        self._bcv_shslg_disabled = False
        self._shslg_tables = None
        self._shslg_consts = {}
        self._shslg_stash = None
        self._shslg_skip_eval = -1
        self._dit_sigma_cache = None
        if not options.get("tiled_diffusion"):
            self._hint_batching()
        self.started = self.dit_speed if arch.is_dit else self.schedule  # for end()'s report once Speed Hacks turn off mid-pass
        if self.tracker is not None or self.dit_speed is not None:
            self._watch_apply_model(model)

    def set_bcv_shslg(self, weight: float):
        self._bcv_shslg_w = max(0.0, float(weight))
        self._shslg_stash = None

    def note_bcv_stats(self, b2: int, b1: int, corr: int, sssi: int):
        self._bcv_stats[0] += int(b2)
        self._bcv_stats[1] += int(b1)
        self._bcv_stats[2] += int(corr)
        self._bcv_stats[3] += int(sssi)

    def _need_for(self, model: TrtModel, want_shallow: bool, call_shape: tuple = None, min_calls: int = 0) -> int:
        load_need = trt_model.load_bytes(model, want_shallow, self.weights)
        arch = model.record.arch
        if call_shape is not None:
            cb_shape = arch.latent_shape(call_shape[0], call_shape[1], call_shape[2], self.channels)
            calls = call_vram(model, self.patcher, cb_shape, unet_batch=call_shape[0])
        else:
            calls = call_vram(model, self.patcher, self._x_shape)
        extra = extra_call_vram(arch, self.patcher, self.module, model.model_dtype())
        return common.padded(load_need + max(calls, min_calls) + extra)

    def _edit_dims(self, h: int, w: int, refs=None) -> dict:
        if self._dit_spec is None or not self._dit_spec.edit_mode:
            return {}
        r = guards.get_edit_context()[0] if refs is None else refs
        return dit_specs.edit_dims(self._dit_spec, h, w, r)

    def _select(self, b: int, h: int, w: int, context: int, edit_kw: dict = None):
        ekw = edit_kw if edit_kw is not None else self._edit_dims(h, w)
        ekey = tuple(sorted(ekw.items())) if ekw else ()
        prefer = self.preferred()
        ckey = (b, h, w, context, frozenset(prefer), ekey)
        hit = self._select_cache.get(ckey)
        if hit is not None:
            return hit
        choice = profiles.select(
            self.shapes, b, h, w, context, prefer=prefer, allow_context_repeat=self.arch.allow_context_repeat, **ekw
        )
        if choice is not None and prefer and len(self._select_cache) < 32:
            self._select_cache[ckey] = choice
        return choice

    def _recent_models(self, *, exclude=None, include=None) -> list:
        return [
            m for m in trt_model.loaded_models()
            if m is not exclude and (m is include or (self._eval_id - self._engine_eval.get(m.record.key, -99)) <= 2)
        ]

    def _disable_shallow(self, key):
        self._no_shallow.add(key)
        if self.tracker is None:
            return
        for r, _ in self.slots:
            if r.speed_hacks is None or r.key in self._no_shallow:
                continue
            m = trt_model.get_model(r.key)
            if m is None or not m.shallow_failed:
                return
        self.tracker.release()
        self.tracker = None

    def _joint_record(self, shapes: list):
        if not shapes:
            return None
        allow = self.arch.allow_context_repeat
        refs = guards.get_edit_context()[0] if (self._dit_spec is not None and self._dit_spec.edit_mode) else ()
        valid = sorted(
            i for i, (r, _) in enumerate(self.slots)
            if all(
                any(profiles.fit(s, b, h, w, ctx, allow_context_repeat=allow, **self._edit_dims(h, w, refs)) is not None for s in r.profile_shapes)
                for b, h, w, ctx in shapes
            )
        )
        if not valid:
            return None
        hb, hh, hw, hctx = max(shapes, key=lambda t: t[0] * t[1] * t[2])
        subset = [self.shapes[i] for i in valid]
        pref = {k for k, i in enumerate(valid) if (m := trt_model.get_model(self.slots[i][0].key)) is not None and m.loaded}
        choice = profiles.select(subset, hb, hh, hw, hctx, prefer=pref, allow_context_repeat=allow, **self._edit_dims(hh, hw, refs))
        return self.slots[valid[choice[0]]][0] if choice is not None else None

    def _covers_anchor(self, record) -> bool:
        if self._anchor is None:
            return False
        ab, ah, aw, actx, _ = self._anchor
        ekw = self._edit_dims(ah, aw)
        return any(profiles.fit(s, ab, ah, aw, actx, allow_context_repeat=self.arch.allow_context_repeat, **ekw) is not None for s in record.profile_shapes)

    def _anchor_act_bytes(self) -> int:
        if self.model is None:
            return 0
        if self._anchor is None:
            return call_vram(self.model, self.patcher, self._x_shape)
        ab, ah, aw, _, _ = self._anchor
        if self.model.loaded and self._covers_anchor(self.model.record):
            anchor_model = self.model
        else:
            slot_keys = {r.key for r, _ in self.slots}
            anchor_model = next(
                (m for m in trt_model.loaded_models() if m.record.key in slot_keys and self._covers_anchor(m.record)),
                self.model,
            )
        return call_vram(anchor_model, self.patcher, self.arch.latent_shape(ab, ah, aw, self.channels), unet_batch=ab)

    def _fits_alone(self, target: TrtModel, want_shallow: bool, call_shape: tuple) -> bool:
        need = self._need_for(target, want_shallow, call_shape, min_calls=self._anchor_act_bytes())
        return common.obtainable(target.load_device, keep=[target, *self._cnet_models], at_least=need) >= need

    def _would_evict_current(self, target: TrtModel, want_shallow: bool, call_shape: tuple) -> bool:
        if target.record.key in self._evicts_anchor:
            return True
        need = self._need_for(target, want_shallow, call_shape, min_calls=self._anchor_act_bytes())
        active = {k for k, ev in self._engine_eval.items() if (self._eval_id - ev) <= 2} | {self.model.record.key}
        other_engines = sum(
            other.loaded_size() for other in trt_model.loaded_models(target.load_device)
            if other is not target and other.record.key not in active
        )
        act_bytes = trt_model.arena_bytes(self.model)
        avail = common.obtainable(target.load_device, keep=[target, *self._cnet_models], engines=False, at_least=need - other_engines - act_bytes) + other_engines + act_bytes
        return avail < need

    def _activate(self, record, x, *, padded: int = None, call_shape: tuple = None, fit: bool = True, discard=None):
        if fit:
            fits(trt_model.model_for(record), self, x, unet_batch=padded)
        model = self.use(record, call_shape, discard=discard)
        if fit:
            make_room_for_activations(model, self.patcher, x, unet_batch=padded, p=self)
        return model

    def _wants_shallow(self, model: TrtModel) -> bool:
        if (
            self._sched is None
            or model.hacks is None
            or model.shallow_failed
            or model.record.key in self._no_shallow
        ):
            return False
        if self._sched.quality > 1.0 + 1e-6:
            return not self.arch.is_dit and self.bcv_owns and self.bcv_shslg_needed and not self._bcv_shslg_disabled
        return not (self.arch.is_dit and self._sched.quality >= 1.0 - 1e-6)

    def _sync_model(self, model: TrtModel, *, run_sync: bool = True):
        had_shallow = model.shallow_loaded
        fresh = self._weights_fresh
        self._weights_fresh = False
        if run_sync:
            with self._hold_only(model, self.patcher, *self._cnet_models):
                model.sync(keep_act_scales=self._lora_transitioned, refresh_params=not fresh)
        if had_shallow and not model.shallow_loaded:
            self._disable_shallow(model.record.key)
        uuid = getattr(self.patcher, "patches_uuid", None)
        if uuid is not None:
            self._synced[model.record.key] = (uuid, model.shallow_loaded)
        self._lora_synced.add(model.record.key)

    def use(self, record, call_shape=None, *, discard=None):
        model = trt_model.model_for(record)
        want_shallow = self._wants_shallow(model)
        uuid = getattr(self.patcher, "patches_uuid", None)
        if (
            model.loaded
            and model.weights is self.weights
            and not (want_shallow and not model.shallow_loaded)
            and uuid is not None
            and self._synced.get(record.key) == (uuid, model.shallow_loaded)
            and model.applied.get("unet")
            and (not self._sched_lora_handles or record.key in self._lora_synced)
            and model.engine is not None
            and model.engine.arena.memory is not None
        ):
            self.model = model
            trt_model.mark_used(self.arch_id, record.key)
            if self.dit_speed is not None:
                self.dit_speed.set_has_shallow(model.shallow_loaded)
            return model
        freshly_synced = False
        if model is not self.model or not model.loaded:
            was_loaded = model.loaded
            if not was_loaded:
                self._synced.pop(record.key, None)
            self._hold()
            if discard is not None and discard is not model and discard.loaded:
                trt_model.unload(discard, keep=False)
            for other in trt_model.loaded_models(opened_only=True):
                if other is not model and not other.loaded:
                    trt_model.unload(other, keep=False)
            others = sorted(
                (other for other in trt_model.loaded_models() if other is not model),
                key=lambda m: trt_model.use_order(m.record.key),
            )
            base_need = self._need_for(model, want_shallow, call_shape) if (others or was_loaded) else 0
            can_reuse_arena = was_loaded and not (want_shallow and not model.shallow_loaded) and model.engine is not None
            cur_need = lambda: max(0, base_need - trt_model.arena_bytes(model)) if can_reuse_arena else base_need
            need = cur_need()
            need_room = need > 0 and (not was_loaded or common.free(model.load_device, at_least=need) < need)
            if need_room and others:
                while others:
                    need = cur_need()
                    if need <= 0 or common.obtainable(model.load_device, keep=[model, self.patcher, *self._cnet_models], engines=False, at_least=need) >= need:
                        break
                    victim = others.pop(0)
                    trt_model.unload(victim, keep=victim.keep)
            need = cur_need()
            if was_loaded and need_room and need > 0 and common.free(model.load_device, at_least=need) < need:
                common.make_room(need, model.load_device, trt_model.loaded_entries(model, self.patcher, *self._cnet_models, engines=True))
            model.weights = self.weights
            model.want_shallow = want_shallow
            model._keep_act_scales = self._lora_transitioned
            sync_before = getattr(model, "_sync_seq", 0)
            try:
                with torch.inference_mode(), trt_model.keeping(self.patcher, *self._cnet_models):
                    common.register(model)
            finally:
                model._keep_act_scales = False
            if not was_loaded and want_shallow and not model.shallow_loaded:
                self._disable_shallow(record.key)
            freshly_synced = getattr(model, "_sync_seq", 0) != sync_before
            if was_loaded and not trt_model.is_most_recent(record.key):
                refits.used(record.key)
            self.model = model
            self._refresh_hold()
        trt_model.mark_used(self.arch_id, record.key)
        if freshly_synced:
            self._sync_model(model, run_sync=False)
        elif (
            uuid is None
            or self._synced.get(record.key) != (uuid, model.shallow_loaded)
            or not model.applied.get("unet")
            or (self._sched_lora_handles and record.key not in self._lora_synced)
        ):
            self._sync_model(model)
        if self._wants_shallow(model) and not model.shallow_loaded:
            need = self._need_for(model, True, call_shape)
            arena = trt_model.arena_bytes(model)
            avail = common.obtainable(model.load_device, keep=[model, self.patcher, *self._cnet_models], at_least=max(0, need - arena)) + arena
            if avail < need:
                if self.bcv_owns:
                    self._disable_bcv_shslg()
                    logger.info("Skipped UNet ShSLG HF for this pass (not enough VRAM for the shallow engine).")
                else:
                    self._disable_shallow(record.key)
                    logger.info(f"Skipped the Speed Hacks part of the {model.name} (not enough VRAM).")
            else:
                model.want_shallow = True
                try:
                    with torch.inference_mode(), self._hold_only(model, self.patcher, *self._cnet_models):
                        model.load_shallow(keep_act_scales=self._lora_transitioned)
                except Exception as e:
                    if self.bcv_owns:
                        self._disable_bcv_shslg()
                        logger.info(f"Skipped UNet ShSLG HF for this pass ({e}).")
                    else:
                        self._disable_shallow(record.key)
                        notify(f"Couldn't load the Speed Hacks part of the {model.name}, so it runs without Speed Hacks: {e}")
                else:
                    if uuid is not None and model.shallow_loaded:
                        self._synced[record.key] = (uuid, True)
        if self.dit_speed is not None:
            self.dit_speed.set_has_shallow(model.shallow_loaded)
        return model

    def preferred(self) -> set:
        loaded = {r.key for r, _ in self.slots if (m := trt_model.get_model(r.key)) is not None and m.loaded}
        if loaded:
            return {i for i, (r, _) in enumerate(self.slots) if r.key in loaded}
        key = trt_model.locked(self.arch_id) or trt_model.last_used(self.arch_id)
        if key is None:
            return set()
        return {i for i, (r, _) in enumerate(self.slots) if r.key == key}

    def _hold(self, *models):
        self._keep = trt_model.hold_entry(self._keep, *models)

    def _refresh_hold(self):
        if self.model is None:
            return
        held = [m for m in dict.fromkeys(trt_model.get_model(r.key) for r, _ in self.slots) if m is not None and m.loaded]
        self._hold(*(held or (self.model,)), self.patcher, *self._cnet_models)

    @contextlib.contextmanager
    def _hold_only(self, *models):
        self._hold(*models)
        try:
            yield
        finally:
            self._refresh_hold()

    def _watch_apply_model(self, model):
        # fresh.Tracker takes x and sigma from apply_model: in FP32, and as the UNet gets them. For DiTs, captures
        # sigma directly for DiTSchedule. A wrapper left by a pass that didn't end is removed first.
        self._unwrap_attr(model, "apply_model")
        before = model.__dict__.get("apply_model")
        original = model.apply_model

        def apply_model(*args, **kwargs):
            prev_sigma = self._apply_sigma
            if not self.bcv_owns:
                if self.dit_speed is not None and self.dit_speed.active:
                    self._apply_sigma = args[1] if len(args) > 1 else kwargs.get("t")
                if self.schedule is not None and self.tracker is not None and self.schedule.active:
                    with self._speed_hacks():
                        x = args[0] if args else kwargs.get("x")
                        t = args[1] if len(args) > 1 else kwargs.get("t")
                        self.tracker.see(x, t)
            try:
                return original(*args, **kwargs)
            finally:
                self._apply_sigma = prev_sigma

        apply_model._trt_before = before
        model.apply_model = apply_model

    @property
    def _sched(self):
        return self.schedule if self.schedule is not None else self.dit_speed

    def _disable_bcv_shslg(self):
        self._bcv_shslg_disabled = True
        self.bcv_shslg_needed = False
        self._bcv_shslg_w = 0.0
        self._shslg_tables = self._shslg_stash = None
        self._shslg_consts.clear()

    def _release_speed_hacks(self):
        for obj in (self.schedule, self.tracker, self.dit_speed):
            if obj is not None:
                obj.release()
        self.schedule = self.tracker = self.dit_speed = None
        self._dit_sigma_cache = None
        self._disable_bcv_shslg()

    @contextlib.contextmanager
    def _speed_hacks(self, rethrow_oom: bool = False):
        from ..engine import runner as engine_mod

        engine_mod.LOGGER.clear()
        failures = gpu.failures()
        try:
            yield
        except Fallback:
            raise
        except Exception as e:
            if trt_model.is_oom(e, failures):
                if rethrow_oom:
                    if isinstance(e, torch.cuda.OutOfMemoryError):
                        raise
                    raise torch.cuda.OutOfMemoryError(str(e)) from None
                self.drop_speed_hacks("Speed Hacks ran out of VRAM")
            else:
                self.drop_speed_hacks(f"Speed Hacks failed ({e})", unexpected(e))

    def drop_speed_hacks(self, reason: str, error: Exception = None):
        notify(f"{reason}, so the rest of this pass runs without them.", error)
        self._release_speed_hacks()

    def _restore(self):
        self._unwrap_attr(self.patcher.model, "memory_required")
        self._unwrap_attr(self.patcher.model, "apply_model")
        self._hold()
        self._torch_partial = self._torch_fast_loaded = self._no_coexist = self._torch_mode = False
        self._torch_snap = self._torch_joint_key = self._apply_sigma = self._lock = None
        self._select_cache.clear()
        self._feeds.clear()
        if self.model is not None and self.model.loaded:
            self.model.engine.release_activations()
        else:
            trt_model.release_unet_arena(common.device())
        self._release_speed_hacks()
        trt_model.clear_weights(self.weights)
        if self.weights is not None:
            self.weights.params.clear()

    def _hint_batching(self):
        # Override memory_required for the pass: 0 when TRT covers the batch, real estimate in _torch_mode, inf when no profile covers it.
        shapes, arch, model = self.shapes, self.arch, self.patcher.model
        self._unwrap_attr(model, "memory_required")
        prev = model.__dict__.get("memory_required")
        base_fn = prev if callable(prev) else getattr(type(model), "memory_required", None)
        base_bound = callable(prev)
        base_takes_cond = False
        if callable(base_fn):
            with contextlib.suppress(TypeError, ValueError):
                params = list(inspect.signature(base_fn).parameters.values())
                need_args = 2 if base_bound else 3
                base_takes_cond = len(params) >= need_args or any(
                    p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD) for p in params
                )
        fit_cache = {}

        def memory_required(input_shape, cond_shapes={}):
            b, _, h, w = arch.spatial(input_shape)
            h, w = guards.padded_hw(arch, h, w)
            lengths = [int(s[1]) if arch.context_extra else math.prod(s[1:-1]) for s in (cond_shapes or {}).get("c_crossattn", ()) if len(s) >= 3]
            if not arch.allow_context_repeat:
                if len(set(lengths)) > 1:
                    return float("inf")
                context = lengths[0] if lengths else None
            else:
                context = math.lcm(*lengths) if lengths else None
            ekw = self._edit_dims(h, w)
            ckey = (b, h, w, context, tuple(sorted(ekw.items())) if ekw else ())
            fits_any = fit_cache.get(ckey)
            if fits_any is None:
                fits_any = any(profiles.fit(s, b, h, w, context, allow_context_repeat=arch.allow_context_repeat, **ekw) is not None for s in shapes)
                if len(fit_cache) < 32:
                    fit_cache[ckey] = fits_any
            if not fits_any:
                return float("inf")
            if self._torch_mode and callable(base_fn):
                if base_bound:
                    return base_fn(input_shape, cond_shapes) if base_takes_cond else base_fn(input_shape)
                return base_fn(model, input_shape, cond_shapes) if base_takes_cond else base_fn(model, input_shape)
            return 0

        memory_required._trt_before = prev
        model.memory_required = memory_required

    def end(self):
        proc = diagnostics.current_proc()
        if self._calls_trt > 0 and not (proc is not None and getattr(proc, "is_hr_pass", False)):
            trt_model.set_locked(self.arch_id, self._lock)
        self._unload_torch_weights()
        self._restore()
        common.memory("after the sampling pass")
        from ..engine.runner import profile_report

        profile_report("sampling pass")
        hacks = self.started
        hacks_used = False
        if isinstance(hacks, dit_speed.DiTSchedule):
            if hacks.shallow_calls or hacks.core_shallow_calls or hacks.tier1_calls:
                hacks_used = True
                total = hacks.shallow_calls + hacks.core_shallow_calls + hacks.full_calls + hacks.cfg_unbatched_calls
                parts = [
                    msg for flag, msg in (
                        (hacks.core_shallow_calls, f"ran {hacks.core_shallow_calls} split-depth shallow"),
                        (hacks.shallow_calls, f"skipped {hacks.shallow_calls} full"),
                        (hacks.cfg_unbatched_calls, f"saved {hacks.cfg_unbatched_calls} CFG-uncond"),
                        (hacks.cfg_batched_calls, f"halved {hacks.cfg_batched_calls} batched-CFG"),
                    ) if flag
                ]
                logger.info(f"Speed Hacks {', '.join(parts)} of {total} {self.arch.name} calls.")
        elif hacks is not None and hacks.shallow_calls:
            hacks_used = True
            logger.info(f"Speed Hacks ran {hacks.shallow_calls} of {hacks.shallow_calls + hacks.full_calls} UNet calls on the shallow engine.")
        b2, b1, corr, sssi = self._bcv_stats
        shslg = self._bcv_shslg_calls
        if b1 or corr or sssi or shslg:
            hacks_used = True
            b_parts = [
                msg for flag, msg in (
                    (b1, f"{b2} full-CFG + {b1} cond-only BCV"),
                    (corr, f"{corr} 2nd-stage"),
                    (shslg, f"{shslg} UNet ShSLG HF"),
                    (sssi, f"{sssi} SSSI steps"),
                ) if flag
            ]
            logger.info(f"Speed Hacks Layer 2: {', '.join(b_parts)}.")
        if self._diag_entry is not None:
            backend = "pytorch" if (self.fallback and self._calls_trt == 0) else ("mixed" if (self._calls_torch > 0 or self.fallback) else "tensorrt")
            diagnostics.update_pass_diag(
                self._diag_entry,
                backend=backend,
                calls_trt=self._calls_trt,
                calls_torch=self._calls_torch,
                speed_hacks="active" if hacks_used else "off",
                precision=(self.model.record.precision if self.model is not None else self._diag_entry.get("precision", "")),
                engine=(self.model.name if self.model is not None else self._diag_entry.get("engine", "")),
            )
        if not hacks_used or hacks is None:
            return
        if hacks.checks:
            logger.debug("Speed Hacks checks (call, age, error): " + ", ".join(f"{i} {a} {e:.4f}" for i, a, e in hacks.checks))
        diagnostics.note_speed_hacks(hacks)

    def fall_back(self, reason: str, error: Exception = None):
        self.fallback = reason
        diagnostics.record_fallback(
            "runtime",
            "oom" if "vram" in reason.lower() else "runtime",
            reason,
            entry=self._diag_entry,
            calls_trt=self._calls_trt,
            calls_torch=self._calls_torch,
        )
        notify(f"{reason}, so the rest of this pass runs on PyTorch.", error)
        if self._torch_fast_loaded:
            self._unload_torch_weights()
        self._restore()
        torch_fallback.load_torch_unet(self.patcher, self.shape)
        raise Fallback(reason)

    def _dit_sigma_for(self, timesteps: torch.Tensor, b: int) -> torch.Tensor:
        s = self._apply_sigma
        if s is not None:
            if isinstance(s, torch.Tensor):
                ver = common.tensor_version(s)
                if ver is not None:
                    meta = (s.data_ptr(), tuple(s.shape), s.stride(), s.dtype, ver, timesteps.device)
                    cached = self._dit_sigma_cache
                    if cached is not None and cached[0] is s and cached[1] == meta:
                        st = cached[2]
                    else:
                        st = s.to(device=timesteps.device, dtype=torch.float32).reshape(-1)
                        # Hold a strong ref to s so pymalloc and the CUDA allocator cannot reuse (id, data_ptr) across steps.
                        self._dit_sigma_cache = (s, meta, st)
                else:
                    st = s.to(device=timesteps.device, dtype=torch.float32).reshape(-1)
            else:
                st = torch.as_tensor(s, device=timesteps.device, dtype=torch.float32).reshape(-1)
            if st.numel() in (1, b):
                return st.expand(b)
        sig = dit_math.sigma_from_timesteps(self.dit_speed.predictor, timesteps).reshape(-1)
        return sig[:b] if sig.numel() >= b else (sig.expand(b) if sig.numel() == 1 else sig[-1:].expand(b))

    def _build_feed(self, x, timesteps, context, y, b: int, h: int, w: int, padded: int, repeats: int, extra_conds=None, skip_blocks: tuple = (), profile: int = 0) -> dict:
        try:
            return self._feeds.build(self.model, x, timesteps, context, y, b, h, w, padded, repeats, extra_conds, skip_blocks=skip_blocks, profile=profile)
        except feeds.FeedError as e:
            self.fall_back(str(e))

    def _note_evictions(self, evicted: list, record, vol: int):
        if self._covers_anchor(record) or vol > self._anchor[4]:
            self._evicts_anchor.update(evicted)
        else:
            self._evicts_anchor.add(record.key)

    def _sync_scheduled_loras(self):
        if not self._sched_lora_handles:
            return
        cur_strengths = tuple(float(e[0]) for e in self._sched_lora_handles)
        if cur_strengths != self._sched_lora_strengths:
            self._sched_lora_strengths = cur_strengths
            self._lora_transitioned = True
            self._feeds.invalidate_lora()
            self.weights.refresh(keep_act_scales=True)
            self._synced.clear()
            self._lora_synced.clear()
            if self._sched is not None:
                self._sched.reset_weights()

    def _select_and_load(self, x, b: int, h: int, w: int, ctx_len: int, cur_shape: tuple, edit_kw: dict, refs, resumed_choice):
        ds = self.arch.downscale
        choice = resumed_choice if resumed_choice is not None else self._select(b, h, w, ctx_len, edit_kw)
        anchor_recent = self.model is not None and self.model.loaded and self._anchor is not None and (self._eval_id - self._last_anchor_eval) <= 2
        if choice is None:
            if anchor_recent and (h, w) != self._anchor[1:3]:
                self._call_torch(f"no profile runs {w * ds}x{h * ds}", cur_shape)
            if self.arch.is_dit:
                ref_note = f" and {len(refs)} reference image(s)" if refs else ""
                self.fall_back(f"No profile runs {w * ds}x{h * ds} with a batch of {b}, {ctx_len}-token prompts{ref_note}")
            tokens = ctx_len // profiles.CONTEXT_PER_CHUNK * profiles.TOKENS_PER_CHUNK
            self.fall_back(
                f"No profile runs {w * ds}x{h * ds} with a UNet batch of {b} and {tokens}-token prompts "
                "(reForge pads the prompt and negative prompt to the same length)"
            )
        index, padded, repeats = choice
        record, profile = self.slots[index]
        prev_model = self.model
        did_sync = False
        if (
            prev_model is None
            or prev_model.record.key != record.key
            or not prev_model.loaded
            or (self._wants_shallow(prev_model) and not prev_model.shallow_loaded)
        ):
            target = trt_model.model_for(record)
            want_shallow = self._wants_shallow(target)
            upgraded, stay = False, None
            returning_to_anchor = prev_model is not None and self._covers_anchor(record) and not self._covers_anchor(prev_model.record)
            if (
                anchor_recent
                and not target.loaded
                and not returning_to_anchor
                and self._would_evict_current(target, want_shallow, (padded, h, w))
            ):
                stay = profiles.select(
                    prev_model.record.profile_shapes, b, h, w, ctx_len, allow_context_repeat=self.arch.allow_context_repeat, **edit_kw
                )
                if stay is not None:
                    record = prev_model.record
                    profile, padded, repeats = stay
                elif (
                    record.key not in self._evicts_anchor
                    and (self._covers_anchor(record) or b * h * w > self._anchor[4])
                    and self._fits_alone(target, want_shallow, (padded, h, w))
                ):
                    upgraded = True
                    self._evicts_anchor.add(prev_model.record.key)
                    self._anchor = None
                else:
                    self._call_torch(f"{w * ds}x{h * ds} would evict it", cur_shape)
            if stay is None:
                need_load = not target.loaded or (want_shallow and not target.shallow_loaded)
                active_before = {m.record.key: m for m in self._recent_models(include=prev_model)}
                try:
                    if need_load and prev_model is not None and prev_model.loaded:
                        load_need = common.padded(trt_model.load_bytes(target, want_shallow, self.weights))
                        if load_need > 0 and common.free(target.load_device, at_least=load_need) < load_need:
                            prev_model.engine.release_activations()
                    if need_load:
                        self._unload_torch_weights()
                    elif self._torch_partial:
                        need_t = max(0, self._need_for(target, want_shallow, (padded, h, w)) - trt_model.arena_bytes(target))
                        if common.obtainable(target.load_device, keep=[target, self.patcher, *self._cnet_models], engines=False, at_least=need_t) < need_t:
                            self._drop_coexist_torch()
                    self._activate(
                        record, x, padded=padded, call_shape=(padded, h, w),
                        fit=prev_model is None, discard=prev_model if upgraded else None,
                    )
                    did_sync = True
                except Exception as e:
                    trt_model.drop_unloaded(record)
                    self.fall_back(f"Couldn't load the {record.arch.name} {record.label} ({e})", unexpected(e))
                evicted = [k for k, m in active_before.items() if k != record.key and not m.loaded]
                if not upgraded and evicted and anchor_recent and self._anchor is not None:
                    self._note_evictions(evicted, record, b * h * w)
                if not anchor_recent and prev_model is not None and prev_model is not self.model:
                    self._anchor = None
                    self._evicts_anchor.clear()
        if self._sched_lora_handles and not did_sync and self.model is not None and self.model.loaded and self.model.record.key not in self._lora_synced:
            try:
                self._sync_model(self.model)
            except Exception as e:
                trt_model.drop_unloaded(self.model.record)
                self.fall_back(f"Couldn't refit scheduled LoRA ({e})", unexpected(e))
        return record, profile, padded, repeats

    @staticmethod
    def _tensor_sig(t: torch.Tensor) -> tuple:
        return (tuple(t.shape), tuple(t.stride()), t.dtype, t.device, t.data_ptr(), common.tensor_version(t))

    def _unpack(self, out_t, h: int, w: int, limit: int):
        spec = self._dit_spec
        if spec is not None and spec.unpack_output is not None:
            return spec.unpack_output(self.module, self.arch, out_t[:limit], h, w)
        return out_t

    @staticmethod
    def _finish(out_tensor, b: int, dtype, orig_spatial):
        res = out_tensor[:b].to(dtype)
        if orig_spatial is not None:
            if len(orig_spatial) == 3:
                ot, oh, ow = orig_spatial
                return res[:, :, :ot, :oh, :ow]
            oh, ow = orig_spatial
            return res[:, :, :oh, :ow]
        return res

    def _touch_anchor(self, engine_key, b: int, h: int, w: int, ctx_len: int):
        vol_cur = b * h * w
        self._engine_eval[engine_key] = self._eval_id
        expired = self._anchor is not None and (self._eval_id - self._last_anchor_eval) > 2
        if self._anchor is None or expired or vol_cur > self._anchor[4] or (vol_cur == self._anchor[4] and (h, w) == self._anchor[1:3]):
            if expired:
                self._evicts_anchor.clear()
            self._anchor = (b, h, w, ctx_len, vol_cur)
            self._last_anchor_eval = self._eval_id
        elif (h, w) == self._anchor[1:3]:
            self._last_anchor_eval = self._eval_id

    def _check_finite(self, engine_key, out_t):
        if engine_key not in self.checked:
            self.checked.add(engine_key)
            if not torch.isfinite(out_t).all():
                self.fall_back("The engine produced NaN/Inf values")

    def _try_dit_out(self, engine_key, out_t, mode_name, b: int, h: int, w: int, ctx_len: int, dtype, orig_spatial):
        chk_key = (engine_key, mode_name)
        if chk_key not in self.shallow_checked:
            self.shallow_checked.add(chk_key)
            if not torch.isfinite(out_t).all():
                self.drop_speed_hacks("Speed Hacks produced NaN/Inf values")
                return None
        self.dit_speed.note_counts(mode_name)
        self._touch_anchor(engine_key, b, h, w, ctx_len)
        return self._finish(out_t, b, dtype, orig_spatial)

    def _prep_core_delta(self, dit_plan: dict, feed: dict, b_cur: int, padded_cur: int, *, groups=None):
        if not self.model.shallow_loaded:
            return None
        exp_tok = dit_specs.dit_core_tokens(self.arch.kind, feed)
        cd = self.dit_speed.prepare_core_delta(dit_plan, groups=groups, dtype=self.model.model_dtype(), expected_tokens=exp_tok)
        if cd is not None and padded_cur > b_cur:
            cd = dit.match_batch(cd, padded_cur).contiguous()
        return cd

    def _run_dit_speed(
        self, x, timesteps, context, y, b: int, h: int, w: int, profile: int, padded: int, repeats: int, ctx_len: int,
        edit_kw: dict, refs, extra_conds, cond_or_uncond, skip_blocks: tuple, prompt_ids: tuple,
        record, stream, engine_key, orig_spatial,
    ) -> tuple:
        if self.bcv_owns or not (self.arch.is_dit and self.dit_speed is not None and not self.dit_speed.idle):
            return None, None, None
        self.dit_speed.set_has_shallow(self.model.shallow_loaded)
        if self.dit_speed.done and not self.dit_speed.tail_cfg_active():
            self.dit_speed.full_calls += 1
            return None, None, None
        dit_plan = dit_sigma = batched_cfg = dit_shallow_run = None
        ref_sig = ()
        if refs or (extra_conds and (extra_conds.get("ref_kv") is not None or extra_conds.get("lq_latent") is not None)):
            ec = extra_conds or {}
            rkv, lq, dsig = ec.get("ref_kv"), ec.get("lq_latent"), ec.get("degrade_sigma")
            ref_sig = (
                tuple(self._tensor_sig(r) for r in refs),
                ec.get("ref_latents_method"),
                tuple(ec.get("image_slots") or ()),
                self._tensor_sig(rkv) if rkv is not None else None,
                self._tensor_sig(lq) if isinstance(lq, torch.Tensor) else None,
                self._tensor_sig(dsig) if isinstance(dsig, torch.Tensor) else (float(dsig) if isinstance(dsig, (int, float)) and not isinstance(dsig, bool) else None),
            )
        with self._speed_hacks():
            dit_sigma = self._dit_sigma_for(timesteps, b)
            dit_plan = self.dit_speed.plan_call(x, dit_sigma, context, cond_or_uncond, prompt_ids, skip_blocks=skip_blocks, ref_sig=ref_sig)
            mode = dit_plan["mode"]
            if mode == "skip_all":
                res = self._try_dit_out(engine_key, self.dit_speed.forecast_step(dit_plan, x, dit_sigma), "skip_all", b, h, w, ctx_len, x.dtype, orig_spatial)
                if res is not None:
                    return res, None, None
                dit_plan = None
            elif mode in ("unbatched_cfg_drop", "unbatched_fastercache"):
                cond_out = self.dit_speed.fresh_cond_for(dit_plan["skey"], require_real=True)
                if cond_out is not None:
                    res = self._try_dit_out(
                        engine_key,
                        self.dit_speed.synthesize_uncond(dit_plan["skey"], mode, cond_out, x.dtype, sigma_slice=dit_sigma, u_now=dit_plan["u"]),
                        mode, b, h, w, ctx_len, x.dtype, orig_spatial,
                    )
                    if res is not None:
                        return res, None, None
                    dit_plan = None
            try_shallow = mode == "shallow"
            if mode in ("batched_cfg_drop", "batched_fastercache", "batched_shallow_cfg"):
                run_groups = [(gi, slc, bkey) for gi, (slc, bkey, is_u, _) in enumerate(dit_plan["groups"]) if not is_u]
                synth_groups = [gi for gi, (_, _, is_u, _) in enumerate(dit_plan["groups"]) if is_u]
                if run_groups and synth_groups:
                    take = (lambda t: t[run_groups[0][1]]) if len(run_groups) == 1 else (lambda t: torch.cat([t[slc] for _, slc, _ in run_groups], dim=0))
                    x_sub = take(x)
                    b_sub = x_sub.shape[0]
                    sub_choice = profiles.select(
                        record.profile_shapes, b_sub, h, w, ctx_len, allow_context_repeat=self.arch.allow_context_repeat, **edit_kw
                    )
                    if sub_choice is not None and sub_choice[1] < padded:
                        sub_profile, sub_padded, sub_repeats = sub_choice
                        t_flat = timesteps.reshape(-1)
                        t_full = t_flat if t_flat.shape[0] == b else t_flat.expand(b)
                        t_sub = take(t_full)
                        ctx_sub = take(context)
                        y_sub = None if y is None else take(y if y.shape[0] == b else y.expand(b, *y.shape[1:]))
                        extra_sub = feeds.slice_extra_conds(extra_conds, b, take)
                        feed_sub = self._build_feed(x_sub, t_sub, ctx_sub, y_sub, b_sub, h, w, sub_padded, sub_repeats, extra_sub, skip_blocks=skip_blocks, profile=sub_profile)
                        cd_sub = None
                        if mode == "batched_shallow_cfg":
                            cd_sub = self._prep_core_delta(
                                dit_plan, feed_sub, b_sub, sub_padded,
                                groups=[dit_plan["groups"][gi] for gi, _, _ in run_groups],
                            )
                            if cd_sub is None:
                                mode = dit_plan["cfg_kind"]
                        batched_cfg = (mode, run_groups, synth_groups, b_sub, sub_profile, feed_sub, cd_sub)
                    elif mode == "batched_shallow_cfg" and dit_plan.get("shallow_fallback"):
                        try_shallow = True
            if try_shallow and self.model.shallow_loaded:
                feed_s = self._build_feed(x, timesteps, context, y, b, h, w, padded, repeats, extra_conds, skip_blocks=skip_blocks, profile=profile)
                cd = self._prep_core_delta(dit_plan, feed_s, b, padded)
                if cd is not None:
                    dit_shallow_run = (feed_s, cd)
        if dit_shallow_run is not None and self.dit_speed is not None:
            feed_s, cd_s = dit_shallow_run
            out_raw = self._infer_with_room({**feed_s, "core_delta": cd_s}, profile, stream, vol=b * h * w, dit_shallow=True)
            if out_raw is not None and self.dit_speed is not None:
                out_s = self._unpack(out_raw[:b], h, w, b)
                with self._speed_hacks():
                    res = self._try_dit_out(engine_key, out_s, "shallow", b, h, w, ctx_len, x.dtype, orig_spatial)
                    if res is not None:
                        for slc, bkey, _, _ in dit_plan["groups"]:
                            self.dit_speed.note_shallow_group(bkey, x[slc], out_s[slc])
                        return res, None, None
            return None, None, None
        if batched_cfg is not None and self.dit_speed is not None:
            mode, run_groups, synth_groups, b_sub, sub_profile, feed_sub, cd_sub = batched_cfg
            is_shallow_sub = mode == "batched_shallow_cfg" and cd_sub is not None
            cfg_kind = dit_plan.get("cfg_kind", mode) if is_shallow_sub else mode
            sub_core = [] if (not is_shallow_sub and self.dit_speed.core_max_consec > 0) else None
            if is_shallow_sub:
                out_raw = self._infer_with_room({**feed_sub, "core_delta": cd_sub}, sub_profile, stream, vol=b_sub * h * w, dit_shallow=True)
                if out_raw is None or self.dit_speed is None:
                    return None, None, None
                out_sub = self._unpack(out_raw[:b_sub], h, w, b_sub)
            else:
                out_sub = self._unpack(self._infer_with_room(feed_sub, sub_profile, stream, vol=b_sub * h * w, capture_core=sub_core)[:b_sub], h, w, b_sub)
                self._check_finite(engine_key, out_sub)
            with self._speed_hacks():
                assembled, off, cond_out = [None] * len(dit_plan["groups"]), 0, None
                cd_full = sub_core[0] if sub_core else None
                for gi, slc, bkey in run_groups:
                    n_rows = slc.stop - slc.start
                    o_slc = out_sub[off : off + n_rows]
                    cd_slc = cd_full[off : off + n_rows] if cd_full is not None else None
                    off += n_rows
                    assembled[gi] = o_slc.to(x.dtype)
                    cond_out = o_slc
                    if is_shallow_sub:
                        self.dit_speed.note_shallow_group(bkey, x[slc], o_slc)
                    else:
                        self.dit_speed.record_full(
                            bkey, x[slc], dit_sigma[slc], o_slc, context[slc], dit_plan["u"],
                            skip_blocks=skip_blocks, core_delta=cd_slc,
                        )
                if cfg_kind == "batched_fastercache" and not self.dit_speed.has_cfg_delta(dit_plan["skey"]):
                    dit_plan = None
                else:
                    for gi in synth_groups:
                        slc_u = dit_plan["groups"][gi][0]
                        assembled[gi] = self.dit_speed.synthesize_uncond(
                            dit_plan["skey"], cfg_kind, cond_out, x.dtype, sigma_slice=dit_sigma[slc_u], u_now=dit_plan["u"],
                        )
                    res = self._try_dit_out(engine_key, torch.cat(assembled, dim=0), mode, b, h, w, ctx_len, x.dtype, orig_spatial)
                    if res is not None:
                        return res, None, None
                    dit_plan = None
        return None, dit_plan, dit_sigma

    def _plan_unet_shallow(self, feed: dict, b: int, cond_or_uncond, prompt_ids: tuple, control):
        if self.bcv_owns:
            return None
        if control is not None and self.schedule is not None:
            self.schedule.deep.clear()
            self.schedule.full_calls += 1
            return None
        if not (self.schedule is not None and self.tracker is not None and not self.schedule.idle and self.model.shallow_loaded):
            return None
        if self.schedule.done:
            self.schedule.full_calls += 1
            return None
        hack = None
        planned_shallow = False
        with self._speed_hacks():
            prompt = feeds.deep_prompt(self.arch, feed)
            ecc = getattr(self.patcher, "extra_concat_condition", None)
            ecc_sig = (id(ecc), tuple(ecc.shape), common.tensor_version(ecc)) if isinstance(ecc, torch.Tensor) else None
            key = (tuple(feed["sample"].shape), tuple(cond_or_uncond or ()), tuple(prompt[0].shape), prompt_ids, ecc_sig)
            slot, deep, origin, stale, kind = self.schedule.call(key)
            planned_shallow = deep is not None
            entry = self.tracker.call(feed["sample"], b)
            if kind is not None and (not self.tracker.valid(stale[1]) or (entry is not None and not self.tracker.anchored(entry, stale[1]))):
                stale = kind = None
            if deep is not None and not (self.tracker.safe(entry, origin) and (entry is not None or self.schedule.step_known())):
                probe = (
                    entry is not None
                    and self.tracker.valid(origin)
                    and self.tracker.anchored(entry, origin)
                    and self.schedule.can_probe()
                    and self.tracker.probe(self.schedule.index)
                )
                stale, kind = ((deep, origin), "retry") if probe else (None, None)
                deep = origin = None
                planned_shallow = False
                self.schedule.ran_full()
            if deep is not None and not self.schedule.compare(slot, key, prompt):
                deep = origin = None
                planned_shallow = False
                self.schedule.ran_full()
            hack = [slot, key, deep, origin, stale, kind, entry, cond_or_uncond, b]
        if hack is None and planned_shallow and self.started is not None:
            self.started.ran_full()
        return hack

    def _record_dit_full(self, dit_plan, x, dit_sigma, out, context, skip_blocks: tuple, core_delta=None):
        if dit_plan is None or self.dit_speed is None:
            return
        with self._speed_hacks():
            b1to1 = bool(dit_plan.get("batched_1to1", False))
            same_lat = bool(dit_plan.get("same_latent", b1to1))
            w_ref = x[dit_plan["groups"][0][0]] if (b1to1 and dit_plan["groups"]) else None
            for slc, bkey, _, _ in dit_plan["groups"]:
                self.dit_speed.record_full(
                    bkey, x[slc], dit_sigma[slc], out[slc], context[slc], dit_plan["u"],
                    same_latent=same_lat, batched=b1to1, wiener_x_ref=w_ref, skip_blocks=skip_blocks,
                    core_delta=core_delta[slc] if core_delta is not None else None,
                )
            self.dit_speed.note_counts("full")

    def _apply_bcv_shslg(
        self, out, deep, feed, x, timesteps, context, y, b: int, h: int, w: int, ctx_len: int,
        record, profile: int, padded: int, cond_or_uncond, stream, engine_key,
    ):
        tags = tuple(cond_or_uncond) if isinstance(cond_or_uncond, (list, tuple)) else ()
        # Split-anchor uncond second call: add stashed cond delta so anchor dd stays unpolluted and CFG stays 1x.
        if tags == (1,):
            stash = self._shslg_stash
            self._shslg_stash = None
            if stash is not None and stash[0] == tuple(x.shape) and stash[1] == self._eval_id:
                return out[:b].float() + stash[2]
            self._shslg_skip_eval = self._eval_id
            return out

        batched_pair = len(tags) == 2 and set(tags) == {0, 1} and b % 2 == 0
        if not batched_pair and tags != (0,):
            return out
        if tags == (0,) and self._shslg_skip_eval == self._eval_id:
            return out

        weight = self._bcv_shslg_w
        if weight <= 0.0 or deep is None or not self.model.shallow_loaded or self._bcv_shslg_disabled:
            return out

        def _blur(d: torch.Tensor) -> torch.Tensor:
            df = d.float()
            bl = torch.nn.functional.avg_pool2d(df, kernel_size=3, stride=1, padding=1, count_include_pad=False)
            return torch.lerp(df, bl, bcv.SHSLG_BLUR_ALPHA).to(d.dtype)

        try:
            if self._shslg_tables is None or self._shslg_tables.device != self.model.load_device:
                self._shslg_tables = fresh.tables(compat.model_sampling(self.patcher.model), self.model.load_device)
                self._shslg_consts.clear()
            sh_feed, sh_profile, out_c_slc = feed, profile, slice(0, b)
            sh_c_slc, deep_in = slice(0, b), deep
            if batched_pair:
                n_img = b // 2
                c_idx, u_idx = tags.index(0), tags.index(1)
                slc_c = slice(c_idx * n_img, (c_idx + 1) * n_img)
                slc_u = slice(u_idx * n_img, (u_idx + 1) * n_img)
                out_c_slc = slc_c
                sub_choice = profiles.select(
                    record.profile_shapes, n_img, h, w, ctx_len, allow_context_repeat=self.arch.allow_context_repeat,
                )
                if sub_choice is not None and sub_choice[1] < padded:
                    sub_profile, sub_padded, sub_repeats = sub_choice
                    t_flat = timesteps.reshape(-1)
                    t_sub = (t_flat if t_flat.shape[0] == b else t_flat.expand(b))[slc_c]
                    ctx_sub = (context if context.shape[0] == b else context.expand(b, *context.shape[1:]))[slc_c]
                    y_sub = None if y is None else (y if y.shape[0] == b else y.expand(b, *y.shape[1:]))[slc_c]
                    sh_feed = self._feeds.build(self.model, x[slc_c], t_sub, ctx_sub, y_sub, n_img, h, w, sub_padded, sub_repeats, None, profile=sub_profile)
                    d_sub = deep[slc_c]
                    if sub_padded > n_img:
                        d_sub = torch.cat([d_sub, d_sub[-1:].expand(sub_padded - n_img, *d_sub.shape[1:])], dim=0)
                    deep_in, sh_profile, sh_c_slc = d_sub, sub_profile, slice(0, n_img)
                else:
                    sh_c_slc = slc_c
            sh_in = {
                **sh_feed,
                "deep": _blur(deep_in),
                **fresh.untracked_inputs(self._shslg_tables, self.module.out_channels, sh_feed["sample"], self._shslg_consts),
            }
            failures = gpu.failures()
            try:
                out_sh = self.model.shallow.infer(sh_in, sh_profile, stream)["latent"]
            except Exception as e:
                if isinstance(e, torch.cuda.OutOfMemoryError) or trt_model.is_oom(e, failures):
                    common.clear_traceback(e)
                    _drop_shallow_for_vram(self.model, self)
                    self._disable_bcv_shslg()
                    logger.info("Disabled UNet ShSLG HF for the rest of this pass due to VRAM pressure.")
                    return out
                raise
            sh_key = (engine_key, "bcv_shslg")
            if sh_key not in self.shallow_checked:
                self.shallow_checked.add(sh_key)
                if not torch.isfinite(out_sh).all():
                    self._disable_bcv_shslg()
                    logger.warning("Disabled UNet ShSLG HF for this pass (shallow engine produced NaN/Inf).")
                    return out
            delta = weight * dit_math.highpass_fft(out[out_c_slc].float() - out_sh[sh_c_slc].float(), cutoff=bcv.SHSLG_CUTOFF)
            self._bcv_shslg_calls += 1
            if batched_pair:
                # Add identical cond delta to both cond and uncond rows: keeps dd = D_c - D_u unpolluted and CFG at exact 1x w.
                out_mod = out[:b].float().clone()
                out_mod[slc_c] += delta
                out_mod[slc_u] += delta
                return out_mod
            self._shslg_stash = (tuple(x.shape), self._eval_id, delta)
            return out[:b].float() + delta
        except Exception as e:
            self._disable_bcv_shslg()
            notify(f"UNet ShSLG HF failed ({e}), so the rest of this pass runs without it.", unexpected(e))
            return out

    def run(self, x, timesteps, context, y, cond_or_uncond=None, extra_conds=None, skip_blocks: tuple = (), prompt_ids: tuple = ()):
        self._sync_scheduled_loras()
        if not isinstance(context, torch.Tensor):
            self.fall_back("The model was given no prompt conditioning")
        x, context, orig_spatial = self._feeds.pad_dit_input(x, context)
        spec = self._dit_spec
        b, c, h, w = self.arch.spatial(x.shape)
        if not isinstance(timesteps, torch.Tensor) or timesteps.numel() not in (1, b):
            self.fall_back(f"The model was given timesteps of shape {tuple(timesteps.shape) if isinstance(timesteps, torch.Tensor) else type(timesteps).__name__}, which doesn't match batch size {b}")
        exp_ctx_ndim = spec.context_ndim if spec is not None else 3
        if c != self.channels or context.ndim != exp_ctx_ndim or context.shape[0] not in (1, b) or context.shape[-1] != self.context_dim or tuple(context.shape[2:-1]) != self.arch.context_extra:
            self.fall_back(f"The model was given {c} input channels and {tuple(context.shape)}-shaped prompts, but the engine takes {self.channels} channels and {(*self.arch.context_extra, self.context_dim)}-wide prompts")
        if self.takes_y and (not isinstance(y, torch.Tensor) or y.ndim != 2 or y.shape[0] not in (1, b) or y.shape[1] != self.arch.adm_channels):
            self.fall_back(f"The model was given a conditioning vector of shape {tuple(y.shape) if isinstance(y, torch.Tensor) else None}, which doesn't match the engine's ({b}, {self.arch.adm_channels})")
        ctx_len = context.shape[1]
        refs = (extra_conds or {}).get("ref_latents") or ()
        edit_kw = self._edit_dims(h, w, refs)
        cur_shape = (b, h, w, ctx_len)
        if self._deferred:
            xb, _, xh, xw = self.arch.spatial(self._x_shape)
            cand = self.arch.latent_shape(max(b, xb * 2), h, w, c) if (h, w) == (xh, xw) else tuple(x.shape)
            sb, _, sh, sw = self.arch.spatial(self.shape)
            cb, _, ch, cw = self.arch.spatial(cand)
            if not self._deferred_seen or cb * ch * cw >= sb * sh * sw:
                self.shape = cand
                self._deferred_seen = True
        resumed_choice = self._maybe_resume_torch_mode(x, b, h, w, ctx_len, cur_shape, edit_kw) if self._torch_mode else None
        if self._eval_id != self._cur_eval_id:
            self._cur_eval_id, self._cur_eval_shapes = self._eval_id, []
        if cur_shape not in self._cur_eval_shapes:
            self._cur_eval_shapes.append(cur_shape)
        record, profile, padded, repeats = self._select_and_load(x, b, h, w, ctx_len, cur_shape, edit_kw, refs, resumed_choice)
        if len(self._cur_eval_shapes) >= 2 and len({(sh, sw) for _, sh, sw, _ in self._cur_eval_shapes}) >= 2:
            loaded_keys = {r.key for r, _ in self.slots if (m := trt_model.get_model(r.key)) is not None and m.loaded}
            if len(loaded_keys) == 1 and (joint := self._joint_record(self._cur_eval_shapes)) is not None and joint.key in loaded_keys:
                self._lock = joint.key
            elif self._lock is not None and (len(loaded_keys) != 1 or self._lock not in loaded_keys):
                self._lock = None

        if self.arch.kind == "moss_image" and refs:
            try:
                extra_conds = self._feeds.prepare_moss_ref_kv(
                    self.weights, extra_conds, self.model.load_device, self.model.model_dtype(),
                    lora_transitioned=self._lora_transitioned or bool(self._sched_lora_handles),
                )
            except Exception as e:
                self.fall_back(f"Couldn't encode MOSS reference images ({e})", unexpected(e))

        stream = torch.cuda.current_stream(self.model.load_device).cuda_stream
        engine_key = self.model.record.key
        vol = b * h * w

        dit_ctx = context if (self.dit_speed is None or context.shape[0] == b) else context.expand(b, *context.shape[1:])
        early, dit_plan, dit_sigma = self._run_dit_speed(
            x, timesteps, dit_ctx, y, b, h, w, profile, padded, repeats, ctx_len,
            edit_kw, refs, extra_conds, cond_or_uncond, skip_blocks, prompt_ids,
            record, stream, engine_key, orig_spatial,
        )
        if early is not None:
            self._note_trt_call()
            return early

        control = (extra_conds or {}).get("control") if not self.arch.is_dit else None
        feed = self._build_feed(x, timesteps, context, y, b, h, w, padded, repeats, extra_conds, skip_blocks=skip_blocks, profile=profile)
        hack = self._plan_unet_shallow(feed, b, cond_or_uncond, prompt_ids, control)
        capture_core = [] if (dit_plan is not None and self.dit_speed is not None and self.dit_speed.core_max_consec > 0) else None
        is_split_uncond = tuple(cond_or_uncond) == (1,) if isinstance(cond_or_uncond, (list, tuple)) else False
        want_shslg = (
            self.bcv_owns
            and not self.arch.is_dit
            and self._bcv_shslg_w > 0.0
            and control is None
            and not self._bcv_shslg_disabled
            and (self.model.shallow_loaded or (is_split_uncond and self._shslg_stash is not None))
        )
        capture_deep = [] if (want_shslg and self.model.shallow_loaded and not is_split_uncond) else None

        out = self._unpack(self._infer_with_room(feed, profile, stream, hack, vol=vol, capture_core=capture_core, capture_deep=capture_deep), h, w, b)
        shallow = bool(hack) and hack[2] is not None and self.schedule is not None
        if not shallow:
            self._check_finite(engine_key, out)
        if shallow and engine_key not in self.shallow_checked:
            self.shallow_checked.add(engine_key)
            if not torch.isfinite(out).all():
                if self.started is not None:
                    self.started.ran_full()
                self.drop_speed_hacks("Speed Hacks produced NaN/Inf values")
                out = self._unpack(self._infer_with_room(feed, profile, stream, vol=vol), h, w, b)
                self._check_finite(engine_key, out)
        if want_shslg:
            out = self._apply_bcv_shslg(
                out, capture_deep[0] if capture_deep else None, feed, x, timesteps, context, y,
                b, h, w, ctx_len, record, profile, padded, cond_or_uncond, stream, engine_key,
            )
        self._record_dit_full(dit_plan, x, dit_sigma, out, dit_ctx, skip_blocks, core_delta=capture_core[0] if capture_core else None)
        self._touch_anchor(engine_key, b, h, w, ctx_len)
        self._note_trt_call()
        return self._finish(out, b, x.dtype, orig_spatial)

    def _note_trt_call(self):
        self._calls_trt += 1
        prec = self.model.record.precision if self.model is not None else ""
        if self._diag_entry is not None:
            diagnostics.update_pass_diag(
                self._diag_entry,
                calls_trt=self._calls_trt,
                backend="mixed" if self._calls_torch > 0 else "tensorrt",
                precision=prec or self._diag_entry.get("precision", ""),
                engine=(self.model.name if self.model is not None else self._diag_entry.get("engine", "")),
            )
        if not self._infotext_noted:
            self._infotext_noted = True
            # Start as Automatic; Pass.end() upgrades infotext to Speed Hacks via note_speed_hacks() only when hacks actually fire.
            diagnostics.write_infotext_pass(mode=diagnostics.AUTOMATIC, precision=prec)

    def _infer_with_room(self, feed, profile, stream, hack=None, vol: int = 0, *, capture_core: list = None, capture_deep: list = None, dit_shallow: bool = False):
        try:
            return self._infer(feed, profile, stream, hack, capture_core=capture_core, capture_deep=capture_deep, dit_shallow=dit_shallow)
        except torch.cuda.OutOfMemoryError as e:
            common.clear_traceback(e)
            dev = self.model.load_device
            before_free = common.free(dev)
            self.model.engine.release_activations()
            unloaded_torch = self._drop_coexist_torch()
            active_other = self._recent_models(exclude=self.model)
            if active_other:
                with self._hold_only(self.model, self.patcher, *self._cnet_models, *active_other):
                    freed = common.free_all(dev, trt_model.loaded_entries(self.model, self.patcher, *self._cnet_models, *active_other), soft=True)
                if unloaded_torch or freed or common.free(dev) > before_free:
                    try:
                        return self._infer(feed, profile, stream, hack, retry=False, capture_core=capture_core, capture_deep=capture_deep, dit_shallow=dit_shallow)
                    except torch.cuda.OutOfMemoryError as e1:
                        common.clear_traceback(e1)
                        self.model.engine.release_activations()
            active_before = {m.record.key: m for m in active_other if m.loaded}
            with self._hold_only(self.model, self.patcher, *self._cnet_models):
                common.free_all(dev, trt_model.loaded_entries(self.model, self.patcher, *self._cnet_models), soft=True)
            evicted = [k for k, m in active_before.items() if not m.loaded]
            if evicted and self._anchor is not None and (self._eval_id - self._last_anchor_eval) <= 2:
                self._note_evictions(evicted, self.model.record, vol)
            try:
                return self._infer(feed, profile, stream, hack, retry=True, capture_core=capture_core, capture_deep=capture_deep, dit_shallow=dit_shallow)
            except torch.cuda.OutOfMemoryError as e:
                common.clear_traceback(e)
                if dit_shallow:
                    if self.model is not None and self.model.shallow_loaded:
                        _drop_shallow_for_vram(self.model, self)
                    self.drop_speed_hacks("Speed Hacks ran out of VRAM")
                    return None
                if hack:
                    hack.clear()
                if self.model is not None and self.model.shallow_loaded:
                    self.model.engine.release_activations()
                    _drop_shallow_for_vram(self.model, self)
                    if self.bcv_owns:
                        self._disable_bcv_shslg()
                        logger.info("Disabled UNet ShSLG HF for the rest of this pass due to VRAM pressure.")
                    elif self.schedule is not None:
                        self.drop_speed_hacks("Speed Hacks ran out of VRAM")
                    try:
                        return self._infer(feed, profile, stream, None, retry=True, capture_core=None)
                    except torch.cuda.OutOfMemoryError as e2:
                        common.clear_traceback(e2)
                self.fall_back("The engine ran out of VRAM")

    def _infer(self, feed, profile, stream, hack=None, retry: bool = False, *, capture_core: list = None, capture_deep: list = None, dit_shallow: bool = False):
        from ..engine import runner as engine_mod

        if dit_shallow:
            with self._speed_hacks(rethrow_oom=True):
                return self.model.shallow.infer(feed, profile, stream)["latent"]
            return None

        slot, key, deep, origin, stale, kind, entry, cond_or_uncond, b = hack or (None,) * 9
        engine_mod.LOGGER.clear()
        failures = gpu.failures()
        try:
            if deep is not None and self.schedule is not None:
                with self._speed_hacks(rethrow_oom=not retry):
                    outputs = self.model.shallow.infer({**feed, "deep": deep, **self.tracker.inputs(entry, origin, feed["sample"])}, profile, stream)
                    if entry is not None:
                        self.tracker.after_shallow(entry, outputs, origin)
                        self.tracker.after_call(entry, outputs["latent"][:b], cond_or_uncond)
                    return outputs["latent"]
                if self.started is not None:
                    self.started.ran_full()
                deep = stale = entry = None
                if hack is not None:
                    hack.clear()
                if retry:
                    self.model.engine.release_activations()
                    if self.model.shallow_loaded:
                        _drop_shallow_for_vram(self.model, self)
                    else:
                        common.mm().soft_empty_cache(force=True)
            engine_mod.LOGGER.clear()
            failures = gpu.failures()
            outputs = self.model.engine.infer(feed, profile, stream)
            out = outputs["latent"]
            if capture_core is not None and "core_delta" in outputs:
                capture_core.clear()
                capture_core.append(outputs["core_delta"])
            if capture_deep is not None and "deep" in outputs:
                capture_deep.clear()
                capture_deep.append(outputs["deep"])
            if slot is not None and "deep" in outputs and self.schedule is not None:
                with self._speed_hacks():
                    self.schedule.keep(slot, key, outputs["deep"], feeds.deep_prompt(self.arch, feed))
                    if kind is not None and entry is not None:
                        inputs = {**feed, "deep": stale[0], **self.tracker.inputs(entry, stale[1], feed["sample"])}
                        shallow = self.model.shallow.infer(inputs, profile, stream)
                        self.tracker.status(shallow)
                        if kind == "check":
                            self.tracker.add_check(entry, out[:b], shallow["latent"][:b], self.schedule.index - stale[1])
                        elif kind == "probe":
                            self.schedule.mark_probed()
                    if entry is not None:
                        self.tracker.after_call(entry, out[:b], cond_or_uncond)
            return out
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as e:
            if trt_model.is_oom(e, failures):
                raise torch.cuda.OutOfMemoryError(str(e)) from None
            self.fall_back(f"The engine failed ({e})", unexpected(e))
