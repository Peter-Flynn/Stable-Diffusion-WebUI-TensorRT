# Sampling-pass orchestration (Pass), VRAM activation sizing/preflight checks, and PyTorch side-call routing.
import contextlib
import inspect
import math

import torch

from . import arch as arch_mod
from . import common, compat, diagnostics, dit, dit_specs, dit_speed, fresh, gpu, guards, profiles, quant, refits, speed, store, torch_fallback, trt_model, working
from .common import logger, notify
from .trt_model import DoesNotFit, TrtModel
from .weights import EffectiveWeights


class Fallback(Exception):
    pass


class _CallTorch(Exception):
    # Raised by Pass.run to run a call on PyTorch (either side-by-side with a resident engine or while paused in _torch_mode).
    pass


def sizes(x, arch) -> str:
    b, _, h, w = arch.spatial(x.shape)
    ds = arch.downscale
    return f"{w * ds}x{h * ds}" + (f", batch size {b}" if b > 1 else "")


def unexpected(error):  # the error, for its traceback, unless a RuntimeError: those messages are complete on their own
    return None if isinstance(error, RuntimeError) else error


def took_key(model: TrtModel, x, unet_batch: int = None, *, has_control: bool = False) -> tuple:
    arch = model.record.arch
    shape = x.shape if hasattr(x, "shape") else x
    b, _, h, w = arch.spatial(shape)
    h, w = guards.padded_hw(arch, h, w)
    refs = guards.get_edit_context()[0] if arch.is_dit else ()
    found = call_shapes(model, shape, unet_batch=unet_batch, refs=refs)
    batch = found[1]["sample"][0] if found is not None else (unet_batch if unet_batch is not None else 2 * b)
    if refs:
        area = sum(
            (max(1, int(r.shape[2])) if (arch.kind == "anima" and r.ndim == 5) else 1) * int(r.shape[-2]) * int(r.shape[-1])
            for r in refs
        )
        return (batch, h, w, area)
    if has_control and not arch.is_dit:
        return (batch, h, w, "ctrl")
    return (batch, h, w)


def call_bytes_for(arch, patcher, batch: int, h: int, w: int, precision=None) -> int:
    kw = {"precision": precision} if precision is not None else {}
    return working.call_bytes(arch, patcher, batch, w * arch.downscale, h * arch.downscale, **kw)


def call_vram(model: TrtModel, patcher, x, unet_batch: int = None, *, with_took: bool = True) -> int:
    arch = model.record.arch
    has_ctrl = not arch.is_dit and getattr(patcher, "controlnet_linked_list", None) is not None
    key = took_key(model, x, unet_batch=unet_batch, has_control=has_ctrl)
    cb = call_bytes_for(arch, patcher, *key[:3], model.record.precision)
    if len(key) > 3 and isinstance(key[3], int) and key[1] * key[2] > 0:
        cb = int(cb * (key[1] * key[2] + key[3]) / (key[1] * key[2]))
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
    rep = arch.allow_context_repeat
    spec = dit_specs.spec_for(arch.kind) if arch.is_dit else None
    if refs is None:
        refs = guards.get_edit_context()[0] if arch.is_dit else ()
    edit_kw = dit_specs.edit_dims(spec, h, w, refs) if (spec is not None and spec.edit_mode) else {}
    if unet_batch is not None:
        choice = profiles.select(held, unet_batch, h, w, None, allow_context_repeat=rep, **edit_kw)
    else:
        choice = (
            profiles.select(held, 2 * b, h, w, None, allow_context_repeat=rep, **edit_kw)
            or profiles.select(held, b, h, w, None, allow_context_repeat=rep, **edit_kw)
        )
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
    if has_control:
        io_total = sum(io.values())
    else:
        ctrl_io = [v for k, v in io.items() if k.startswith("ctrl_")]
        io_total = sum(v for k, v in io.items() if not k.startswith("ctrl_")) + max(ctrl_io, default=0)
    total = act + io_total
    if cache is not None:
        if len(cache) >= 32:
            cache.clear()
        cache[key] = total
    return total


def fits(model: TrtModel, p: "Pass", x, unet_batch: int = None):
    arch = model.record.arch
    calls = call_vram(model, p.patcher, x, unet_batch=unet_batch) + extra_call_vram(arch, p.patcher, p.module, model.model_dtype())
    held = model.loaded_size()
    load_need = trt_model.load_bytes(model, p._wants_shallow(model), p.weights)
    engine = held + load_need
    need = held + common.padded(load_need + calls)  # margin only on what isn't in VRAM yet
    room = trt_model.obtainable(model.load_device, keep=[model, *p._cnet_models], at_least=need - held) + held
    logger.info(
        f"The {model.name} at {sizes(x, arch)} needs {common.gib(need)} of VRAM ({common.gib(engine)} for the engine, {common.gib(calls)} "
        f"to run it, {common.gib(need - engine - calls)} margin); {common.gib(room)} can be freed."
    )
    if need > room:
        raise DoesNotFit(f"it needs {common.gib(need)} of VRAM at {sizes(x, arch)}, and at most {common.gib(room)} can be freed")


def make_room_for_activations(model: TrtModel, patcher, x, unet_batch: int = None):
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
    free = trt_model.make_room_evicting(need, model.load_device, trt_model.loaded_entries(model, patcher, *cnet_models))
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
        diagnostics.new_pass_diag(arch, x, backend="pytorch", fallback_stage="preflight", fallback_category=category, fallback_reason=why)
        diagnostics.write_infotext_pass(mode="PyTorch fallback", fallback=why)
        return None, False

    records = []
    prec_note = ""
    if arch is not None:
        records, saved, prec, _ = store.resolve_runtime_engines(arch, patcher, precision_override=diagnostics.precision_override())
        if not records and saved != quant.AUTO:
            prec_note = f" ({quant.LABELS.get(prec, prec)})"
    if not records:  # with "Automatic" that's normal (e.g. a refiner of another architecture), so no warning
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
    if hacks and (blocked := guards.hacks_blocked_reason(arch, patcher, x)):
        logger.debug(f"Disabled TensorRT Speed Hacks while {blocked} is active.")
        hacks = False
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
        if p._torch_partial:
            if not p._torch_mode:
                p._no_coexist = True
            p._unload_torch_weights()
            try:
                return _done(call())
            except torch.cuda.OutOfMemoryError as e2:
                common.clear_traceback(e2)
        with contextlib.suppress(Fallback):
            p.fall_back("Running a side call on PyTorch ran out of VRAM")
    return None


class Pass(torch_fallback.TorchFallbackMixin):
    _ctrl_slots = ()
    _ctrl_zero_slab = None
    _cnet_models = ()

    def __init__(self, records: list, patcher, x, hacks: bool = False):
        self.patcher = patcher
        model = patcher.model
        arch = records[0].arch
        self.arch = arch
        self.arch_id = arch.id
        self.schedule = self.tracker = self.dit_speed = None
        self._rope_cache = {}
        self._select_cache = {}
        self._ctx_rep_cache = None
        self._moss_ref_kv_cache = None
        self._apply_sigma = None
        if hacks and (blocked := guards.hacks_blocked_reason(arch, patcher, x)):
            logger.debug(f"Disabled TensorRT Speed Hacks while {blocked} is active.")
            hacks = False
        if hacks:
            try:
                if arch.is_dit:
                    if dit_specs.out_channels(model.diffusion_model, arch) == arch.in_channels:
                        self.dit_speed = dit_speed.DiTSchedule(compat.model_sampling(model), *diagnostics.speed_settings())
                    else:
                        logger.debug(f"Disabled TensorRT Speed Hacks for {arch.name} (in_channels != out_channels).")
                        hacks = False
                else:
                    self.tracker = fresh.Tracker(compat.model_sampling(model), common.device(), model.diffusion_model.out_channels)
                    self.schedule = speed.Schedule(*diagnostics.speed_settings())
            except Exception as e:
                notify(f"Speed Hacks failed ({e}), so this pass runs without them.", e)
                self.tracker = self.schedule = self.dit_speed = None
                hacks = False
        self.slots = store.slots(records)
        self.model = None
        self.weights = EffectiveWeights(patcher)
        self._sched_lora_handles = compat.scheduled_lora_handles(patcher)
        self._sched_lora_strengths = tuple(float(e[0]) for e in self._sched_lora_handles) if self._sched_lora_handles else ()
        self._lora_synced = set()
        self._lora_transitioned = False
        self.module = patcher.model.diffusion_model
        self.shapes, self.takes_y = [r.profile_shapes[j] for r, j in self.slots], bool(arch.adm_channels)
        self.takes_guidance = bool(getattr(arch, "has_guidance", False))
        self._dit_spec = dit_specs.spec_for(arch.kind) if arch.is_dit else None
        self.skip_count = records[0].skip_count if (self._dit_spec is not None and self._dit_spec.skip_blocks) else 0
        self._skip_masks = {}
        self._ctrl_slots = records[0].ctrl_slots if not arch.is_dit else ()
        self._ctrl_supported_in = frozenset(idx for _, kind, idx, _, _ in self._ctrl_slots if kind == "input")
        self._ctrl_supported_out = frozenset(idx for _, kind, idx, _, _ in self._ctrl_slots if kind == "output")
        self._ctrl_has_mid = any(kind == "middle" for _, kind, _, _, _ in self._ctrl_slots)
        self._ctrl_zero_slab = None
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
        if not options.get("tiled_diffusion"):
            self._hint_batching()
        self.started = self.dit_speed if arch.is_dit else self.schedule  # for end()'s report once Speed Hacks turn off mid-pass
        self._watching = False
        if hacks:
            self._watch_apply_model(model)

    def _need_for(self, model: TrtModel, want_shallow: bool, call_shape: tuple = None, min_calls: int = 0) -> int:
        load_need = trt_model.load_bytes(model, want_shallow, self.weights)
        arch = model.record.arch
        has_ctrl = not arch.is_dit and getattr(self.patcher, "controlnet_linked_list", None) is not None
        if call_shape is not None:
            cb = call_bytes_for(arch, self.patcher, *call_shape, model.record.precision)
            tkey = (*call_shape, "ctrl") if has_ctrl else call_shape
            calls = max(cb, model.took.get(tkey, 0))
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
        cur_key = self.model.record.key if (self.model is not None and self.model.loaded) else None
        ekw = edit_kw if edit_kw is not None else self._edit_dims(h, w)
        ekey = tuple(sorted(ekw.items())) if ekw else ()
        ckey = (b, h, w, context, cur_key, ekey)
        hit = self._select_cache.get(ckey)
        if hit is not None:
            return hit
        allow = self.arch.allow_context_repeat
        choice = profiles.select(self.shapes, b, h, w, context, prefer=self.preferred(), allow_context_repeat=allow, **ekw)
        if choice is None or cur_key is None or self.slots[choice[0]][0].key == cur_key:
            if choice is not None and cur_key is not None and len(self._select_cache) < 32:
                self._select_cache[ckey] = choice
            return choice
        # Prefer another engine already resident in VRAM over loading an unloaded one from RAM or disk.
        loaded = {i for i, (r, _) in enumerate(self.slots) if (m := trt_model._models.get(r.key)) is not None and m.loaded}
        if loaded:
            alt = profiles.select(self.shapes, b, h, w, context, prefer=loaded, allow_context_repeat=allow, **ekw)
            if alt is not None and alt[0] in loaded:
                return alt
        return choice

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
        pref = {k for k, i in enumerate(valid) if (m := trt_model._models.get(self.slots[i][0].key)) is not None and m.loaded}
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
                (m for m in trt_model._models.values() if m.loaded and m.record.key in slot_keys and self._covers_anchor(m.record)),
                self.model,
            )
        return call_vram(anchor_model, self.patcher, self.arch.latent_shape(ab, ah, aw, self.channels), unet_batch=ab)

    def _would_evict_current(self, target: TrtModel, want_shallow: bool, call_shape: tuple) -> bool:
        if target.record.key in self._evicts_anchor:
            return True
        need = self._need_for(target, want_shallow, call_shape, min_calls=self._anchor_act_bytes())
        active = {k for k, ev in self._engine_eval.items() if (self._eval_id - ev) <= 2} | {self.model.record.key}
        other_engines = sum(
            other.loaded_size() for other in trt_model._models.values()
            if other is not target and other.record.key not in active and other.loaded and other.load_device == target.load_device
        )
        act_bytes = trt_model.arena_bytes(self.model)
        avail = trt_model.obtainable(target.load_device, keep=[target, *self._cnet_models], engines=False, at_least=need - other_engines - act_bytes) + other_engines + act_bytes
        return avail < need

    def _torch_act_bytes(self, shape: tuple) -> int:
        sb, sh, sw, _ = shape
        est = call_bytes_for(self.arch, self.patcher, sb, sh, sw, self.model.record.precision if self.model is not None else None)
        full_shape = list(self.arch.latent_shape(sb, sh, sw, self.channels))
        with contextlib.suppress(Exception):
            model = self.patcher.model
            fn = getattr(type(model), "memory_required", None)
            if callable(fn):
                pt = fn(model, full_shape)
            else:
                saved = model.__dict__.pop("memory_required", torch_fallback._MISSING)
                try:
                    pt = self.patcher.memory_required(full_shape)
                finally:
                    if saved is not torch_fallback._MISSING:
                        model.__dict__["memory_required"] = saved
            if pt and pt != float("inf"):
                est = max(est, int(pt))
        return est

    def _can_coexist_torch(self, dev, shape: tuple) -> tuple:
        if self._no_coexist or self.model is None:
            return False, 0, 0
        headroom = max(common.padded(self._anchor_act_bytes()), common.padded(self._torch_act_bytes(shape)), 1024 << 20)
        missing = 0 if self._torch_partial else max(0, self.patcher.model_size() - self.patcher.loaded_size())
        want = headroom + missing
        return trt_model.obtainable(dev, keep=[self.patcher, *self._cnet_models], engines=False, at_least=want) >= want, headroom, missing

    def _ensure_torch_loaded(self, dev, act_room: int, missing: int, keep, *, partial_ok: bool, err_msg: str):
        if not self._torch_partial and missing > 0:
            loading = False
            try:
                had = common.make_room(missing + act_room, dev, keep)
                budget = min(max(0, had - act_room), missing) if partial_ok else missing
                if budget > 0:
                    self._snapshot_torch_cpu()
                    full = budget >= missing
                    loading = True
                    with torch.inference_mode():
                        if full:
                            self._fast_load_torch_unet(dev)
                        # +1 MiB triggers reForge's full_load branch (strict >), avoiding lowvram tail-module loops.
                        loaded = self.patcher.partially_load(dev, extra_memory=missing + (1 << 20) if full else budget)
                    self._torch_partial = loaded > 0
            except BaseException as e:
                if loading:
                    self._rollback_torch_load()
                if not isinstance(e, Exception):
                    raise
                common.clear_traceback(e)
                if not loading:
                    self._unload_torch_weights(force=True)
                logger.debug(f"{err_msg}: {e}")
                self.fall_back(f"{err_msg} ({e})", unexpected(e))
        elif self._torch_partial and common.free(dev, at_least=act_room) < act_room:
            common.make_room(act_room, dev, keep)

    def _call_torch(self, why: str, shape: tuple):
        dev = common.device()
        if self.model is not None and self.model.loaded:
            self.model.engine.release_activations()
        coexist, headroom, missing = self._can_coexist_torch(dev, shape)
        if coexist:
            if not self._torch_logged:
                self._torch_logged = True
                logger.info(f"Running side calls on PyTorch while keeping the {self.model.name} in VRAM ({why}).")
            self._ensure_torch_loaded(
                dev, headroom, missing, trt_model.loaded_entries(self.patcher, *self._cnet_models, engines=True),
                partial_ok=False, err_msg=f"Couldn't run a side call beside the {self.model.name}",
            )
            raise _CallTorch()
        self._enter_torch_mode(why, shape)
        raise _CallTorch()

    def _enter_torch_mode(self, why: str, shape: tuple):
        name = self.model.name if self.model is not None else "engine"
        if not self._torch_logged:
            self._torch_logged = True
            logger.info(f"Pausing the {name} for PyTorch while mixed sizes run ({why}); TensorRT will resume once sizes settle.")
        if self.schedule is not None:
            self.schedule.deep.clear()
            self.schedule._missed.clear()
        if self.dit_speed is not None:
            self.dit_speed.release()
        self._hold(self.patcher, *self._cnet_models)
        for m in list(trt_model._models.values()):
            if m.loaded or m.opened:
                trt_model.unload(m, keep=m.loaded)
        self.model = None
        self._synced.clear()
        self._torch_mode = True
        if self._cur_eval_id != self._eval_id:
            self._cur_eval_id, self._cur_eval_shapes = self._eval_id, []
        if shape not in self._cur_eval_shapes:
            self._cur_eval_shapes.append(shape)
        self._torch_joint_key = None
        self._torch_stable_evals = 0
        dev = common.device()
        missing = max(0, self.patcher.model_size() - self.patcher.loaded_size())
        sb, _, sh, sw = self.arch.spatial(self.shape)
        act_room = common.padded(max(self._torch_act_bytes((sb, sh, sw, 0)), self._torch_act_bytes(shape)))
        self._ensure_torch_loaded(
            dev, act_room, missing, trt_model.loaded_entries(self.patcher, *self._cnet_models),
            partial_ok=True, err_msg=f"Couldn't run PyTorch while {name} was paused",
        )

    def _activate(self, record, x, *, padded: int = None, call_shape: tuple = None, fit: bool = True):
        if fit:
            fits(trt_model.model_for(record), self, x, unet_batch=padded)
        model = self.use(record, call_shape)
        if fit:
            make_room_for_activations(model, self.patcher, x, unet_batch=padded)
        return model

    def _maybe_resume_torch_mode(self, x, b: int, h: int, w: int, ctx_len: int, cur_shape: tuple, edit_kw: dict = None):
        if self._eval_id == self._cur_eval_id:
            if cur_shape not in self._cur_eval_shapes:
                self._cur_eval_shapes.append(cur_shape)
            raise _CallTorch()
        prev_shapes = self._cur_eval_shapes
        self._cur_eval_id, self._cur_eval_shapes = self._eval_id, [cur_shape]
        joint = self._joint_record(prev_shapes)
        if joint is None:
            self._torch_joint_key, self._torch_stable_evals = None, 0
            raise _CallTorch()
        if joint.key == self._torch_joint_key:
            self._torch_stable_evals += 1
        else:
            self._torch_joint_key, self._torch_stable_evals = joint.key, 1
        multi = len({(sh, sw) for _, sh, sw, _ in prev_shapes}) > 1
        if self._remaining_steps is None:
            enough_left = True
        elif multi:
            enough_left = self._remaining_steps >= 5
        elif self._sched is not None:
            enough_left = self._remaining_steps >= 6
        else:
            enough_left = self._remaining_steps * self._evals_per_step >= 16
        if self._torch_resumes < 2 and enough_left and (multi or self._torch_stable_evals >= 2):
            ekw = edit_kw if edit_kw is not None else self._edit_dims(h, w)
            fit_cur = profiles.select(joint.profile_shapes, b, h, w, ctx_len, allow_context_repeat=self.arch.allow_context_repeat, **ekw)
            if fit_cur is not None:
                self._resume_from_torch_mode(joint, x, fit_cur[1])
                slot_idx = next(i for i, (r, j) in enumerate(self.slots) if r.key == joint.key and j == fit_cur[0])
                return (slot_idx, fit_cur[1], fit_cur[2])
            self._torch_joint_key, self._torch_stable_evals = None, 0
        raise _CallTorch()

    def _resume_from_torch_mode(self, record, x, padded: int):
        self._torch_mode = False
        self._torch_joint_key = None
        self._torch_stable_evals = 0
        self._torch_resumes += 1
        self._anchor = None
        self._last_anchor_eval = -1
        self._evicts_anchor.clear()
        self._engine_eval.clear()
        logger.info(f"Resuming TensorRT on the {record.arch.name} {record.label}.")
        _, _, xh, xw = self.arch.spatial(x.shape)
        xh, xw = guards.padded_hw(self.arch, xh, xw)
        try:
            with self.tracker.park() if self.tracker is not None else contextlib.nullcontext():
                self._unload_torch_weights()
                self._activate(record, x, padded=padded, call_shape=(padded, xh, xw))
        except Exception as e:
            trt_model.drop_unloaded(record)
            self.fall_back(f"Couldn't resume the {record.arch.name} {record.label} ({e})", unexpected(e))

    def _wants_shallow(self, model: TrtModel) -> bool:
        return bool(self.schedule is not None and model.hacks is not None and not model.shallow_failed)

    def _sync_model(self, model: TrtModel, *, run_sync: bool = True):
        if run_sync:
            model.sync(keep_act_scales=self._lora_transitioned)
        uuid = getattr(self.patcher, "patches_uuid", None)
        if uuid is not None:
            self._synced[model.record.key] = (uuid, model.shallow_loaded)
        self._lora_synced.add(model.record.key)

    def use(self, record, call_shape=None):
        model = trt_model.model_for(record)
        want_shallow = self._wants_shallow(model)
        freshly_synced = False
        if model is not self.model or not model.loaded:
            was_loaded = model.loaded
            if not was_loaded:
                self._synced.pop(record.key, None)
            self._hold()
            for other in list(trt_model._models.values()):
                if other is not model and other.opened and not other.loaded:
                    trt_model.unload(other, keep=False)
            others = sorted(
                (other for other in trt_model._models.values() if other is not model and other.loaded),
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
                    if need <= 0 or trt_model.obtainable(model.load_device, keep=[model, self.patcher, *self._cnet_models], engines=False, at_least=need) >= need:
                        break
                    trt_model.unload(others.pop(0))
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
            freshly_synced = getattr(model, "_sync_seq", 0) != sync_before
            if was_loaded and not trt_model.is_most_recent(record.key):
                refits.used(record.key)
            self.model = model
            self._hold(model, self.patcher, *self._cnet_models)
        trt_model.mark_used(self.arch_id, record.key)
        uuid = getattr(self.patcher, "patches_uuid", None)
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
            model.want_shallow = True
            try:
                with torch.inference_mode():
                    model.load_shallow(keep_act_scales=self._lora_transitioned)
            except Exception as e:
                notify(f"Couldn't load the Speed Hacks part of the {model.name}, so it runs without Speed Hacks: {e}")
            else:
                if uuid is not None and model.shallow_loaded:
                    self._synced[record.key] = (uuid, True)
        return model

    def preferred(self) -> set:
        if self.model is not None and self.model.loaded:
            key = self.model.record.key
            return {i for i, (r, _) in enumerate(self.slots) if r.key == key}
        key = trt_model.last_used(self.arch_id)
        if key is None:
            return set()
        keys = {key} | {r.key for r, _ in self.slots if (m := trt_model._models.get(r.key)) is not None and m.loaded}
        return {i for i, (r, _) in enumerate(self.slots) if r.key in keys}

    def _hold(self, *models):
        self._keep = trt_model.hold_entry(self._keep, *models)

    def _watch_apply_model(self, model):
        # fresh.Tracker takes x and sigma from apply_model: in FP32, and as the UNet gets them. For DiTs, captures
        # sigma directly for DiTSchedule. A wrapper left by a pass that didn't end is removed first.
        stale = model.__dict__.get("apply_model")
        if hasattr(stale, "_trt_before"):
            self._put_apply_model(model, stale._trt_before)
        before = model.__dict__.get("apply_model")
        original = model.apply_model

        def apply_model(*args, **kwargs):
            prev_sigma = self._apply_sigma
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
        self._watching = True

    @property
    def _sched(self):
        return self.schedule if self.schedule is not None else self.dit_speed

    def _release_speed_hacks(self):
        for obj in (self.schedule, self.tracker, self.dit_speed):
            if obj is not None:
                obj.release()
        self.schedule = self.tracker = self.dit_speed = None

    @contextlib.contextmanager
    def _speed_hacks(self, rethrow_oom: bool = False):
        from . import engine as engine_mod

        # Speed Hacks' own work: an error in it turns them off for the rest of the pass, and the engine keeps running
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

    @staticmethod
    def _put_apply_model(model, value):
        if value is None:
            model.__dict__.pop("apply_model", None)
        else:
            model.apply_model = value

    def _restore(self):
        self.patcher.model.__dict__.pop("memory_required", None)
        if self._watching:
            self._watching = False
            current = self.patcher.model.__dict__.get("apply_model")
            if hasattr(current, "_trt_before"):
                self._put_apply_model(self.patcher.model, current._trt_before)
        self._hold()
        self._torch_partial = self._torch_fast_loaded = self._no_coexist = self._torch_mode = False
        self._torch_snap = self._torch_joint_key = self._apply_sigma = None
        self._rope_cache.clear()
        self._skip_masks.clear()
        self._ctrl_zero_slab = None
        self._select_cache.clear()
        self._ctx_rep_cache = None
        self._moss_ref_kv_cache = None
        if self.model is not None and self.model.loaded:
            self.model.engine.release_activations()
        else:
            trt_model.release_unet_arena(common.device())
        self._release_speed_hacks()
        for model in trt_model._models.values():
            if model.weights is self.weights:
                model.weights = None  # don't keep this checkpoint alive
        if self.weights is not None:
            self.weights.params.clear()

    def _hint_batching(self):
        # Override memory_required for the pass: 0 when TRT covers the batch, real estimate in _torch_mode, inf when no profile covers it.
        shapes, arch, model = self.shapes, self.arch, self.patcher.model
        base_fn = getattr(type(model), "memory_required", None)
        base_takes_cond = False
        if callable(base_fn):
            with contextlib.suppress(TypeError, ValueError):
                params = list(inspect.signature(base_fn).parameters.values())
                base_takes_cond = len(params) >= 3 or any(
                    p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD) for p in params
                )

        def memory_required(input_shape, cond_shapes={}):
            b, _, h, w = arch.spatial(input_shape)
            h, w = guards.padded_hw(arch, h, w)
            lengths = [int(s[1]) if arch.context_extra else math.prod(s[1:-1]) for s in cond_shapes.get("c_crossattn", ()) if len(s) >= 3]
            if not arch.allow_context_repeat:
                if len(set(lengths)) > 1:
                    return float("inf")
                context = lengths[0] if lengths else None
            else:
                context = math.lcm(*lengths) if lengths else None
            ekw = self._edit_dims(h, w)
            if profiles.select(shapes, b, h, w, context, allow_context_repeat=arch.allow_context_repeat, **ekw) is None:
                return float("inf")
            if self._torch_mode and callable(base_fn):
                return base_fn(model, input_shape, cond_shapes) if base_takes_cond else base_fn(model, input_shape)
            return 0

        model.memory_required = memory_required

    def end(self):
        self._unload_torch_weights()
        self._restore()
        common.memory("after the sampling pass")
        from .engine import profile_report

        profile_report("sampling pass")
        hacks = self.started
        hacks_used = False
        if isinstance(hacks, dit_speed.DiTSchedule):
            if hacks.shallow_calls or hacks.tier1_calls:
                hacks_used = True
                total = hacks.shallow_calls + hacks.full_calls + hacks.cfg_unbatched_calls
                parts = [
                    msg for flag, msg in (
                        (hacks.shallow_calls, f"skipped {hacks.shallow_calls} full"),
                        (hacks.cfg_unbatched_calls, f"saved {hacks.cfg_unbatched_calls} CFG-uncond"),
                        (hacks.cfg_batched_calls, f"halved {hacks.cfg_batched_calls} batched-CFG"),
                    ) if flag
                ]
                logger.info(f"Speed Hacks {', '.join(parts)} of {total} {self.arch.name} calls.")
        elif hacks is not None and hacks.shallow_calls:
            hacks_used = True
            logger.info(f"Speed Hacks ran {hacks.shallow_calls} of {hacks.shallow_calls + hacks.full_calls} UNet calls on the shallow engine.")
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
        if not hacks_used:
            return
        if hacks.checks:
            logger.debug("Speed Hacks checks (call, age, error): " + ", ".join(f"{i} {a} {e:.4f}" for i, a, e in hacks.checks))
        diagnostics.note_speed_hacks(hacks)

    def fall_back(self, reason: str, error: Exception = None):
        self.fallback = reason
        if self._diag_entry is not None:
            diagnostics.update_pass_diag(
                self._diag_entry,
                backend="mixed" if self._calls_trt > 0 else "pytorch",
                calls_trt=self._calls_trt,
                calls_torch=self._calls_torch,
                fallback_stage="runtime",
                fallback_category="oom" if "vram" in reason.lower() else "runtime",
                fallback_reason=reason,
            )
        diagnostics.write_infotext_pass(mode="PyTorch fallback", fallback=reason)
        notify(f"{reason}, so the rest of this pass runs on PyTorch.", error)
        if self._torch_fast_loaded:
            self._unload_torch_weights()
        self._restore()
        torch_fallback.load_torch_unet(self.patcher, self.shape)
        raise Fallback(reason)

    def _dit_sigma_for(self, timesteps: torch.Tensor, b: int) -> torch.Tensor:
        if self._apply_sigma is not None:
            st = torch.as_tensor(self._apply_sigma, device=timesteps.device, dtype=torch.float32).reshape(-1)
            if st.numel() in (1, b):
                return st.expand(b)
        sig = dit_speed.sigma_from_timesteps(self.dit_speed.predictor, timesteps).reshape(-1)
        return sig[:b] if sig.numel() >= b else (sig.expand(b) if sig.numel() == 1 else sig[-1:].expand(b))

    def _prepare_moss_ref_kv(self, extra_conds):
        if self.arch.kind != "moss_image" or not extra_conds or not extra_conds.get("ref_latents"):
            return extra_conds
        if extra_conds.get("ref_kv") is not None:
            return extra_conds
        dev = self.model.load_device
        dtype = self.model.model_dtype()
        refs = extra_conds["ref_latents"]
        rkv = None
        if compat.is_neo() and not self._lora_transitioned:
            with contextlib.suppress(Exception):
                from backend.args import dynamic_args as dyn

                cand = getattr(dyn, "moss_ref_kv", None)
                if isinstance(cand, torch.Tensor) and cand.ndim == 5:
                    n_ref = sum(int(r.shape[-2]) * int(r.shape[-1]) for r in refs)
                    b_ref = max(int(r.shape[0]) for r in refs)
                    if (
                        cand.shape[0] in (1, b_ref)
                        and cand.shape[1] == dit_specs._moss_layers(self.module)
                        and cand.shape[2] == 2
                        and cand.shape[3] == n_ref
                        and cand.shape[4] == dit_specs._moss_hidden_dim(self.module)
                    ):
                        rkv = cand
        if rkv is None:
            ref_sig = tuple((tuple(r.shape), r.data_ptr(), common.tensor_version(r)) for r in refs)
            cached = self._moss_ref_kv_cache
            if cached is not None and cached[0] == ref_sig:
                rkv = cached[1]
            else:
                rkv = dit.moss_preprocess_refs_streaming(self.module, self.weights, refs, dtype, dev)
                self._moss_ref_kv_cache = (ref_sig, rkv)
        if rkv.device != dev or rkv.dtype != dtype or not rkv.is_contiguous():
            rkv = rkv.to(device=dev, dtype=dtype).contiguous()
        return {**extra_conds, "ref_kv": rkv}

    def _ensure_ctrl_zero_slab(self, max_bytes: int, dev) -> torch.Tensor:
        need = max(int(max_bytes), 16)
        slab = self._ctrl_zero_slab
        if slab is None or slab.device != dev or slab.numel() < need:
            slab = torch.zeros((need,), dtype=torch.uint8, device=dev)
            self._ctrl_zero_slab = slab
        return slab

    @staticmethod
    def _ctrl_zero_view(slab: torch.Tensor, b: int, ch: int, th: int, tw: int, dtype: torch.dtype) -> torch.Tensor:
        nbytes = b * ch * th * tw * dtype.itemsize
        z = slab[:nbytes].view(dtype).view(b, ch, th, tw)
        z._trt_static_zero = True
        return z

    def _populate_control_feed(self, feed: dict, control, b: int, padded: int, h: int, w: int, profile: int):
        slots = self.model.record.ctrl_slots if self.model is not None else ()
        if not slots:
            if control is not None:
                self.fall_back("TensorRT engines can't apply ControlNet")
            return
        dev = self.model.load_device
        dtype = self.model.model_dtype()
        itemsize = dtype.itemsize
        prof_shapes = self.model.record.profile_shapes[profile]
        slot_dims = []
        max_zero_bytes = 0
        for cname, kind, idx, ch, sc in slots:
            th, tw = max(1, math.ceil(h / sc)), max(1, math.ceil(w / sc))
            bounds = prof_shapes.get(cname)
            if bounds is not None and (
                padded < bounds[0][0] or padded > bounds[2][0]
                or th < bounds[0][2] or th > bounds[2][2]
                or tw < bounds[0][3] or tw > bounds[2][3]
            ):
                self.fall_back(f"ControlNet tensor for {cname} ({padded}x{ch}x{th}x{tw}) is outside profile bounds")
            slot_dims.append((cname, kind, idx, ch, th, tw))
            nbytes = padded * ch * th * tw * itemsize
            if nbytes > max_zero_bytes:
                max_zero_bytes = nbytes
        if control is None:
            slab = self._ensure_ctrl_zero_slab(max_zero_bytes, dev)
            for cname, _, _, ch, th, tw in slot_dims:
                feed[cname] = self._ctrl_zero_view(slab, padded, ch, th, tw, dtype)
            return
        if not isinstance(control, dict):
            self.fall_back("Unsupported ControlNet payload")
        in_list = control.get("input") or ()
        mid_list = control.get("middle") or ()
        out_list = control.get("output") or ()
        n_in = len(getattr(self.module, "input_blocks", ()))
        n_out = len(getattr(self.module, "output_blocks", ()))
        if slots is self._ctrl_slots:
            supported_in, supported_out, has_mid_slot = self._ctrl_supported_in, self._ctrl_supported_out, self._ctrl_has_mid
        else:
            supported_in = {idx for _, kind, idx, _, _ in slots if kind == "input"}
            supported_out = {idx for _, kind, idx, _, _ in slots if kind == "output"}
            has_mid_slot = any(kind == "middle" for _, kind, _, _, _ in slots)
        for idx in range(min(n_in, len(in_list))):
            if in_list[len(in_list) - 1 - idx] is not None and idx not in supported_in:
                self.fall_back(f"ControlNet input injection at block {idx} isn't supported by this engine")
        if mid_list and mid_list[-1] is not None and not has_mid_slot:
            self.fall_back("ControlNet middle injection isn't supported by this engine")
        for idx in range(min(n_out, len(out_list))):
            if out_list[len(out_list) - 1 - idx] is not None and idx not in supported_out:
                self.fall_back(f"ControlNet output injection at block {idx} isn't supported by this engine")
        slab = None
        for cname, kind, idx, ch, th, tw in slot_dims:
            if kind == "input":
                raw = in_list[len(in_list) - 1 - idx] if idx < len(in_list) else None
            elif kind == "middle":
                raw = mid_list[-1] if mid_list else None
            else:
                raw = out_list[len(out_list) - 1 - idx] if idx < len(out_list) else None
            if raw is None:
                if slab is None:
                    slab = self._ensure_ctrl_zero_slab(max_zero_bytes, dev)
                feed[cname] = self._ctrl_zero_view(slab, padded, ch, th, tw, dtype)
                continue
            if not isinstance(raw, torch.Tensor) or raw.ndim != 4 or raw.shape[1] != ch or raw.shape[0] not in (1, b):
                self.fall_back(f"ControlNet tensor for {cname} has shape {tuple(raw.shape) if isinstance(raw, torch.Tensor) else type(raw).__name__}")
            if raw.shape[-2] != th or raw.shape[-1] != tw:
                raw = torch.nn.functional.interpolate(raw.float(), size=(th, tw), mode="bicubic", align_corners=False)
            t = raw.to(device=dev, dtype=dtype)
            if t.shape[0] == 1 and padded > 1:
                t = t.expand(padded, ch, th, tw).contiguous()
            elif t.shape[0] < padded:
                t = t.repeat(-(-padded // t.shape[0]), 1, 1, 1)[:padded].contiguous()
            else:
                t = t.contiguous()
            feed[cname] = t

    def _build_feed(self, x, timesteps, context, y, b: int, h: int, w: int, padded: int, repeats: int, extra_conds=None, skip_blocks: tuple = (), profile: int = 0) -> dict:
        t = timesteps.reshape(-1)
        if repeats > 1:
            cver = common.tensor_version(context)
            hit = self._ctx_rep_cache
            if cver is not None and hit is not None and hit[0] is context and hit[1] == cver and hit[2] == repeats:
                ctx_t = hit[3]
            else:
                ctx_t = context.repeat(1, repeats, 1)
                self._ctx_rep_cache = (context, cver, repeats, ctx_t) if cver is not None else None
        else:
            ctx_t = context
        feed = {
            "sample": x,
            "timesteps": t if t.shape[0] == b else t.expand(b),
            "encoder_hidden_states": ctx_t,
        }
        if y is not None and self.takes_y:
            feed["y"] = y if y.shape[0] == b else y.expand(b, *y.shape[1:])
        if self.takes_guidance and extra_conds and extra_conds.get("guidance") is not None:
            g = extra_conds["guidance"].reshape(-1).float()
            feed["guidance"] = g if g.shape[0] == b else g.expand(b)
        spec = self._dit_spec
        if spec is not None and spec.runtime_extra_feed is not None:
            spec.runtime_extra_feed(self.arch, self.module, feed, h, w, self._rope_cache, self.model.load_device, extra_conds=extra_conds)
        if not self.arch.is_dit:
            self._populate_control_feed(feed, (extra_conds or {}).get("control"), b, padded, h, w, profile)
        if skip_blocks and self.skip_count > 0:
            dev = self.model.load_device
            mkey = (skip_blocks, str(dev))
            mask = self._skip_masks.get(mkey)
            if mask is None:
                if len(self._skip_masks) >= 16:
                    self._skip_masks.clear()
                mask = torch.zeros((self.skip_count,), device=dev, dtype=torch.bool)
                mask[list(skip_blocks)] = True
                self._skip_masks[mkey] = mask
            feed["skip"] = mask
        if padded > b:
            no_rep = spec.no_batch_repeat if spec is not None else frozenset()
            feed = {
                k: v
                if (k in no_rep or (k.startswith("ctrl_") and v.shape[0] == padded) or (k in ("ref_tokens", "ref_kv") and v.shape[0] == 1))
                else v.repeat(-(-padded // v.shape[0]), *([1] * (v.dim() - 1)))[:padded]
                for k, v in feed.items()
            }
        return feed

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
            self._moss_ref_kv_cache = None
            self.weights.refresh(keep_act_scales=True)
            self._synced.clear()
            self._lora_synced.clear()
            if self.schedule is not None:
                self.schedule.reset_weights()
            if self.dit_speed is not None:
                self.dit_speed.reset_weights()

    def _pad_dit_input(self, x, context):
        orig_spatial = None
        spec = self._dit_spec
        if spec is not None:
            if spec.context_ndim == 3 and context.ndim > 3:
                context = context.reshape(context.shape[0], -1, context.shape[-1])
            ps = spec.patch_spatial
            if ps > 1:
                orig_h, orig_w = x.shape[-2], x.shape[-1]
                pad_h, pad_w = (-orig_h) % ps, (-orig_w) % ps
                if pad_h or pad_w:
                    orig_spatial = (x.shape[2], orig_h, orig_w) if x.ndim == 5 else (orig_h, orig_w)
                    pad_spec = (0, pad_w, 0, pad_h, 0, 0) if x.ndim == 5 else (0, pad_w, 0, pad_h)
                    x = torch.nn.functional.pad(x, pad_spec, mode=spec.pad_mode)
        return x, context, orig_spatial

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
        if prev_model is None or prev_model.record.key != record.key or not prev_model.loaded:
            target = trt_model.model_for(record)
            want_shallow = self._wants_shallow(target)
            upgraded, was_anchor_recent, stay = False, anchor_recent, None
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
                elif b * h * w <= self._anchor[4] or record.key in self._evicts_anchor:
                    self._call_torch(f"{w * ds}x{h * ds} would evict it", cur_shape)
                else:
                    upgraded = True
                    self._evicts_anchor.add(prev_model.record.key)
                    self._anchor = None
            if stay is None:
                need_load = not target.loaded or (want_shallow and not target.shallow_loaded)
                active_before = {
                    m.record.key: m for m in trt_model._models.values()
                    if m.loaded and (m is prev_model or (self._eval_id - self._engine_eval.get(m.record.key, -99)) <= 2)
                }
                try:
                    if need_load and prev_model is not None and prev_model.loaded:
                        prev_model.engine.release_activations()
                    if need_load:
                        self._unload_torch_weights()
                    elif self._torch_partial:
                        need_t = max(0, self._need_for(target, want_shallow, (padded, h, w)) - trt_model.arena_bytes(target))
                        if trt_model.obtainable(target.load_device, keep=[target, self.patcher, *self._cnet_models], engines=False, at_least=need_t) < need_t:
                            self._no_coexist = True
                            self._unload_torch_weights()
                    self._activate(record, x, padded=padded, call_shape=(padded, h, w), fit=prev_model is None)
                    did_sync = True
                except Exception as e:
                    trt_model.drop_unloaded(record)
                    self.fall_back(f"Couldn't load the {record.arch.name} {record.label} ({e})", unexpected(e))
                evicted = [k for k, m in active_before.items() if k != record.key and not m.loaded]
                if not upgraded and evicted and was_anchor_recent and self._anchor is not None:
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
    def _slice_extra_conds(extra_conds: dict, b: int, take):
        if not extra_conds:
            return None
        extra_sub = {}
        for ek, ev in extra_conds.items():
            if ev is None:
                continue
            if ek == "ref_latents":
                sub_refs = []
                for r in ev:
                    if isinstance(r, torch.Tensor) and r.shape[0] == b:
                        sub_refs.append(take(r))
                    elif isinstance(r, torch.Tensor) and r.shape[0] > 1 and b % r.shape[0] == 0:
                        sub_refs.append(take(r.repeat(b // r.shape[0], *([1] * (r.ndim - 1)))))
                    else:
                        sub_refs.append(r)
                extra_sub[ek] = sub_refs
            elif ek == "ref_kv":
                if isinstance(ev, torch.Tensor) and ev.shape[0] == b:
                    extra_sub[ek] = take(ev)
                elif isinstance(ev, torch.Tensor) and 1 < ev.shape[0] < b and b % ev.shape[0] == 0:
                    extra_sub[ek] = take(ev.repeat(b // ev.shape[0], *([1] * (ev.ndim - 1))))
                else:
                    extra_sub[ek] = ev
            elif isinstance(ev, torch.Tensor):
                ef = ev.reshape(-1) if (ek == "degrade_sigma" or ev.ndim <= 1) else ev
                if ef.shape[0] == 1 and b > 1:
                    ef = ef.expand(b, *ef.shape[1:])
                elif ef.shape[0] != b and ef.shape[0] > 0 and b % ef.shape[0] == 0:
                    ef = ef.repeat(b // ef.shape[0], *([1] * (ef.ndim - 1)))
                extra_sub[ek] = take(ef) if ef.shape[0] == b else ev
            else:
                extra_sub[ek] = ev
        return extra_sub

    def _run_dit_speed(
        self, x, timesteps, context, y, b: int, h: int, w: int, padded: int, ctx_len: int,
        edit_kw: dict, refs, extra_conds, cond_or_uncond, skip_blocks: tuple, prompt_ids: tuple,
        record, stream, unpack, check_finite, try_dit_out,
    ) -> tuple:
        # DiT Speed Hacks (quality-tiered dual VDE/FreqCa forecasting + orthogonal CFG acceleration).
        # Returns (early_result, dit_plan, dit_sigma); early_result is non-None when the call was satisfied without full inference.
        if not (self.arch.is_dit and self.dit_speed is not None and not self.dit_speed.idle):
            return None, None, None
        if self.dit_speed.done and not self.dit_speed.tail_cfg_active():
            self.dit_speed.full_calls += 1
            return None, None, None
        dit_plan = dit_sigma = batched_cfg = None
        ref_sig = ()
        if refs or (extra_conds and (extra_conds.get("ref_kv") is not None or extra_conds.get("lq_latent") is not None)):
            rkv = (extra_conds or {}).get("ref_kv")
            lq = (extra_conds or {}).get("lq_latent")
            dsig = (extra_conds or {}).get("degrade_sigma")
            ref_sig = (
                tuple((tuple(r.shape), r.data_ptr(), common.tensor_version(r)) for r in refs),
                (extra_conds or {}).get("ref_latents_method"),
                tuple((extra_conds or {}).get("image_slots") or ()),
                (tuple(rkv.shape), rkv.data_ptr(), common.tensor_version(rkv)) if rkv is not None else None,
                (tuple(lq.shape), lq.data_ptr(), common.tensor_version(lq)) if isinstance(lq, torch.Tensor) else None,
                (tuple(dsig.shape), dsig.data_ptr(), common.tensor_version(dsig)) if isinstance(dsig, torch.Tensor) else (float(dsig) if isinstance(dsig, (int, float)) and not isinstance(dsig, bool) else None),
            )
        with self._speed_hacks():
            dit_sigma = self._dit_sigma_for(timesteps, b)
            dit_plan = self.dit_speed.plan_call(x, dit_sigma, context, cond_or_uncond, prompt_ids, skip_blocks=skip_blocks, ref_sig=ref_sig)
            mode = dit_plan["mode"]
            if mode == "skip_all":
                res = try_dit_out(self.dit_speed.forecast_step(dit_plan, x, dit_sigma), "skip_all")
                if res is not None:
                    return res, None, None
                dit_plan = None
            elif mode in ("unbatched_cfg_drop", "unbatched_fastercache"):
                cond_out = self.dit_speed.fresh_cond_for(dit_plan["skey"])
                if cond_out is not None:
                    res = try_dit_out(self.dit_speed.synthesize_uncond(dit_plan["skey"], mode, cond_out, x.dtype), mode)
                    if res is not None:
                        return res, None, None
                    dit_plan = None
            elif mode in ("batched_cfg_drop", "batched_fastercache"):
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
                        extra_sub = self._slice_extra_conds(extra_conds, b, take)
                        feed_sub = self._build_feed(x_sub, t_sub, ctx_sub, y_sub, b_sub, h, w, sub_padded, sub_repeats, extra_sub, skip_blocks=skip_blocks)
                        batched_cfg = (mode, run_groups, synth_groups, b_sub, sub_profile, feed_sub)
        if batched_cfg is not None and self.dit_speed is not None:
            mode, run_groups, synth_groups, b_sub, sub_profile, feed_sub = batched_cfg
            out_sub = unpack(self._infer_with_room(feed_sub, sub_profile, stream, vol=b_sub * h * w)[:b_sub], b_sub)
            check_finite(out_sub)
            with self._speed_hacks():
                assembled, off, cond_out = [None] * len(dit_plan["groups"]), 0, None
                for gi, slc, bkey in run_groups:
                    n_rows = slc.stop - slc.start
                    o_slc = out_sub[off : off + n_rows]
                    off += n_rows
                    assembled[gi] = o_slc.to(x.dtype)
                    cond_out = o_slc
                    self.dit_speed.record_full(bkey, x[slc], dit_sigma[slc], o_slc, context[slc], dit_plan["u"], skip_blocks=skip_blocks)
                if mode == "batched_fastercache" and not self.dit_speed.has_cfg_delta(dit_plan["skey"]):
                    dit_plan = None
                else:
                    for gi in synth_groups:
                        assembled[gi] = self.dit_speed.synthesize_uncond(dit_plan["skey"], mode, cond_out, x.dtype)
                    res = try_dit_out(torch.cat(assembled, dim=0), mode)
                    if res is not None:
                        return res, None, None
                    dit_plan = None
        return None, dit_plan, dit_sigma

    def _plan_unet_shallow(self, feed: dict, b: int, cond_or_uncond, prompt_ids: tuple, control):
        if control is not None and self.schedule is not None:
            self.schedule.deep.clear()
            self.schedule.full_calls += 1
            return None
        if not (self.schedule is not None and not self.schedule.idle and self.model.shallow_loaded):
            return None
        if self.schedule.done:
            self.schedule.full_calls += 1
            return None
        hack = None
        planned_shallow = False
        with self._speed_hacks():
            prompt = self._deep_prompt(feed)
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
            if deep is not None:
                self.schedule.compare(slot, key, prompt)
            hack = [slot, key, deep, origin, stale, kind, entry, cond_or_uncond, b]
        if hack is None and planned_shallow and self.started is not None:
            self.started.ran_full()
        return hack

    def _record_dit_full(self, dit_plan, x, dit_sigma, out, context, skip_blocks: tuple):
        if dit_plan is None or self.dit_speed is None:
            return
        with self._speed_hacks():
            b1to1 = bool(dit_plan.get("batched_1to1", False))
            w_ref = x[dit_plan["groups"][0][0]] if (b1to1 and dit_plan["groups"]) else None
            for slc, bkey, _, _ in dit_plan["groups"]:
                self.dit_speed.record_full(
                    bkey, x[slc], dit_sigma[slc], out[slc], context[slc], dit_plan["u"], same_latent=b1to1, wiener_x_ref=w_ref, skip_blocks=skip_blocks
                )
            self.dit_speed.note_counts("full")

    def run(self, x, timesteps, context, y, cond_or_uncond=None, extra_conds=None, skip_blocks: tuple = (), prompt_ids: tuple = ()):
        self._sync_scheduled_loras()
        x, context, orig_spatial = self._pad_dit_input(x, context)
        spec = self._dit_spec
        b, c, h, w = self.arch.spatial(x.shape)
        exp_ctx_ndim = spec.context_ndim if spec is not None else 3
        if c != self.channels or context.ndim != exp_ctx_ndim or context.shape[-1] != self.context_dim or tuple(context.shape[2:-1]) != self.arch.context_extra:
            self.fall_back(f"The model was given {c} input channels and {tuple(context.shape[2:])}-wide prompts, but the engine takes {self.channels} and {(*self.arch.context_extra, self.context_dim)}")
        if y is not None and self.takes_y and (y.ndim != 2 or y.shape[0] not in (1, b) or y.shape[1] != self.arch.adm_channels):
            self.fall_back(f"The model was given a conditioning vector of shape {tuple(y.shape)}, which doesn't match the engine's ({b}, {self.arch.adm_channels})")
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

        if self.arch.kind == "moss_image" and refs:
            try:
                extra_conds = self._prepare_moss_ref_kv(extra_conds)
            except Exception as e:
                self.fall_back(f"Couldn't encode MOSS reference images ({e})", unexpected(e))

        def _unpack(out_t, limit=b):
            if spec is not None and spec.unpack_output is not None:
                return spec.unpack_output(self.module, self.arch, out_t[:limit], h, w)
            return out_t

        def _finish(out_tensor):
            res = out_tensor[:b].to(x.dtype)
            if orig_spatial is not None:
                if len(orig_spatial) == 3:
                    ot, oh, ow = orig_spatial
                    res = res[:, :, :ot, :oh, :ow]
                else:
                    oh, ow = orig_spatial
                    res = res[:, :, :oh, :ow]
            return res

        def _touch_anchor(engine_key):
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

        stream = torch.cuda.current_stream(self.model.load_device).cuda_stream
        engine_key = self.model.record.key
        vol = b * h * w

        def _check_finite(out_t):
            if engine_key not in self.checked:
                self.checked.add(engine_key)
                if not torch.isfinite(out_t).all():
                    self.fall_back("The engine produced NaN/Inf values")

        def _try_dit_out(out_t, mode_name):
            chk_key = (engine_key, mode_name)
            if chk_key not in self.shallow_checked:
                self.shallow_checked.add(chk_key)
                if not torch.isfinite(out_t).all():
                    self.drop_speed_hacks("Speed Hacks produced NaN/Inf values")
                    return None
            self.dit_speed.note_counts(mode_name)
            _touch_anchor(engine_key)
            return _finish(out_t)

        early, dit_plan, dit_sigma = self._run_dit_speed(
            x, timesteps, context, y, b, h, w, padded, ctx_len,
            edit_kw, refs, extra_conds, cond_or_uncond, skip_blocks, prompt_ids,
            record, stream, _unpack, _check_finite, _try_dit_out,
        )
        if early is not None:
            self._note_trt_call()
            return early

        control = (extra_conds or {}).get("control") if not self.arch.is_dit else None
        feed = self._build_feed(x, timesteps, context, y, b, h, w, padded, repeats, extra_conds, skip_blocks=skip_blocks, profile=profile)
        hack = self._plan_unet_shallow(feed, b, cond_or_uncond, prompt_ids, control)

        out = _unpack(self._infer_with_room(feed, profile, stream, hack, vol=vol))
        shallow = bool(hack) and hack[2] is not None and self.schedule is not None
        if not shallow:
            _check_finite(out)
        if shallow and engine_key not in self.shallow_checked:
            self.shallow_checked.add(engine_key)
            if not torch.isfinite(out).all():
                if self.started is not None:
                    self.started.ran_full()
                self.drop_speed_hacks("Speed Hacks produced NaN/Inf values")
                out = _unpack(self._infer_with_room(feed, profile, stream, vol=vol))
                _check_finite(out)
        self._record_dit_full(dit_plan, x, dit_sigma, out, context, skip_blocks)
        _touch_anchor(engine_key)
        self._note_trt_call()
        return _finish(out)

    def _deep_prompt(self, feed: dict) -> tuple:
        out_ch = self.arch.out_channels or 4
        sample = feed["sample"]
        extra_ch = sample[:, out_ch:] if (sample.ndim >= 4 and sample.shape[1] > out_ch) else None
        if extra_ch is not None:
            return (feed["encoder_hidden_states"], feed.get("y"), extra_ch)
        return (feed["encoder_hidden_states"], feed.get("y"))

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
            diagnostics.write_infotext_pass(mode=diagnostics.SPEED_HACKS if self._sched is not None else diagnostics.AUTOMATIC, precision=prec)

    def _infer_with_room(self, feed, profile, stream, hack=None, vol: int = 0):
        try:
            return self._infer(feed, profile, stream, hack)
        except torch.cuda.OutOfMemoryError as e:
            common.clear_traceback(e)
            dev = self.model.load_device
            before_free = common.free(dev)
            self.model.engine.release_activations()
            unloaded_torch = self._torch_partial
            if self._torch_partial:
                self._no_coexist = True
            self._unload_torch_weights()
            active_other = [
                m for m in trt_model._models.values()
                if m is not self.model and m.loaded and (self._eval_id - self._engine_eval.get(m.record.key, -99)) <= 2
            ]
            # Stage 1: evict non-engine models (CLIP/VAE) and stale engines while keeping active engines of this pass resident.
            if active_other:
                freed = trt_model.free_all(dev, trt_model.loaded_entries(self.model, self.patcher, *self._cnet_models, *active_other), soft=True)
                if unloaded_torch or freed or common.free(dev) > before_free:
                    try:
                        return self._infer(feed, profile, stream, hack, retry=False)
                    except torch.cuda.OutOfMemoryError as e1:
                        common.clear_traceback(e1)
                        self.model.engine.release_activations()
            active_before = {m.record.key: m for m in active_other if m.loaded}
            trt_model.free_all(dev, trt_model.loaded_entries(self.model, self.patcher, *self._cnet_models), soft=True)
            evicted = [k for k, m in active_before.items() if not m.loaded]
            if evicted and self._anchor is not None and (self._eval_id - self._last_anchor_eval) <= 2:
                self._note_evictions(evicted, self.model.record, vol)
            try:
                return self._infer(feed, profile, stream, hack, retry=True)
            except torch.cuda.OutOfMemoryError as e:
                common.clear_traceback(e)
                if hack and hack[2] is not None and self.schedule is not None and self.started is not None:
                    self.started.ran_full()
                if hack:
                    hack.clear()
                self.fall_back("The engine ran out of VRAM")

    def _infer(self, feed, profile, stream, hack=None, retry: bool = False):
        from . import engine as engine_mod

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
                    common.mm().soft_empty_cache(force=True)
            engine_mod.LOGGER.clear()
            failures = gpu.failures()
            outputs = self.model.engine.infer(feed, profile, stream)
            out = outputs["latent"]
            if slot is not None and "deep" in outputs and self.schedule is not None:
                with self._speed_hacks():
                    self.schedule.keep(slot, key, outputs["deep"], self._deep_prompt(feed))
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
