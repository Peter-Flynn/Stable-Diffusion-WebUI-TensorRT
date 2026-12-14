# WebUI hook wiring and public runtime facade for running reForge/Neo UNets and DiTs on TensorRT engines.
# Subsystem modules (strict acyclic DAG):
#   diagnostics.py     — WebUI settings, SdUnet option, pass/VAE telemetry, infotext tracking
#   guards.py          — eligibility checks, SLG bytecode check, Edit Mode & ControlNet guards
#   trt_model.py       — TrtModel, shared UNet activation arena, LRU registry, VRAM eviction hooks
#   torch_fallback.py  — PyTorch coexistence/pause/resume, CPU snapshot/restore, pinned-DMA upload, --async-offload fix
#   feeds.py           — FeedBuilder, ControlNet zero-slab/injection, MOSS ref_kv cache, DiT padding
#   sampling.py        — Pass orchestration, activation sizing, preflight resolution, side-call fallback
import contextlib
import functools
import importlib
import inspect
import sys

import torch

from . import diagnostics, guards, sampling, torch_fallback, trt_model
from .. import common, compat
from ..dit import specs as dit_specs
from ..engine import refits, staging
from ..speed import bcv, dit_math, fresh
from ..vae import strips, run as vae_run
from ..common import logger, notify
from .diagnostics import (  # noqa: F401 — public re-exports for ui/ & scripts/tensorrt_extension.py
    AUTOMATIC,
    FULL_END,
    FULL_START,
    INFOTEXT,
    QUALITY,
    SPEED_HACKS,
    last_run_snapshot,
    list_unets,
    record_vae_event,
    setting,
)
from .sampling import Fallback, Pass
from .torch_fallback import _CallTorch
from .trt_model import (  # noqa: F401 — public re-exports for ui/ & external callers
    DoesNotFit,
    TrtModel,
    memory_snapshot,
)

_pass = None
_latest_sigmas = None
_denoiser_state = None  # active CFGDenoiser.forward call, so a refiner switch inside it can start the new pass on that step
_installed = set()  # (owner, name) hooks already installed, so another extension wrapping on top doesn't cause double-wrapping
_hook_failures = set()  # install_hooks runs every generation: log each failure once
_prompts = []
_prompt_seen = {}  # id(cond) -> (cond, rep id), cleared at pass end, capped at 128
_prompt_reps = []  # [(rep id, cond), ...], capped at 32
_bcv = bcv.BcvController()


def end_pass():
    global _pass
    p, _pass = _pass, None
    if p is not None and _bcv.expected_model is p.patcher.model:
        p.bcv_owns = False
        p.note_bcv_stats(_bcv.b2_calls, _bcv.b1_calls, _bcv.corr_calls, _bcv.sssi_calls)
    _bcv.reset()
    _prompts.clear()
    _prompt_seen.clear()
    _prompt_reps.clear()
    if p is not None:
        p.end()


def release_all(clear_ram_cache: bool = True):
    end_pass()
    bcv._sssi_rings.cache_clear()
    dit_math._radial_freq_grid.cache_clear()
    dit_math._lf_mask.cache_clear()
    dit_math._parseval_weights.cache_clear()
    fresh._TABLES_CACHE.clear()
    trt_model.release_models(clear_ram_cache=clear_ram_cache)


def _begin(records, hacks, patcher, x, prepare):
    mm = common.mm()
    with torch.inference_mode():
        torch_fallback.unload_torch_unet(patcher)
        prev_state = mm.vram_state
        # sampling_prepare applies object_patches and pre_run hooks; stubbing patcher.load avoids weight loops,
        # Forge Neo --pin-shared-memory cudaHostRegister stalls, and reForge DynamicVRAM VBAR/CUDA uploads.
        mm.vram_state = mm.VRAMState.NO_VRAM
        skip_load = hasattr(patcher, "__dict__") and callable(getattr(patcher, "load", None))
        had_load = skip_load and "load" in patcher.__dict__
        prev_load = patcher.__dict__.get("load") if had_load else None
        if skip_load:
            patcher.load = lambda *a, **kw: None
        with trt_model.suppress_free():
            try:
                prepare(patcher, x)
            finally:
                if skip_load:
                    if had_load:
                        patcher.load = prev_load
                    else:
                        patcher.__dict__.pop("load", None)
                mm.vram_state = prev_state
        cnet_models = guards.controlnet_models(patcher)
        if cnet_models:
            try:
                with trt_model.keeping(patcher):
                    mm.load_models_gpu(cnet_models, memory_required=guards.controlnet_infer_bytes(patcher))
            except Exception as e:
                logger.debug(f"Couldn't pre-load ControlNet models onto GPU: {e}")
        p = record = None
        try:
            # Pre-apply initial scheduled LoRA weights (at current progress during mid-generation refiner switches) to avoid double-refit.
            start_t = float(_denoiser_state[3]) / float(_denoiser_state[2]) if (_denoiser_state is not None and _denoiser_state[2]) else 0.0
            compat.apply_scheduled_lora_step0(patcher, start_t)
            p = Pass(records, patcher, x, hacks)
            p._diag_entry = diagnostics.new_pass_diag(
                p.arch,
                x,
                backend="tensorrt",
                precision=(records[0].precision if records else ""),
                speed_hacks="active" if p._sched is not None else "off",
            )
            if p._deferred:
                # Wrappers such as MultiDiffusion rewrite x into smaller tiles before the UNet runs: wait for the first
                # actual UNet call so we load the tile engine directly instead of loading and immediately evicting the canvas one.
                p._hold(patcher, *p._cnet_models)
                return p
            arch = p.arch
            b, _, h, w = arch.spatial(x.shape)
            h, w = guards.padded_hw(arch, h, w)
            choice = sampling._select_batch_profile(arch, p.shapes, b, h, w, prefer=p.preferred(), edit_kw=p._edit_dims(h, w))
            if choice is None:
                raise RuntimeError(f"no profile covers {sampling.sizes(x, arch)}")
            record = p.slots[choice[0]][0]
            p._activate(record, x)
            diagnostics.update_pass_diag(p._diag_entry, engine=p.model.name, precision=record.precision)
        except BaseException as e:
            if record is not None:
                trt_model.drop_unloaded(record)
            if not isinstance(e, Exception):
                if p is not None:
                    p._restore()
                else:
                    Pass._unwrap_attr(patcher.model, "memory_required")
                    Pass._unwrap_attr(patcher.model, "apply_model")
                raise
            why = str(e)
            entry = p._diag_entry if (p is not None and p._diag_entry is not None) else diagnostics.new_pass_diag(records[0].arch if records else None, x, backend="pytorch")
            diagnostics.update_pass_diag(
                entry,
                backend="pytorch",
                fallback_stage="load",
                fallback_category="oom" if isinstance(e, DoesNotFit) or "vram" in why.lower() else "load_error",
                fallback_reason=why,
            )
            diagnostics.write_infotext_pass(mode="PyTorch fallback", fallback=why)
            notify(f"Couldn't run the engine ({e}), so this pass runs on PyTorch.", sampling.unexpected(e))
            if p is not None:
                p.fallback = why
                p.end()
            else:
                Pass._unwrap_attr(patcher.model, "memory_required")
                Pass._unwrap_attr(patcher.model, "apply_model")
            torch_fallback.load_torch_unet(patcher, (x.shape[0] * 2, *x.shape[1:]))
            return None
    return p


def _begin_step(p: Pass, index: int, total, steps, step, x, sigma, cond_scale=None):
    if p.bcv_owns:
        _prompts.clear()
        return
    try:
        if p.schedule is not None:
            p.schedule.begin(index, total, steps, step, sigma)
            _prompts.clear()
            if p.schedule.done:
                p.tracker.release()
            elif not p.schedule.idle:
                p.tracker.begin(index, x)
        elif p.dit_speed is not None:
            p.dit_speed.begin(index, total, steps, step, sigma, cond_scale=cond_scale)
            _prompts.clear()
    except Exception as e:
        p.drop_speed_hacks(f"Speed Hacks failed ({e})", e)


def _dispatch_forward(module, x, transformer_options, run_args, orig_call, check_fn, extra_conds=None):
    p = _pass
    if p is not None and p.fallback is None and module is p.module:
        opts = transformer_options or {}
        try:
            skip_blocks = check_fn(p, opts) or ()
            return p.run(*run_args, opts.get("cond_or_uncond"), extra_conds=extra_conds, skip_blocks=skip_blocks, prompt_ids=tuple(_prompts))
        except _CallTorch:
            res = sampling.run_torch_side_call(p, orig_call, x, opts.get("cond_or_uncond"))
            if res is not None:
                return res
        except Fallback:
            pass
    return orig_call()


def _wrap_forward(original):
    def forward(self, x, timesteps=None, context=None, y=None, control=None, transformer_options={}, **kwargs):
        p = _pass
        if p is None or p.fallback is not None or self is not p.module:
            return original(self, x, timesteps, context, y, control, transformer_options, **kwargs)

        def _check(p_, opts):
            if control is not None and not p_._ctrl_slots:
                p_.fall_back("TensorRT engines can't apply ControlNet")
            return guards.check_transformer_options(p_, opts, "UNet")

        def _orig():
            # Host UNet forward pops from control["input"/"middle"/"output"] lists in-place; copy lists so OOM retries see intact control tensors.
            ctrl = {k: list(v) if isinstance(v, list) else v for k, v in control.items()} if isinstance(control, dict) else control
            return original(self, x, timesteps, context, y, ctrl, transformer_options, **kwargs)

        return _dispatch_forward(
            self, x, transformer_options, (x, timesteps, context, y),
            _orig, _check,
            extra_conds={"control": control} if control is not None else None,
        )

    return forward


def _wrap_dit_forward(original):
    def forward(self, *args, **kwargs):
        p = _pass
        if p is not None and p.fallback is None and self is p.module and p._dit_spec is not None:
            orig = lambda: original(self, *args, **kwargs)
            parsed = p._dit_spec.extract_call(self, p.arch, *args, **kwargs)
            if parsed is None:
                with contextlib.suppress(Fallback):
                    p.fall_back(f"TensorRT engines can't run this {p.arch.name} call")
                return orig()
            x, timesteps, context, y, extra_conds, t_opts = parsed
            dyn_refs, dyn_slots, moss_method = guards.get_edit_context()
            refs = dyn_refs if dyn_refs else ((extra_conds or {}).get("ref_latents") or ())
            if refs:
                ok, why = guards.edit_supported(p.arch, refs, moss_method, x=x)
                if not ok:
                    with contextlib.suppress(Fallback):
                        p.fall_back(f"TensorRT engines can't apply {why}")
                    return orig()
                ec = dict(extra_conds) if extra_conds else {}
                ec["ref_latents"] = list(refs)
                if dyn_slots and "image_slots" not in ec:
                    ec["image_slots"] = list(dyn_slots)
                if p.arch.kind == "moss_image" and isinstance(context, torch.Tensor) and context.ndim >= 2:
                    ec["f_offset"] = -context.shape[1] if moss_method != "index_timestep_zero_text_start" else 0
                extra_conds = ec
            return _dispatch_forward(
                self, x, t_opts, (x, timesteps, context, y), orig,
                lambda p_, opts: guards.check_transformer_options(p_, opts, p_.arch.name),
                extra_conds=extra_conds,
            )
        return original(self, *args, **kwargs)

    return forward


def _wrap_prepare(original):
    def sampling_prepare(unet, x, *args, **kwargs):
        global _pass, _latest_sigmas
        end_pass()
        diagnostics.set_generation_thread()
        if _denoiser_state is None:
            _latest_sigmas = None
        records, hacks = sampling.engine_records(unet, x, sigmas=_latest_sigmas)
        if records is None:
            with common.evictable():
                return original(unet, x, *args, **kwargs)
        _pass = _begin(records, hacks, unet, x, lambda u, v: original(u, v, *args, **kwargs))
        if _pass is not None and _denoiser_state is not None:
            _pass._eval_id = 1
            if _denoiser_state[2]:
                _pass._remaining_steps = max(0, int(_denoiser_state[2]) - int(_denoiser_state[3]))
            if (sched := _pass._sched) is not None:
                # Refiner switch mid-denoiser: get_sigmas doesn't run again, and the switch step is already in flight.
                if _latest_sigmas is not None:
                    sched.sigmas = list(_latest_sigmas)
                state_args = _denoiser_state
                proc = diagnostics.current_proc()
                if proc is not None and (ref_cfg := getattr(proc, "refiner_cfg", None)):
                    state_args = (*state_args[:-1], ref_cfg)
                _begin_step(_pass, *state_args)

    return sampling_prepare


def _wrap_end_pass(original):
    def wrapped(*args, **kwargs):
        end_pass()
        return original(*args, **kwargs)

    return wrapped


def _wrap_denoiser(original):
    def forward(self, x, sigma, *args, **kwargs):
        global _denoiser_state
        p = _pass
        if p is not None and p.fallback is None:
            p._eval_id += 1
        current_state = None
        mode = setting()
        if mode in (AUTOMATIC, SPEED_HACKS):
            try:
                from modules import shared

                state = shared.state
                if mode == SPEED_HACKS:
                    raw_scale = kwargs.get("cond_scale") if "cond_scale" in kwargs else (args[2] if len(args) >= 3 else None)
                    cond_scale = bcv._read_effective_cfg(self, cond_scale=raw_scale, multi_max=True)
                else:
                    cond_scale = None
                current_state = (int(self.step), self.total_steps, state.sampling_steps, state.sampling_step, x, sigma, cond_scale)
                if p is not None and p.fallback is None and state.sampling_steps:
                    step_now = int(state.sampling_step)
                    p._remaining_steps = max(0, int(state.sampling_steps) - step_now)
                    if p._last_step is None:
                        p._last_step, p._step_evals = step_now, 1
                    elif step_now == p._last_step:
                        p._step_evals += 1
                    else:
                        p._evals_per_step = max(1, p._step_evals)
                        p._last_step, p._step_evals = step_now, 1
            except Exception as e:
                if p is not None and p._sched is not None and p.fallback is None:
                    p.drop_speed_hacks(f"Speed Hacks failed ({e})", e)
            else:
                if p is not None and p._sched is not None and p.fallback is None:
                    _begin_step(p, *current_state)
        prev_state, _denoiser_state = _denoiser_state, current_state
        try:
            denoised = original(self, x, sigma, *args, **kwargs)
        finally:
            _denoiser_state = prev_state
        active = _pass
        if active is not None and not active.bcv_owns and active.schedule is not None and active.tracker is not None and active.tracker.current is not None:
            try:
                tiled = active.tracker.current.x is None
                checked = active.tracker.finish(denoised, x, sigma, eps=bool(getattr(self, "classic_ddim_eps_estimation", False)))
                if (active.tracker.measured or (tiled and active.tracker.noisy)) and active.schedule.kind == "probe":
                    active.schedule.mark_probed()
                if checked is not None:
                    active.schedule.checked(*checked)
            except Exception as e:
                active.drop_speed_hacks(f"Speed Hacks failed ({e})", e)
        return denoised

    return forward


def _wrap_get_sigmas(original):
    def get_sigmas(self, p, steps, *args, **kwargs):
        global _latest_sigmas
        sigmas = original(self, p, steps, *args, **kwargs)
        sched = _pass._sched if _pass is not None else None
        try:
            values = [float(s) for s in sigmas.reshape(-1).tolist()]
        except Exception as e:
            _latest_sigmas = None
            if sched is not None and sched.index is None:
                _pass.drop_speed_hacks(f"Speed Hacks failed ({e})", sampling.unexpected(e))
            return sigmas
        _latest_sigmas = values
        if sched is not None and sched.index is None:
            sched.sigmas = values
        return sigmas

    return get_sigmas


def _wrap_vae(fn, role: str, op: str, arg_name: str, *, check_options: bool = False):
    def wrap(original):
        def wrapped(self, *args, **kwargs):
            # Only on the generation's thread: WebUI's progress endpoint decodes live previews on another thread.
            x = args[0] if args else kwargs.get(arg_name)
            opts = (args[1] if len(args) > 1 else kwargs.get("vae_options")) if check_options else None
            if x is not None and not opts and setting() in (AUTOMATIC, SPEED_HACKS) and diagnostics.is_generation_thread():
                try:
                    out = fn(self, x)
                    if out is not None:
                        return out
                except Exception as e:
                    diagnostics.record_vae_event(op, "pytorch", reason=str(e))
                    notify(f"The VAE {role} engines failed ({e}), so this {op} runs on PyTorch.", e)
            return original(self, *args, **kwargs)

        return wrapped

    return wrap


def _wrap_vae_reload(original):
    def wrapped(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        finally:
            vae_run.invalidate_weights()

    return wrapped


def _same_cond(a, b) -> bool:
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same_cond(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same_cond(x, y) for x, y in zip(a, b))
    if isinstance(a, torch.Tensor):
        return a.shape == b.shape and a.dtype == b.dtype and a.device == b.device and bool(torch.equal(a, b))
    if hasattr(a, "dtype") and hasattr(a, "shape") and hasattr(a, "tobytes"):
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        if a.dtype == object:
            return all(_same_cond(x, y) for x, y in zip(a.flat, b.flat))
        if getattr(a.dtype, "hasobject", False):
            return all(_same_cond(tuple(x), tuple(y)) for x, y in zip(a.flat, b.flat))
        return bool((a == b).all())
    return bool(a == b)


def _cond_key(schedule, step) -> int:
    if len(schedule) == 1:
        return id(schedule[0].cond)
    cond = next((e.cond for e in schedule if step <= e.end_at_step), schedule[-1].cond)
    cid = id(cond)
    entry = _prompt_seen.get(cid)
    if entry is not None and entry[0] is cond:
        return entry[1]
    for rep_id, rep in _prompt_reps:
        if _same_cond(cond, rep):
            if len(_prompt_seen) < 128:
                _prompt_seen[cid] = (cond, rep_id)
            return rep_id
    if len(_prompt_reps) < 32:
        _prompt_reps.append((cid, cond))
        if len(_prompt_seen) < 128:
            _prompt_seen[cid] = (cond, cid)
    return cid


def _note_prompts(schedules_of, step):
    if _pass is None or _pass.fallback is not None:
        return
    sched = _pass._sched
    if sched is None or (not sched.active and not _pass.bcv_owns):
        return
    try:
        _prompts.append(tuple(_cond_key(s, step) for s in schedules_of()))
    except Exception:
        _prompts.append(None)


def _wrap_reconstruct_cond_batch(original):
    def reconstruct_cond_batch(c, current_step):
        _note_prompts(lambda: c, current_step)
        return original(c, current_step)

    return reconstruct_cond_batch


def _wrap_reconstruct_multicond_batch(original):
    def reconstruct_multicond_batch(c, current_step):
        _note_prompts(lambda: [prompt.schedules for prompts in c.batch for prompt in prompts], current_step)
        if _pass is not None and _pass.fallback is None and _pass.dit_speed is not None:
            with contextlib.suppress(Exception):
                if any(len(prompts) > 1 for prompts in c.batch):
                    _pass.dit_speed.note_multi_cond()
        return original(c, current_step)

    return reconstruct_multicond_batch


def _wrap_calc_cond_uncond_batch(original, *, allow_slg: bool = False):
    # Forge Neo reverses [COND, UNCOND] when 2*B splits by memory_required, starving unbatched CFG shortcuts.
    # Only reorder when Forge Neo would split into two calls anyway. Layer 2 BCV/SSSI relies on _bcv._in_call
    # (not allow_slg) so Forge Neo works regardless of whether tensorrt_extension.py or slg.py loads first.
    def calc_cond_uncond_batch(model, cond, uncond, x_in, timestep, model_options):
        if _bcv.mode in ("anchor", "cond_only", "corrector"):
            return _bcv.handle_calc_cond(original, model, cond, uncond, x_in, timestep, model_options, list_return=False)
        p = _pass
        split_cond_first = False
        opts = model_options or {}
        calc_fn = opts.get("sampler_calc_cond_batch_function")
        if (
            p is not None
            and p.fallback is None
            and not p._torch_mode
            and p.dit_speed is not None
            and model is p.patcher.model
            and p.dit_speed._cfg_shortcuts_allowed()
            and isinstance(cond, (list, tuple))
            and isinstance(uncond, (list, tuple))
            and len(cond) == 1
            and len(uncond) == 1
            and isinstance(cond[0], dict)
            and isinstance(uncond[0], dict)
            and not opts.get("model_function_wrapper")
            and (calc_fn is None or (allow_slg and guards.is_slg_cond_batch(calc_fn)))
            and not any(
                item.get(k) is not None
                for item in (cond[0], uncond[0])
                for k in ("control", "batch_indices", "area", "mask", "hooks")
            )
        ):
            with contextlib.suppress(Exception):
                c_shapes = []
                for item in (cond[0], uncond[0]):
                    ca = (item.get("model_conds") or {}).get("c_crossattn")
                    t_ca = getattr(ca, "cond", ca)
                    if isinstance(t_ca, torch.Tensor):
                        c_shapes.append(tuple(t_ca.shape))
                in_shape = [2 * x_in.shape[0], *x_in.shape[1:]]
                try:
                    req = model.memory_required(in_shape, {"c_crossattn": c_shapes}) if c_shapes else model.memory_required(in_shape)
                except TypeError:
                    req = model.memory_required(in_shape)
                split_cond_first = req >= common.mm().get_free_memory(x_in.device)
        capture_sssi = (
            _bcv.mode == "passive_sssi"
            and not _bcv._in_call
            and not _bcv.aborted
            and bool(cond)
            and (_bcv.expected_model is None or model is _bcv.expected_model)
        )
        if capture_sssi:
            _bcv._in_call = True
        try:
            if split_cond_first:
                out_cond, _ = original(model, cond, None, x_in, timestep, model_options)
                _, out_uncond = original(model, [], uncond, x_in, timestep, model_options)
                res = (out_cond, out_uncond)
            else:
                res = original(model, cond, uncond, x_in, timestep, model_options)
        finally:
            if capture_sssi:
                _bcv._in_call = False
        if capture_sssi:
            oc = res[0]
            _bcv.last_dc = oc.float().detach() if isinstance(oc, torch.Tensor) else None
        return res

    return calc_cond_uncond_batch


def _wrap_reforge_calc_cond_batch(original):
    def calc_cond_batch(model, conds, x_in, timestep, model_options):
        if _bcv.mode != "off":
            if isinstance(conds, (list, tuple)) and len(conds) == 2:
                return _bcv.handle_calc_cond(original, model, conds[0], conds[1], x_in, timestep, model_options, list_return=True)
            if _bcv.mode in ("anchor", "cond_only", "corrector") and not _bcv._in_call and (_bcv.expected_model is None or model is _bcv.expected_model):
                _bcv.aborted = True
                _bcv.last_dc = _bcv.last_du = None
        return original(model, conds, x_in, timestep, model_options)

    return calc_cond_batch


def _wrap_k_sampler(kind: str):
    def wrap(original):
        sig = inspect.signature(original)

        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            p = _pass
            if (
                p is None
                or p.fallback is not None
                or p._torch_mode
                or p._sched is None
                or setting() != SPEED_HACKS
                or _bcv.mode != "off"
            ):
                return original(*args, **kwargs)
            try:
                bound = sig.bind(*args, **kwargs)
                bound.apply_defaults()
                ba = bound.arguments
                model, x, sigmas = ba["model"], ba["x"], ba["sigmas"]
            except Exception:
                return original(*args, **kwargs)
            inner = getattr(model, "inner_model", None)
            target_m = getattr(inner, "inner_model", None)
            target_unet = getattr(getattr(target_m, "forge_objects", None), "unet", None)
            if target_m is not None and target_m not in (p.patcher, p.patcher.model, p.module) and target_unet is not p.patcher:
                return original(*args, **kwargs)
            sched = p._sched
            pred = compat.model_sampling(p.patcher.model)
            is_flow = bcv.is_flow_predictor(pred)
            allow_corr = bool(p._dit_spec.bcv_corrector) if p._dit_spec is not None else False
            return _bcv.run_sampler(
                kind, original, model, x, sigmas,
                pass_obj=p,
                is_dit=p.arch.is_dit,
                is_flow=is_flow,
                warmup=sched.warmup,
                tail=sched.tail,
                quality=sched.quality,
                allow_corrector=allow_corr,
                get_prompt_sig=lambda: (tuple(_prompts), p._sched_lora_strengths),
                is_pass_live=lambda: _pass is p and p.fallback is None and not p._torch_mode and p._sched is not None,
                extra_args=ba.get("extra_args"),
                callback=ba.get("callback"),
                disable=ba.get("disable"),
                eta=float(ba.get("eta", 1.0) if ba.get("eta") is not None else 1.0),
                s_noise=float(ba.get("s_noise", 1.0) if ba.get("s_noise") is not None else 1.0),
                s_churn=float(ba.get("s_churn", 0.0) if ba.get("s_churn") is not None else 0.0),
                rf_noise_scale=float(getattr(pred, "noise_scale", 1.0) or 1.0),
                noise_sampler=ba.get("noise_sampler"),
                orig_args=args,
                orig_kwargs=kwargs,
            )

        return wrapped

    return wrap


def _hook(owner, name, wrap, *, rebind: bool = False):
    key = (owner, name)
    if key in _installed:
        return
    current = getattr(owner, name)
    if not hasattr(current, "_trt_original"):
        replacement = wrap(current)
        replacement._trt_original = current
        setattr(owner, name, replacement)
        if rebind:
            for module in list(sys.modules.values()):
                namespace = getattr(module, "__dict__", None)
                if isinstance(namespace, dict) and namespace.get(name) is current:
                    setattr(module, name, replacement)
    _installed.add(key)


_missing_mods = set()


def _import_optional(mod_name: str):
    if mod_name in _missing_mods and mod_name not in sys.modules:
        return None
    try:
        return importlib.import_module(mod_name)
    except Exception:
        _missing_mods.add(mod_name)
        return None


def _hook_failed(message: str):
    if message not in _hook_failures:
        _hook_failures.add(message)
        logger.warning(message)


def install_hooks():
    from modules import processing

    sampler_mod = compat.sampling_module()
    _hook(compat.unet_class(), "forward", _wrap_forward)
    seen_dit = set()
    for spec in dit_specs.all_specs():
        dit_cls = compat.dit_class(spec.kind)
        if dit_cls is not None and dit_cls not in seen_dit:
            seen_dit.add(dit_cls)
            _hook(dit_cls, "forward", _wrap_dit_forward)
    _hook(processing.StableDiffusionProcessing, "close", _wrap_end_pass)
    _hook(sampler_mod, "sampling_prepare", _wrap_prepare, rebind=True)
    _hook(sampler_mod, "sampling_cleanup", _wrap_end_pass, rebind=True)
    _hook(common.mm(), "free_memory", trt_model.wrap_free_memory, rebind=True)
    _hook(common.mm(), "get_free_memory", trt_model.wrap_get_free_memory, rebind=True)
    _hook(common.mm(), "unload_all_models", trt_model.wrap_unload_all, rebind=True)
    if compat.is_neo():
        try:
            from backend.sampling import sampling_function as neo_sf

            if callable(getattr(neo_sf, "calc_cond_uncond_batch", None)):
                _hook(neo_sf, "calc_cond_uncond_batch", _wrap_calc_cond_uncond_batch, rebind=True)
            for slg_name in ("slg.py", "modules.processing_scripts.slg"):
                slg_mod = sys.modules.get(slg_name)
                if slg_mod is None or (slg_mod, "_calc_cond_uncond_batch") in _installed:
                    continue
                cur = getattr(slg_mod, "_calc_cond_uncond_batch", None)
                if callable(cur) and not getattr(cur, "_trt_slg_cond_first", False):
                    base = getattr(cur, "_trt_original", cur)
                    wrapped = _wrap_calc_cond_uncond_batch(base, allow_slg=True)
                    wrapped._trt_original = base
                    wrapped._trt_slg_cond_first = True
                    slg_mod._calc_cond_uncond_batch = wrapped
                _installed.add((slg_mod, "_calc_cond_uncond_batch"))
        except Exception as e:
            logger.debug(f"Couldn't hook Forge Neo's calc_cond_uncond_batch for COND-first split ordering: {e}")
    else:
        try:
            from ldm_patched.modules import ops as ldm_ops

            if (ldm_ops, "cast_bias_weight") not in _installed and torch_fallback.needs_async_offload_fix(ldm_ops, common.mm()):
                _hook(ldm_ops, "cast_bias_weight", torch_fallback.wrap_cast_bias_weight, rebind=True)
                logger.debug("Applied record_stream workaround for reForge's --async-offload cast_bias_weight.")
        except Exception as e:
            logger.debug(f"Couldn't check reForge's cast_bias_weight for --async-offload workaround: {e}")
        # Hook comfy.samplers on modern reForge; only probe legacy ldm_patched.modules.samplers when comfy is absent.
        for mod_name in ("comfy.samplers", "ldm_patched.modules.samplers"):
            cmod = _import_optional(mod_name)
            if cmod is not None and callable(getattr(cmod, "calc_cond_batch", None)):
                _hook(cmod, "calc_cond_batch", _wrap_reforge_calc_cond_batch, rebind=True)
                break
    k_mods = ["k_diffusion.sampling", "k_diff.k_diffusion.sampling"]
    comfy_k = _import_optional("comfy.k_diffusion.sampling")
    k_mods.append("comfy.k_diffusion.sampling" if comfy_k is not None else "ldm_patched.k_diffusion.sampling")
    for mod_name in k_mods:
        kmod = comfy_k if mod_name == "comfy.k_diffusion.sampling" else _import_optional(mod_name)
        if kmod is None:
            continue
        for fn_name in bcv.SUPPORTED_SAMPLERS:
            if callable(getattr(kmod, fn_name, None)):
                _hook(kmod, fn_name, _wrap_k_sampler(fn_name[len("sample_"):]), rebind=True)
    try:
        vae_cls = compat.vae_class()
        _hook(vae_cls, "decode", _wrap_vae(vae_run.decode, "decoder", "decode", "samples_in", check_options=True))
        _hook(vae_cls, "encode", _wrap_vae(vae_run.encode, "encoder", "encode", "pixel_samples"))
    except Exception as e:
        _hook_failed(f"Couldn't hook the WebUI's VAE, so it always runs on PyTorch: {e}")
    try:
        from modules import sd_vae

        for fn_name in ("reload_vae_weights", "restore_vae_weights"):
            if callable(getattr(sd_vae, fn_name, None)):
                _hook(sd_vae, fn_name, _wrap_vae_reload, rebind=True)
    except Exception as e:
        logger.debug(f"Couldn't hook sd_vae reload helpers: {e}")
    try:
        from modules import sd_samplers_cfg_denoiser

        _hook(sd_samplers_cfg_denoiser.CFGDenoiser, "forward", _wrap_denoiser)
    except Exception as e:
        _hook_failed(f"Couldn't hook the WebUI's CFG denoiser, so Speed Hacks never skip a step: {e}")
    try:
        from modules import sd_samplers_kdiffusion

        # AlterSampler and LCMSampler subclass KDiffusionSampler; AlterSampler overrides get_sigmas without calling super.
        classes = [sd_samplers_kdiffusion.KDiffusionSampler]
        for cls in classes:
            classes.extend(c for c in cls.__subclasses__() if c not in classes)
            if "get_sigmas" in cls.__dict__:
                _hook(cls, "get_sigmas", _wrap_get_sigmas)
    except Exception as e:
        _hook_failed(f"Couldn't hook the WebUI's sampler schedules, so Speed Hacks place their start and end shares by call count: {e}")
    try:
        from modules import prompt_parser

        _hook(prompt_parser, "reconstruct_cond_batch", _wrap_reconstruct_cond_batch, rebind=True)
        _hook(prompt_parser, "reconstruct_multicond_batch", _wrap_reconstruct_multicond_batch, rebind=True)
    except Exception as e:
        _hook_failed(f"Couldn't hook the WebUI's prompt schedules, so Speed Hacks see prompt edits a call late: {e}")


# Each batch starts on the engine that fits it best rather than the one the last batch ended on.
def new_batch():
    trt_model.clear_last_used()
    diagnostics.reset_batch()


def new_generation(p=None):
    global _latest_sigmas
    end_pass()
    common.new_generation()
    _latest_sigmas = None
    diagnostics.reset_diagnostics()
    diagnostics.detach_and_clear_infotext(p)
    diagnostics.set_generation(p)
    if setting() not in (AUTOMATIC, SPEED_HACKS):
        trt_model.unload_inactive()
    else:
        refits.trim()
        strips.trim_pinned()
        staging.trim_pin_pool()
        vae_run.prewarm()
    try:
        install_hooks()
    except Exception as e:
        notify(f"Couldn't hook reForge's sampler, so the engines don't run: {e}", e)
