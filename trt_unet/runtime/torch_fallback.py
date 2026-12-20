# PyTorch UNet fallback helpers: unloading/loading, CPU weight snapshotting & fast pointer restore,
# double-buffered pinned-DMA GPU slab upload with in-place LoRA merge, and reForge --async-offload stream fix.
import collections
import contextlib
import inspect
import sys

import torch

from . import guards, trt_model
from .. import common, compat, profiles
from ..engine import refits, staging, working
from ..common import inference_mode, logger
from ..engine.weights import EffectiveWeights

_BackupWeight = collections.namedtuple("Dimension", ["weight", "inplace_update"])
_MISSING = object()


class _CallTorch(Exception):
    # Raised by Pass.run to run a call on PyTorch (either side-by-side with a resident engine or while paused in _torch_mode).
    pass


# Returns the error for its traceback unless it is a RuntimeError (whose message is complete on its own).
def unexpected(error):
    return None if isinstance(error, RuntimeError) else error


@inference_mode
def unload_torch_unet(patcher):
    mm = common.mm()
    unloaded = False
    for lm in trt_model.loaded_entries(patcher):
        ram_loaded = callable(getattr(lm.model, "loaded_ram_size", None)) and lm.model.loaded_ram_size() > 0
        if lm.model_loaded_memory() > 0 or ram_loaded:
            lm.model_unload()
            mm.current_loaded_models.remove(lm)
            unloaded = True
    if unloaded:
        mm.soft_empty_cache(force=True)


@inference_mode
def load_torch_unet(patcher, shape):
    estimate = patcher.model_options.get("memory_peak_estimation_modifier", patcher.memory_required)
    required = estimate(list(shape)) + getattr(patcher, "extra_preserved_memory_during_sampling", 0)
    if callable(getattr(patcher, "has_online_lora", None)) and patcher.has_online_lora():
        try:
            from backend import utils as neo_utils

            required += neo_utils.nested_compute_size(
                patcher.weight_wrapper_patches,
                element_size=neo_utils.dtype_to_element_size(patcher.model.computation_dtype),
            )
        except Exception:
            pass
    cnet_models = guards.controlnet_models(patcher)
    if cnet_models:
        required += guards.controlnet_infer_bytes(patcher)
    with common.evictable():
        common.mm().load_models_gpu([patcher, *cnet_models], memory_required=required)


class TorchFallbackMixin:
    def _snapshot_torch_cpu(self):
        # Hold references to the UNet's existing CPU weights before partially_load moves them to VRAM so unloading
        # simply restores the CPU pointers (~50ms) instead of copying 4.8 GiB back over PCIe (~3.3s). Skipped on
        # RAM-constrained hosts so we never hold extra RAM pressure when free RAM is tight.
        # Under NO_VRAM with LoRAs, reForge/Neo attaches tiny LowVramPatch hooks (a few KB in loaded_size) while leaving
        # every weight parameter on CPU; verify parameters directly instead of requiring loaded_size() == 0.
        if (
            self._torch_snap is not None
            or self.patcher.loaded_size() > (16 << 20)
            or getattr(self.patcher, "backup", None)
            or (callable(getattr(self.patcher, "is_dynamic", None)) and self.patcher.is_dynamic())
        ):
            return
        if (
            getattr(self.patcher, "weight_inplace_update", False)
            or getattr(self.patcher, "is_injected", False)
            or getattr(self.patcher, "ejected", False)
            or getattr(self.patcher, "weight_wrapper_patches", None)
            or getattr(self.patcher, "pinned", None)
        ):
            return
        model = getattr(self.patcher, "model", None)
        if not isinstance(model, torch.nn.Module):
            return
        uuid = getattr(self.patcher, "patches_uuid", None)
        cur_uuid = getattr(model, "current_weight_patches_uuid", None)
        if cur_uuid not in (None, uuid):
            return
        try:
            if refits.memory()[0] < self.patcher.model_size() + (2 << 30):
                return
        except Exception:
            return
        off = torch.device(self.patcher.offload_device)
        if off.type != "cpu":
            return
        params, bufs, attrs = [], [], []
        for mod in model.modules():
            for name, p in mod._parameters.items():
                if p is not None:
                    if p.device != off or type(p) is not torch.nn.Parameter or type(p.data) is not torch.Tensor:
                        return
                    params.append((mod, name, p, p.data))
            for name, b in mod._buffers.items():
                if b is not None and b.device == off:
                    bufs.append((mod, name, b))
            a = {
                k: (list(mod.__dict__[k]) if isinstance(mod.__dict__[k], list) else mod.__dict__[k]) if k in mod.__dict__ else _MISSING
                for k in ("weight_function", "bias_function")
            }
            for k in compat.SNAPSHOT_ATTRS:
                a[k] = mod.__dict__.get(k, _MISSING)
            attrs.append((mod, a))
        state = (
            getattr(model, "model_lowvram", True),
            getattr(model, "lowvram_patch_counter", 0),
            getattr(model, "model_loaded_weight_memory", 0),
            model.__dict__.get("device", _MISSING),
            uuid,
            self.patcher.__dict__.get("current_device", _MISSING),
            model.__dict__.get("model_offload_buffer_memory", _MISSING),
            cur_uuid,
        )
        self._torch_snap = (params, bufs, attrs, state)

    def _restore_torch_snap(self, snap):
        params, bufs, attrs, state = snap
        with torch.inference_mode():
            if hasattr(self.patcher, "unpatch_hooks"):
                self.patcher.unpatch_hooks()
            if hasattr(self.patcher, "unpin_all_weights"):
                self.patcher.unpin_all_weights()
            self.patcher.backup.clear()
            for mod, name, p, cpu_data in params:
                p.data = cpu_data
                mod._parameters[name] = p
            for mod, name, cpu_buf in bufs:
                mod._buffers[name] = cpu_buf
            for mod, a in attrs:
                for k, v in a.items():
                    if v is _MISSING:
                        mod.__dict__.pop(k, None)
                    elif k in ("weight_function", "bias_function") and isinstance(v, list):
                        mod.__dict__[k] = list(v)
                    else:
                        mod.__dict__[k] = v
            m = self.patcher.model
            m.model_lowvram, m.lowvram_patch_counter, m.model_loaded_weight_memory, m_dev, _, p_dev, offload_buf, cur_uuid = state
            m.current_weight_patches_uuid = cur_uuid
            if m_dev is _MISSING:
                m.__dict__.pop("device", None)
            else:
                m.device = m_dev
            if p_dev is _MISSING:
                self.patcher.__dict__.pop("current_device", None)
            else:
                self.patcher.current_device = p_dev
            if offload_buf is _MISSING:
                m.__dict__.pop("model_offload_buffer_memory", None)
            else:
                m.model_offload_buffer_memory = offload_buf

    def _fast_load_torch_unet(self, dev: torch.device):
        # Streams CPU UNet parameters into <=64 MiB GPU slabs (ordered by ModelPatcher._load_list() so partially_unload
        # releases them incrementally) via double-buffered pinned DMA and merges standard LoRAs in-place on GPU, so
        # reForge/Neo's partially_load() only performs bookkeeping instead of 1,680 pageable copies.
        if self._torch_snap is None or dev.type != "cuda":
            return
        entries = compat.load_list_entries(self.patcher)
        if entries is None:
            return
        model = self.patcher.model
        off = torch.device(self.patcher.offload_device)
        patches = getattr(self.patcher, "patches", None) or {}
        if patches:
            self.weights.refresh(keep_act_scales=self._lora_transitioned)
        use_lora = bool(patches) and self.weights.patches is patches and self.weights.module is getattr(model, "diffusion_model", None)
        prefix_dm = "diffusion_model."
        align256, align16 = lambda n: (n + 255) & ~255, staging.align16
        safe_dtypes = (torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.int32, torch.int64, torch.uint8, torch.int8)
        lora_dtypes = (torch.float16, torch.bfloat16, torch.float32)

        param_refs = collections.Counter(id(p) for mod in model.modules() for p in mod._parameters.values() if p is not None)

        def _ok_param(mod, name, p, dtypes) -> bool:
            return (
                p.device == off
                and param_refs[id(p)] == 1
                and type(p.data) is torch.Tensor
                and p.data.dtype in dtypes
                and p.data.is_contiguous()
                and p.numel() > 0
                and not callable(getattr(mod, f"convert_{name}", None))
            )

        slab_cap = 64 << 20
        slab_groups, cur_direct, cur_lora, cur_bytes, lora_mods, seen_p = [], [], [], 0, [], set()
        for prefix, mod, param_names in entries:
            mod_patched, mod_direct = [], []
            for name in param_names:
                p = mod._parameters.get(name)
                if p is None or id(p) in seen_p:
                    continue
                seen_p.add(id(p))
                full_key = f"{prefix}.{name}" if prefix else name
                if full_key in patches:
                    mod_patched.append((name, full_key, p))
                elif _ok_param(mod, name, p, safe_dtypes):
                    d = p.data
                    nb = d.numel() * d.element_size()
                    mod_direct.append((p, d, nb, align256(nb)))
            # Patched modules without ldm_patched_cast_weights/comfy_cast_weights/parameters_manual_cast are skipped by partially_unload(); leave to WebUI.
            if mod_patched and not compat.has_cast_weights(mod):
                continue
            mod_lora = []
            if mod_patched and use_lora and not compat.is_patched_weights(mod):
                cand, ok_mod = [], True
                for name, full_key, p in mod_patched:
                    if not full_key.startswith(prefix_dm) or not _ok_param(mod, name, p, lora_dtypes):
                        ok_mod = False
                        break
                    short = full_key[len(prefix_dm):]
                    items = self.weights.fast_lora(short) if self.weights.params.get(short) is p else None
                    if items is None or any((u.is_cuda and u.device != dev) or (dn.is_cuda and dn.device != dev) for u, dn, _ in items):
                        ok_mod = False
                        break
                    d = p.data
                    nb = d.numel() * d.element_size()
                    cand.append((full_key, p, d, items, nb, align256(nb)))
                if ok_mod and cand:
                    mod_lora = cand
                    lora_mods.append(mod)
            mod_bytes = sum(x[3] for x in mod_direct) + sum(x[5] for x in mod_lora)
            if mod_bytes == 0:
                continue
            if cur_bytes > 0 and cur_bytes + mod_bytes > slab_cap:
                slab_groups.append((cur_direct, cur_lora))
                cur_direct, cur_lora, cur_bytes = [], [], 0
            cur_direct.extend(mod_direct)
            cur_lora.extend(mod_lora)
            cur_bytes += mod_bytes
        if cur_bytes > 0:
            slab_groups.append((cur_direct, cur_lora))

        slab_sizes, direct_plan, lora_plan = [], [], []
        for slab_idx, (s_direct, s_lora) in enumerate(slab_groups):
            s_off = 0
            for p, d, nb, anb in s_direct:
                direct_plan.append((slab_idx, s_off, p, d, nb, anb))
                s_off += anb
            for full_key, p, d, items, nb, anb in s_lora:
                lora_plan.append((slab_idx, s_off, full_key, p, d, items, nb))
                s_off += anb
            slab_sizes.append(s_off)

        total_aligned = sum(slab_sizes)
        if total_aligned < (32 << 20):
            return

        slabs = []
        pin_backing = pins = lora_gbufs = copy_stream = compute_stream = None
        mutated = synced = failed = False
        try:
            with common.on_device(dev):
                slabs = [torch.empty(s_total, dtype=torch.uint8, device=dev) for s_total in slab_sizes]
                chunk = min(slab_cap, total_aligned)
                pin_backing = staging.acquire_pins(chunk)
                pins = [s[:chunk] for s in pin_backing]
                max_lora_bytes = max(
                    (
                        sum(align16(t.numel() * t.element_size()) for u, dn, _ in items for t in (u, dn) if not t.is_cuda)
                        for _, _, _, _, _, items, _ in lora_plan
                    ),
                    default=0,
                )
                if max_lora_bytes > 0:
                    lora_gbufs = [torch.empty(max_lora_bytes, dtype=torch.uint8, device=dev) for _ in range(2)]
                copy_stream = torch.cuda.Stream(device=dev)
                compute_stream = torch.cuda.current_stream(dev)
                ev_alloc = torch.cuda.Event()
                ev_alloc.record(compute_stream)
                copy_stream.wait_event(ev_alloc)
                ev_copy = [torch.cuda.Event() for _ in range(2)]
                ev_lora_use = [torch.cuda.Event() for _ in range(2)]
                slot_used, lora_used = [False, False], [False, False]

                slot, p_off, cur_slab, s_base = 0, 0, -1, 0

                def flush_direct():
                    nonlocal slot, p_off
                    if p_off <= 0:
                        return
                    with torch.cuda.stream(copy_stream):
                        slabs[cur_slab][s_base : s_base + p_off].copy_(pins[slot][:p_off], non_blocking=True)
                        ev_copy[slot].record(copy_stream)
                    slot_used[slot] = True
                    slot ^= 1
                    if slot_used[slot]:
                        ev_copy[slot].synchronize()
                    p_off = 0

                for slab_idx, s_off, p, d, nb, anb in direct_plan:
                    if slab_idx != cur_slab or p_off + anb > chunk:
                        flush_direct()
                        cur_slab, s_base = slab_idx, s_off
                    view = slabs[slab_idx][s_off : s_off + nb].view(d.dtype).view(d.shape)
                    if anb > chunk:
                        view.copy_(d)
                        s_base = s_off + anb
                    else:
                        pins[slot][p_off : p_off + nb].view(d.dtype).view(d.shape).copy_(d)
                        p_off += anb
                    mutated = True
                    p.data = view
                flush_direct()

                if lora_plan:
                    def stage_lora(idx):
                        slab_idx, off_s, full_key, p, d, items, nb = lora_plan[idx]
                        sview = slabs[slab_idx][off_s : off_s + nb].view(d.dtype).view(d.shape)
                        base_end = align16(nb)
                        l_tensors = [t if (t.is_cuda or t.is_contiguous()) else t.contiguous() for u, dn, _ in items for t in (u, dn)]
                        packed = staging.plan_pack(l_tensors, dev) if any(not t.is_cuda for t in l_tensors) else None
                        offsets, l_total, l_pin = packed if packed is not None else (None, 0, 0)
                        if base_end + l_pin > chunk:
                            return None, sview, d, items, full_key, p
                        sl = idx & 1
                        if slot_used[sl]:
                            ev_copy[sl].synchronize()
                        pbuf = pins[sl]
                        pbuf[:nb].view(d.dtype).view(d.shape).copy_(d)
                        if l_pin > 0:
                            staging.fill_pinned(l_tensors, offsets, pbuf[base_end:])
                        with torch.cuda.stream(copy_stream):
                            if lora_used[sl]:
                                copy_stream.wait_event(ev_lora_use[sl])
                            slabs[slab_idx][off_s : off_s + nb].copy_(pbuf[:nb], non_blocking=True)
                            if l_total > 0:
                                staging.dma_packed(l_tensors, offsets, l_total, l_pin, lora_gbufs[sl], pbuf[base_end:] if l_pin > 0 else None)
                            ev_copy[sl].record(copy_stream)
                        slot_used[sl] = True
                        gviews = staging.staged_views(l_tensors, offsets, lora_gbufs[sl]) if l_total > 0 else l_tensors
                        g_items = [(gviews[2 * i], gviews[2 * i + 1], sc) for i, (_, _, sc) in enumerate(items)]
                        return sl, sview, d, g_items, full_key, p

                    staged = stage_lora(0)
                    for idx in range(len(lora_plan)):
                        sl, sview, d, g_items, full_key, p = staged
                        if idx + 1 < len(lora_plan):
                            staged = stage_lora(idx + 1)
                        if sl is None:
                            sview.copy_(d)
                            g_ready = [(u if u.is_cuda else u.to(dev), dn if dn.is_cuda else dn.to(dev), sc) for u, dn, sc in g_items]
                            EffectiveWeights.apply_fast_lora(sview, g_ready, d.dtype, out=sview)
                            del g_ready
                        else:
                            compute_stream.wait_event(ev_copy[sl])
                            EffectiveWeights.apply_fast_lora(sview, g_items, d.dtype, out=sview)
                            ev_lora_use[sl].record(compute_stream)
                            lora_used[sl] = True
                        mutated = True
                        p.data = sview
                        self.patcher.backup[full_key] = _BackupWeight(d, False)

                copy_stream.synchronize()
                compute_stream.synchronize()
                synced = True
                for mod in lora_mods:
                    compat.mark_patched_weights(mod)
                self._torch_fast_loaded = True
        except BaseException as e:
            failed = True
            if isinstance(e, Exception):
                common.clear_traceback(e)
                logger.debug(f"Couldn't fast-upload PyTorch UNet weights; falling back to reForge loader: {e}")
            else:
                raise
        finally:
            if not synced:
                streams_ok = True
                for s in (copy_stream, compute_stream):
                    if s is not None:
                        try:
                            s.synchronize()
                        except Exception:
                            streams_ok = False
                synced = streams_ok
            if synced and pin_backing is not None:
                staging.release_pins(pin_backing)
            if failed:
                if mutated and self._torch_snap is not None:
                    with contextlib.suppress(Exception):
                        self._restore_torch_snap(self._torch_snap)
                slabs.clear()
                slabs = None
            pin_backing = pins = lora_gbufs = None

    def _unload_torch_weights(self, force: bool = False):
        snap, self._torch_snap = self._torch_snap, None
        fast_loaded, self._torch_fast_loaded = self._torch_fast_loaded, False
        if not force and not self._torch_partial and not fast_loaded:
            return
        self._torch_partial = False
        is_dyn = callable(getattr(self.patcher, "is_dynamic", None)) and self.patcher.is_dynamic()
        base_lowvram = snap[3][1] if snap is not None else 0
        base_loaded = snap[3][2] if snap is not None else 0
        cur_uuid = getattr(self.patcher.model, "current_weight_patches_uuid", None)
        ext_unloaded = (
            snap is not None
            and cur_uuid not in (None, snap[3][4])
            and self.patcher.loaded_size() <= base_loaded
            and not trt_model.loaded_entries(self.patcher)
        )
        no_extra = (
            not fast_loaded
            and self.patcher.loaded_size() <= base_loaded
            and getattr(self.patcher.model, "lowvram_patch_counter", 0) <= base_lowvram
        )
        if not force and not is_dyn and (ext_unloaded or no_extra):
            self.weights.refresh(keep_act_scales=self._lora_transitioned)
            return
        restored = False
        if snap is not None and (force or fast_loaded or bool(trt_model.loaded_entries(self.patcher))):
            if getattr(self.patcher, "patches_uuid", None) == snap[3][4] and (force or cur_uuid in (None, snap[3][4])):
                try:
                    dev = common.device()
                    if dev.type == "cuda":
                        with contextlib.suppress(Exception):
                            torch.cuda.synchronize(dev)
                    self._restore_torch_snap(snap)
                    restored = True
                except Exception as e:
                    logger.debug(f"Couldn't fast-restore temporary PyTorch UNet weights: {e}")
        snap = None
        if not restored:
            try:
                with torch.inference_mode():
                    self.patcher.partially_unload(self.patcher.offload_device, sys.maxsize)
                    if is_dyn and callable(getattr(self.patcher, "partially_unload_ram", None)):
                        self.patcher.partially_unload_ram(sys.maxsize)
            except Exception as e:
                logger.debug(f"Couldn't offload temporary PyTorch UNet weights: {e}")
        self.weights.refresh(keep_act_scales=self._lora_transitioned)
        common.mm().soft_empty_cache(force=True)

    def _drop_coexist_torch(self) -> bool:
        if not self._torch_partial:
            return False
        if not self._torch_mode:
            self._no_coexist = True
        self._unload_torch_weights()
        return True

    def _rollback_torch_load(self):
        if self._torch_snap is not None:
            self._unload_torch_weights(force=True)
            return
        self._torch_partial = self._torch_fast_loaded = False
        with contextlib.suppress(Exception), torch.inference_mode():
            if hasattr(self.patcher, "detach"):
                self.patcher.detach()
            else:
                self.patcher.partially_unload(self.patcher.offload_device, sys.maxsize)
        with contextlib.suppress(Exception):
            self.weights.refresh(keep_act_scales=self._lora_transitioned)
        with contextlib.suppress(Exception):
            common.mm().soft_empty_cache(force=True)

    @staticmethod
    def _put_attr(obj, name: str, value):
        if value is None:
            obj.__dict__.pop(name, None)
        else:
            setattr(obj, name, value)

    @classmethod
    def _unwrap_attr(cls, obj, name: str):
        cur = obj.__dict__.get(name)
        if hasattr(cur, "_trt_before"):
            cls._put_attr(obj, name, cur._trt_before)

    @classmethod
    @contextlib.contextmanager
    def _raw_attr(cls, obj, name: str):
        saved = obj.__dict__.get(name, _MISSING)
        raw = saved
        while hasattr(raw, "_trt_before"):
            raw = raw._trt_before
        if raw is not saved:
            cls._put_attr(obj, name, raw)
        try:
            yield
        finally:
            if raw is not saved:
                obj.__dict__[name] = saved

    def _torch_act_bytes(self, shape: tuple) -> int:
        sb, sh, sw, _ = shape
        prec = self.model.record.precision if self.model is not None else None
        est = working.call_bytes(self.arch, self.patcher, sb, sw * self.arch.downscale, sh * self.arch.downscale, precision=prec)
        full_shape = list(self.arch.latent_shape(sb, sh, sw, self.channels))
        with contextlib.suppress(Exception), self._raw_attr(self.patcher.model, "memory_required"):
            pt = self.patcher.memory_required(full_shape)
            if pt and pt != float("inf"):
                est = max(est, int(pt))
        return est

    def _can_coexist_torch(self, dev, shape: tuple) -> tuple:
        if self._no_coexist or self.model is None:
            return False, 0, 0
        headroom = max(common.padded(self._anchor_act_bytes()), common.padded(self._torch_act_bytes(shape)), 1024 << 20)
        missing = 0 if self._torch_partial else max(0, self.patcher.model_size() - self.patcher.loaded_size())
        want = headroom + missing
        return common.obtainable(dev, keep=[self.patcher, *self._cnet_models], engines=False, at_least=want) >= want, headroom, missing

    def _ensure_torch_loaded(self, dev, act_room: int, missing: int, keep, *, partial_ok: bool, err_msg: str):
        if not self._torch_partial and missing > 0:
            loading = False
            try:
                had = common.make_room(missing + act_room, dev, keep)
                budget = min(max(0, had - act_room), missing) if partial_ok else missing
                self._snapshot_torch_cpu()
                full = budget >= missing
                loading = True
                with torch.inference_mode():
                    if full:
                        self._fast_load_torch_unet(dev)
                    # +1 MiB triggers reForge's full_load branch (strict >), avoiding lowvram tail-module loops.
                    # Even budget == 0 must run partially_load so LowVramPatch hooks stream CPU weights safely.
                    self.patcher.partially_load(dev, extra_memory=missing + (1 << 20) if full else budget)
                self._torch_partial = True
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
        if self._sched is not None:
            self._sched.release()
        if self.tracker is not None:
            self.tracker.check = None
        self._shslg_tables = self._shslg_stash = self._dit_sigma_cache = None
        self._shslg_consts.clear()
        self._feeds.clear()
        self._hold(self.patcher, *self._cnet_models)
        for m in trt_model.loaded_models(opened_only=True):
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


def needs_async_offload_fix(ldm_ops, mm) -> bool:
    # With --async-offload (NUM_STREAMS > 1), reForge's cast_bias_weight lacks record_stream(current_stream) on
    # offload-stream temporaries, letting --cuda-malloc overwrite weights still read by current_stream.
    if getattr(mm, "NUM_STREAMS", 1) <= 1 or callable(getattr(ldm_ops, "uncast_bias_weight", None)):
        return False
    cbw = getattr(ldm_ops, "cast_bias_weight", None)
    if not callable(cbw):
        return False
    orig = getattr(cbw, "_trt_original", cbw)
    try:
        cbw_src = inspect.getsource(orig)
    except (OSError, TypeError):
        return callable(getattr(mm, "get_offload_stream", None))
    if "get_offload_stream" not in cbw_src or "record_stream" in cbw_src:
        return False
    cast_to = getattr(mm, "cast_to", None)
    if callable(cast_to):
        with contextlib.suppress(OSError, TypeError):
            if "record_stream" in inspect.getsource(cast_to):
                return False
    return True


def wrap_cast_bias_weight(original):
    def cast_bias_weight(s, *args, **kwargs):
        result = original(s, *args, **kwargs)
        if isinstance(result, tuple) and len(result) == 2 and getattr(common.mm(), "NUM_STREAMS", 1) > 1:
            weight, bias = result
            for t, attr in ((weight, "weight"), (bias, "bias")):
                if isinstance(t, torch.Tensor) and t is not getattr(s, attr, None) and t.is_cuda:
                    t.record_stream(torch.cuda.current_stream(t.device))
        return result

    return cast_bias_weight
