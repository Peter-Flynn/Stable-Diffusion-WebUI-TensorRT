# Engine input feed preparation for UNet and DiT sampling passes: ControlNet zero-slab & slot injection,
# MOSS reference KV caching, DiT spatial padding, context-repeat/RoPE/SLG skip-mask caches, and CFG batch slicing.
import contextlib
import math

import torch

from .. import common, compat
from ..dit import models as dit, specs as dit_specs


class FeedError(Exception):
    pass


def deep_prompt(arch, feed: dict) -> tuple:
    out_ch = arch.out_channels or 4
    sample = feed["sample"]
    extra_ch = sample[:, out_ch:] if (sample.ndim >= 4 and sample.shape[1] > out_ch) else None
    if extra_ch is not None:
        return (feed["encoder_hidden_states"], feed.get("y"), extra_ch)
    return (feed["encoder_hidden_states"], feed.get("y"))


def _slice_ref(t, b: int, take):
    if isinstance(t, torch.Tensor):
        if t.shape[0] == b:
            return take(t)
        if 1 < t.shape[0] < b and b % t.shape[0] == 0:
            return take(dit.match_batch(t, b))
    return t


def slice_extra_conds(extra_conds: dict, b: int, take):
    if not extra_conds:
        return None
    extra_sub = {}
    for ek, ev in extra_conds.items():
        if ev is None:
            continue
        if ek == "ref_latents":
            extra_sub[ek] = [_slice_ref(r, b, take) for r in ev]
        elif ek == "ref_kv":
            extra_sub[ek] = _slice_ref(ev, b, take)
        elif isinstance(ev, torch.Tensor):
            ef = ev.reshape(-1) if (ek == "degrade_sigma" or ev.ndim <= 1) else ev
            if ef.shape[0] == 1 or (ef.shape[0] > 0 and b % ef.shape[0] == 0):
                ef = dit.match_batch(ef, b)
            extra_sub[ek] = take(ef) if ef.shape[0] == b else ev
        else:
            extra_sub[ek] = ev
    return extra_sub


class FeedBuilder:
    def __init__(self, arch, module, dit_spec, first_record):
        self.arch = arch
        self.module = module
        self.dit_spec = dit_spec
        self._patch_spatial = (
            (arch.multiple // arch.downscale) if (dit_spec is not None and arch.downscale > 0) else (dit_spec.patch_spatial if dit_spec is not None else 1)
        )
        self.takes_y = bool(arch.adm_channels)
        self.takes_guidance = bool(getattr(arch, "has_guidance", False))
        self.skip_count = first_record.skip_count if (dit_spec is not None and dit_spec.skip_blocks) else 0
        self.ctrl_slots = first_record.ctrl_slots if not arch.is_dit else ()
        self._ctrl_supported_in = frozenset(idx for _, kind, idx, _, _ in self.ctrl_slots if kind == "input")
        self._ctrl_supported_out = frozenset(idx for _, kind, idx, _, _ in self.ctrl_slots if kind == "output")
        self._ctrl_has_mid = any(kind == "middle" for _, kind, _, _, _ in self.ctrl_slots)
        self._ctrl_zero_slab = None
        self._ctrl_zero_cache = {}
        self._ctrl_dims_cache = {}
        self._rope_cache = {}
        self._ctx_rep_cache = None
        self._skip_masks = {}
        self._moss_ref_kv_cache = None
        self._moss_dyn_kv_cache = None

    def clear(self):
        self._rope_cache.clear()
        self._skip_masks.clear()
        self._ctrl_zero_slab = None
        self._ctrl_zero_cache.clear()
        self._ctrl_dims_cache.clear()
        self._ctx_rep_cache = None
        self._moss_ref_kv_cache = None
        self._moss_dyn_kv_cache = None

    def invalidate_lora(self):
        self._moss_ref_kv_cache = None
        self._moss_dyn_kv_cache = None

    def pad_dit_input(self, x, context):
        orig_spatial = None
        spec = self.dit_spec
        if spec is not None:
            if spec.context_ndim == 3 and context.ndim > 3:
                context = context.reshape(context.shape[0], -1, context.shape[-1])
            ps = self._patch_spatial
            if ps > 1:
                orig_h, orig_w = x.shape[-2], x.shape[-1]
                pad_h, pad_w = (-orig_h) % ps, (-orig_w) % ps
                if pad_h or pad_w:
                    orig_spatial = (x.shape[2], orig_h, orig_w) if x.ndim == 5 else (orig_h, orig_w)
                    pad_spec = (0, pad_w, 0, pad_h, 0, 0) if x.ndim == 5 else (0, pad_w, 0, pad_h)
                    x = torch.nn.functional.pad(x, pad_spec, mode="circular")
        return x, context, orig_spatial

    def prepare_moss_ref_kv(self, weights, extra_conds, dev, dtype, *, lora_transitioned: bool = False):
        if self.arch.kind != "moss_image" or not extra_conds or not extra_conds.get("ref_latents"):
            return extra_conds
        if extra_conds.get("ref_kv") is not None:
            return extra_conds
        refs = tuple(extra_conds["ref_latents"])
        rkv = None
        if compat.is_neo() and not lora_transitioned:
            with contextlib.suppress(Exception):
                from backend.args import dynamic_args as dyn

                cand = getattr(dyn, "moss_ref_kv", None)
                if isinstance(cand, torch.Tensor) and cand.ndim == 5:
                    n_ref = sum(int(r.shape[-2]) * int(r.shape[-1]) for r in refs)
                    b_ref = math.lcm(*(int(r.shape[0]) for r in refs))
                    if (
                        cand.shape[0] in (1, b_ref)
                        and cand.shape[1] == dit_specs._moss_layers(self.module)
                        and cand.shape[2] == 2
                        and cand.shape[3] == n_ref
                        and cand.shape[4] == dit_specs._moss_hidden_dim(self.module)
                    ):
                        rkv = cand
        if rkv is not None:
            self._moss_ref_kv_cache = None
            if rkv.device != dev or rkv.dtype != dtype or not rkv.is_contiguous():
                # Cache converted host dyn.moss_ref_kv (~2 GiB at 1024px) across steps instead of recopying every step.
                dc = self._moss_dyn_kv_cache
                cver = common.tensor_version(rkv)
                if dc is not None and dc[0] is rkv and dc[1] == cver and dc[2] == dev and dc[3] == dtype:
                    rkv = dc[4]
                else:
                    self._moss_dyn_kv_cache = None
                    conv = rkv.to(device=dev, dtype=dtype).contiguous()
                    self._moss_dyn_kv_cache = (rkv, cver, dev, dtype, conv)
                    rkv = conv
            else:
                self._moss_dyn_kv_cache = None
        else:
            self._moss_dyn_kv_cache = None
            ref_sig = tuple((tuple(r.shape), tuple(r.stride()), r.dtype, r.device, r.data_ptr(), common.tensor_version(r)) for r in refs)
            cached = self._moss_ref_kv_cache
            # Retain `refs` alongside `ref_sig` so freed inference tensors cannot ABA-reuse the same data_ptr.
            if cached is not None and cached[0] == ref_sig and cached[1] == dev and cached[2] == dtype:
                rkv = cached[4]
            else:
                self._moss_ref_kv_cache = None
                rkv = dit.moss_preprocess_refs_streaming(self.module, weights, refs, dtype, dev)
                if rkv.device != dev or rkv.dtype != dtype or not rkv.is_contiguous():
                    rkv = rkv.to(device=dev, dtype=dtype).contiguous()
                self._moss_ref_kv_cache = (ref_sig, dev, dtype, refs, rkv)
        return {**extra_conds, "ref_kv": rkv}

    def _ensure_ctrl_zero_slab(self, max_bytes: int, dev) -> torch.Tensor:
        need = max(int(max_bytes), 16)
        slab = self._ctrl_zero_slab
        if slab is None or slab.device != dev or slab.numel() < need:
            self._ctrl_zero_slab = None
            self._ctrl_zero_cache.clear()
            slab = torch.zeros((need,), dtype=torch.uint8, device=dev)
            self._ctrl_zero_slab = slab
        return slab

    @staticmethod
    def _ctrl_zero_view(slab: torch.Tensor, b: int, ch: int, th: int, tw: int, dtype: torch.dtype) -> torch.Tensor:
        nbytes = b * ch * th * tw * dtype.itemsize
        z = slab[:nbytes].view(dtype).view(b, ch, th, tw)
        z._trt_static_zero = True
        return z

    def populate_control(self, feed: dict, control, model, b: int, padded: int, h: int, w: int, profile: int):
        slots = model.record.ctrl_slots if model is not None else ()
        if not slots:
            if control is not None:
                raise FeedError("TensorRT engines can't apply ControlNet")
            return
        dev = model.load_device
        dtype = model.model_dtype()
        if control is None:
            ckey = (model.record.key, profile, padded, h, w, dev, dtype)
            zc = self._ctrl_zero_cache.get(ckey)
            if zc is not None:
                feed.update(zc)
                return
        dkey = (model.record.key, profile, padded, h, w)
        dc = self._ctrl_dims_cache.get(dkey)
        if dc is not None:
            slot_dims, max_elems = dc
        else:
            prof_shapes = model.record.profile_shapes[profile]
            slot_dims = []
            max_elems = 0
            for cname, kind, idx, ch, sc in slots:
                th, tw = max(1, math.ceil(h / sc)), max(1, math.ceil(w / sc))
                bounds = prof_shapes.get(cname)
                if bounds is not None and (
                    padded < bounds[0][0] or padded > bounds[2][0]
                    or th < bounds[0][2] or th > bounds[2][2]
                    or tw < bounds[0][3] or tw > bounds[2][3]
                ):
                    raise FeedError(f"ControlNet tensor for {cname} ({padded}x{ch}x{th}x{tw}) is outside profile bounds")
                slot_dims.append((cname, kind, idx, ch, th, tw))
                elems = padded * ch * th * tw
                if elems > max_elems:
                    max_elems = elems
            if len(self._ctrl_dims_cache) >= 16:
                self._ctrl_dims_cache.clear()
            self._ctrl_dims_cache[dkey] = (slot_dims, max_elems)
        itemsize = dtype.itemsize
        if control is None:
            slab = self._ensure_ctrl_zero_slab(max_elems * itemsize, dev)
            zeros = {cname: self._ctrl_zero_view(slab, padded, ch, th, tw, dtype) for cname, _, _, ch, th, tw in slot_dims}
            if len(self._ctrl_zero_cache) >= 16:
                self._ctrl_zero_cache.clear()
            self._ctrl_zero_cache[ckey] = zeros
            feed.update(zeros)
            return
        if not isinstance(control, dict):
            raise FeedError("Unsupported ControlNet payload")
        in_list = control.get("input") or ()
        mid_list = control.get("middle") or ()
        out_list = control.get("output") or ()
        n_in = len(getattr(self.module, "input_blocks", ()))
        n_out = len(getattr(self.module, "output_blocks", ()))
        if slots is self.ctrl_slots:
            supported_in, supported_out, has_mid_slot = self._ctrl_supported_in, self._ctrl_supported_out, self._ctrl_has_mid
        else:
            supported_in = {idx for _, kind, idx, _, _ in slots if kind == "input"}
            supported_out = {idx for _, kind, idx, _, _ in slots if kind == "output"}
            has_mid_slot = any(kind == "middle" for _, kind, _, _, _ in slots)
        for idx in range(min(n_in, len(in_list))):
            if in_list[len(in_list) - 1 - idx] is not None and idx not in supported_in:
                raise FeedError(f"ControlNet input injection at block {idx} isn't supported by this engine")
        if mid_list and mid_list[-1] is not None and not has_mid_slot:
            raise FeedError("ControlNet middle injection isn't supported by this engine")
        for idx in range(min(n_out, len(out_list))):
            if out_list[len(out_list) - 1 - idx] is not None and idx not in supported_out:
                raise FeedError(f"ControlNet output injection at block {idx} isn't supported by this engine")
        resolved = []
        max_zero_bytes = 0
        for cname, kind, idx, ch, th, tw in slot_dims:
            if kind == "input":
                raw = in_list[len(in_list) - 1 - idx] if idx < len(in_list) else None
            elif kind == "middle":
                raw = mid_list[-1] if mid_list else None
            else:
                raw = out_list[len(out_list) - 1 - idx] if idx < len(out_list) else None
            resolved.append((cname, ch, th, tw, raw))
            if raw is None:
                nbytes = padded * ch * th * tw * itemsize
                if nbytes > max_zero_bytes:
                    max_zero_bytes = nbytes
        slab = self._ensure_ctrl_zero_slab(max_zero_bytes, dev) if max_zero_bytes > 0 else None
        for cname, ch, th, tw, raw in resolved:
            if raw is None:
                feed[cname] = self._ctrl_zero_view(slab, padded, ch, th, tw, dtype)
                continue
            if not isinstance(raw, torch.Tensor) or raw.ndim != 4 or raw.shape[1] != ch or raw.shape[0] not in (1, b):
                raise FeedError(f"ControlNet tensor for {cname} has shape {tuple(raw.shape) if isinstance(raw, torch.Tensor) else type(raw).__name__}")
            if raw.shape[-2] != th or raw.shape[-1] != tw:
                raw = torch.nn.functional.interpolate(raw.float(), size=(th, tw), mode="bicubic", align_corners=False)
            t = dit.match_batch(raw.to(device=dev, dtype=dtype), padded).contiguous()
            feed[cname] = t

    def build(self, model, x, timesteps, context, y, b: int, h: int, w: int, padded: int, repeats: int, extra_conds=None, skip_blocks: tuple = (), profile: int = 0) -> dict:
        t = timesteps.reshape(-1)
        if repeats > 1:
            cver = common.tensor_version(context)
            hit = self._ctx_rep_cache
            if hit is not None and hit[0] is context and hit[1] == cver and hit[2] == repeats:
                ctx_t = hit[3]
            else:
                self._ctx_rep_cache = None
                ctx_t = context.repeat(1, repeats, 1)
                self._ctx_rep_cache = (context, cver, repeats, ctx_t)
        else:
            ctx_t = context
        if ctx_t.shape[0] == 1 and b > 1:
            ctx_t = ctx_t.expand(b, *ctx_t.shape[1:])
        feed = {
            "sample": x,
            "timesteps": t if t.shape[0] == b else t.expand(b),
            "encoder_hidden_states": ctx_t,
        }
        if y is not None and self.takes_y:
            feed["y"] = y if y.shape[0] == b else y.expand(b, *y.shape[1:])
        if self.takes_guidance and extra_conds and extra_conds.get("guidance") is not None:
            raw_g = extra_conds["guidance"]
            if not isinstance(raw_g, torch.Tensor) or raw_g.numel() == 0 or (raw_g.numel() != b and b % raw_g.numel() != 0):
                raise FeedError(
                    f"The model was given guidance of shape {tuple(raw_g.shape) if isinstance(raw_g, torch.Tensor) else type(raw_g).__name__}, "
                    f"which doesn't match batch size {b}"
                )
            feed["guidance"] = dit.match_batch(raw_g.reshape(-1).float(), b)
        spec = self.dit_spec
        if spec is not None and spec.runtime_extra_feed is not None:
            spec.runtime_extra_feed(
                self.arch, self.module, feed, h, w, self._rope_cache, model.load_device,
                extra_conds=extra_conds, dtype=model.model_dtype(),
            )
        if not self.arch.is_dit:
            self.populate_control(feed, (extra_conds or {}).get("control"), model, b, padded, h, w, profile)
        if skip_blocks and self.skip_count > 0:
            dev = model.load_device
            mkey = (skip_blocks, dev)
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
                else dit.match_batch(v, padded)
                for k, v in feed.items()
            }
        return feed
