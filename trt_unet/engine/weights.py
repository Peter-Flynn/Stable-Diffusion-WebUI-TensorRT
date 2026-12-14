import ctypes
import hashlib
import math
import weakref

import torch

from . import staging
from .. import common, compat
from ..build import quant

PREFIX = "diffusion_model."


class _Same:
    # Identity of an object without keeping it alive. id() isn't enough: a later object (e.g. another LoRA of the
    # same rank) can reuse a freed object's id.
    __slots__ = ("ref",)

    def __init__(self, obj):
        try:
            self.ref = weakref.ref(obj)
        except TypeError:
            self.ref = lambda: obj

    def __eq__(self, other):
        return isinstance(other, _Same) and self.ref() is not None and self.ref() is other.ref()

    __hash__ = None


def _identity(value):
    if isinstance(value, torch.Tensor):
        return ("tensor", _Same(value), tuple(value.shape))
    if isinstance(value, (list, tuple)):
        return tuple(_identity(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((k, _identity(v)) for k, v in value.items()))
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return ("object", _Same(value))


_C_BYTES = {k: ctypes.c_char * k for k in (4, 8, 16, 32, 64, 128)}
_PLAIN_TENSORS = (torch.Tensor, torch.nn.Parameter)


def _feed_cpu_contiguous(t: torch.Tensor, limit: int, h) -> bool:
    if not (t.is_cpu and t.is_contiguous()):
        return False
    es = t.element_size()
    nb = t.numel() * es
    if nb == 0:
        return True
    ptr = t.data_ptr()
    k = limit * es
    if nb <= k * 2:
        ct = _C_BYTES.get(nb) or (ctypes.c_char * nb)
        h.update(ct.from_address(ptr))
    else:
        ct = _C_BYTES.get(k) or (ctypes.c_char * k)
        h.update(ct.from_address(ptr))
        h.update(ct.from_address(ptr + nb - k))
    return True


def _append_sample_bytes(t: torch.Tensor, limit: int, out: list):
    if t.is_cpu and t.is_contiguous():
        es = t.element_size()
        nb = t.numel() * es
        if nb == 0:
            return
        ptr = t.data_ptr()
        if nb <= limit * 2 * es:
            out.append(ctypes.string_at(ptr, nb))
        else:
            k = limit * es
            out.append(ctypes.string_at(ptr, k))
            out.append(ctypes.string_at(ptr + nb - k, k))
        return
    raw = t.detach()
    if raw.element_size() == 1:
        raw = raw.view(torch.uint8)
    flat = raw.reshape(-1)
    if flat.numel() <= limit * 2:
        out.append(flat.contiguous().view(torch.uint8))
    else:
        out.append(flat[:limit].contiguous().view(torch.uint8))
        out.append(flat[-limit:].contiguous().view(torch.uint8))


def _append_fingerprint_parts(t, out: list):
    if t is None:
        out.append(b"\x00")
        return
    if type(t) in _PLAIN_TENSORS:
        _append_sample_bytes(t, 16, out)
        return
    qdata = getattr(t, "_qdata", None)
    if isinstance(qdata, torch.Tensor):
        _append_sample_bytes(qdata, 16, out)
        params = getattr(t, "_params", None)
        if params is not None:
            p_tensors = staging.param_tensor_attrs(params)
            if p_tensors is not None:
                for _, val in p_tensors:
                    _append_sample_bytes(val, 4, out)
            else:
                for attr in ("scale", "block_scale", "s_channel", "codebook", "correction"):
                    val = getattr(params, attr, None)
                    if isinstance(val, torch.Tensor):
                        _append_sample_bytes(val, 4, out)
        return
    raw = t.data if isinstance(t, torch.nn.Parameter) else t
    if isinstance(raw, torch.Tensor):
        _append_sample_bytes(raw, 16, out)
    else:
        out.append(b"\x00")


def fingerprint_tensors(tensors, *, extra_meta: bytes = b"") -> str:
    h = hashlib.sha256()
    if extra_meta:
        h.update(extra_meta)
    any_seen = bool(extra_meta)
    raw_heads = None
    for t in tensors:
        any_seen = True
        if raw_heads is None:
            if t is None:
                h.update(b"\x00")
                continue
            if type(t) in _PLAIN_TENSORS:
                if _feed_cpu_contiguous(t, 16, h):
                    continue
            raw_heads = []
        _append_fingerprint_parts(t, raw_heads)
    if not any_seen:
        return ""
    if raw_heads:
        # Batch GPU slices into one D2H copy per device while preserving exact input order.
        by_dev = {}
        for idx, item in enumerate(raw_heads):
            if isinstance(item, torch.Tensor) and item.device.type != "cpu":
                by_dev.setdefault(item.device, []).append((idx, item))
        if by_dev:
            for items in by_dev.values():
                joined = torch.cat([item for _, item in items]).cpu().numpy().tobytes()
                off = 0
                for idx, item in items:
                    n = item.numel()
                    raw_heads[idx] = joined[off : off + n]
                    off += n
        for item in raw_heads:
            h.update(item if isinstance(item, bytes) else item.numpy().tobytes())
    return h.hexdigest()


class EffectiveWeights:
    def __init__(self, patcher):
        self.patcher = patcher
        self.module = patcher.model.diffusion_model
        # Layers that store weights in another form than they compute with (scaled-FP8 / MixedPrecisionOps Linear).
        self.converters = {}
        self.weight_modules = {}
        init_params = None
        if isinstance(self.module, torch.nn.Module):
            init_params = {}
            seen, stack, conv_cls = set(), [("", self.module)], {}
            while stack:
                prefix, m = stack.pop()
                mid = id(m)
                if mid in seen:
                    continue
                seen.add(mid)
                md = m.__dict__
                bufs = md.get("_buffers")
                if bufs:
                    for b_name, b_val in bufs.items():
                        if b_val is not None:
                            init_params[prefix + b_name] = b_val
                ps = md.get("_parameters")
                if ps:
                    cls = type(m)
                    has_c = conv_cls.get(cls)
                    if has_c is None:
                        has_c = any(a.startswith("convert_") for c in cls.__mro__ for a in c.__dict__)
                        conv_cls[cls] = has_c
                    for p_name, p_val in ps.items():
                        if p_val is not None:
                            full = prefix + p_name
                            init_params[full] = p_val
                            self.weight_modules[full] = m
                            if prefix and (has_c or ("convert_" + p_name) in md):
                                fn = getattr(m, "convert_" + p_name, None)
                                if callable(fn):
                                    self.converters[full] = fn
                mods = md.get("_modules")
                if mods:
                    for child_name, child in reversed(mods.items()):
                        if child is not None:
                            stack.append((prefix + child_name + ".", child))
        else:
            for n, m in self.module.named_modules():
                for p, _ in m.named_parameters(recurse=False):
                    full = f"{n}.{p}" if n else p
                    self.weight_modules[full] = m
                    if n and callable(getattr(m, f"convert_{p}", None)):
                        self.converters[full] = getattr(m, f"convert_{p}")
        self.passthrough_count = 0
        self.refresh(_params=init_params)
        self.base_version = (_Same(self.module), self._fingerprint())
        self._base_sig = (self.base_version, None)
        self._base_act_sig = (self.base_version, "act_scale", ())
        self._last_act_scale_sig = None
        self._act_scale_frozen_sig = None

    @staticmethod
    def _entry_stamp(entries) -> tuple:
        return tuple((id(e), e[0] if isinstance(e, (list, tuple)) and e else None) for e in entries)

    def _online_for_key(self, full: str) -> list:
        ws = self.wrappers.get(full)
        if not ws:
            return []
        wkey = (id(ws), id(ws[0])) if len(ws) == 1 else (id(ws), *(id(w) for w in ws))
        hit = self._online_by_key.get(full)
        if hit is not None and hit[0] == wkey:
            return hit[1]
        online = [entry for w in ws if compat.is_online_lora_patch(w) for entry in w.patch]
        self._online_by_key[full] = (wkey, online)
        return online

    def _all_online_entries(self) -> list:
        plen = len(PREFIX)
        entries = []
        for k, ws in self.wrappers.items():
            if k.startswith(PREFIX) and ws and k[plen:] in self.params:
                entries.extend(self._online_for_key(k))
        return entries

    def refresh(self, *, keep_act_scales: bool = False, _params: dict = None, refresh_params: bool = True):  # reForge/Neo replaces the module's parameters when it loads or unloads it
        if _params is not None:
            self.params = _params
        elif refresh_params or not hasattr(self, "params"):
            self.params = compat.module_params(self.module)
        self.backup = getattr(self.patcher, "backup", {}) or {}
        self.patches = getattr(self.patcher, "patches", {}) or {}
        self.wrappers = getattr(self.patcher, "weight_wrapper_patches", {}) or {}
        self._online_by_key = {}
        self._all_patches_sig = None
        self._sig_cache = {}
        if keep_act_scales:
            if getattr(self, "_act_scale_frozen_sig", None) is None and hasattr(self, "base_version"):
                self._act_scale_frozen_sig = getattr(self, "_last_act_scale_sig", None) or (self.base_version, "act_scale", self.all_patches_signature())
        else:
            self._act_scales = {}
            self._act_scale_frozen_sig = None
            self._last_act_scale_sig = None
        self._native_act_cache = {}

    def _patches_for(self, name: str):
        base_name = quant.base_weight_name(name)
        full = PREFIX + base_name
        baked = self.patches.get(full)
        online = self._online_for_key(full) if self.wrappers else ()
        if not online:
            return baked
        return (list(baked) if baked else []) + online

    def _has_any_patch(self) -> bool:
        plen = len(PREFIX)
        for k, v in self.patches.items():
            if v and k.startswith(PREFIX) and k[plen:] in self.params:
                return True
        if not self.wrappers:
            return False
        return any(
            k.startswith(PREFIX) and ws and k[plen:] in self.params and self._online_for_key(k)
            for k, ws in self.wrappers.items()
        )

    def all_patches_signature(self):
        if not self.patches and not self.wrappers:
            return ()
        stamp = (len(self.wrappers), self._entry_stamp(self._all_online_entries())) if self.wrappers else None
        cached = self._all_patches_sig
        if cached is not None and cached[0] == stamp:
            return cached[1]
        candidates = set()
        plen = len(PREFIX)
        for src in (self.patches, self.wrappers):
            for k in src:
                if k.startswith(PREFIX):
                    bn = k[plen:]
                    if bn in self.params:
                        candidates.add(bn)
        items = []
        for base_name in sorted(candidates):
            patches = self._patches_for(base_name)
            if patches:
                items.append((base_name, _identity(patches)))
        sig = tuple(items)
        self._all_patches_sig = (stamp, sig)
        return sig

    def has(self, name: str) -> bool:
        parts = quant.split_fused_weight_name(name)
        if parts is not None:
            return all(self.has(p) for p in parts)
        base_name = quant.base_weight_name(name)
        return base_name in self.params or PREFIX + base_name in self.backup

    def base(self, name: str) -> torch.Tensor:
        parts = quant.split_fused_weight_name(name)
        if parts is not None:
            return staging.FusedBase(self.base(p) for p in parts)
        base_name = quant.base_weight_name(name)
        # reForge/Neo keeps the original of a weight it patched in place in `backup`. Keep QuantizedTensor/ParameterGGUF
        # wrappers intact so dequantization sees their metadata; use `.data` on plain Parameters for inference-mode safety.
        src = compat.backup_weight(self.backup, PREFIX + base_name, self.params.get(base_name))
        if src is None:
            raise RuntimeError(f"The engine has a weight this model doesn't ({base_name}); rebuild the engine")
        if staging.is_quantized_weight(src):
            return src
        return src.data

    def _fingerprint(self) -> str:  # samples every weight: two checkpoints can differ in only a few layers (a merged LoRA)
        if not self.params:
            return ""
        backup = self.backup
        if not backup:
            return fingerprint_tensors(p for _, p in sorted(self.params.items()))
        return fingerprint_tensors(compat.backup_weight(backup, PREFIX + n, p) for n, p in sorted(self.params.items()))

    def is_patched(self, name: str) -> bool:
        if quant.is_any_scale_weight(name):
            return False
        parts = quant.split_fused_weight_name(name)
        if parts is not None:
            return any(self.is_patched(p) for p in parts)
        return bool(self._patches_for(name))

    def _act_scale_signature(self):
        if self._act_scale_frozen_sig is not None:
            return self._act_scale_frozen_sig
        sig = self._base_act_sig if (not self.patches and not self.wrappers) else (self.base_version, "act_scale", self.all_patches_signature())
        self._last_act_scale_sig = sig
        return sig

    def signature_fn(self):
        # Evaluates the shared act_scale signature at most once across a full engine weight scan.
        act_sig = None

        def _sig(name: str):
            nonlocal act_sig
            if quant.is_act_scale_weight(name):
                if act_sig is None:
                    act_sig = self._act_scale_signature()
                return act_sig
            return self.signature(name)

        return _sig

    def signature(self, name: str):
        if quant.is_act_scale_weight(name):
            return self._act_scale_signature()
        if not self.patches and not self.wrappers:
            return self._base_sig
        parts = quant.split_fused_weight_name(name)
        if parts is not None:
            if not any((PREFIX + p) in self.patches or (PREFIX + p) in self.wrappers for p in parts):
                return self._base_sig
            psigs = tuple(self.signature(p) for p in parts)
            return self._base_sig if all(s == self._base_sig for s in psigs) else (self.base_version, "fused", psigs)
        base_name = quant.base_weight_name(name)
        full = PREFIX + base_name
        if full not in self.patches and full not in self.wrappers:
            return self._base_sig
        kstamp = self._entry_stamp(self._online_for_key(full)) if full in self.wrappers else None
        cached = self._sig_cache.get(base_name)
        if cached is not None and cached[0] == kstamp:
            return cached[1]
        patches = self._patches_for(base_name)
        sig = (self.base_version, _identity(patches) if patches else None)
        self._sig_cache[base_name] = (kstamp, sig)
        return sig

    _LORA_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

    def _has_module_scale(self, base_name: str) -> bool:
        if not base_name.endswith(".weight"):
            return False
        mod = self.weight_modules.get(base_name)
        return mod is not None and isinstance(getattr(mod, "scale_weight", None), torch.Tensor)

    def needs_gpu(self, name: str, target_dtype: torch.dtype = None) -> bool:
        if quant.is_act_scale_weight(name):
            return False
        if quant.is_weight_scale_weight(name):
            return True
        if quant.split_fused_weight_name(name) is not None:
            return True
        base_name = quant.base_weight_name(name)
        if self._patches_for(base_name) or self.converters.get(base_name) is not None or self._has_module_scale(base_name):
            return True
        raw = self.base(base_name)
        if staging.is_quantized_weight(raw) or staging.is_plain_fp8_tensor(raw):
            return True
        if type(raw) is torch.Tensor and target_dtype is not None and raw.dtype != target_dtype:
            if target_dtype == torch.float16 and raw.dtype == torch.bfloat16:
                return True
            if raw.numel() >= 65536 and target_dtype in (torch.float16, torch.bfloat16) and raw.dtype in (torch.float32, torch.float16, torch.bfloat16):
                return True
        return False

    def _native_act_scales(self, kind: str) -> dict:
        if kind not in (quant.FP8, quant.FP4):
            return {}
        cached = self._native_act_cache.get(kind)
        if cached is not None:
            return cached
        entries, cuda_by_dev = {}, {}
        for base_name, mod in self.weight_modules.items():
            if not base_name.endswith(".weight") or not self.has(base_name):
                continue
            found = staging.native_input_scale(mod, self.base(base_name), kind)
            if found is None:
                continue
            raw, ratio = found
            if isinstance(raw, torch.Tensor):
                cuda_by_dev.setdefault(raw.device, []).append((base_name, raw, ratio))
            else:
                entries[base_name] = (raw, raw * ratio)
        for items in cuda_by_dev.values():
            vals = torch.stack([t for _, t, _ in items]).cpu().tolist()
            for (base_name, _, ratio), raw_v in zip(items, vals):
                if math.isfinite(raw_v) and raw_v > 0.0:
                    entries[base_name] = (raw_v, raw_v * ratio)
        scales = {}
        if entries:
            # Share max(sibling_scales) across projections guaranteed to consume the same input activation
            # (e.g. self_attn.{q,k,v}, cross_attn.{k,v}, ffn_up/ffn_gate) while rejecting 1.0 placeholders.
            groups = {}
            for base_name, pair in entries.items():
                groups.setdefault(quant.shared_input_siblings(base_name), []).append(pair)
            for sibs, pairs in groups.items():
                calibrated = [trt_v for raw_v, trt_v in pairs if abs(raw_v - 1.0) > 1e-6]
                if not calibrated:
                    continue
                val = max(calibrated)
                for sib in sibs:
                    if self.has(sib):
                        scales[sib] = val
        self._native_act_cache[kind] = scales
        return scales

    def act_scale(self, name: str, dtype: torch.dtype, kind: str = quant.INT8) -> torch.Tensor:
        min_scale = staging.min_scale_for(dtype)
        if quant.is_fmha_scale_weight(name):
            scales = self._act_scales.get(quant.FP8)
            if scales is None:
                from .. import arch as arch_mod

                scales = self._act_scales[quant.FP8] = quant.calibrate_act_scales(arch_mod.detect(self.patcher), self, kind=quant.FP8)
            val = scales.get(name)
            if val is None or not (val > 0.0):
                val = quant.fallback_act_scale(name, kind=quant.FP8)
            return torch.tensor(max(min_scale, float(val)), dtype=dtype)
        parts = quant.split_fused_weight_name(name)
        if parts is not None:
            val = max(float(self.act_scale(p, torch.float32, kind=kind).item()) for p in parts)
            return torch.tensor(max(min_scale, val), dtype=dtype)
        base_name = quant.base_weight_name(name)
        if not self._has_any_patch():
            native_val = self._native_act_scales(kind).get(base_name)
            if native_val is not None and native_val > 0.0:
                return torch.tensor(max(min_scale, float(native_val)), dtype=dtype)
        scales = self._act_scales.get(kind)
        if scales is None:
            from .. import arch as arch_mod

            arch = arch_mod.detect(self.patcher)
            scales = self._act_scales[kind] = quant.calibrate_act_scales(arch, self, kind=kind)
        val = scales.get(base_name)
        if val is None or not (val > 0.0):
            val = quant.fallback_act_scale(base_name, kind=kind)
        return torch.tensor(max(min_scale, float(val)), dtype=dtype)

    def fast_lora(self, name: str):
        # Standard LoRA (up @ down) can stage alongside base in pinned memory for in-place FP32 addmm_; unusual patches return None.
        # Fused Linear weights encode the constituent part index in meta as (part_idx, scale) so WeightStager stays agnostic.
        parts = quant.split_fused_weight_name(name)
        if parts is not None:
            fused_items, tail = [], None
            for pi, p in enumerate(parts):
                if self.converters.get(p) is not None or self._has_module_scale(p):
                    return None
                b = self.base(p)
                if type(b) is not torch.Tensor or b.ndim < 2 or b.shape[0] <= 0:
                    return None
                if tail is None:
                    tail = b.shape[1:]
                elif b.shape[1:] != tail:
                    return None
                if self._patches_for(p):
                    p_items = self.fast_lora(p)
                    if p_items is None:
                        return None
                    fused_items.extend((u, d, (pi, sc)) for u, d, sc in p_items)
            return fused_items or None
        base_name = quant.base_weight_name(name)
        if self.converters.get(base_name) is not None or self._has_module_scale(base_name):
            return None
        patches = self._patches_for(base_name)
        if not patches:
            return None
        base = self.base(base_name)
        if type(base) is not torch.Tensor or base.ndim < 2 or base.shape[0] <= 0:
            return None
        rows, total, items = base.shape[0], base.numel(), []
        for entry in patches:
            if not isinstance(entry, (tuple, list)) or len(entry) < 5:
                return None
            strength, v, strength_model, offset, func = entry[:5]
            if strength_model != 1.0 or offset is not None or func is not None:
                return None
            if type(v).__name__ == "LoRAAdapter" and type(v).__module__.endswith(".lora") and hasattr(v, "weights"):
                ws = v.weights
            elif isinstance(v, tuple) and len(v) == 2 and v[0] == "lora":
                ws = v[1]
            else:
                return None
            if not isinstance(ws, (tuple, list)) or len(ws) < 6:
                return None
            up, down, alpha, mid, dora_scale, reshape = ws[:6]
            if (
                mid is not None or dora_scale is not None or reshape is not None
                or type(up) is not torch.Tensor or type(down) is not torch.Tensor
                or up.dtype not in self._LORA_DTYPES or down.dtype not in self._LORA_DTYPES
                or up.ndim < 2 or down.ndim < 2 or down.shape[0] <= 0 or up.shape[0] != rows
            ):
                return None
            if up.numel() // rows != down.shape[0] or rows * (down.numel() // down.shape[0]) != total:
                return None
            scale = float(strength) * (float(alpha) / float(down.shape[0]) if alpha is not None else 1.0)
            items.append((up, down, scale))
        return items

    @staticmethod
    def _cat_fused(gparts, dtype: torch.dtype) -> tuple:
        rows = [p.shape[0] for p in gparts]
        weight = torch.empty((sum(rows), *gparts[0].shape[1:]), dtype=dtype, device=gparts[0].device)
        off, slices = 0, []
        for p, r in zip(gparts, rows):
            sl = weight[off : off + r]
            sl.copy_(p)
            slices.append(sl)
            off += r
        return weight, slices

    @staticmethod
    def apply_fast_lora(gpu_base, gpu_items: list, dtype=torch.float16, out: torch.Tensor = None) -> torch.Tensor:
        if isinstance(gpu_base, staging.FusedBase):
            weight, slices = EffectiveWeights._cat_fused(gpu_base.parts, torch.float32)
            for up, down, (pi, scale) in gpu_items:
                if scale != 0.0:
                    sl = slices[pi]
                    sl.reshape(sl.shape[0], -1).addmm_(
                        up.to(torch.float32).flatten(start_dim=1), down.to(torch.float32).flatten(start_dim=1), alpha=scale
                    )
        else:
            weight = gpu_base.to(torch.float32, copy=True, memory_format=torch.contiguous_format)
            flat = weight.reshape(weight.shape[0], -1)
            for up, down, scale in gpu_items:
                if scale != 0.0:
                    flat.addmm_(up.to(torch.float32).flatten(start_dim=1), down.to(torch.float32).flatten(start_dim=1), alpha=scale)
        if out is not None:
            out.copy_(weight)
            return out
        return weight if dtype == torch.float32 else weight.to(dtype)

    def apply_on_gpu(self, name: str, gpu_base, dtype=torch.float16, gpu_lora: list = None, *, device=None) -> torch.Tensor:
        parts = quant.split_fused_weight_name(name)
        if parts is not None:
            gparts = (
                gpu_base.parts
                if isinstance(gpu_base, staging.FusedBase)
                else tuple(staging.move_weight(self.base(p), device if device is not None else common.device()) for p in parts)
            )
            fused = staging.FusedBase(gparts)
            if gpu_lora is not None:
                return self.apply_fast_lora(fused, gpu_lora, dtype)
            items = self.fast_lora(name)
            if items is not None:
                dev = gparts[0].device if device is None else device
                return self.apply_fast_lora(fused, [(u.to(dev), d.to(dev), sc) for u, d, sc in items], dtype)
            if all(
                type(gb) is torch.Tensor
                and self.converters.get(p) is None
                and not self._has_module_scale(p)
                and not self._patches_for(p)
                for p, gb in zip(parts, gparts)
            ):
                return torch.cat(gparts, dim=0) if all(gb.dtype == dtype for gb in gparts) else self._cat_fused(gparts, dtype)[0]
            return torch.cat([self.apply_on_gpu(p, gb, dtype, device=device) for p, gb in zip(parts, gparts)], dim=0)
        base_name = quant.base_weight_name(name)
        if gpu_lora is not None:
            return self.apply_fast_lora(gpu_base, gpu_lora, dtype)
        items = self.fast_lora(base_name)
        if items is not None:
            dev = gpu_base.device if device is None else device
            return self.apply_fast_lora(gpu_base, [(u.to(dev), d.to(dev), s) for u, d, s in items], dtype)
        conv = self.converters.get(base_name)
        mod = self.weight_modules.get(base_name)
        patches = self._patches_for(base_name)
        if conv is None and not self._has_module_scale(base_name) and not patches and type(gpu_base) is torch.Tensor:
            # Direct cast avoids an FP32 intermediate; copy=True prevents aliasing reusable staging buffers.
            return gpu_base.to(dtype, copy=True, memory_format=torch.contiguous_format)
        weight = staging.dequantize_weight(gpu_base, conv, module=mod, device=device, out_dtype=torch.float32 if patches else dtype)
        if patches:
            full = PREFIX + base_name
            has_mal = any(
                isinstance(e, (tuple, list)) and len(e) >= 2 and isinstance(e[1], tuple) and len(e[1]) >= 1 and e[1][0] == "model_as_lora"
                for e in patches
            )
            if has_mal:
                weight = compat.merge_weight(patches, weight, full, original_weights={full: [(weight.clone(), None)]})
            else:
                weight = compat.merge_weight(patches, weight, full)
        return weight if weight.dtype == dtype else weight.to(dtype)

    @staticmethod
    def _fused_fp4_compatible(orig_bases, gscale_dtype) -> bool:
        if all(
            getattr(ob, "gguf_cls", None) is not None and staging._gguf_name(ob, ob.gguf_cls) == "NVFP4"
            for ob in orig_bases
        ):
            return True
        gs_dt = gscale_dtype or torch.bfloat16
        min_s = staging.min_scale_for(gs_dt)
        ref = None
        for ob in orig_bases:
            qp = staging.qtensor_parts(ob)
            if qp is None or staging._layout_name(qp[1]) != "TensorCoreNVFP4Layout":
                return False
            s = getattr(qp[2], "scale", None)
            if not isinstance(s, torch.Tensor) or s.device.type != "cpu" or s.numel() != 1:
                return False
            v = float(s.detach().float().item())
            if not math.isfinite(v) or v <= 0.0:
                return False
            q = float(torch.tensor(max(v, min_s), dtype=gs_dt).item())
            if ref is None:
                ref = q
            elif q != ref:
                return False
        return ref is not None

    def quantize_on_gpu(
        self,
        name: str,
        gpu_base,
        quant_kind: str,
        scale_dtype: torch.dtype,
        gpu_lora: list = None,
        *,
        gscale_dtype: torch.dtype = None,
        device=None,
    ) -> tuple:
        parts = quant.split_fused_weight_name(name)
        if parts is not None:
            dev = device if device is not None else common.device()
            gparts = gpu_base.parts if isinstance(gpu_base, staging.FusedBase) else tuple(staging.move_weight(self.base(p), dev) for p in parts)
            if (
                gpu_lora is None
                and quant_kind in (quant.FP8, quant.INT8, quant.MXFP8, quant.FP4)
                and not quant.is_transposed_weight(name)
                and not any(self._patches_for(p) for p in parts)
            ):
                orig_bases = tuple(self.base(p) for p in parts)
                passed = [] if (quant_kind != quant.FP4 or self._fused_fp4_compatible(orig_bases, gscale_dtype)) else None
                if passed is not None:
                    for p, gb, ob in zip(parts, gparts, orig_bases):
                        r = staging.passthrough_quant(
                            gb, quant_kind, scale_dtype, gscale_dtype=gscale_dtype,
                            module=self.weight_modules.get(p), orig_base=ob,
                        )
                        if r is None:
                            passed = None
                            break
                        passed.append(r)
                if passed is not None:
                    self.passthrough_count += 1
                    cat_q = staging.cat_raw([r[0] for r in passed], dim=0)
                    cat_s = staging.cat_raw([r[1] for r in passed], dim=0)
                    return (cat_q, cat_s, passed[0][2]) if quant_kind == quant.FP4 else (cat_q, cat_s)
            w_fp32 = self.apply_on_gpu(name, staging.FusedBase(gparts), torch.float32, gpu_lora=gpu_lora, device=device)
            return quant.quantize_for_refit(
                w_fp32, quant_kind, scale_dtype, gscale_dtype=gscale_dtype, transposed=quant.is_transposed_weight(name), in_place=True,
            )
        base_name = quant.base_weight_name(name)
        if gpu_lora is None and not self._patches_for(base_name) and not quant.is_transposed_weight(name):
            native = staging.passthrough_quant(
                gpu_base, quant_kind, scale_dtype, gscale_dtype=gscale_dtype,
                module=self.weight_modules.get(base_name), orig_base=self.base(base_name),
            )
            if native is not None:
                self.passthrough_count += 1
                return native
        w_fp32 = self.apply_on_gpu(name, gpu_base, torch.float32, gpu_lora=gpu_lora, device=device)
        can_inplace = type(gpu_base) is not torch.Tensor or not common.same_storage(w_fp32, gpu_base)
        return quant.quantize_for_refit(
            w_fp32, quant_kind, scale_dtype, gscale_dtype=gscale_dtype, transposed=quant.is_transposed_weight(name), in_place=can_inplace,
        )

    def tensor(self, name: str, device="cpu", dtype=torch.float16, *, kind: str = quant.INT8) -> torch.Tensor:
        if quant.is_act_scale_weight(name):
            t = self.act_scale(name, dtype, kind=kind)
            return t if device is None else t.to(device)
        parts = quant.split_fused_weight_name(name)
        if parts is not None:
            tensors = [self.tensor(p, device, dtype) for p in parts]
            if device is None and len({t.device for t in tensors}) > 1:
                dev = common.device()
                tensors = [t if t.device == dev else t.to(dev) for t in tensors]
            return torch.cat(tensors, dim=0)
        base = self.base(name)
        if not self.needs_gpu(name, dtype):
            if dtype is not None and base.dtype != dtype:
                base = base.to(dtype=dtype)
            return base if device is None else base.to(device)
        # Two steps: one .to(device, float32) would convert on the CPU first.
        dev = common.device()
        weight = self.apply_on_gpu(name, staging.move_weight(base, dev), dtype, device=dev)
        return weight if device is None else weight.to(device)
