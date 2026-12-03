import hashlib
import weakref

import torch

from . import common, compat, quant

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


_BITS = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def checksum_tensor(t: torch.Tensor) -> torch.Tensor:
    # The tensor's raw bits summed as int64 words, on its own device: exact for every dtype (FP8, BF16 included),
    # changes with any value, much faster than hashing, and no copy from VRAM to RAM.
    flat = t.detach().reshape(-1)
    size = flat.element_size()
    per = 8 // size
    if not flat.is_contiguous() or flat.storage_offset() % per:
        flat = flat.clone(memory_format=torch.contiguous_format)  # .view(torch.int64) needs contiguous, word-aligned storage
    whole = flat.numel() // per * per
    total = flat[:whole].view(torch.int64).sum()
    if whole < flat.numel():
        total = total + flat[whole:].view(_BITS[size]).sum(dtype=torch.int64)
    return total


def checksum(t: torch.Tensor) -> int:
    return int(checksum_tensor(t))


def _head_bytes(t: torch.Tensor, limit: int, *, to_cpu: bool = True) -> torch.Tensor:
    raw = t.detach()
    if raw.element_size() == 1:
        raw = raw.view(torch.uint8)
    out = raw.reshape(-1)[:limit].contiguous().view(torch.uint8)
    return out.cpu() if to_cpu else out


def _fingerprint_head(t, *, to_cpu: bool = True) -> torch.Tensor:
    if t is None:
        return torch.zeros(1, dtype=torch.uint8)
    qdata = getattr(t, "_qdata", None)
    if isinstance(qdata, torch.Tensor):
        parts = [_head_bytes(qdata, 16, to_cpu=to_cpu)]
        params = getattr(t, "_params", None)
        if params is not None:
            p_tensors = compat.param_tensor_attrs(params)
            if p_tensors is not None:
                for _, val in p_tensors:
                    parts.append(_head_bytes(val, 4, to_cpu=to_cpu))
            else:
                for attr in ("scale", "block_scale", "s_channel", "codebook", "correction"):
                    val = getattr(params, attr, None)
                    if isinstance(val, torch.Tensor):
                        parts.append(_head_bytes(val, 4, to_cpu=to_cpu))
        if len(parts) == 1:
            return parts[0]
        if not to_cpu and len({p.device for p in parts}) > 1:
            parts = [p.cpu() for p in parts]
        return torch.cat(parts)
    raw = t.data if isinstance(t, torch.nn.Parameter) else t
    return _head_bytes(raw, 16, to_cpu=to_cpu) if isinstance(raw, torch.Tensor) else torch.zeros(1, dtype=torch.uint8)


class EffectiveWeights:
    def __init__(self, patcher):
        self.patcher = patcher
        self.module = patcher.model.diffusion_model
        # Layers that store weights in another form than they compute with (scaled-FP8 / MixedPrecisionOps Linear).
        self.converters = {}
        self.weight_modules = {}
        for n, m in self.module.named_modules():
            for p, _ in m.named_parameters(recurse=False):
                full = f"{n}.{p}" if n else p
                self.weight_modules[full] = m
                if n and callable(getattr(m, f"convert_{p}", None)):
                    self.converters[full] = getattr(m, f"convert_{p}")
        self.passthrough_count = 0
        self.refresh()
        self.base_version = (_Same(self.module), self._fingerprint())
        self._base_sig = (self.base_version, None)
        self._base_act_sig = (self.base_version, "act_scale", ())
        self._last_act_scale_sig = None
        self._act_scale_frozen_sig = None

    def refresh(self, *, keep_act_scales: bool = False):  # reForge/Neo replaces the module's parameters when it loads or unloads it
        self.params = compat.module_params(self.module)
        self.backup = getattr(self.patcher, "backup", {}) or {}
        self.patches = getattr(self.patcher, "patches", {}) or {}
        self.wrappers = getattr(self.patcher, "weight_wrapper_patches", {}) or {}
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
        wrappers = self.wrappers.get(full)
        if not wrappers:
            return baked
        online = [entry for w in wrappers if compat.is_online_lora_patch(w) for entry in w.patch]
        if not online:
            return baked
        return (list(baked) if baked else []) + online

    def all_patches_signature(self):
        if not self.patches and not self.wrappers:
            return ()
        if not self.wrappers and self._all_patches_sig is not None:
            return self._all_patches_sig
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
        if not self.wrappers:
            self._all_patches_sig = sig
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
            return compat.FusedBase(self.base(p) for p in parts)
        base_name = quant.base_weight_name(name)
        backup = self.backup.get(PREFIX + base_name)
        if backup is None and base_name not in self.params:
            raise RuntimeError(f"The engine has a weight this model doesn't ({base_name}); rebuild the engine")
        # reForge/Neo keeps the original of a weight it patched in place in `backup`. Keep QuantizedTensor/ParameterGGUF
        # wrappers intact so dequantization sees their metadata; use `.data` on plain Parameters for inference-mode safety.
        src = getattr(backup, "weight", backup) if backup is not None else self.params[base_name]
        if compat.is_quantized_weight(src):
            return src
        return src.data

    def _fingerprint(self) -> str:  # samples every weight: two checkpoints can differ in only a few layers (a merged LoRA)
        if not self.params:
            return ""
        raw_heads = [_fingerprint_head(self.base(n), to_cpu=False) for n in sorted(self.params)]
        # Batch GPU slices into one D2H copy per device while preserving exact sorted-name byte order.
        by_dev = {}
        for idx, h in enumerate(raw_heads):
            if h.device.type != "cpu":
                by_dev.setdefault(h.device, []).append((idx, h))
        if by_dev:
            cpu_heads = list(raw_heads)
            for dev, items in by_dev.items():
                joined = torch.cat([h for _, h in items]).cpu()
                off = 0
                for idx, h in items:
                    n = h.numel()
                    cpu_heads[idx] = joined[off : off + n]
                    off += n
            raw_heads = cpu_heads
        return hashlib.sha256(torch.cat(raw_heads).numpy().tobytes()).hexdigest()

    def is_patched(self, name: str) -> bool:
        if quant.is_any_scale_weight(name):
            return False
        parts = quant.split_fused_weight_name(name)
        if parts is not None:
            return any(self.is_patched(p) for p in parts)
        return bool(self._patches_for(name))

    def signature(self, name: str):
        if quant.is_act_scale_weight(name):
            if self._act_scale_frozen_sig is not None:
                return self._act_scale_frozen_sig
            sig = self._base_act_sig if (not self.patches and not self.wrappers) else (self.base_version, "act_scale", self.all_patches_signature())
            self._last_act_scale_sig = sig
            return sig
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
        if full not in self.wrappers:
            cached = self._sig_cache.get(name)
            if cached is not None:
                return cached
        patches = self._patches_for(name)
        sig = (self.base_version, _identity(patches) if patches else None)
        if full not in self.wrappers:
            self._sig_cache[name] = sig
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
        if compat.is_quantized_weight(raw) or compat.is_plain_fp8_tensor(raw):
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
        raw_by_fmt = {}
        entries = {}  # base_name -> (layer_fmt, raw_v, trt_v)
        for base_name, mod in self.weight_modules.items():
            if not base_name.endswith(".weight") or not self.has(base_name):
                continue
            found = compat.native_input_scale(mod, self.base(base_name), kind)
            if found is not None:
                layer_fmt, raw_v, trt_v = found
                raw_by_fmt.setdefault(layer_fmt, []).append(raw_v)
                entries[base_name] = (layer_fmt, raw_v, trt_v)
        # Reject uncalibrated formats that store 1.0 as a placeholder input_scale on every layer of that format,
        # and drop individual 1.0 placeholder entries on partially calibrated checkpoints (e.g. .comfy_quant).
        bad_fmts = {fmt for fmt, vals in raw_by_fmt.items() if vals and all(abs(v - 1.0) <= 1e-6 for v in vals)}
        per_layer = {k: (raw_v, trt_v) for k, (fmt, raw_v, trt_v) in entries.items() if fmt not in bad_fmts}
        scales = {}
        if per_layer:
            # Share max(sibling_scales) across projections guaranteed to consume the same input activation
            # (e.g. self_attn.{q,k,v}, cross_attn.{k,v}, ffn_up/ffn_gate) so hybrid checkpoints keeping one
            # sibling in BF16 inherit calibrated scales and shared QDQ sites never clip any sibling.
            groups = {}
            for base_name, pair in per_layer.items():
                sibs = quant.shared_input_siblings(base_name)
                groups.setdefault(sibs, []).append(pair)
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
        parts = quant.split_fused_weight_name(name)
        if parts is not None:
            min_scale = compat.min_scale_for(dtype)
            val = max(float(self.act_scale(p, torch.float32, kind=kind).item()) for p in parts)
            return torch.tensor(max(min_scale, val), dtype=dtype)
        base_name = quant.base_weight_name(name)
        min_scale = compat.min_scale_for(dtype)
        if not self.all_patches_signature():
            native_val = self._native_act_scales(kind).get(base_name)
            if native_val is not None and native_val > 0.0:
                return torch.tensor(max(min_scale, float(native_val)), dtype=dtype)
        scales = self._act_scales.get(kind)
        if scales is None:
            from . import arch as arch_mod

            arch = arch_mod.detect(self.patcher)
            scales = self._act_scales[kind] = quant.calibrate_act_scales(arch, self, kind=kind)
        val = scales.get(base_name)
        if val is None or not (val > 0.0):
            val = quant.fallback_act_scale(base_name, kind=kind)
        return torch.tensor(max(min_scale, float(val)), dtype=dtype)

    def fast_lora(self, name: str):
        # Standard LoRA (up @ down) can stage alongside base in pinned memory for in-place FP32 addmm_; unusual patches return None.
        if quant.split_fused_weight_name(name) is not None:
            return None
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
    def apply_fast_lora(gpu_base: torch.Tensor, gpu_items: list, dtype=torch.float16, out: torch.Tensor = None) -> torch.Tensor:
        weight = gpu_base.to(torch.float32, copy=True, memory_format=torch.contiguous_format)
        flat = weight.reshape(weight.shape[0], -1)
        for up, down, scale in gpu_items:
            if scale != 0.0:
                flat.addmm_(up.to(torch.float32).flatten(start_dim=1), down.to(torch.float32).flatten(start_dim=1), alpha=scale)
        if out is not None:
            out.copy_(weight)
            return out
        return weight if dtype == torch.float32 else weight.to(dtype)

    def apply_on_gpu(self, name: str, gpu_base: torch.Tensor, dtype=torch.float16, gpu_lora: list = None, *, device=None) -> torch.Tensor:
        parts = quant.split_fused_weight_name(name)
        if parts is not None:
            gparts = (
                gpu_base.parts
                if isinstance(gpu_base, compat.FusedBase)
                else tuple(compat.move_weight(self.base(p), device if device is not None else common.device()) for p in parts)
            )
            if all(
                type(gb) is torch.Tensor
                and self.converters.get(p) is None
                and not self._has_module_scale(p)
                and not self._patches_for(p)
                and gb.dtype == dtype
                for p, gb in zip(parts, gparts)
            ):
                return torch.cat(gparts, dim=0).contiguous()
            return torch.cat([self.apply_on_gpu(p, gb, dtype, device=device) for p, gb in zip(parts, gparts)], dim=0).contiguous()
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
        weight = compat.dequantize_weight(gpu_base, conv, module=mod, device=device)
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

    def quantize_on_gpu(
        self,
        name: str,
        gpu_base: torch.Tensor,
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
            gparts = gpu_base.parts if isinstance(gpu_base, compat.FusedBase) else tuple(compat.move_weight(self.base(p), dev) for p in parts)
            if (
                quant_kind in (quant.FP8, quant.INT8, quant.MXFP8)
                and not quant.is_transposed_weight(name)
                and not any(self._patches_for(p) for p in parts)
            ):
                passed = [
                    compat.passthrough_quant(gb, quant_kind, scale_dtype, gscale_dtype=gscale_dtype, module=self.weight_modules.get(p))
                    for p, gb in zip(parts, gparts)
                ]
                if all(r is not None for r in passed):
                    self.passthrough_count += 1
                    q_dt = passed[0][0].dtype
                    q_cat = (
                        torch.cat([r[0].contiguous().view(torch.uint8) for r in passed], dim=0).view(q_dt)
                        if q_dt.itemsize == 1 and q_dt != torch.uint8
                        else torch.cat([r[0] for r in passed], dim=0)
                    )
                    return q_cat.contiguous(), torch.cat([r[1] for r in passed], dim=0).contiguous()
            w_fp32 = self.apply_on_gpu(name, compat.FusedBase(gparts), torch.float32, device=device)
            return quant.quantize_for_refit(
                w_fp32, quant_kind, scale_dtype, gscale_dtype=gscale_dtype, transposed=quant.is_transposed_weight(name), in_place=True,
            )
        base_name = quant.base_weight_name(name)
        if gpu_lora is None and not self._patches_for(base_name) and not quant.is_transposed_weight(name):
            native = compat.passthrough_quant(
                gpu_base, quant_kind, scale_dtype, gscale_dtype=gscale_dtype, module=self.weight_modules.get(base_name),
            )
            if native is not None:
                self.passthrough_count += 1
                return native
        w_fp32 = self.apply_on_gpu(name, gpu_base, torch.float32, gpu_lora=gpu_lora, device=device)
        can_inplace = w_fp32 is not gpu_base and (
            type(gpu_base) is not torch.Tensor or w_fp32.untyped_storage().data_ptr() != gpu_base.untyped_storage().data_ptr()
        )
        return quant.quantize_for_refit(
            w_fp32, quant_kind, scale_dtype, gscale_dtype=gscale_dtype, transposed=quant.is_transposed_weight(name), in_place=can_inplace,
        )

    def tensor(self, name: str, device="cpu", dtype=torch.float16) -> torch.Tensor:
        if quant.is_act_scale_weight(name):
            t = self.act_scale(name, dtype)
            return t if device is None else t.to(device)
        parts = quant.split_fused_weight_name(name)
        if parts is not None:
            tensors = []
            for p in parts:
                t = self.tensor(p, device, dtype)
                if dtype is not None and t.dtype != dtype:
                    t = t.to(dtype)
                tensors.append(t)
            if device is None and len({t.device for t in tensors}) > 1:
                dev = common.device()
                tensors = [t if t.device == dev else t.to(dev) for t in tensors]
            return torch.cat(tensors, dim=0).contiguous()
        base = self.base(name)
        if not self.needs_gpu(name, dtype):
            return base if device is None else base.to(device)
        # Two steps: one .to(device, float32) would convert on the CPU first.
        dev = common.device()
        weight = self.apply_on_gpu(name, compat.move_weight(base, dev), dtype, device=dev)
        return weight if device is None else weight.to(device)
