# Quantized-weight format detection, pinned-DMA slab staging (WeightStager),
# dequantization (GGUF, bitsandbytes, FP8, QuantizedTensor), and native FP8/MXFP8/NVFP4/INT8 passthrough.
import copy
import dataclasses
import math
import threading

import torch

_FP8_E4M3 = getattr(torch, "float8_e4m3fn", None)
_FP8_E5M2 = getattr(torch, "float8_e5m2", None)
_E8M0 = getattr(torch, "float8_e8m0fnu", None)
_PLAIN_FP8_DTYPES = tuple(d for d in (_FP8_E4M3, _FP8_E5M2) if d is not None)


def is_plain_fp8_tensor(t) -> bool:
    return type(t) is torch.Tensor and t.dtype in _PLAIN_FP8_DTYPES


def _is_bnb_4bit(t) -> bool:
    return type(t).__name__ == "Params4bit" and getattr(t, "quant_state", None) is not None


def _is_bnb_int8(t) -> bool:
    return type(t).__name__ == "Int8Params" and getattr(t, "dtype", None) == torch.int8


def _is_ggml_tensor(t) -> bool:
    return type(t).__name__ == "GGMLTensor" and hasattr(t, "tensor_type") and hasattr(t, "tensor_shape")


_UNQUANTIZED_GGUF = ("F32", "F16", "BF16")


def _is_unknown_gguf(t) -> bool:
    if not hasattr(t, "gguf_cls") or t.gguf_cls is not None:
        return False
    qname = getattr(getattr(t, "tensor_type", None), "name", None)
    return qname is not None and qname not in _UNQUANTIZED_GGUF


def is_quantized_weight(t) -> bool:
    if type(t) in (torch.Tensor, torch.nn.Parameter):
        return False
    if hasattr(t, "gguf_cls"):
        return t.gguf_cls is not None or _is_unknown_gguf(t)
    if _is_bnb_4bit(t) or _is_bnb_int8(t) or _is_ggml_tensor(t):
        return True
    if hasattr(t, "_qdata") and callable(getattr(t, "dequantize", None)):
        return True
    return bool(getattr(t, "is_quantized", False)) or (
        type(t).__name__ == "QuantizedTensor" and callable(getattr(t, "dequantize", None))
    )


def logical_shape(t) -> tuple:
    if _is_bnb_4bit(t):
        qs_shape = getattr(t.quant_state, "shape", None)
        if qs_shape is not None:
            return tuple(int(d) for d in qs_shape)
    if _is_ggml_tensor(t):
        ts = getattr(t, "tensor_shape", None)
        if ts is not None:
            return tuple(int(d) for d in ts)
    return tuple(getattr(t, "shape", ()))


class FusedBase:
    __slots__ = ("parts",)

    def __init__(self, parts):
        self.parts = tuple(parts)


def move_weight(t, dev):
    if isinstance(t, FusedBase):
        return FusedBase(move_weight(p, dev) for p in t.parts)
    # Preserve Parameter subclasses (Params4bit / Int8Params) whose .to() can drop quant metadata; dequantize_weight moves them.
    if _is_bnb_4bit(t) or _is_bnb_int8(t):
        return t
    return t.to(dev)


def param_tensor_attrs(params, *, plain_only: bool = False):
    if params is None:
        return []
    is_dc = dataclasses.is_dataclass(params)
    pdict = getattr(params, "__dict__", None)
    slots = set()
    for cls in type(params).__mro__:
        cls_slots = cls.__dict__.get("__slots__")
        if isinstance(cls_slots, str):
            cls_slots = (cls_slots,)
        if cls_slots:
            slots.update(s for s in cls_slots if s not in ("__dict__", "__weakref__"))
    if not is_dc and not isinstance(pdict, dict) and not slots:
        return None
    names = {f.name for f in dataclasses.fields(params)} if is_dc else set()
    if isinstance(pdict, dict):
        names.update(pdict.keys())
    names.update(slots)
    out = []
    for k in sorted(names):
        v = getattr(params, k, None)
        if isinstance(v, torch.Tensor):
            if plain_only and type(v) is not torch.Tensor:
                return None
            out.append((k, v))
    return out


def qtensor_parts(t):
    qdata = getattr(t, "_qdata", None)
    layout = getattr(t, "_layout_cls", None)
    params = getattr(t, "_params", None)
    if isinstance(qdata, torch.Tensor) and layout is not None and params is not None:
        return qdata, layout, params
    return None


def cat_raw(tensors, dim: int = 0) -> torch.Tensor:
    dt = tensors[0].dtype
    if dt.itemsize == 1 and dt != torch.uint8:
        return torch.cat([t.contiguous().view(torch.uint8) for t in tensors], dim=dim).view(dt)
    return torch.cat(tensors, dim=dim)


def _first_part(parts):
    return parts[0]


def _with_params(cls, layout, params, updates, qdata):
    if updates:
        params = copy.copy(params)
        for attr, tv in updates:
            object.__setattr__(params, attr, tv)
    return cls(qdata, layout, params)


def staging_plan(t):
    if isinstance(t, FusedBase):
        all_raw, slices, rebuilders = [], [], []
        for p in t.parts:
            sp = staging_plan(p)
            if sp is None:
                return None
            raws, reb = sp
            start = len(all_raw)
            all_raw.extend(raws)
            slices.append((start, len(all_raw)))
            rebuilders.append(reb)
        if not all_raw:
            return None

        def _rebuild_fused(views, _slices=slices, _rebs=rebuilders):
            return FusedBase(reb(views[a:b]) for (a, b), reb in zip(_slices, _rebs))

        return all_raw, _rebuild_fused
    if type(t) is torch.Tensor:
        return None if t.device.type == "meta" else ([t], _first_part)
    if getattr(t, "gguf_cls", None) is not None and callable(getattr(t, "copy_with_data", None)):
        raw = t.data
        return ([raw], lambda parts, src=t: src.copy_with_data(parts[0])) if type(raw) is torch.Tensor and raw.device.type != "meta" else None
    qp = qtensor_parts(t)
    if qp is not None and type(qp[0]) is torch.Tensor and callable(getattr(t, "dequantize", None)):
        qdata, layout, params = qp
        p_tensors = param_tensor_attrs(params, plain_only=True)
        if p_tensors is None:
            return None
        raw_list = [qdata] + [v for _, v in p_tensors]
        if any(p.device.type == "meta" for p in raw_list):
            return None
        attr_names = [k for k, _ in p_tensors]
        cls = type(t)

        def _rebuild(parts, _cls=cls, _layout=layout, _params=params, _attrs=attr_names):
            return _with_params(_cls, _layout, _params, list(zip(_attrs, parts[1:])), parts[0])

        return raw_list, _rebuild
    return None


def align16(n: int) -> int:
    return (n + 15) & ~15


def plan_pack(tensors: list, dev, *, dry: bool = False):
    offsets, total, pin_total = (None if dry else []), 0, 0
    for ti, t in enumerate(tensors):
        if t.is_cuda:
            if t.device != dev:
                return None
            if not dry:
                offsets.append(None)
            continue
        contig = t.is_contiguous()
        if ti == 0 and not contig:
            return None
        nb = t.numel() * t.element_size()
        if nb == 0:
            return None
        if not dry and not contig:
            t = tensors[ti] = t.contiguous()
        pinned = contig and t.is_pinned()
        if not dry:
            offsets.append((total, nb, t.dtype, t.shape, None if pinned else pin_total))
        if not pinned:
            pin_total = align16(pin_total + nb)
        total = align16(total + nb)
    return (offsets, total, pin_total) if total > 0 else None


def fill_pinned(tensors, offsets, pbuf):
    for t, spec in zip(tensors, offsets):
        if spec is not None and spec[4] is not None:
            _, nb, _, _, poff = spec
            pbuf[poff : poff + nb].copy_(t.reshape(-1).view(torch.uint8))


def dma_packed(tensors, offsets, total: int, pin_total: int, gbuf, pbuf):
    if pin_total == total:
        gbuf[:total].copy_(pbuf[:total], non_blocking=True)
        return
    for t, spec in zip(tensors, offsets):
        if spec is not None and spec[4] is None:
            goff, nb, _, _, _ = spec
            gbuf[goff : goff + nb].copy_(t.reshape(-1).view(torch.uint8), non_blocking=True)
    if pin_total > 0:
        deltas = {spec[0] - spec[4] for spec in offsets if spec is not None and spec[4] is not None}
        if len(deltas) == 1:
            base_off = next(iter(deltas))
            gbuf[base_off : base_off + pin_total].copy_(pbuf[:pin_total], non_blocking=True)
        else:
            for spec in offsets:
                if spec is not None and spec[4] is not None:
                    goff, nb, _, _, poff = spec
                    gbuf[goff : goff + nb].copy_(pbuf[poff : poff + nb], non_blocking=True)


def staged_views(tensors, offsets, gbuf) -> list:
    return [t if s is None else gbuf[s[0] : s[0] + s[1]].view(s[2]).view(s[3]) for t, s in zip(tensors, offsets)]


_PIN_POOL_LOCK = threading.Lock()
_PIN_POOL = []
_PIN_POOL_IDLE = 0
_PIN_POOL_CAP = 160 << 20


def acquire_pins(pin_nb: int) -> list:
    global _PIN_POOL_IDLE
    with _PIN_POOL_LOCK:
        _PIN_POOL_IDLE = 0
        if len(_PIN_POOL) == 2 and _PIN_POOL[0].numel() >= pin_nb and _PIN_POOL[1].numel() >= pin_nb:
            slabs = list(_PIN_POOL)
            _PIN_POOL.clear()
            return slabs
        if _PIN_POOL:
            _PIN_POOL.clear()
    with torch.inference_mode(False):
        return [torch.empty(pin_nb, dtype=torch.uint8, pin_memory=True) for _ in range(2)]


def release_pins(slabs):
    global _PIN_POOL_IDLE
    if not slabs or len(slabs) != 2 or any(s.numel() > _PIN_POOL_CAP for s in slabs):
        return
    with _PIN_POOL_LOCK:
        if not _PIN_POOL or slabs[0].numel() > _PIN_POOL[0].numel():
            _PIN_POOL[:] = slabs
            _PIN_POOL_IDLE = 0


def trim_pin_pool(force: bool = False):
    global _PIN_POOL_IDLE
    with _PIN_POOL_LOCK:
        if not _PIN_POOL:
            _PIN_POOL_IDLE = 0
            return
        _PIN_POOL_IDLE += 1
        if force or _PIN_POOL_IDLE >= 2:
            _PIN_POOL.clear()
            _PIN_POOL_IDLE = 0


def pin_pool_bytes() -> int:
    with _PIN_POOL_LOCK:
        return int(sum(s.numel() * s.element_size() for s in _PIN_POOL))


class WeightStager:
    def __init__(self, dev, gpu_size: int = 0, pin_size: int = 0, *, dual_gpu: bool = False, dma: bool = False):
        self.dev = torch.device(dev)
        self.dual = bool(dual_gpu)
        self.buf_nb = self.pin_nb = 0
        self.pins = self._pin_backing = self.gpu_bufs = self.copy_stream = self.compute_stream = self.ev_copy = self.ev_use = None
        self.slot_used = [False, False]
        self.slot = 0
        self._keep_pinned = []
        self._want_dma = bool(dma)
        self._ready = False
        if self.dev.type != "cuda" or (not dma and gpu_size < (256 << 10)):
            self._ready = True
            return
        self.buf_nb = gpu_size if gpu_size >= (256 << 10) else 0
        self.pin_nb = min(_PIN_POOL_CAP, max(0, pin_size))

    def _ensure_ready(self):
        # Allocate lazily on first copy_to_gpu()/stage() so host_items activation calibration runs without competing VRAM/pinned slabs.
        if self._ready:
            return
        self._ready = True
        use_gpu = self.buf_nb >= (256 << 10)
        pin_nb = self.pin_nb
        if not use_gpu and not self._want_dma:
            return
        acquired_pins = None
        try:
            with torch.cuda.device(self.dev):
                if use_gpu:
                    self.gpu_bufs = [torch.empty(self.buf_nb, dtype=torch.uint8, device=self.dev) for _ in range(2 if self.dual else 1)]
                if pin_nb > 0:
                    acquired_pins = acquire_pins(pin_nb)
                    self._pin_backing = acquired_pins
                    self.pins = [s[:pin_nb] for s in acquired_pins]
                if self.dual or pin_nb > 0:
                    self.ev_copy = [torch.cuda.Event() for _ in range(2)]
                if self.dual:
                    self.copy_stream = torch.cuda.Stream(device=self.dev)
                    self.compute_stream = torch.cuda.current_stream(self.dev)
                    self.ev_use = [torch.cuda.Event() for _ in range(2)]
                    # Order stream-ordered gpu_bufs allocations on compute_stream ahead of copy_stream writes.
                    self.ev_use[0].record(self.compute_stream)
                    self.copy_stream.wait_event(self.ev_use[0])
        except RuntimeError:
            if acquired_pins is not None:
                release_pins(acquired_pins)
            self.pins = self._pin_backing = self.gpu_bufs = self.copy_stream = self.compute_stream = self.ev_copy = self.ev_use = None
            self.buf_nb = self.pin_nb = 0

    def _acquire_pin_slot(self, *, sync: bool = True) -> int:
        slot = self.slot
        self.slot = slot ^ 1
        if sync and self.slot_used[slot]:
            self.ev_copy[slot].synchronize()
        return slot

    def copy_to_gpu(self, raw: torch.Tensor):
        if not self.dual or raw.is_cuda:
            return None
        self._ensure_ready()
        if self.copy_stream is None:
            return None
        nb = raw.numel() * raw.element_size()
        if nb < (1 << 20):
            return None
        raw_c = raw if raw.is_contiguous() else raw.contiguous()
        already_pinned = raw_c.is_pinned()
        if not already_pinned and (self.pins is None or nb > self.pin_nb):
            return None
        try:
            g = torch.empty(raw_c.shape, dtype=raw_c.dtype, device=self.dev)
        except (torch.cuda.OutOfMemoryError, RuntimeError):
            return None
        slot = self.slot
        self.ev_use[slot].record(self.compute_stream)
        if already_pinned:
            self._keep_pinned.append(raw_c)
            src_u8 = raw_c.reshape(-1).view(torch.uint8)
        else:
            slot = self._acquire_pin_slot()
            src_u8 = self.pins[slot][:nb]
            src_u8.copy_(raw_c.reshape(-1).view(torch.uint8))
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(self.ev_use[slot])
            g.reshape(-1).view(torch.uint8).copy_(src_u8, non_blocking=True)
            if not already_pinned:
                self.ev_copy[slot].record(self.copy_stream)
            g.record_stream(self.copy_stream)
        if not already_pinned:
            self.slot_used[slot] = True
        return g

    def stage(self, base, lora_items=None):
        plan = staging_plan(base)
        if plan is None:
            return (None, None, None) if self.dual else move_weight(base, self.dev)
        base_parts, rebuild_base = plan
        n_base = len(base_parts)
        tensors = list(base_parts)
        scales = []
        if lora_items is not None:
            for up, down, sc in lora_items:
                tensors.extend((up, down))
                scales.append(sc)
        if all(t.is_cuda and t.device == self.dev for t in tensors):
            return (None, base, lora_items) if self.dual else base
        self._ensure_ready()
        packed = plan_pack(tensors, self.dev) if self.gpu_bufs is not None else None
        if packed is None or packed[1] > self.buf_nb or (packed[2] > 0 and (self.pins is None or packed[2] > self.pin_nb)):
            to_dev = lambda t: t if (t.is_cuda and t.device == self.dev) else t.to(self.dev)
            g_base = rebuild_base([to_dev(p) for p in base_parts])
            if not self.dual:
                return g_base
            g_items = None if lora_items is None else [(to_dev(u), to_dev(d), sc) for u, d, sc in lora_items]
            return None, g_base, g_items
        offsets, total, pin_total = packed
        if self.dual:
            slot = self._acquire_pin_slot(sync=pin_total > 0)
            gbuf = self.gpu_bufs[slot]
            if pin_total > 0:
                fill_pinned(tensors, offsets, self.pins[slot])
            if pin_total < total:
                self._keep_pinned.extend(t for t, s in zip(tensors, offsets) if s is not None and s[4] is None)
            with torch.cuda.stream(self.copy_stream):
                if self.slot_used[slot]:
                    self.copy_stream.wait_event(self.ev_use[slot])
                dma_packed(tensors, offsets, total, pin_total, gbuf, self.pins[slot] if pin_total > 0 else None)
                self.ev_copy[slot].record(self.copy_stream)
            self.slot_used[slot] = True
            gviews = staged_views(tensors, offsets, gbuf)
            g_base = rebuild_base(gviews[:n_base])
            if lora_items is None:
                return slot, g_base, None
            return slot, g_base, [(gviews[n_base + 2 * i], gviews[n_base + 2 * i + 1], sc) for i, sc in enumerate(scales)]
        s = pbuf = None
        if pin_total > 0:
            s = self._acquire_pin_slot()
            pbuf = self.pins[s]
            fill_pinned(tensors, offsets, pbuf)
        dma_packed(tensors, offsets, total, pin_total, self.gpu_bufs[0], pbuf)
        if s is not None:
            self.ev_copy[s].record(torch.cuda.current_stream(self.dev))
            self.slot_used[s] = True
        return rebuild_base(staged_views(tensors, offsets, self.gpu_bufs[0]))

    def wait_ready(self, slot):
        if slot is not None:
            self.compute_stream.wait_event(self.ev_copy[slot])

    def mark_used(self, slot):
        if slot is not None:
            self.ev_use[slot].record(self.compute_stream)

    def sync_copy(self):
        if self.copy_stream is not None:
            self.copy_stream.synchronize()
            self._keep_pinned.clear()

    def clear_pinned(self):
        self._keep_pinned.clear()

    def release(self):
        synced = True
        if self.dual:
            for s in (self.copy_stream, self.compute_stream):
                if s is not None:
                    try:
                        s.synchronize()
                    except Exception:
                        synced = False
        elif self.dev.type == "cuda" and (self.gpu_bufs is not None or self.pins is not None):
            try:
                torch.cuda.current_stream(self.dev).synchronize()
            except Exception:
                synced = False
        self._keep_pinned.clear()
        backing = self._pin_backing
        self.pins = self._pin_backing = self.gpu_bufs = self.copy_stream = self.compute_stream = self.ev_copy = self.ev_use = None
        self.buf_nb = self.pin_nb = 0
        if synced and backing is not None:
            release_pins(backing)


def _fp8_scale_compatible(scale, shape) -> bool:
    if scale is None:
        return True
    if not isinstance(scale, torch.Tensor):
        return False
    if scale.numel() == 1:
        return True
    return len(shape) in (2, 4) and tuple(scale.shape) in ((int(shape[0]),), (int(shape[0]),) + (1,) * (len(shape) - 1))


def _fp8_incompat_format(scale) -> tuple:
    if isinstance(scale, torch.Tensor) and scale.ndim == 2 and scale.shape[1] > 1:
        return "fp8_blockwise", "FP8 (blockwise)"
    return "other:fp8_scale", "FP8"


def _dequant_fp8_tensor(qdata: torch.Tensor, scale, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if scale is None:
        return qdata.to(out_dtype, copy=True, memory_format=torch.contiguous_format)
    out = qdata.to(torch.float32, copy=True, memory_format=torch.contiguous_format)
    if not isinstance(scale, torch.Tensor):
        raise ValueError(f"Unsupported FP8 scale type {type(scale).__name__}")
    s = scale.to(device=qdata.device, dtype=torch.float32)
    if s.ndim == 0 or s.numel() == 1:
        out.mul_(s.reshape(()))
    elif s.ndim == 1 and qdata.ndim >= 2 and s.shape[0] == qdata.shape[0]:
        out.mul_(s.reshape((-1,) + (1,) * (qdata.ndim - 1)))
    elif s.ndim == qdata.ndim and all(a == b or b == 1 for a, b in zip(qdata.shape, s.shape)):
        out.mul_(s)
    elif (
        s.ndim == 2
        and qdata.ndim == 2
        and s.shape[0] > 0
        and s.shape[1] > 0
        and qdata.shape[0] % s.shape[0] == 0
        and qdata.shape[1] % s.shape[1] == 0
    ):
        bh, bw = qdata.shape[0] // s.shape[0], qdata.shape[1] // s.shape[1]
        out.reshape(s.shape[0], bh, s.shape[1], bw).mul_(s[:, None, :, None])
    else:
        raise ValueError(f"Unsupported FP8 scale shape {tuple(s.shape)} for weight {tuple(qdata.shape)}")
    return out if out_dtype == torch.float32 else out.to(out_dtype)


def dequantize_weight(t, converter=None, module=None, device=None, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    gguf_cls = getattr(t, "gguf_cls", None)
    if gguf_cls is not None:
        from backend.operations_gguf import dequantize_tensor

        moved = False
        if device is not None and isinstance(getattr(t, "data", None), torch.Tensor) and t.data.device != torch.device(device) and callable(getattr(t, "copy_with_data", None)):
            dst = t.data.to(device)
            if dst is not t.data:
                t = t.copy_with_data(dst)
                moved = True
        if not getattr(t, "baked", True):
            if not moved and callable(getattr(t, "copy_with_data", None)):
                t = t.copy_with_data(t.data.clone())
            gguf_cls.bake(t)
        return dequantize_tensor(t).to(out_dtype).contiguous()
    if _is_unknown_gguf(t):
        qname = getattr(getattr(t, "tensor_type", None), "name", "unknown")
        raise RuntimeError(f"Unsupported GGUF quantization format {qname}")
    if _is_ggml_tensor(t):
        qname = getattr(getattr(t, "tensor_type", None), "name", "GGML")
        raise RuntimeError(f"Unsupported external GGMLTensor format {qname}")
    if _is_bnb_4bit(t):
        try:
            import bitsandbytes.functional as bnb_f
        except ImportError as e:
            raise RuntimeError("bitsandbytes is required to dequantize 4-bit weights") from e
        dev = torch.device(device) if device is not None else t.data.device
        raw = t.data if t.data.device == dev else t.data.to(dev)
        qs = copy.deepcopy(t.quant_state)
        if callable(getattr(qs, "to", None)):
            moved = qs.to(dev)
            if moved is not None:
                qs = moved
        else:
            for attr in ("absmax", "code", "offset"):
                v = getattr(qs, attr, None)
                if isinstance(v, torch.Tensor) and v.device != dev:
                    setattr(qs, attr, v.to(dev))
            s2 = getattr(qs, "state2", None)
            if s2 is not None:
                for attr in ("absmax", "code"):
                    v = getattr(s2, attr, None)
                    if isinstance(v, torch.Tensor) and v.device != dev:
                        setattr(s2, attr, v.to(dev))
        return bnb_f.dequantize_4bit(raw, qs).to(out_dtype).contiguous()
    if _is_bnb_int8(t):
        scb = getattr(t, "SCB", None)
        if not isinstance(scb, torch.Tensor) and module is not None:
            scb = getattr(getattr(module, "state", None), "SCB", None)
        if not isinstance(scb, torch.Tensor):
            raise RuntimeError("bitsandbytes Int8Params is missing SCB scale tensor")
        dev = torch.device(device) if device is not None else t.data.device
        raw = t.data if t.data.device == dev else t.data.to(dev)
        s = scb.to(device=dev, dtype=torch.float32)
        if s.ndim == 1 and raw.ndim >= 2 and s.shape[0] == raw.shape[0]:
            s = s.reshape((-1,) + (1,) * (raw.ndim - 1))
        return (raw.to(torch.float32) * (s / 127.0)).to(out_dtype).contiguous()
    if is_quantized_weight(t):
        qp = qtensor_parts(t)
        if qp is not None:
            qdata, layout, params = qp
            layout_s = _layout_name(layout)
            if layout_s in (*_FP8_E4M3_LAYOUTS, "TensorCoreFP8E5M2Layout") and not getattr(params, "transposed", False):
                dev = torch.device(device) if device is not None else qdata.device
                q = qdata if qdata.device == dev else qdata.to(dev)
                orig = tuple(getattr(params, "orig_shape", ()) or ())
                scale = getattr(params, "scale", None)
                if len(orig) == q.ndim and all(0 < o <= s for o, s in zip(orig, q.shape)) and tuple(q.shape) != orig:
                    slices = tuple(slice(0, int(o)) for o in orig)
                    scale_matches_orig = (
                        scale is None
                        or not isinstance(scale, torch.Tensor)
                        or scale.numel() == 1
                        or (scale.ndim == 1 and scale.shape[0] == orig[0])
                        or (scale.ndim == len(orig) and all(a == b or b == 1 for a, b in zip(orig, scale.shape)))
                    )
                    attempts = (True, False) if scale_matches_orig else (False, True)
                    for i, slice_first in enumerate(attempts):
                        try:
                            return _dequant_fp8_tensor(q[slices], scale, out_dtype) if slice_first else _dequant_fp8_tensor(q, scale, out_dtype)[slices].contiguous()
                        except ValueError:
                            if i:
                                raise
                return _dequant_fp8_tensor(q, scale, out_dtype)
            qdev = torch.device(device) if device is not None else qdata.device
            moved_q = qdata.device != qdev
            if moved_q:
                qdata = qdata.to(qdev)
            p_tensors = param_tensor_attrs(params)
            if moved_q or (p_tensors and any(v.device != qdev for _, v in p_tensors)):
                if callable(getattr(params, "to_device", None)):
                    params_copy = copy.copy(params)
                    moved = params_copy.to_device(qdev)
                    params = moved if moved is not None else params_copy
                    p_tensors = param_tensor_attrs(params)
                updates = [(k, v.to(qdev)) for k, v in (p_tensors or ()) if v.device != qdev]
                t = _with_params(type(t), layout, params, updates, qdata)
        out = converter(t, inplace=False) if converter is not None else t.dequantize()
        return out.to(out_dtype, copy=(out is t), memory_format=torch.contiguous_format)
    raw = t.data if isinstance(t, torch.nn.Parameter) else t
    if device is not None and isinstance(raw, torch.Tensor) and raw.device != torch.device(device):
        raw = raw.to(device)
    if is_plain_fp8_tensor(raw) and module is not None:
        sw = getattr(module, "scale_weight", None)
        if isinstance(sw, torch.Tensor):
            return _dequant_fp8_tensor(raw, sw, out_dtype)
    if converter is not None:
        weight = converter(raw.to(torch.float32, copy=True, memory_format=torch.contiguous_format), inplace=True)
        return weight if weight.dtype == out_dtype else weight.to(out_dtype)
    return raw.to(out_dtype, copy=True, memory_format=torch.contiguous_format)


def _layout_name(layout) -> str:
    # Forge Neo subclasses comfy_kitchen layouts with trailing underscores (e.g. TensorCoreNVFP4Layout_).
    return (layout.__name__ if isinstance(layout, type) else str(layout)).rstrip("_")


def _gguf_name(t, gguf_cls, default: str = "") -> str:
    return getattr(getattr(t, "tensor_type", None), "name", None) or getattr(gguf_cls, "__name__", default)


def _is_custom_fp8(module) -> bool:
    return (
        module is not None
        and callable(getattr(module, "convert_weight", None))
        and not hasattr(module, "scale_weight")
        and not hasattr(module, "quant_format")
    )


def min_scale_for(dtype: torch.dtype) -> float:
    return 1e-4 if dtype == torch.float16 else 1e-12


def sanitize_float_scale(s_f: torch.Tensor, dtype: torch.dtype) -> tuple:
    min_s = min_scale_for(dtype)
    bad = ~torch.isfinite(s_f) | (s_f == 0)
    neg = (~bad) & (s_f < 0)
    safe = torch.where(bad, s_f.new_full((), min_s), s_f.abs().clamp_min(min_s)).to(dtype).contiguous()
    return safe, bad, neg


_FP8_E4M3_LAYOUTS = ("TensorCoreFP8E4M3Layout", "TensorCoreFP8Layout")
_LAYOUT_FORMATS = {
    "TensorCoreNVFP4Layout": ("fp4", "NVFP4"),
    "TensorCoreFP8E5M2Layout": ("fp8_e5m2", "FP8 E5M2"),
    "TensorCoreMXFP8Layout": ("mxfp8", "MXFP8"),
    "TensorCoreConvRotW4A4Layout": ("convrot_w4a4", "ConvRot W4A4"),
}


def layer_quant_format(weight, module=None) -> tuple:
    gguf_cls = getattr(weight, "gguf_cls", None)
    if gguf_cls is not None:
        qname = _gguf_name(weight, gguf_cls, "GGUF")
        if qname == "NVFP4":
            return "fp4", "GGUF NVFP4"
        return (None, None) if qname in _UNQUANTIZED_GGUF else (f"gguf:{qname}", f"GGUF {qname}")
    if _is_unknown_gguf(weight):
        qname = getattr(getattr(weight, "tensor_type", None), "name", "GGUF")
        return f"gguf:{qname}", f"GGUF {qname}"
    if _is_ggml_tensor(weight):
        qname = getattr(getattr(weight, "tensor_type", None), "name", None)
        return (f"gguf:{qname}", f"GGUF {qname}") if qname else ("gguf:GGML", "GGUF")
    if _is_bnb_4bit(weight):
        return "bnb_nf4", "bitsandbytes 4-bit"
    if _is_bnb_int8(weight):
        return "bnb_int8", "bitsandbytes INT8"
    qdata, layout = getattr(weight, "_qdata", None), getattr(weight, "_layout_cls", None)
    if isinstance(qdata, torch.Tensor) and layout is not None:
        layout_s = _layout_name(layout)
        if layout_s in _FP8_E4M3_LAYOUTS:
            params = getattr(weight, "_params", None)
            scale = getattr(params, "scale", None)
            shape = tuple(getattr(params, "orig_shape", ()) or qdata.shape)
            return ("fp8", "FP8") if _fp8_scale_compatible(scale, shape) else _fp8_incompat_format(scale)
        if layout_s in _LAYOUT_FORMATS:
            return _LAYOUT_FORMATS[layout_s]
        if layout_s == "TensorWiseINT8Layout":
            return ("convrot_int8", "INT8 ConvRot") if getattr(getattr(weight, "_params", None), "convrot", False) else ("int8", "INT8")
        if layout_s == "AsymW4A8Int8Layout":
            fmt = getattr(module, "quant_format", None)
            return fmt or "asym_w4a8_int8", "W6A8" if fmt == "w6a8_int8" else "W4A8"
        return f"other:{layout_s}", layout_s
    raw = weight.data if isinstance(weight, torch.nn.Parameter) else weight
    if isinstance(raw, torch.Tensor):
        if raw.dtype == _FP8_E4M3:
            if _is_custom_fp8(module):
                return "other:fp8_custom", "FP8"
            sw = getattr(module, "scale_weight", None) if module is not None else None
            return ("fp8", "FP8") if _fp8_scale_compatible(sw, raw.shape) else _fp8_incompat_format(sw)
        if raw.dtype == _FP8_E5M2:
            return "fp8_e5m2", "FP8 E5M2"
    return None, None


def _passthrough_per_channel(qdata: torch.Tensor, scale, kind: str, scale_dtype: torch.dtype, *, scale_check=None):
    rows, dev = int(qdata.shape[0]), qdata.device
    if scale is None:
        # Clone into owned storage: Engine.refit() passes views into reusable ping-pong staging buffers.
        return qdata.clone(memory_format=torch.contiguous_format), torch.ones((rows,), device=dev, dtype=scale_dtype)
    if not isinstance(scale, torch.Tensor):
        return None
    bc_shape = (rows,) + (1,) * (qdata.ndim - 1)
    if scale.numel() == 1:
        shape_ok = 1
    elif tuple(scale.shape) in ((rows,), bc_shape):
        shape_ok = rows
    else:
        return None
    cpu_src = (
        scale_check
        if (isinstance(scale_check, torch.Tensor) and scale_check.device.type == "cpu")
        else (scale if scale.device.type == "cpu" else None)
    )
    chk_cpu = cpu_src.detach().float() if cpu_src is not None else None
    if scale_dtype == torch.float16:
        # Prefer the CPU-resident checkpoint scale when available to avoid per-layer GPU->CPU sync stalls.
        chk = chk_cpu if chk_cpu is not None else scale.detach().float()
        nonzero_fin = torch.isfinite(chk) & (chk != 0)
        if bool((nonzero_fin & ((chk.abs() < 1e-4) | (chk.abs() > 65504.0))).any()):
            return None
    s_f = scale.to(device=dev, dtype=torch.float32).reshape(shape_ok)
    if shape_ok == 1:
        s_f = s_f.expand(rows)
    if chk_cpu is not None and bool((torch.isfinite(chk_cpu) & (chk_cpu > 0)).all()):
        return qdata.clone(memory_format=torch.contiguous_format), s_f.clamp_min(min_scale_for(scale_dtype)).to(scale_dtype).contiguous()
    safe_s, bad, neg = sanitize_float_scale(s_f, scale_dtype)
    if kind == "fp8":
        q_u8 = torch.bitwise_xor(qdata.contiguous().view(torch.uint8), neg.to(torch.uint8).reshape(bc_shape) << 7)
        q_u8 = torch.where(bad.reshape(bc_shape), q_u8.new_zeros(()), q_u8)
        return q_u8.view(_FP8_E4M3).contiguous(), safe_s
    if kind == "int8":
        q_i8 = qdata.contiguous()
        q_neg = torch.where(q_i8 == -128, q_i8.new_full((), 127), -q_i8)
        q_out = torch.where(bad.reshape(bc_shape), q_i8.new_zeros(()), torch.where(neg.reshape(bc_shape), q_neg, q_i8)).contiguous()
        return q_out, safe_s
    return None


def passthrough_quant(gpu_base, kind: str, scale_dtype: torch.dtype, *, gscale_dtype: torch.dtype = None, module=None, orig_base=None):
    from ..build import quant

    gguf_cls = getattr(gpu_base, "gguf_cls", None)
    if gguf_cls is not None:
        shape = tuple(getattr(gpu_base, "shape", ()))
        if kind == quant.FP4 and _gguf_name(gpu_base, gguf_cls) == "NVFP4" and len(shape) == 2:
            return quant.gguf_nvfp4_to_trt(gpu_base.data, int(shape[0]), int(shape[1]), gscale_dtype=gscale_dtype)
        return None

    qp = qtensor_parts(gpu_base)
    if qp is not None:
        qdata, layout, params = qp
        if getattr(params, "transposed", False) or qdata.ndim != 2:
            return None
        orig_shape = tuple(getattr(params, "orig_shape", ()) or getattr(gpu_base, "shape", ()))
        if len(orig_shape) != 2:
            return None
        rows, cols = int(orig_shape[0]), int(orig_shape[1])
        if rows <= 0 or cols <= 0 or qdata.shape[0] < rows:
            return None
        layout_s = _layout_name(layout)
        if kind == quant.FP4 and layout_s == "TensorCoreNVFP4Layout":
            if cols % quant.FP4_BLOCK_SIZE != 0 or qdata.dtype != torch.uint8 or qdata.shape[1] < cols // 2:
                return None
            block_scale, gscale = getattr(params, "block_scale", None), getattr(params, "scale", None)
            if not isinstance(block_scale, torch.Tensor) or not isinstance(gscale, torch.Tensor) or gscale.numel() != 1:
                return None
            if block_scale.dtype not in (_FP8_E4M3, torch.uint8):
                return None
            w_sf = quant.unswizzle_nvfp4_scales(block_scale.to(device=qdata.device).contiguous().view(torch.uint8), rows, cols // quant.FP4_BLOCK_SIZE)
            if w_sf is None:
                return None
            return quant.sanitize_fp4_block_scales(
                quant.swap_fp4_nibbles(qdata[:rows, : cols // 2]), w_sf, rows, cols, gscale, gscale_dtype=gscale_dtype
            )
        if kind == quant.MXFP8 and layout_s == "TensorCoreMXFP8Layout":
            if cols % quant.MXFP8_BLOCK_SIZE != 0 or qdata.dtype != _FP8_E4M3 or qdata.shape[1] < cols:
                return None
            block_scale = getattr(params, "scale", None)
            allowed_sdt = (_E8M0, torch.uint8) if _E8M0 is not None else (torch.uint8,)
            if not isinstance(block_scale, torch.Tensor) or block_scale.dtype not in allowed_sdt:
                return None
            w_sf = quant.unswizzle_nvfp4_scales(block_scale.to(device=qdata.device).contiguous().view(torch.uint8), rows, cols // quant.MXFP8_BLOCK_SIZE)
            return None if w_sf is None else quant.sanitize_mxfp8_block_scales(qdata[:rows, :cols], w_sf, rows, cols)
        orig_scale = getattr(getattr(orig_base, "_params", None), "scale", None) if orig_base is not None else None
        if kind == quant.FP8 and layout_s in _FP8_E4M3_LAYOUTS:
            if qdata.dtype != _FP8_E4M3 or qdata.shape[1] < cols:
                return None
            return _passthrough_per_channel(qdata[:rows, :cols], getattr(params, "scale", None), quant.FP8, scale_dtype, scale_check=orig_scale)
        if kind == quant.INT8 and layout_s == "TensorWiseINT8Layout":
            # INT8 engines rotate activations by quant.hadamard(), so only matching group-256 ConvRot weights pass through.
            if not getattr(params, "convrot", False) or getattr(params, "convrot_groupsize", None) != quant.CONVROT_GROUP:
                return None
            if getattr(params, "tiled", False) or cols % quant.CONVROT_GROUP != 0 or cols > quant.CONVROT_MAX_K:
                return None
            if qdata.dtype != torch.int8 or qdata.shape[1] < cols:
                return None
            return _passthrough_per_channel(qdata[:rows, :cols], getattr(params, "scale", None), quant.INT8, scale_dtype, scale_check=orig_scale)
        return None

    raw = gpu_base.data if isinstance(gpu_base, torch.nn.Parameter) else gpu_base
    if kind == quant.FP8 and type(raw) is torch.Tensor and raw.dtype == _FP8_E4M3 and raw.ndim in (2, 4):
        if _is_custom_fp8(module):
            return None
        return _passthrough_per_channel(raw, getattr(module, "scale_weight", None) if module is not None else None, quant.FP8, scale_dtype)
    return None


# NVFP4 engines keep separate V projections in FP8: scale_fp8 = amax/448 = (amax/2688) * 6, and vice versa.
_INPUT_SCALE_RATIO = {("fp8", "fp8"): 1.0, ("fp4", "fp4"): 1.0, ("fp4", "fp8"): 6.0, ("fp8", "fp4"): 1.0 / 6.0}


# Returns (raw_val_or_cuda_scalar, ratio) so callers can batch CUDA D2H syncs.
def native_input_scale(module, weight, target_kind: str):
    if module is None:
        return None
    sc = getattr(module, "input_scale", None)
    if sc is None:
        sc = getattr(module, "scale_input", None)
    if sc is None:
        return None
    ratio = _INPUT_SCALE_RATIO.get((layer_quant_format(weight, module)[0], target_kind))
    if ratio is None:
        return None
    if isinstance(sc, torch.Tensor):
        if sc.device.type == "meta" or sc.numel() != 1:
            return None
        raw = sc.detach().float().reshape(()) if sc.is_cuda else float(sc.detach().float().item())
    elif isinstance(sc, (int, float)) and not isinstance(sc, bool):
        raw = float(sc)
    else:
        return None
    if isinstance(raw, float) and (not math.isfinite(raw) or raw <= 0.0):
        return None
    return raw, ratio
