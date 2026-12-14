# GPU precision capabilities, VRAM-aware auto-selection, ONNX weight/activation quantization, and on-the-fly GPU refit
# quantization for DiT and UNet architectures. Keeps checkpoint quantization formats (BF16, FP8, MXFP8, NVFP4,
# INT8-ConvRot, W4A4, W4A8, W6A8, GGUF + LoRA) completely orthogonal to engine execution precision.
import collections
import contextlib
from dataclasses import dataclass, field
import functools
import math
import os
import re
import struct
import sys
import threading
import types
import weakref

import torch
import torch.nn.functional as F

from .. import common, compat
from ..engine import staging

AUTO = "auto"
BF16 = "bf16"
FP16 = "fp16"
MXFP8 = "mxfp8"
FP8 = "fp8"
FP4 = "fp4"
INT8 = "int8"
INT4 = "int4"

EXPLICIT_PRECISIONS = (BF16, MXFP8, FP8, FP4, INT8, INT4, FP16)
ALL_PRECISIONS = (AUTO, *EXPLICIT_PRECISIONS)
LABELS = {
    AUTO: "Auto",
    BF16: "BF16",
    MXFP8: "MXFP8",
    FP8: "FP8",
    FP4: "NVFP4",
    INT8: "INT8",
    INT4: "INT4",
    FP16: "FP16",
}
SCALE_SUFFIX = ".__trt_scale__"
GSCALE_SUFFIX = ".__trt_gscale__"
ACT_SCALE_SUFFIX = ".__trt_act_scale__"
FMHA_Q_SCALE_SUFFIX = ".__trt_fmha_q_scale__"
FMHA_K_SCALE_SUFFIX = ".__trt_fmha_k_scale__"
FMHA_V_SCALE_SUFFIX = ".__trt_fmha_v_scale__"
_FMHA_SCALE_SUFFIXES = (FMHA_Q_SCALE_SUFFIX, FMHA_K_SCALE_SUFFIX, FMHA_V_SCALE_SUFFIX)
# Short-context cross-attention and text-encoder self-attention fall out of TRT 11.5 FP8 _gemm_mha_v2 into slower
# unfused Myelin softmax and are text-conditioning sensitive; keep them in native BF16/FP16.
_FMHA_SKIP_PATTERNS = (".cross_attn.", ".attn2.", "text_embedder.", "context_refiner.", "txtfusion.")
TRANSPOSE_SUFFIX = ".__trt_t__"
FUSED_PREFIX = "__fused__:"
FUSED_SEP = "||"
INT4_BLOCK_SIZE = 64
FP4_BLOCK_SIZE = 16
MXFP8_BLOCK_SIZE = 32
# INT8 engines are ConvRot W8A8 matching comfy-kitchen's TensorWiseINT8Layout(convrot=True): weights and activations
# are rotated along K by a block-diagonal 256x256 regular Hadamard, with dynamic per-row activation quantization.
CONVROT_GROUP = 256
# INT8 GEMMs write FP16 with weights dequantized by 2^-14 so every integer sum |n| <= K*127^2 stays inside FP16's
# normal range (2^-14 for |n| = 1, <= 65504 for K <= 66,540) with 11 significant bits.
CONVROT_GEMM_SHIFT = 14
CONVROT_MAX_K = 65536
# Smallest strictly positive float8_e4m3fn subnormal (2^-9) so NVFP4 block scales never underflow to 0.
_FP8_MIN_POS = 2.0**-9
# Headroom left beyond engine weights for activations, CUDA context, and sampler state when auto-selecting precision.
AUTO_HEADROOM = int(3.2 * 2**30)
MIN_QUANT_DIM = 512

_FP8_SMALL_PATTERNS = (
    "cross_attn.k_proj", "cross_attn.v_proj", "cross_attn.output_proj", "text_embedder.",
    "attn2.to_out.0",
)
# Bounded LRU list of (cache_key, amax_dict) using exact == equality (supports weakref _Same patch keys).
_act_amax_cache = []


def is_gscale_weight(name: str) -> bool:
    return name.endswith(GSCALE_SUFFIX)


def is_weight_scale_weight(name: str) -> bool:
    return name.endswith((SCALE_SUFFIX, GSCALE_SUFFIX))


def is_fmha_scale_weight(name: str) -> bool:
    return name.endswith(_FMHA_SCALE_SUFFIXES)


def is_act_scale_weight(name: str) -> bool:
    return name.endswith((ACT_SCALE_SUFFIX, *_FMHA_SCALE_SUFFIXES))


def is_any_scale_weight(name: str) -> bool:
    return name.endswith((SCALE_SUFFIX, GSCALE_SUFFIX, ACT_SCALE_SUFFIX, *_FMHA_SCALE_SUFFIXES))


def weight_name_of_scale(name: str) -> str:
    return name.removesuffix(SCALE_SUFFIX).removesuffix(GSCALE_SUFFIX)


def _strip_act_suffix(name: str) -> str:
    for suf in (ACT_SCALE_SUFFIX, *_FMHA_SCALE_SUFFIXES):
        if name.endswith(suf):
            return name[: -len(suf)]
    return name


def is_transposed_weight(name: str) -> bool:
    return _strip_act_suffix(weight_name_of_scale(name)).endswith(TRANSPOSE_SUFFIX)


def base_weight_name(name: str) -> str:
    return _strip_act_suffix(weight_name_of_scale(name)).removesuffix(TRANSPOSE_SUFFIX)


def fused_weight_name(parts) -> str:
    return FUSED_PREFIX + FUSED_SEP.join(parts)


def split_fused_weight_name(name: str):
    base = base_weight_name(name)
    if base.startswith(FUSED_PREFIX):
        return tuple(base[len(FUSED_PREFIX):].split(FUSED_SEP))
    return None


def scale_weight_name(name: str) -> str:
    return name if name.endswith(SCALE_SUFFIX) else name + SCALE_SUFFIX


def gscale_weight_name(name: str) -> str:
    return name if name.endswith(GSCALE_SUFFIX) else name + GSCALE_SUFFIX


def act_scale_weight_name(name: str) -> str:
    return name if name.endswith(ACT_SCALE_SUFFIX) else name + ACT_SCALE_SUFFIX


def transposed_weight_name(name: str) -> str:
    return name if name.endswith(TRANSPOSE_SUFFIX) else name + TRANSPOSE_SUFFIX


_ONNX_TYPE_SINCE = {"FLOAT8E4M3FN": (1, 14), "FLOAT4E2M1": (1, 18)}  # onnx release adding each TensorProto type


def _onnx_has_type(attr: str) -> bool:
    # Importing onnx costs ~0.3 s on the first pass when nothing else needs it; check installed metadata first.
    mod = sys.modules.get("onnx")
    if mod is not None:
        return getattr(mod.TensorProto, attr, None) is not None
    since = _ONNX_TYPE_SINCE.get(attr)
    if since is not None:
        try:
            from importlib.metadata import PackageNotFoundError, version

            nums = re.findall(r"\d+", version("onnx"))
            if len(nums) >= 2:
                return (int(nums[0]), int(nums[1])) >= since
        except PackageNotFoundError:
            return True
        except Exception:
            pass
    try:
        import onnx

        return getattr(onnx.TensorProto, attr, None) is not None
    except ImportError:
        return True


@functools.lru_cache(maxsize=None)
def _has_quant_runtime(trt_attrs: tuple, onnx_attr: str) -> bool:
    try:
        import tensorrt as trt

        if any(getattr(trt.DataType, a, None) is None for a in trt_attrs):
            return False
    except ImportError:
        pass
    return _onnx_has_type(onnx_attr)


def _fp4_available() -> bool:
    return _has_quant_runtime(("FP4",), "FLOAT4E2M1")


def _mxfp8_available() -> bool:
    return _has_quant_runtime(("E8M0", "FP8"), "FLOAT8E4M3FN")


def supported_precisions(sm: tuple = None) -> tuple:
    sm = sm if sm is not None else common.gpu_sm()
    if sm >= (10, 0):  # Blackwell+
        precs = [BF16]
        if _mxfp8_available():
            precs.append(MXFP8)
        precs.append(FP8)
        if _fp4_available():
            precs.append(FP4)
        return (*precs, INT8, INT4, FP16)
    if sm >= (8, 9):  # Ada, Hopper
        return (BF16, FP8, INT8, INT4, FP16)
    if sm >= (8, 0):  # Ampere
        return (BF16, INT8, INT4, FP16)
    return (FP16, INT8, INT4)  # Turing minimum baseline (sm >= 75)


def supported_precisions_for(arch, sm: tuple = None) -> tuple:
    sm = sm if sm is not None else common.gpu_sm()
    if arch is None or getattr(arch, "is_dit", False):
        return supported_precisions(sm)
    if sm >= (10, 0):
        return (FP16, MXFP8, FP8) if _mxfp8_available() else (FP16, FP8)
    if sm >= (8, 9):
        return (FP16, FP8)
    return (FP16,)


def param_count(module) -> int:
    if module is None:
        return 0
    seen, total = set(), 0
    for p in module.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total += int(math.prod(staging.logical_shape(p)))
    return total


# Bytes/param including block/channel scales and ~5% unquantized embedders/norms/modulations (~20% for INT8).
_WEIGHT_BYTE_FACTOR = {BF16: 2, FP16: 2, MXFP8: 1.08, FP8: 1.05, FP4: 0.60, INT8: 1.25, INT4: 0.59}


def estimated_weight_bytes(params: int, precision: str) -> int:
    return int(params * _WEIGHT_BYTE_FACTOR.get(precision, 2)) if params > 0 else 0


@dataclass
class CheckpointQuantInfo:
    total: int = 0
    counts: dict = field(default_factory=dict)
    labels: dict = field(default_factory=dict)
    native_counts: dict = field(default_factory=dict)  # prec -> (native, eligible_total)

    @property
    def quantized_total(self) -> int:
        return sum(c for fmt, c in self.counts.items() if fmt is not None)

    @property
    def dominant(self):
        if self.total <= 0 or self.quantized_total * 2 < self.total:
            return None
        non_float = [(c, fmt) for fmt, c in self.counts.items() if fmt is not None and c > 0]
        return max(non_float)[1] if non_float else None

    @property
    def dominant_label(self):
        dom = self.dominant
        if dom is None:
            return None
        gguf_types = sorted(
            ((c, fmt.split(":", 1)[1]) for fmt, c in self.counts.items() if isinstance(fmt, str) and fmt.startswith("gguf:") and c > 0),
            reverse=True,
        )
        if dom.startswith("gguf:") and len(gguf_types) > 1:
            return f"GGUF ({'/'.join(name for _, name in gguf_types[:3])})"
        return self.labels.get(dom, dom)

    def is_native_passthrough(self, precision: str) -> bool:
        if precision == FP8:
            native, tot = self.counts.get(FP8, 0), self.total
        else:
            native, tot = self.native_counts.get(precision, (0, 0))
        return tot > 0 and native * 5 >= tot * 4

    @property
    def native_precision(self):
        return next((p for p in (FP4, MXFP8, FP8, INT8) if self.is_native_passthrough(p)), None)

    def is_non_native_quantized_for(self, precision: str) -> bool:
        return self.dominant is not None and (self.dominant != precision or precision == INT8) and not self.is_native_passthrough(precision)


@functools.lru_cache(maxsize=1)
def _arch_defaults() -> dict:
    from ..dit import specs as dit_specs

    specs = dit_specs.all_specs()
    return {
        attr: tuple(dict.fromkeys(x for s in specs for x in getattr(s, attr)))
        for attr in ("quant_prefixes", "int8_skip_substrings", "fp4_fp8_fallback_suffixes", "sibling_groups")
    }


def _arch_opt(arch, attr: str) -> tuple:
    val = getattr(arch, attr, None) if arch is not None else None
    return _arch_defaults()[attr] if val is None else val


_SIBLING_ATTN = (
    ("q_proj", "k_proj", "v_proj"),
    ("to_q", "to_k", "to_v"),
)


def shared_input_siblings(weight_name: str) -> tuple:
    base = base_weight_name(weight_name)
    if not base.endswith(".weight"):
        return (base,)
    stem = base.removesuffix(".weight")
    if "." not in stem:
        return (base,)
    parent, leaf = stem.rsplit(".", 1)
    parent_leaf = parent.rsplit(".", 1)[-1]
    for q, k, v in _SIBLING_ATTN:
        if leaf in (q, k, v):
            if parent_leaf in ("self_attn", "attn1", "attn"):
                return tuple(f"{parent}.{s}.weight" for s in (q, k, v))
            # cross_attn.q_proj / attn2.to_q take image tokens while k/v take text context, so never group Q with K/V.
            return (f"{parent}.{k}.weight", f"{parent}.{v}.weight") if leaf in (k, v) else (base,)
    for p_match, leaves in _arch_defaults()["sibling_groups"]:
        if leaf in leaves and (p_match == "*" or parent_leaf == p_match):
            return tuple(f"{parent}.{s}.weight" for s in leaves)
    return (base,)


_CKPT_META_LOCK = threading.Lock()
_ckpt_meta_cache = {}  # (id(dm), arch_id) -> (weakref(dm), n_top_mods, n_backup, sample_checks, ckpt_info, param_count)


def _sample_ok(checks: tuple) -> bool:
    for mref, wref, wtype, wdt, sc_id in checks:
        m = mref()
        if m is None:
            return False
        w = m.__dict__.get("_parameters", {}).get("weight")
        if w is None or wref() is not w or type(w) is not wtype or getattr(w, "dtype", None) != wdt or id(getattr(m, "scale_weight", None)) != sc_id:
            return False
    return True


def _cached_ckpt_meta(patcher, arch):
    dm = getattr(getattr(patcher, "model", None), "diffusion_model", None) if patcher is not None else None
    if dm is None:
        return CheckpointQuantInfo(), 0
    backup = getattr(patcher, "backup", None) or {}
    is_nn = isinstance(dm, torch.nn.Module)
    key = (id(dm), getattr(arch, "id", None))
    n_top = len(dm.__dict__.get("_modules", ())) if is_nn else -1
    if is_nn:
        with _CKPT_META_LOCK:
            hit = _ckpt_meta_cache.get(key)
            if hit is not None and hit[0]() is dm and hit[1] == n_top and hit[2] == len(backup) and _sample_ok(hit[3]):
                return hit[4], hit[5]
    info, w_mods, pcount = _compute_checkpoint_quant_info(dm, backup, arch=arch)
    if is_nn:
        n = len(w_mods)
        if n <= 16:
            picked = w_mods
        else:
            step = max(1, (n - 1) // 7)
            picked = [w_mods[i] for i in range(0, n, step)][:8]
            if picked[-1] is not w_mods[-1]:
                picked.append(w_mods[-1])
        with contextlib.suppress(TypeError):
            entry = (
                weakref.ref(dm),
                n_top,
                len(backup),
                tuple((weakref.ref(m), weakref.ref(w), type(w), getattr(w, "dtype", None), id(getattr(m, "scale_weight", None))) for m, w in picked),
                info,
                pcount,
            )
            with _CKPT_META_LOCK:
                for k in [k for k, v in _ckpt_meta_cache.items() if v[0]() is None]:
                    _ckpt_meta_cache.pop(k, None)
                if len(_ckpt_meta_cache) >= 8:
                    _ckpt_meta_cache.pop(next(iter(_ckpt_meta_cache)))
                _ckpt_meta_cache[key] = entry
    return info, pcount


def _compute_checkpoint_quant_info(dm, backup: dict, arch=None) -> tuple:
    preferred, fallback_all, w_mods = [], [], []
    is_nn = isinstance(dm, torch.nn.Module)
    seen_p, pcount = set(), 0
    for mod_name, mod in dm.named_modules():
        if is_nn:
            for p in mod.__dict__.get("_parameters", {}).values():
                if p is not None and id(p) not in seen_p:
                    seen_p.add(id(p))
                    pcount += int(math.prod(staging.logical_shape(p)))
        if isinstance(mod, torch.nn.Embedding):
            continue
        w_param = mod.__dict__.get("_parameters", {}).get("weight") if is_nn else getattr(mod, "weight", None)
        if not isinstance(w_param, torch.Tensor):
            continue
        if is_nn:
            w_mods.append((mod, w_param))
        w_name = f"{mod_name}.weight" if mod_name else "weight"
        w = compat.backup_weight(backup, "diffusion_model." + w_name, w_param)
        shape = staging.logical_shape(w)
        if len(shape) != 2 or shape[0] < MIN_QUANT_DIM or shape[1] < MIN_QUANT_DIM:
            continue
        entry = (w_name, w, mod, shape)
        fallback_all.append(entry)
        if _eligible_weight(w_name, list(shape), FP8, arch=arch):
            preferred.append(entry)
    if not is_nn:
        pcount = param_count(dm)
    entries = preferred or fallback_all
    if not entries:
        return CheckpointQuantInfo(), w_mods, pcount
    counts, labels = {}, {}
    native_counts = {FP4: [0, 0], MXFP8: [0, 0], INT8: [0, 0]}
    int8_skips = _arch_opt(arch, "int8_skip_substrings")
    for w_name, w, mod, shape in entries:
        fmt, lbl = staging.layer_quant_format(w, mod)
        counts[fmt] = counts.get(fmt, 0) + 1
        if fmt is not None and lbl and fmt not in labels:
            labels[fmt] = lbl
        is_gguf = getattr(w, "gguf_cls", None) is not None
        w_params = getattr(w, "_params", None)
        elig = (
            (FP4, FP4, not _fp4_uses_fp8_fallback(w_name, arch=arch) and shape[1] % FP4_BLOCK_SIZE == 0, not is_gguf or shape[1] % 64 == 0),
            (MXFP8, MXFP8, shape[1] % MXFP8_BLOCK_SIZE == 0, True),
            (
                INT8, "convrot_int8",
                shape[1] % CONVROT_GROUP == 0 and shape[1] <= CONVROT_MAX_K and (not int8_skips or not any(s in w_name for s in int8_skips)),
                getattr(w_params, "convrot_groupsize", None) == CONVROT_GROUP and not getattr(w_params, "tiled", False),
            ),
        )
        for p, native_fmt, ok, can_pass in elig:
            if ok:
                native_counts[p][1] += 1
                if fmt == native_fmt and can_pass:
                    native_counts[p][0] += 1
    return (
        CheckpointQuantInfo(
            total=len(entries),
            counts=counts,
            labels=labels,
            native_counts={p: tuple(v) for p, v in native_counts.items()},
        ),
        w_mods,
        pcount,
    )


def checkpoint_quant_info(patcher, arch=None) -> CheckpointQuantInfo:
    return _cached_ckpt_meta(patcher, arch)[0]


def auto_precision(arch, params: int, sm: tuple = None, total_vram: int = None, ckpt_info: CheckpointQuantInfo = None) -> str:
    sm = sm if sm is not None else common.gpu_sm()
    allowed = supported_precisions_for(arch, sm)
    vram = common.gpu_vram() if total_vram is None else int(total_vram)
    fits = lambda p: vram <= 0 or params <= 0 or estimated_weight_bytes(params, p) + AUTO_HEADROOM <= vram
    native = ckpt_info.native_precision if ckpt_info is not None else None
    if not getattr(arch, "is_dit", False):
        # UNets: lossless native pass-through for FP8/MXFP8 checkpoints; otherwise FP16 unless tight VRAM requires FP8.
        if native in (MXFP8, FP8) and native in allowed and fits(native):
            return native
        if fits(FP16):
            return FP16
        for q8 in (MXFP8, FP8):
            if q8 in allowed and fits(q8):
                return q8
        return FP16
    full_16 = BF16 if BF16 in allowed else FP16
    # Match native NVFP4/MXFP8/FP8/ConvRot-INT8 checkpoints on supported GPUs when they fit; otherwise upcast cleanly.
    if native in (FP4, MXFP8, FP8, INT8) and native in allowed and fits(native):
        return native
    if fits(full_16):
        return full_16
    for q8 in (MXFP8, FP8, INT8):
        if q8 in allowed and fits(q8):
            return q8
    return next((p for p in (FP4, INT4, MXFP8, FP8, INT8) if p in allowed), full_16)


def resolve_precision(arch, patcher=None, requested: str = None, sm: tuple = None, total_vram: int = None, *, ckpt_info: CheckpointQuantInfo = None) -> str:
    if arch is None:
        return FP16
    sm = sm if sm is not None else common.gpu_sm()
    allowed = supported_precisions_for(arch, sm)
    if requested and requested != AUTO:
        if requested in allowed:
            return requested
        common.logger.warning(f"Precision {requested!r} isn't supported for {getattr(arch, 'name', 'this model')} on sm{sm[0]}{sm[1]}; selecting automatically.")
    if ckpt_info is None and patcher is not None:
        ckpt_info, pcount = _cached_ckpt_meta(patcher, arch)
    else:
        module = getattr(getattr(patcher, "model", None), "diffusion_model", None) if patcher is not None else None
        pcount = param_count(module)
    return auto_precision(arch, pcount, sm=sm, total_vram=total_vram, ckpt_info=ckpt_info)


def compute_dtype(precision: str, sm: tuple = None, *, arch=None) -> torch.dtype:
    # Native-FP16 UNets (SDXL/SD1.5) run unquantized layers faster with higher mantissa precision in FP16 while
    # quantized linears, Conv2d, and FMHA run in FP8/MXFP8; DiTs require BF16 exponent range.
    if arch is not None and not getattr(arch, "is_dit", True) and precision in (FP16, FP8, MXFP8):
        return torch.float16
    if precision in (BF16, MXFP8, FP8, FP4):
        return torch.bfloat16
    if precision == FP16:
        return torch.float16
    return torch.bfloat16 if (sm if sm is not None else common.gpu_sm()) >= (8, 0) else torch.float16


def is_quantized_precision(precision: str) -> bool:
    return precision in (MXFP8, FP8, FP4, INT8, INT4)


def _fp4_uses_fp8_fallback(name: str, arch=None) -> bool:
    parts = split_fused_weight_name(name)
    if parts is not None:
        return any(_fp4_uses_fp8_fallback(p, arch=arch) for p in parts)
    # Keep separate attention V projections in FP8 inside NVFP4 engines (avoids TensorRT#4879 on SM100/120).
    suffixes = _arch_opt(arch, "fp4_fp8_fallback_suffixes")
    return bool(suffixes) and name.endswith(suffixes)


@functools.lru_cache(maxsize=2)
def hadamard(size: int = CONVROT_GROUP) -> torch.Tensor:
    # Exact match to comfy-kitchen's _build_hadamard (normalized Kronecker powers of the symmetric 4x4 regular
    # Hadamard) so ConvRot INT8 checkpoint weights pass straight through at refit.
    if size < 4:
        raise ValueError(f"Hadamard size must be a power of 4 >= 4, got {size}")
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32)
    h = h4
    while h.shape[0] < size:
        h = torch.kron(h, h4)
    if h.shape[0] != size:
        raise ValueError(f"Hadamard size must be a power of 4, got {size}")
    return h / math.sqrt(size)


@functools.lru_cache(maxsize=2)
def _hadamard_on(dev_type: str, dev_index, dtype: torch.dtype) -> torch.Tensor:
    dev = torch.device(dev_type, dev_index) if dev_index is not None else torch.device(dev_type)
    return hadamard().to(device=dev, dtype=dtype)


def convrot_rotate(w: torch.Tensor) -> torch.Tensor:
    rows, cols = w.shape
    if cols % CONVROT_GROUP != 0:
        raise ValueError(f"Weight width {cols} is not divisible by ConvRot group size {CONVROT_GROUP}")
    h = _hadamard_on(w.device.type, w.device.index, w.dtype)
    return (w.reshape(rows, cols // CONVROT_GROUP, CONVROT_GROUP) @ h).reshape(rows, cols)


def _eligible_weight(name: str, dims: list, precision: str, arch=None) -> bool:
    parts = split_fused_weight_name(name)
    if parts is not None:
        return len(dims) == 2 and all(_eligible_weight(p, dims, precision, arch=arch) for p in parts)
    if not name.endswith(".weight"):
        return False
    prefixes = _arch_opt(arch, "quant_prefixes")
    low = name.lower()
    if not prefixes or not name.startswith(prefixes) or "adaln" in low or "norm" in low:
        return False
    if arch is not None and not getattr(arch, "is_dit", True):
        if len(dims) == 4:
            return precision == FP8 and dims[0] >= 256 and dims[1] >= 256
        if len(dims) != 2 or dims[0] < MIN_QUANT_DIM or dims[1] < MIN_QUANT_DIM or precision not in (FP8, MXFP8):
            return False
        if ".emb_layers." in name or not (".transformer_blocks." in name or ".proj_in." in name or ".proj_out." in name):
            return False
    elif len(dims) != 2 or dims[0] < MIN_QUANT_DIM or dims[1] < MIN_QUANT_DIM:
        return False
    if precision == INT8:
        if dims[1] > CONVROT_MAX_K:
            return False
        int8_skips = _arch_opt(arch, "int8_skip_substrings")
        if int8_skips and any(s in name for s in int8_skips):
            return False
    block = {INT4: INT4_BLOCK_SIZE, MXFP8: MXFP8_BLOCK_SIZE, INT8: CONVROT_GROUP}.get(precision)
    if block is None and precision == FP4 and not _fp4_uses_fp8_fallback(name, arch=arch):
        block = FP4_BLOCK_SIZE
    return block is None or dims[1] % block == 0


def _onnx_dtype_for(dtype: torch.dtype):
    import onnx

    return {
        torch.float16: onnx.TensorProto.FLOAT16,
        torch.bfloat16: onnx.TensorProto.BFLOAT16,
        torch.float32: onnx.TensorProto.FLOAT,
    }[dtype]


def _fp8_act_scale_for(weight_name: str) -> float:
    return 0.25 if any(p in weight_name for p in _FP8_SMALL_PATTERNS) else 2.0


def fallback_act_scale(weight_name: str, kind: str = FP8) -> float:
    parts = split_fused_weight_name(weight_name)
    if parts is not None:
        return max(fallback_act_scale(p, kind) for p in parts)
    scale = _fp8_act_scale_for(base_weight_name(weight_name))
    return max(1e-6, scale / 6.0) if kind == FP4 else scale


_REDUCE_OPS_18 = frozenset({
    "ReduceMean", "ReduceMax", "ReduceMin", "ReduceProd",
    "ReduceL1", "ReduceL2", "ReduceLogSum", "ReduceLogSumExp", "ReduceSumSquare",
})


def _upgrade_opset17_nodes(graph):
    import onnx
    from onnx import helper

    axes_cache = {}
    for node in graph.node:
        if node.op_type in _REDUCE_OPS_18:
            axes_attr = next((a for a in node.attribute if a.name == "axes"), None)
            if axes_attr is not None:
                axes = tuple(axes_attr.ints)
                node.attribute.remove(axes_attr)
                if len(node.input) < 2 or not node.input[1]:
                    init_name = axes_cache.get(axes)
                    if init_name is None:
                        tag = "_".join(f"m{abs(a)}" if a < 0 else str(a) for a in axes)
                        init_name = f"__trt_reduce_axes_{tag}"
                        graph.initializer.append(
                            helper.make_tensor(init_name, onnx.TensorProto.INT64, [len(axes)], list(axes))
                        )
                        axes_cache[axes] = init_name
                    if len(node.input) < 2:
                        node.input.append(init_name)
                    else:
                        node.input[1] = init_name
        elif node.op_type == "Split":
            if (len(node.input) < 2 or not node.input[1]) and not any(a.name == "num_outputs" for a in node.attribute):
                node.attribute.append(helper.make_attribute("num_outputs", len(node.output)))


def ensure_opset(model, min_opset: int, min_ir: int, extra_domains=()):
    from onnx import helper

    model.ir_version = max(model.ir_version, min_ir)
    upgraded_from_17 = False
    for imp in model.opset_import:
        if imp.domain in ("", "ai.onnx") and imp.version < min_opset:
            upgraded_from_17 = upgraded_from_17 or imp.version < 18
            imp.version = min_opset
    existing = {imp.domain for imp in model.opset_import}
    for domain, ver in extra_domains:
        if domain not in existing:
            model.opset_import.append(helper.make_opsetid(domain, ver))
    if upgraded_from_17:
        _upgrade_opset17_nodes(model.graph)


def _is_2d_transpose(node) -> bool:
    if node.op_type != "Transpose":
        return False
    from . import graph as graph_mod

    perm = graph_mod._attr(node, "perm")
    return perm is None or list(perm) == [1, 0]


_ONNX_VERSIONS = {FP4: (23, 11), INT4: (21, 10), MXFP8: (20, 10)}


def quantize_onnx_graph(model, precision: str, act_dtype: torch.dtype, *, shapes: dict = None, arch=None) -> dict:
    if not is_quantized_precision(precision):
        return {}

    import onnx
    from onnx import helper, numpy_helper

    elem_fp4 = getattr(onnx.TensorProto, "FLOAT4E2M1", None)
    if precision == FP4 and elem_fp4 is None:
        raise RuntimeError("NVFP4 quantization requires onnx >= 1.18 with TensorProto.FLOAT4E2M1")

    graph = model.graph
    act_elem = _onnx_dtype_for(act_dtype)
    q_elem_map = {
        MXFP8: onnx.TensorProto.FLOAT8E4M3FN,
        FP8: onnx.TensorProto.FLOAT8E4M3FN,
        INT8: onnx.TensorProto.INT8,
        INT4: onnx.TensorProto.INT4,
    }
    if elem_fp4 is not None:
        q_elem_map[FP4] = elem_fp4

    consumers = {}
    for node in graph.node:
        for inp_name in node.input:
            consumers.setdefault(inp_name, []).append(node)

    added_shapes, removed_names, renames, remove_node_ids = {}, set(), {}, set()
    dq_nodes, new_inputs, dq_weight_origin, used_w_kinds = [], [], {}, set()

    def add_input(name: str, elem_type: int, dims_list: list):
        new_inputs.append(helper.make_tensor_value_info(name, elem_type, dims_list))
        added_shapes[name] = dims_list

    def matmul_rhs_only(name: str, seen_t: bool = False) -> bool:
        # INT8's row and channel scales multiply the MatMul output, so skip Gemm (whose bias would also be scaled)
        # and require a 2D Transpose so dims[0] aligns with the output-channel broadcast axis.
        users = consumers.get(name, [])
        return bool(users) and all(
            matmul_rhs_only(u.output[0], True) if (not seen_t and _is_2d_transpose(u))
            else (seen_t and u.op_type == "MatMul" and list(u.input).index(name) == 1)
            for u in users
        )

    for inp in list(graph.input):
        t = inp.type.tensor_type
        dims = [d.dim_value for d in t.shape.dim]
        if not _eligible_weight(inp.name, dims, precision, arch=arch):
            continue
        orig_name = inp.name
        w_kind = FP8 if (precision == FP4 and _fp4_uses_fp8_fallback(orig_name, arch=arch)) else precision
        if w_kind == INT8 and not matmul_rhs_only(orig_name):
            continue
        used_w_kinds.add(w_kind)
        c_nodes = consumers.get(orig_name, [])
        fold_transpose = w_kind == INT4 and len(c_nodes) == 1 and _is_2d_transpose(c_nodes[0])
        t.elem_type = q_elem_map[w_kind]
        w_name = rename_src = orig_name
        if fold_transpose:
            tr_node = c_nodes[0]
            w_name = transposed_weight_name(orig_name)
            n_out, k_in = dims
            inp.name = w_name
            del t.shape.dim[:]
            for dv in (k_in, n_out):
                t.shape.dim.add().dim_value = dv
            added_shapes[w_name] = [k_in, n_out]
            removed_names.add(orig_name)
            rename_src = tr_node.output[0]
            remove_node_ids.add(id(tr_node))
        s_name, dq_out = scale_weight_name(w_name), w_name + ".__trt_dq__"
        final_out = dq_out
        if w_kind == MXFP8:
            add_input(s_name, onnx.TensorProto.UINT8, [dims[0], dims[1] // MXFP8_BLOCK_SIZE])
            dq_nodes.append(helper.make_node(
                "TRT_MXFP8DequantizeLinear", [w_name, s_name], [dq_out],
                name=w_name + ".dq", domain="trt", axis=-1, block_size=MXFP8_BLOCK_SIZE, output_dtype=act_elem,
            ))
        elif w_kind == FP4:
            gs_name, scales_out = gscale_weight_name(w_name), w_name + ".__trt_scales__"
            add_input(s_name, onnx.TensorProto.FLOAT8E4M3FN, [dims[0], dims[1] // FP4_BLOCK_SIZE])
            add_input(gs_name, act_elem, [])
            dq_nodes.append(helper.make_node("DequantizeLinear", [s_name, gs_name], [scales_out], name=w_name + ".dq_s"))
            dq_nodes.append(helper.make_node("DequantizeLinear", [w_name, scales_out], [dq_out], name=w_name + ".dq", axis=-1, block_size=FP4_BLOCK_SIZE))
        else:
            if fold_transpose:
                scale_dims, dq_attrs = [dims[1] // INT4_BLOCK_SIZE, dims[0]], {"axis": 0, "block_size": INT4_BLOCK_SIZE}
            elif w_kind == INT4:
                scale_dims, dq_attrs = [dims[0], dims[1] // INT4_BLOCK_SIZE], {"axis": 1, "block_size": INT4_BLOCK_SIZE}
            else:
                scale_dims, dq_attrs = [dims[0]], {"axis": 0}
            # TRT 11.5 refittable INT4 WoQ requires FP32 scale + Cast (BF16 scale triggers CASK non-refittable assertion).
            # INT8 keeps its FP32 per-channel scale post-GEMM so constant per-tensor FP16 DQ scales fuse into an INT8->FP16 GEMM.
            scale_elem = onnx.TensorProto.FLOAT if w_kind in (INT4, INT8) else act_elem
            add_input(s_name, scale_elem, scale_dims)
            dq_scale, dq_attrs = ("__trt_convrot_wshift", {}) if w_kind == INT8 else (s_name, dq_attrs)
            dq_nodes.append(helper.make_node("DequantizeLinear", [w_name, dq_scale], [dq_out], name=w_name + ".dq", **dq_attrs))
            if scale_elem != act_elem and w_kind != INT8:
                final_out = w_name + ".__trt_dq_cast__"
                dq_nodes.append(helper.make_node("Cast", [dq_out], [final_out], name=w_name + ".dq_cast", to=act_elem))
        renames[rename_src] = final_out
        dq_weight_origin[final_out] = (orig_name, w_kind)

    if not renames:
        return {}

    min_opset, min_ir = _ONNX_VERSIONS.get(precision, (19, 9))
    ensure_opset(model, min_opset, min_ir, (("trt", 1),) if precision in (FP4, MXFP8) else ())

    kept_nodes = []
    for node in graph.node:
        if id(node) in remove_node_ids:
            continue
        for i, inp_name in enumerate(node.input):
            if inp_name in renames:
                node.input[i] = renames[inp_name]
        kept_nodes.append(node)

    # Insert explicit activation Q/DQ before MatMul/Gemm/Conv nodes consuming quantized weights for Tensor Core selection.
    if precision in (MXFP8, FP8, INT8, FP4):
        for node in kept_nodes:
            if node.op_type in ("Cast", "Transpose") and node.input and node.input[0] in dq_weight_origin:
                dq_weight_origin[node.output[0]] = dq_weight_origin[node.input[0]]

        zp_names = {}
        for zp_kind in (FP8, INT8):
            if zp_kind in used_w_kinds:
                zp_name = f"__trt_act_zp_{zp_kind}"
                graph.initializer.append(helper.make_tensor(zp_name, q_elem_map[zp_kind], [], b"\x00", raw=True))
                zp_names[zp_kind] = zp_name

        qdq_cache, final_nodes, row_scales = {}, [], {}
        if INT8 in used_w_kinds:
            graph.initializer.extend((
                numpy_helper.from_array(hadamard().numpy(), "__trt_convrot_h_f32"),
                helper.make_tensor("__trt_convrot_rows", onnx.TensorProto.INT64, [2], [-1, CONVROT_GROUP]),
                helper.make_tensor("__trt_convrot_axis", onnx.TensorProto.INT64, [1], [-1]),
                helper.make_tensor("__trt_convrot_inv", onnx.TensorProto.FLOAT, [], [1.0 / 127.0]),
                helper.make_tensor("__trt_convrot_min", onnx.TensorProto.FLOAT, [], [1e-30]),
                helper.make_tensor("__trt_convrot_one", onnx.TensorProto.FLOAT, [], [1.0]),
                helper.make_tensor("__trt_convrot_one_f16", onnx.TensorProto.FLOAT16, [], [1.0]),
                helper.make_tensor("__trt_convrot_wshift", onnx.TensorProto.FLOAT16, [], [2.0 ** -CONVROT_GEMM_SHIFT]),
                helper.make_tensor("__trt_convrot_unshift", onnx.TensorProto.FLOAT, [], [2.0 ** CONVROT_GEMM_SHIFT]),
            ))
            final_nodes.append(helper.make_node("Cast", ["__trt_convrot_h_f32"], ["__trt_convrot_h"], name="__trt_convrot_h", to=act_elem))
        for node in kept_nodes:
            if node.op_type in ("MatMul", "Gemm", "Conv") and len(node.input) >= 2 and node.input[1] in dq_weight_origin:
                orig_w, w_kind = dq_weight_origin[node.input[1]]
                act_in = node.input[0]
                cache_key = (act_in, w_kind)
                dq_out = qdq_cache.get(cache_key)
                if dq_out is None:
                    idx = len(qdq_cache)
                    dq_out = f"__trt_act_dq_{idx}"
                    if w_kind == MXFP8:
                        f8_out, sf_out = f"__trt_act_mxf8_{idx}", f"__trt_act_mxsf_{idx}"
                        final_nodes.extend((
                            helper.make_node(
                                "TRT_MXFP8DynamicQuantize", [act_in], [f8_out, sf_out],
                                name=f"__trt_act_mxfp8q_{idx}", domain="trt", axis=-1,
                                block_size=MXFP8_BLOCK_SIZE, output_dtype=onnx.TensorProto.FLOAT8E4M3FN,
                            ),
                            helper.make_node(
                                "TRT_MXFP8DequantizeLinear", [f8_out, sf_out], [dq_out],
                                name=f"__trt_act_mxfp8dq_{idx}", domain="trt", axis=-1,
                                block_size=MXFP8_BLOCK_SIZE, output_dtype=act_elem,
                            ),
                        ))
                    elif w_kind == INT8:
                        p = f"__trt_convrot_{idx}"
                        row_scales[dq_out] = p + "_s"
                        final_nodes.extend((
                            helper.make_node("Shape", [act_in], [p + "_shape"], name=p + "_shape"),
                            helper.make_node("Reshape", [act_in, "__trt_convrot_rows"], [p + "_g"], name=p + "_g"),
                            helper.make_node("MatMul", [p + "_g", "__trt_convrot_h"], [p + "_gr"], name=p + "_rot"),
                            helper.make_node("Reshape", [p + "_gr", p + "_shape"], [p + "_r"], name=p + "_r"),
                            helper.make_node("Cast", [p + "_r"], [p + "_f"], name=p + "_f", to=onnx.TensorProto.FLOAT),
                            # Reduce row max in act_elem (exact) before FP32 Cast so non-opt token counts run faster.
                            helper.make_node("Abs", [p + "_r"], [p + "_abs"], name=p + "_abs"),
                            helper.make_node("ReduceMax", [p + "_abs", "__trt_convrot_axis"], [p + "_amax16"], name=p + "_amax16", keepdims=1),
                            helper.make_node("Cast", [p + "_amax16"], [p + "_amax"], name=p + "_amax", to=onnx.TensorProto.FLOAT),
                            helper.make_node("Mul", [p + "_amax", "__trt_convrot_inv"], [p + "_s0"], name=p + "_s0"),
                            helper.make_node("Max", [p + "_s0", "__trt_convrot_min"], [p + "_s"], name=p + "_s"),
                            helper.make_node("Div", [p + "_f", p + "_s"], [p + "_x"], name=p + "_x"),
                            helper.make_node("QuantizeLinear", [p + "_x", "__trt_convrot_one", zp_names[INT8]], [p + "_q"], name=p + "_q"),
                            helper.make_node("DequantizeLinear", [p + "_q", "__trt_convrot_one_f16", zp_names[INT8]], [dq_out], name=p + "_dq"),
                        ))
                    else:
                        s_name = act_scale_weight_name(orig_w)
                        if s_name not in added_shapes:
                            add_input(s_name, act_elem, [])
                        if w_kind == FP4:
                            f4_out, sf_out, sc_out = f"__trt_act_f4_{idx}", f"__trt_act_sf_{idx}", f"__trt_act_sc_{idx}"
                            final_nodes.extend((
                                helper.make_node(
                                    "TRT_FP4DynamicQuantize", [act_in, s_name], [f4_out, sf_out],
                                    name=f"__trt_act_fp4q_{idx}", domain="trt", axis=-1,
                                    block_size=FP4_BLOCK_SIZE, scale_type=onnx.TensorProto.FLOAT8E4M3FN,
                                ),
                                helper.make_node("DequantizeLinear", [sf_out, s_name], [sc_out], name=f"__trt_act_dqs_{idx}"),
                                helper.make_node("DequantizeLinear", [f4_out, sc_out], [dq_out], name=f"__trt_act_dql_{idx}", axis=-1, block_size=FP4_BLOCK_SIZE),
                            ))
                        else:
                            zp_name, q_out = zp_names[w_kind], f"__trt_act_q_{idx}"
                            final_nodes.extend((
                                helper.make_node("QuantizeLinear", [act_in, s_name, zp_name], [q_out], name=f"__trt_act_ql_{idx}"),
                                helper.make_node("DequantizeLinear", [q_out, s_name, zp_name], [dq_out], name=f"__trt_act_dql_{idx}"),
                            ))
                    qdq_cache[cache_key] = dq_out
                node.input[0] = dq_out
                if dq_out in row_scales:
                    out, raw = node.output[0], node.output[0] + ".__trt_convrot_raw"
                    node.output[0] = raw
                    final_nodes.append(node)
                    final_nodes.extend((
                        helper.make_node("Cast", [raw], [raw + "_f"], name=raw + "_f", to=onnx.TensorProto.FLOAT),
                        helper.make_node("Mul", [raw + "_f", row_scales[dq_out]], [raw + "_s"], name=raw + "_s"),
                        helper.make_node("Mul", [raw + "_s", scale_weight_name(orig_w)], [raw + "_sw"], name=raw + "_sw"),
                        helper.make_node("Mul", [raw + "_sw", "__trt_convrot_unshift"], [raw + "_u"], name=raw + "_u"),
                        helper.make_node("Cast", [raw + "_u"], [out], name=raw + "_cast", to=act_elem),
                    ))
                    continue
            final_nodes.append(node)
        kept_nodes = final_nodes

    if precision in (FP8, MXFP8, FP4):
        kept_nodes = _inject_fp8_fmha(graph, kept_nodes, act_dtype, dq_weight_origin, added_shapes, add_input)

    graph.input.extend(new_inputs)
    del graph.node[:]
    graph.node.extend(dq_nodes + kept_nodes)

    if shapes is not None:
        for old_n in removed_names:
            shapes.pop(old_n, None)
        shapes.update(added_shapes)
    return added_shapes


_FMHA_PASSTHROUGH_OPS = frozenset({
    "Transpose", "Reshape", "Slice", "Concat", "Mul", "Cast", "Squeeze", "Unsqueeze",
    "QuantizeLinear", "DequantizeLinear",
    "TRT_MXFP8DynamicQuantize", "TRT_MXFP8DequantizeLinear", "TRT_FP4DynamicQuantize",
})


def _scalar_init(name: str, val: float, dtype: torch.dtype):
    from onnx import helper

    if dtype in (torch.bfloat16, torch.float16):
        raw = struct.pack("<h", torch.tensor(val, dtype=dtype).view(torch.int16).item())
    else:
        raw = struct.pack("<f", float(val))
    return helper.make_tensor(name, _onnx_dtype_for(dtype), [], raw, raw=True)


def _inject_fp8_fmha(graph, kept_nodes: list, act_dtype: torch.dtype, dq_weight_origin: dict, added_shapes: dict, add_input) -> list:
    import onnx
    from onnx import helper

    from . import graph as graph_mod

    act_elem = _onnx_dtype_for(act_dtype)
    prod = {}
    users = collections.defaultdict(list)
    const_scalars = {init.name for init in graph.initializer if math.prod(init.dims) == 1}
    w_origin = {k: v[0] for k, v in dq_weight_origin.items()}
    for inp in graph.input:
        if inp.name.endswith(".weight") or inp.name.startswith(FUSED_PREFIX):
            w_origin.setdefault(inp.name, inp.name)

    for i, node in enumerate(kept_nodes):
        for o in node.output:
            if o:
                prod[o] = (i, node)
        for inp in node.input:
            if inp:
                users[inp].append((i, node))
        if node.op_type == "Constant" and node.attribute and node.attribute[0].name == "value":
            if math.prod(node.attribute[0].t.dims) == 1:
                const_scalars.add(node.output[0])
        elif node.op_type == "Cast" and node.input and node.input[0] in const_scalars:
            const_scalars.add(node.output[0])
        if node.op_type in ("Cast", "Transpose") and node.input and node.input[0] in w_origin:
            w_origin.setdefault(node.output[0], w_origin[node.input[0]])

    def _find_out_proj(start_tensor: str):
        reached = {start_tensor}
        frontier = [start_tensor]
        best = None
        for _ in range(16):
            if not frontier:
                break
            nxt = []
            for tname in frontier:
                for ni, u in users.get(tname, ()):
                    if u.op_type in ("MatMul", "Gemm") and len(u.input) >= 2 and u.input[0] == tname and u.input[1] in w_origin:
                        if best is None or ni < best[0]:
                            best = (ni, w_origin[u.input[1]])
                    elif u.op_type in _FMHA_PASSTHROUGH_OPS:
                        for o in u.output:
                            if o and o not in reached:
                                reached.add(o)
                                nxt.append(o)
            frontier = nxt
        if best is None:
            return None
        ow = best[1]
        parts = split_fused_weight_name(ow)
        return parts[0] if parts is not None else ow

    remove, replace = set(), {}
    zp_name, sp_name = "__trt_fmha_zp", "__trt_fmha_sp"
    n_patched = 0
    for sm_i, sm in enumerate(kept_nodes):
        if sm.op_type != "Softmax" or graph_mod._attr(sm, "axis", -1) not in (-1, 3):
            continue
        p_name = sm.output[0]
        p_users = users.get(p_name, ())
        if len(p_users) != 1:
            continue
        mm2_i, mm2 = p_users[0]
        if mm2.op_type != "MatMul" or len(mm2.input) < 2 or mm2.input[0] != p_name:
            continue
        v_name = mm2.input[1]
        mul_p = prod.get(sm.input[0])
        if mul_p is None:
            continue
        mul_i, mul = mul_p
        if mul.op_type != "Mul" or len(users[mul.output[0]]) != 1:
            continue
        a, b = mul.input[0], mul.input[1]
        if b in const_scalars:
            mm1_out, sc_in = a, b
        elif a in const_scalars:
            mm1_out, sc_in = b, a
        else:
            continue
        mm1_p = prod.get(mm1_out)
        if mm1_p is None:
            continue
        mm1_i, mm1 = mm1_p
        if mm1.op_type != "MatMul" or len(users[mm1_out]) != 1:
            continue
        q_name, kt_name = mm1.input[0], mm1.input[1]
        kt_p = prod.get(kt_name)
        if kt_p is None:
            continue
        tr_i, tr = kt_p
        if tr.op_type != "Transpose" or len(users[kt_name]) != 1:
            continue
        perm = graph_mod._attr(tr, "perm")
        if perm is None or list(perm) not in ([0, 1, 3, 2], [0, 2, 3, 1]):
            continue
        k_name = tr.input[0]

        o_w = _find_out_proj(mm2.output[0])
        if o_w is None or any(pat in o_w for pat in _FMHA_SKIP_PATTERNS):
            continue
        sq_n, sk_n, sv_n = o_w + FMHA_Q_SCALE_SUFFIX, o_w + FMHA_K_SCALE_SUFFIX, o_w + FMHA_V_SCALE_SUFFIX
        if sq_n in added_shapes or sk_n in added_shapes or sv_n in added_shapes:
            continue
        for sn in (sq_n, sk_n, sv_n):
            add_input(sn, act_elem, [])
        idx = n_patched
        n_patched += 1
        # TRT 11.5 FP8 _gemm_mha_v2 requires QDQ on all four of Q, K, P, V with activation-dtype scalar scales;
        # Softmax output P is bounded in [0, 1] so scale_P = 1/448 is exact and constant.
        seq = [
            helper.make_node("QuantizeLinear", [q_name, sq_n, zp_name], [f"__trt_fa_qq_{idx}"], name=f"__trt_fa_qql_{idx}"),
            helper.make_node("DequantizeLinear", [f"__trt_fa_qq_{idx}", sq_n, zp_name], [f"__trt_fa_qdq_{idx}"], name=f"__trt_fa_qdql_{idx}"),
            helper.make_node("QuantizeLinear", [k_name, sk_n, zp_name], [f"__trt_fa_kq_{idx}"], name=f"__trt_fa_kql_{idx}"),
            helper.make_node("DequantizeLinear", [f"__trt_fa_kq_{idx}", sk_n, zp_name], [f"__trt_fa_kdq_{idx}"], name=f"__trt_fa_kdql_{idx}"),
            helper.make_node("Transpose", [f"__trt_fa_kdq_{idx}"], [f"__trt_fa_kt_{idx}"], perm=list(perm)),
            helper.make_node("MatMul", [f"__trt_fa_qdq_{idx}", f"__trt_fa_kt_{idx}"], [f"__trt_fa_mm1_{idx}"]),
            helper.make_node("Mul", [f"__trt_fa_mm1_{idx}", sc_in], [f"__trt_fa_sc_{idx}"]),
            helper.make_node("Softmax", [f"__trt_fa_sc_{idx}"], [f"__trt_fa_sm_{idx}"], axis=-1),
            helper.make_node("QuantizeLinear", [f"__trt_fa_sm_{idx}", sp_name, zp_name], [f"__trt_fa_pq_{idx}"], name=f"__trt_fa_pql_{idx}"),
            helper.make_node("DequantizeLinear", [f"__trt_fa_pq_{idx}", sp_name, zp_name], [f"__trt_fa_pdq_{idx}"], name=f"__trt_fa_pdql_{idx}"),
            helper.make_node("QuantizeLinear", [v_name, sv_n, zp_name], [f"__trt_fa_vq_{idx}"], name=f"__trt_fa_vql_{idx}"),
            helper.make_node("DequantizeLinear", [f"__trt_fa_vq_{idx}", sv_n, zp_name], [f"__trt_fa_vdq_{idx}"], name=f"__trt_fa_vdql_{idx}"),
            helper.make_node("MatMul", [f"__trt_fa_pdq_{idx}", f"__trt_fa_vdq_{idx}"], [mm2.output[0]]),
        ]
        remove.update((tr_i, mm1_i, mul_i, sm_i, mm2_i))
        replace[mm2_i] = seq

    if not replace:
        return kept_nodes
    graph.initializer.extend((
        helper.make_tensor(zp_name, onnx.TensorProto.FLOAT8E4M3FN, [], b"\x00", raw=True),
        _scalar_init(sp_name, 1.0 / 448.0, act_dtype),
    ))
    rebuilt = []
    for i, node in enumerate(kept_nodes):
        if i in replace:
            rebuilt.extend(replace[i])
        if i not in remove:
            rebuilt.append(node)
    return rebuilt


def pack_int4(q_int8: torch.Tensor) -> torch.Tensor:
    """Packs signed INT4 values in [-8, 7] two per uint8 byte: even -> low nibble, odd -> high nibble."""
    flat = q_int8.reshape(-1).contiguous()
    if flat.numel() & 1:
        flat = torch.cat([flat, flat.new_zeros(1)])
    u = flat.view(torch.uint8) if flat.dtype == torch.int8 else flat.to(torch.uint8)
    pairs = u.view(-1, 2)
    return ((pairs[:, 0] & 0x0F) | ((pairs[:, 1] & 0x0F) << 4)).contiguous()


def pack_fp4(x_fp32: torch.Tensor) -> torch.Tensor:
    """Quantizes values in [-6, 6] to NVIDIA FP4 E2M1 (round-to-nearest-even), packed even|odd<<4."""
    flat = x_fp32.float().reshape(-1).contiguous()
    if flat.numel() & 1:
        flat = torch.cat([flat, flat.new_zeros(1)])
    sign = (flat < 0).to(torch.uint8) << 3
    a = flat.abs()
    # Round-to-nearest-even midpoints for {0, 0.5, 1, 1.5, 2, 3, 4, 6}: even ties use '>', odd ties use '>='.
    # Values >= 6.0 naturally saturate at code 7 (no separate clamp pass needed).
    code = (
        (a > 0.25).to(torch.uint8)
        + (a >= 0.75)
        + (a > 1.25)
        + (a >= 1.75)
        + (a > 2.50)
        + (a >= 3.50)
        + (a > 5.00)
    ).to(torch.uint8)
    pairs = (sign | code).view(-1, 2)
    return (pairs[:, 0] | (pairs[:, 1] << 4)).contiguous()


def swap_fp4_nibbles(qdata: torch.Tensor) -> torch.Tensor:
    """Converts comfy_kitchen's `(even << 4) | odd` FP4 byte packing to TensorRT's `even | (odd << 4)` layout."""
    u = qdata.contiguous()
    u = u.view(torch.uint8) if u.dtype != torch.uint8 else u
    return (((u & 0x0F) << 4) | ((u >> 4) & 0x0F)).contiguous()


def unswizzle_nvfp4_scales(blocked: torch.Tensor, rows: int, cols: int):
    """Exact inverse of comfy_kitchen / Forge Neo's 128x4 `to_blocked()` scale swizzle."""
    if rows <= 0 or cols <= 0:
        return None
    n_row_blocks, n_col_blocks = (rows + 127) // 128, (cols + 3) // 4
    padded_rows, padded_cols = n_row_blocks * 128, n_col_blocks * 4
    if blocked.numel() != padded_rows * padded_cols:
        return None
    x = blocked.contiguous().reshape(n_row_blocks, n_col_blocks, 32, 4, 4)
    x = x.transpose(2, 3).reshape(n_row_blocks, n_col_blocks, 128, 4)
    return x.permute(0, 2, 1, 3).reshape(padded_rows, padded_cols)[:rows, :cols].contiguous()


def sanitize_fp4_block_scales(
    q_trt: torch.Tensor, w_sf: torch.Tensor, rows: int, cols: int, gscale: torch.Tensor = None, *, gscale_dtype: torch.dtype = None,
) -> tuple:
    dev = q_trt.device
    sf_u8 = w_sf.to(device=dev).contiguous().view(torch.uint8).reshape(rows, cols // FP4_BLOCK_SIZE)
    abs_sf = sf_u8 & 0x7F
    zero_blk = (abs_sf == 0x00) | (abs_sf == 0x7F)
    safe_sf = torch.where(zero_blk, abs_sf.new_full((), 0x01), abs_sf).view(torch.float8_e4m3fn).contiguous()
    neg_blk = (sf_u8 & 0x80) != 0

    gs_dt = gscale_dtype or torch.bfloat16
    if gscale is None:
        safe_gs = torch.ones((), device=dev, dtype=gs_dt)
        zero_all, flip_all = zero_blk, neg_blk
    else:
        safe_gs, zero_gs, neg_gs = staging.sanitize_float_scale(gscale.to(device=dev, dtype=torch.float32).reshape(()), gs_dt)
        safe_gs = safe_gs.reshape(())
        zero_all = zero_blk | zero_gs
        flip_all = neg_blk ^ neg_gs

    q_blk = q_trt.contiguous().reshape(rows, cols // FP4_BLOCK_SIZE, FP4_BLOCK_SIZE // 2)
    q_blk = torch.where(
        zero_all.unsqueeze(-1),
        q_blk.new_zeros(()),
        torch.where(flip_all.unsqueeze(-1), torch.bitwise_xor(q_blk, 0x88), q_blk),
    )
    return q_blk.reshape(-1).contiguous(), safe_sf, safe_gs


def sanitize_mxfp8_block_scales(q_fp8: torch.Tensor, w_sf_u8: torch.Tensor, rows: int, cols: int) -> tuple:
    sf_u8 = w_sf_u8.to(device=q_fp8.device).contiguous().view(torch.uint8).reshape(rows, cols // MXFP8_BLOCK_SIZE)
    bad = sf_u8 == 0xFF
    safe_sf = torch.where(bad, sf_u8.new_full((), 127), sf_u8).contiguous()
    q_u8 = q_fp8.contiguous().view(torch.uint8).reshape(rows, cols // MXFP8_BLOCK_SIZE, MXFP8_BLOCK_SIZE)
    q_u8 = torch.where(bad.unsqueeze(-1), q_u8.new_zeros(()), q_u8)
    return q_u8.view(torch.float8_e4m3fn).reshape(rows, cols).contiguous(), safe_sf


def gguf_nvfp4_to_trt(raw_data: torch.Tensor, rows: int, cols: int, *, gscale_dtype: torch.dtype = None):
    """Converts raw GGUF NVFP4 blocks (36 B / 64 elems) directly to TRT NVFP4."""
    if rows <= 0 or cols <= 0 or cols % 64 != 0:
        return None
    raw = raw_data.contiguous().view(torch.uint8).reshape(-1)
    if raw.numel() != rows * (cols // 64) * 36:
        return None
    blocks = raw.reshape(rows, cols // 64, 36)
    packed = blocks[..., 4:].reshape(rows, cols // 64, 4, 8)
    nibbles = torch.cat((packed & 0x0F, (packed >> 4) & 0x0F), dim=-1)
    q_trt = nibbles[..., ::2] | (nibbles[..., 1::2] << 4)
    return sanitize_fp4_block_scales(q_trt, blocks[..., :4] & 0x7F, rows, cols, gscale_dtype=gscale_dtype)


def _amax(t: torch.Tensor, dim=None) -> torch.Tensor:
    lo, hi = torch.aminmax(t) if dim is None else torch.aminmax(t, dim=dim)
    return torch.maximum(hi, -lo)


def _blocks(w: torch.Tensor, block_size: int, transposed: bool, label: str) -> tuple:
    k_dim = w.shape[0] if transposed else w.shape[1]
    if k_dim % block_size != 0:
        raise ValueError(f"Weight width {k_dim} is not divisible by {label} block size {block_size}")
    if transposed:
        return w.reshape(k_dim // block_size, block_size, w.shape[1]), 1
    return w.reshape(w.shape[0], k_dim // block_size, block_size), -1


def quantize_for_refit(
    weight_fp32: torch.Tensor,
    kind: str,
    scale_dtype: torch.dtype,
    *,
    gscale_dtype: torch.dtype = None,
    transposed: bool = False,
    in_place: bool = False,
) -> tuple:
    is_conv = weight_fp32.ndim == 4 and kind == FP8 and not transposed
    if not is_conv and weight_fp32.ndim != 2:
        raise ValueError(f"Expected 2D weight for {kind} quantization, got shape {tuple(weight_fp32.shape)}")
    w = weight_fp32 if weight_fp32.dtype == torch.float32 else weight_fp32.float()
    if transposed:
        w = w.t().contiguous()
    # Guard against views aliasing caller storage (e.g. already-transposed view where .t().contiguous() is zero-copy).
    owned = (in_place and w.is_contiguous()) or not common.same_storage(w, weight_fp32)
    div = lambda t, s: t.div_(s) if owned else (t / s)
    min_scale = staging.min_scale_for(scale_dtype)
    reduce_dim = 0 if transposed else 1
    if kind == MXFP8:
        blocks, blk_dim = _blocks(w, MXFP8_BLOCK_SIZE, transposed, "MXFP8")
        blk_amax = _amax(blocks, blk_dim)
        # Smallest power-of-2 E8M0 scale >= blk_amax / 448; normal exponents in [1, 254], 127 (1.0) for zero/non-finite.
        bad = ~torch.isfinite(blk_amax) | (blk_amax == 0)
        safe_ratio = torch.where(bad, blk_amax.new_ones(()), (blk_amax / 448.0).clamp(min=2.0**-126, max=2.0**127))
        exp = torch.where(bad, blk_amax.new_full((), 127, dtype=torch.int32), (torch.ceil(torch.log2(safe_ratio)).to(torch.int32) + 127).clamp(1, 254))
        scale_f32 = (exp << 23).view(torch.float32).unsqueeze(blk_dim)
        q_f = div(blocks, scale_f32).clamp_(-448.0, 448.0)
        return q_f.to(torch.float8_e4m3fn).reshape(w.shape).contiguous(), exp.to(torch.uint8).contiguous()
    if kind in (FP8, INT8):
        qmax, out_dt = (448.0, torch.float8_e4m3fn) if kind == FP8 else (127.0, torch.int8)
        if kind == INT8:
            if transposed:
                raise ValueError("Transposed INT8 ConvRot quantization is not supported")
            w = convrot_rotate(w)
            owned = True
        amax = _amax(w.reshape(w.shape[0], -1), 1) if is_conv else _amax(w, reduce_dim)
        scale = (amax / qmax).clamp_min(min_scale).to(scale_dtype).contiguous()
        sc = scale.float().view(-1, 1, 1, 1) if is_conv else scale.float().unsqueeze(reduce_dim)
        q_f = div(w, sc)
        if kind == INT8:
            q_f.round_()
        return q_f.clamp_(-qmax, qmax).to(out_dt).contiguous(), scale
    if kind == INT4:
        blocks, blk_dim = _blocks(w, INT4_BLOCK_SIZE, transposed, "INT4")
        scale = (_amax(blocks, blk_dim) / 7.0).clamp_min(min_scale).to(scale_dtype).contiguous()
        q_i8 = div(blocks, scale.float().unsqueeze(blk_dim)).round_().clamp_(-8.0, 7.0).to(torch.int8)
        return pack_int4(q_i8), scale
    if kind == FP4:
        blocks, blk_dim = _blocks(w, FP4_BLOCK_SIZE, transposed, "FP4")
        gs_dt = gscale_dtype or torch.bfloat16
        blk_amax = _amax(blocks, blk_dim)
        w_gs = (blk_amax.amax() / 2688.0).clamp_min(staging.min_scale_for(gs_dt)).to(gs_dt).reshape(())
        gs_f = w_gs.float()
        w_sf = (blk_amax / (6.0 * gs_f)).clamp(_FP8_MIN_POS, 448.0).to(torch.float8_e4m3fn).contiguous()
        q_f = div(blocks, (w_sf.float() * gs_f).unsqueeze(blk_dim))
        return pack_fp4(q_f), w_sf, w_gs
    raise ValueError(f"Unsupported quantization kind {kind!r}")


def _calib_stager(source, dev: torch.device) -> staging.WeightStager:
    if dev.type != "cuda":
        return staging.WeightStager(dev)
    max_cpu = max_unpinned = 0
    for name in source.params:
        plan = staging.staging_plan(source.base(name))
        packed = staging.plan_pack(plan[0], dev, dry=True) if plan is not None else None
        if packed is not None:
            max_cpu = max(max_cpu, packed[1])
            max_unpinned = max(max_unpinned, packed[2])
    if max_cpu < (256 << 10):
        return staging.WeightStager(dev)
    try:
        free_b = max(0, int(common.free(dev, trim=False)))
    except Exception:
        free_b = 0
    vram_cap = max(0, free_b // 4) if free_b else (160 << 20)
    cap = min(max_cpu, 160 << 20, vram_cap)
    if vram_cap < (4 << 20) or cap < (256 << 10):
        return staging.WeightStager(dev)
    return staging.WeightStager(dev, cap, min(cap, max_unpinned), dual_gpu=False)


def _calib_small_cache(source, dev: torch.device) -> dict:
    # Pre-stage small unpatched plain params (norms, biases, modulations <= 65536 elems) once on GPU.
    if dev.type != "cuda":
        return {}
    out = {}
    for name in source.params:
        if source.is_patched(name):
            continue
        raw = source.base(name)
        if type(raw) is torch.Tensor and raw.numel() <= 65536 and not staging.is_plain_fp8_tensor(raw):
            if source.converters.get(name) is None and not source._has_module_scale(name):
                out[name] = raw if raw.device == dev else raw.to(dev, non_blocking=True)
    return out


class _ProxySeq(list):
    def __call__(self, x):
        for child in self:
            x = child(x)
        return x


class _CalibProxy:
    def __init__(self, mod, prefix: str, source, device=None, dtype: torch.dtype = None, stats: dict = None, stager: staging.WeightStager = None, small: dict = None, amax_memo: list = None, pending_attn: list = None):
        self._mod = mod
        self._prefix = prefix
        self._ctx = source if isinstance(source, tuple) else (source, device, dtype, stats, stager, small or {}, amax_memo if amax_memo is not None else [], pending_attn)

    def _child_prefix(self, key) -> str:
        return f"{self._prefix}.{key}" if self._prefix else str(key)

    def _wrap(self, child, key):
        return type(self)(child, self._child_prefix(key), self._ctx)

    def _load(self, p_name: str, dtype: torch.dtype, *, use_staging: bool = False, cast_plain: bool = True):
        source, dev, _, _, stager, small, _, _ = self._ctx
        cached = small.get(p_name)
        if cached is not None:
            return cached.to(dtype) if (cast_plain and cached.dtype != dtype) else cached
        base_t = source.base(p_name)
        if use_staging and stager is not None:
            t_dev = stager.stage(base_t)
        else:
            t_dev = base_t if (isinstance(base_t, torch.Tensor) and base_t.device == dev) else staging.move_weight(base_t, dev)
        if source.needs_gpu(p_name, dtype):
            return source.apply_on_gpu(p_name, t_dev, dtype, device=dev)
        return t_dev.to(dtype) if cast_plain else t_dev

    def _x_amax(self, x: torch.Tensor) -> torch.Tensor:
        memo = self._ctx[6]
        ptr, shape = x.data_ptr(), x.shape
        for ref, r_ptr, r_shape, val in memo:
            if ref is x and r_ptr == ptr and r_shape == shape:
                return val
        mx = _amax(x.detach()).float()
        mx = torch.where(torch.isfinite(mx), mx, mx.new_zeros(()))
        if len(memo) >= 4:
            memo.pop(0)
        memo.append((x, ptr, shape, mx))
        return mx

    _UNBOUND_MOD_METHODS = frozenset({
        "parameters", "named_parameters", "buffers", "named_buffers", "modules", "named_modules",
        "children", "named_children", "state_dict", "to", "type", "float", "half", "bfloat16", "cpu", "cuda",
    })

    def __getattr__(self, attr: str):
        val = getattr(self._mod, attr)
        if isinstance(val, torch.nn.Module):
            return self._wrap(val, attr)
        if isinstance(val, torch.Tensor):
            source, dev, _, _, _, _, _, _ = self._ctx
            if isinstance(val, torch.nn.Parameter):
                p_name = self._child_prefix(attr)
                if source.has(p_name):
                    return self._load(p_name, torch.float32, cast_plain=False)
            return val.to(dev) if val.device != dev else val
        if isinstance(val, types.MethodType) and val.__self__ is self._mod and attr not in self._UNBOUND_MOD_METHODS:
            return types.MethodType(val.__func__, self)
        return val

    def __getitem__(self, key):
        if isinstance(self._mod, (torch.nn.Sequential, torch.nn.ModuleList)):
            items = list(self._mod._modules.items())
            if isinstance(key, slice):
                wrapped = [self._wrap(m, k) if isinstance(m, torch.nn.Module) else m for k, m in items[key]]
                return _ProxySeq(wrapped) if isinstance(self._mod, torch.nn.Sequential) else wrapped
            k, val = items[key]
            return self._wrap(val, k) if isinstance(val, torch.nn.Module) else val
        val = self._mod[key]
        return self._wrap(val, key) if isinstance(val, torch.nn.Module) else val

    def __iter__(self):
        if isinstance(self._mod, (torch.nn.Sequential, torch.nn.ModuleList)):
            for k, child in self._mod._modules.items():
                yield self._wrap(child, k) if isinstance(child, torch.nn.Module) else child
            return
        for i, child in enumerate(self._mod):
            yield self._wrap(child, i) if isinstance(child, torch.nn.Module) else child

    def __len__(self):
        return len(self._mod)

    def _norm_wb(self, mod, affine_attr: str):
        source, _, dtype, _, _, _, _, _ = self._ctx
        if not getattr(mod, affine_attr, True):
            return dtype, None, None
        w_name, b_name = self._child_prefix("weight"), self._child_prefix("bias")
        w = self._load(w_name, dtype) if getattr(mod, "weight", None) is not None and source.has(w_name) else None
        b = self._load(b_name, dtype) if getattr(mod, "bias", None) is not None and source.has(b_name) else None
        return dtype, w, b

    def __call__(self, *args, **kwargs):
        mod = self._mod
        if isinstance(mod, torch.nn.Linear) or (type(mod).__name__ == "Linear" and hasattr(mod, "weight") and hasattr(mod, "bias")):
            x = args[0]
            source, dev, dtype, stats, stager, _, _, pending_attn = self._ctx
            w_name = self._child_prefix("weight")
            if stats is not None and x.is_floating_point():
                mx = self._x_amax(x)
                prev = stats.get(w_name)
                stats[w_name] = mx if prev is None else torch.maximum(prev, mx)
            if pending_attn:
                q_mx, k_mx, v_mx = pending_attn.pop()
                pending_attn.clear()
                if stats is not None:
                    for suf, amx in zip(_FMHA_SCALE_SUFFIXES, (q_mx, k_mx, v_mx)):
                        fk = w_name + suf
                        prev = stats.get(fk)
                        stats[fk] = amx if prev is None else torch.maximum(prev, amx)
            b_name = self._child_prefix("bias")
            b = self._load(b_name, dtype) if mod.bias is not None and source.has(b_name) else None
            # When standard LoRAs are attached, apply them in low-rank activation space instead of dense FP32 weight merge.
            fast_items = source.fast_lora(w_name) if callable(getattr(source, "fast_lora", None)) else None
            if fast_items is not None:
                base_t = source.base(w_name)
                w_dev = stager.stage(base_t) if stager is not None else (base_t if base_t.device == dev else staging.move_weight(base_t, dev))
                w = w_dev if w_dev.dtype == dtype else w_dev.to(dtype)
                x_in = x if x.dtype == w.dtype else x.to(w.dtype)
                out = F.linear(x_in, w, b)
                for up, down, sc in fast_items:
                    if sc != 0.0:
                        d_m = down.to(device=dev, dtype=w.dtype).flatten(start_dim=1)
                        u_m = up.to(device=dev, dtype=w.dtype).flatten(start_dim=1)
                        out = out + sc * F.linear(F.linear(x_in, d_m), u_m)
                return out
            w = self._load(w_name, dtype, use_staging=True)
            return F.linear(x.to(w.dtype), w, b)
        if isinstance(mod, torch.nn.Conv2d) or (type(mod).__name__ == "Conv2d" and hasattr(mod, "weight") and hasattr(mod, "stride")):
            x = args[0]
            source, _, dtype, stats, _, _, _, _ = self._ctx
            w_name, b_name = self._child_prefix("weight"), self._child_prefix("bias")
            if stats is not None and x.is_floating_point():
                mx = self._x_amax(x)
                prev = stats.get(w_name)
                stats[w_name] = mx if prev is None else torch.maximum(prev, mx)
            w = self._load(w_name, dtype, use_staging=True)
            b = self._load(b_name, dtype) if mod.bias is not None and source.has(b_name) else None
            x_in = x.to(w.dtype)
            if getattr(mod, "padding_mode", "zeros") != "zeros":
                pad = mod.padding if isinstance(mod.padding, tuple) else (mod.padding, mod.padding)
                x_in = F.pad(x_in, (pad[1], pad[1], pad[0], pad[0]), mode=mod.padding_mode)
                return F.conv2d(x_in, w, b, mod.stride, (0, 0), mod.dilation, mod.groups)
            return F.conv2d(x_in, w, b, mod.stride, mod.padding, mod.dilation, mod.groups)
        if isinstance(mod, torch.nn.GroupNorm) or (type(mod).__name__ == "GroupNorm" and hasattr(mod, "num_groups")):
            dtype, w, b = self._norm_wb(mod, "affine")
            return F.group_norm(args[0].to(dtype), mod.num_groups, w, b, mod.eps)
        if isinstance(mod, torch.nn.LayerNorm) or (type(mod).__name__ == "LayerNorm" and hasattr(mod, "normalized_shape")):
            dtype, w, b = self._norm_wb(mod, "elementwise_affine")
            return F.layer_norm(args[0].to(dtype), mod.normalized_shape, w, b, mod.eps)
        if type(mod).__name__ == "TimestepEmbedSequential":
            h = args[0]
            emb = args[1] if len(args) > 1 else kwargs.get("emb")
            ctx = args[2] if len(args) > 2 else kwargs.get("context")
            opts = args[3] if len(args) > 3 else kwargs.get("transformer_options", {})
            out_shape = args[4] if len(args) > 4 else kwargs.get("output_shape")
            for child in self:
                mro = {c.__name__ for c in type(child._mod).__mro__}
                if "TimestepBlock" in mro:
                    h = child(h, emb)
                elif "SpatialTransformer" in mro:
                    h = child(h, ctx, opts)
                elif "Upsample" in mro and out_shape is not None:
                    h = child(h, output_shape=out_shape)
                else:
                    h = child(h)
            return h
        if isinstance(mod, torch.nn.Sequential):
            out = args[0]
            for child in self:
                out = child(out)
            return out
        return type(mod).forward(self, *args, **kwargs)


def _calib_cache_path(arch_id: str) -> str:
    from .. import store

    return os.path.join(store.root(), arch_id, ".calib-cache")


def _load_disk_calib(arch_id: str, key: str):
    try:
        path = _calib_cache_path(arch_id)
        if not os.path.isfile(path):
            return None
        data = common.read_json(path)
        entry = data.get(key) if isinstance(data, dict) else None
        if isinstance(entry, dict) and entry:
            return {
                k: float(v)
                for k, v in entry.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0.0
            }
    except Exception:
        pass
    return None


def _save_disk_calib(arch_id: str, key: str, amaxes: dict):
    try:
        path = _calib_cache_path(arch_id)
        if not os.path.isdir(os.path.dirname(path)):
            return
        data = {}
        if os.path.isfile(path):
            with contextlib.suppress(OSError, ValueError):
                old = common.read_json(path)
                if isinstance(old, dict):
                    data = dict(old)
        data.pop(key, None)
        data[key] = amaxes
        while len(data) > 16:
            data.pop(next(iter(data)))
        common.write_json(path, data, indent=None)
    except Exception:
        pass


def _lru_put(cache: list, key, val, limit: int = 8):
    if len(cache) >= limit:
        cache.pop(0)
    cache.append((key, val))


@contextlib.contextmanager
def _capture_attn_amax(pending: list):
    orig_sdpa = F.scaled_dot_product_attention
    in_opt = [False]

    def _rec(q, k, v):
        qm, km, vm = _amax(q.detach()).float(), _amax(k.detach()).float(), _amax(v.detach()).float()
        zero = qm.new_zeros(())
        pending.append((
            torch.where(torch.isfinite(qm), qm, zero),
            torch.where(torch.isfinite(km), km, zero),
            torch.where(torch.isfinite(vm), vm, zero),
        ))

    def _sdpa_wrap(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
        if not in_opt[0] and attn_mask is None and not is_causal:
            _rec(q, k, v)
        return orig_sdpa(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kw)

    def _opt_attn_wrap(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kw):
        if skip_reshape:
            b, _, _, dh = q.shape
            qh, kh, vh = q, k, v
        else:
            b, _, c = q.shape
            dh = c // heads
            qh, kh, vh = (t.reshape(b, -1, heads, dh).transpose(1, 2) for t in (q, k, v))
        if mask is None:
            _rec(qh, kh, vh)
        else:
            mask = mask.unsqueeze(0) if mask.ndim == 2 else mask
            mask = mask.unsqueeze(1) if mask.ndim == 3 else mask
        in_opt[0] = True
        try:
            out = orig_sdpa(qh, kh, vh, attn_mask=mask)
        finally:
            in_opt[0] = False
        return out if skip_output_reshape else out.transpose(1, 2).reshape(b, -1, heads * dh)

    F.scaled_dot_product_attention = _sdpa_wrap
    try:
        with compat.patch_attention(_opt_attn_wrap):
            yield
    finally:
        F.scaled_dot_product_attention = orig_sdpa


@contextlib.contextmanager
def streaming_proxy(module, source, dtype: torch.dtype, device, *, stats: dict = None, pending_attn: list = None):
    dev = torch.device(device)
    stager = _calib_stager(source, dev)
    small, proxy = {}, None
    try:
        small = _calib_small_cache(source, dev)
        proxy = _CalibProxy(module, "", source, dev, dtype, stats, stager=stager, small=small, pending_attn=pending_attn)
        with torch.inference_mode():
            yield proxy
    finally:
        if proxy is not None:
            proxy._ctx[6].clear()
        small.clear()
        stager.release()


def _calibrate_act_amax(arch, source, kind: str = FP8, device=None) -> dict:
    from ..dit import specs as dit_specs
    from ..speed import unet as speed

    if arch is None or source is None:
        return {}
    is_dit = bool(getattr(arch, "is_dit", False))
    spec = dit_specs.spec_for(arch.kind) if is_dit else None
    if is_dit and spec is None:
        return {}
    dtype = compute_dtype(kind, arch=arch)
    patch_sig = source.all_patches_signature() if callable(getattr(source, "all_patches_signature", None)) else ()
    bv = getattr(source, "base_version", None)
    fp = bv[1] if isinstance(bv, tuple) and len(bv) >= 2 and isinstance(bv[1], str) else bv
    cache_key = (arch.id, fp, patch_sig, str(dtype))
    for i, (k, val) in enumerate(_act_amax_cache):
        if k == cache_key:
            _act_amax_cache.append(_act_amax_cache.pop(i))
            return val
    disk_key = f"{fp}:{dtype}" + (":f1" if is_dit else ":u4") if (not patch_sig and isinstance(fp, str) and fp) else None
    if disk_key is not None:
        cached_disk = _load_disk_calib(arch.id, disk_key)
        if cached_disk:
            _lru_put(_act_amax_cache, cache_key, cached_disk)
            return cached_disk

    dev = torch.device(device) if device is not None else common.device()
    dm, stats, pending_attn = source.module, {}, []
    sigmas, x_stds = (0.95, 0.50, 0.08), (1.0, 0.85, 0.70)
    with common.on_device(dev):
        gen = torch.Generator(device=dev).manual_seed(0)
        try:
            with _capture_attn_amax(pending_attn), streaming_proxy(dm, source, dtype, dev, stats=stats, pending_attn=pending_attn) as proxy:
                if is_dit:
                    t = torch.tensor(sigmas, device=dev, dtype=torch.float32)
                    h, w, seq, ctx_scale = spec.calib_shape
                    shape = arch.latent_shape(1, h, w, arch.in_channels)
                    x = torch.cat([torch.randn(shape, generator=gen, device=dev, dtype=dtype) * s for s in x_stds], dim=0)
                    ctx = torch.randn((len(sigmas), seq, *arch.context_extra, arch.context_dim), generator=gen, device=dev, dtype=dtype) * ctx_scale
                    feed = {"sample": x, "timesteps": t, "encoder_hidden_states": ctx}
                    if arch.adm_channels:
                        feed["y"] = torch.randn((len(sigmas), arch.adm_channels), generator=gen, device=dev, dtype=dtype)
                    if arch.has_guidance:
                        feed["guidance"] = torch.full((len(sigmas),), 3.5, device=dev, dtype=torch.float32)
                    spec.runtime_extra_feed(arch, dm, feed, h, w, None, dev)
                    ordered = [feed[n] for n in spec.input_names(arch)]
                    spec.trace_forward(proxy, *ordered)
                else:
                    t = torch.tensor((950.0, 500.0, 80.0), device=dev, dtype=torch.float32)
                    side = 16
                    x = torch.cat([torch.randn((1, arch.in_channels, side, side), generator=gen, device=dev, dtype=dtype) * s for s in x_stds], dim=0)
                    # CLIP-L / OpenCLIP-G embeddings have std ~3 and BOS massive activations (~850); 30.0 * 48x headroom = 1440 avoids clipping.
                    ctx = torch.randn((3, 77, arch.context_dim), generator=gen, device=dev, dtype=dtype) * 3.0
                    ctx[:, 0, 0] = 30.0
                    y = torch.randn((3, arch.adm_channels), generator=gen, device=dev, dtype=dtype) if arch.adm_channels else None
                    speed.full_forward(proxy, x, t, ctx, y)
                keys = list(stats)
                vals = torch.stack([stats[k] for k in keys]).cpu().tolist() if keys else []
        except Exception as e:
            common.logger.debug(f"{kind.upper()} activation calibration fell back to role defaults: {e}")
            return {}

    amaxes = {w_name: float(mx) for w_name, mx in zip(keys, vals) if math.isfinite(mx) and mx > 0.0}
    if amaxes:
        _lru_put(_act_amax_cache, cache_key, amaxes)
        if disk_key is not None:
            _save_disk_calib(arch.id, disk_key, amaxes)
    return amaxes


# 48x headroom above synthetic 128x128 calibration amax avoids clipping 10-45x coherent-image spikes inside E4M3FN's
# 28,672x normal dynamic range while keeping 597x normal precision below cal_amax.
_FP_ACT_HEADROOM = 48.0
_ACT_SCALE_PARAMS = {
    FP8: (_FP_ACT_HEADROOM / 448.0, 1e-6),
    FP4: (_FP_ACT_HEADROOM / 2688.0, 1e-6),
}


def calibrate_act_scales(arch, source, kind: str = FP8, device=None) -> dict:
    amaxes = _calibrate_act_amax(arch, source, kind=kind, device=device)
    if not amaxes:
        return {}
    mult, floor = _ACT_SCALE_PARAMS[kind]
    return {w_name: max(floor, mx * mult) for w_name, mx in amaxes.items()}


def onnx_tensor_nbytes(elem_type: int, dims: list) -> int:
    import onnx

    numel = math.prod(dims)
    elem_fp4 = getattr(onnx.TensorProto, "FLOAT4E2M1", None)
    if elem_type == onnx.TensorProto.INT4 or (elem_fp4 is not None and elem_type == elem_fp4):
        return (numel + 1) // 2
    sizes = {
        onnx.TensorProto.BOOL: 1,
        onnx.TensorProto.FLOAT8E4M3FN: 1,
        onnx.TensorProto.INT8: 1,
        onnx.TensorProto.UINT8: 1,
        onnx.TensorProto.FLOAT16: 2,
        onnx.TensorProto.BFLOAT16: 2,
        onnx.TensorProto.INT16: 2,
        onnx.TensorProto.UINT16: 2,
        onnx.TensorProto.FLOAT: 4,
        onnx.TensorProto.INT32: 4,
        onnx.TensorProto.UINT32: 4,
        onnx.TensorProto.DOUBLE: 8,
        onnx.TensorProto.INT64: 8,
        onnx.TensorProto.UINT64: 8,
    }
    return numel * sizes[elem_type]
