# Single-source-of-truth registry of supported Forge Neo DiT architectures.
# Each DitSpec describes detection, shapes, ONNX tracing, quantization policy, and runtime dispatch.
from dataclasses import dataclass, field
from typing import Callable

import torch

from . import common, dit


@dataclass(frozen=True)
class DitSpec:
    kind: str
    cls_path: tuple
    families: dict
    downscale: int
    latent_ndim: int
    patch_spatial: int
    context_ndim: int = 3
    pad_mode: str = "circular"
    allow_context_repeat: bool = False
    opt_batch_mult: int = 1
    preset_name: str = ""
    preset_portrait: tuple = (832, 1216)
    preset_tokens: tuple = (1, 256, 1024)
    quant_prefixes: tuple = ()
    int8_skip_substrings: tuple = ()
    fp4_fp8_fallback_suffixes: tuple = ()
    sibling_groups: tuple = ()  # ((parent_leaf_or_star, (leaf1, leaf2, ...)), ...)
    calib_shape: tuple = (8, 8, 32, 1.0)  # (h_lat, w_lat, seq_len, ctx_scale)
    extra_input_ranks: dict = field(default_factory=dict)
    no_batch_repeat: frozenset = frozenset()
    skip_blocks: tuple = ()  # (patches_replace_group, block_kind), e.g. ("dit", "single_block")
    detect: Callable = None
    head_dim: Callable = None
    input_names: Callable = None
    engine_extra_shapes: Callable = None
    call_extra_shapes: Callable = None
    trace_inputs: Callable = None
    trace_forward: Callable = None
    runtime_extra_feed: Callable = None
    extract_call: Callable = None


# ---------------------------------------------------------------------------
# Shared helper builders
# ---------------------------------------------------------------------------

def _base_axes(arch, context_ndim: int = 3) -> dict:
    s_axes = {0: "batch", 3: "height", 4: "width"} if arch.latent_ndim == 5 else {0: "batch", 2: "height", 3: "width"}
    return {
        "sample": s_axes,
        "timesteps": {0: "batch"},
        "encoder_hidden_states": {0: "batch", 1: "context"},
        "latent": dict(s_axes),
    }


def _linear_in(mod, fallback: int = 0) -> int:
    if mod is not None:
        in_f = getattr(mod, "in_features", None)
        if common.is_int(in_f, 1):
            return int(in_f)
        w = getattr(mod, "weight", None)
        if w is not None and len(w.shape) >= 2:
            return int(w.shape[1])
    return int(fallback)


def _pe_head_dim(module, attr: str = "pe_embedder", default: int = 128) -> int:
    pe = getattr(module, attr, None)
    dim = getattr(pe, "dim", None)
    if common.is_int(dim, 2):
        return int(dim)
    axes = getattr(module, "axes_dim", None) or getattr(module, "axes_dims", None)
    if axes:
        return int(sum(axes))
    return default


def _extra_kwargs_present(kwargs: dict, allowed=()) -> bool:
    for k, v in kwargs.items():
        if k == "transformer_options" or k in allowed:
            continue
        if v is not None:
            return True
    return False


# ---------------------------------------------------------------------------
# 1. Anima
# ---------------------------------------------------------------------------

def _detect_anima(module, config, ratio):
    if ratio not in (None, 8):
        return None
    in_ch = getattr(module, "in_channels", config.get("in_channels"))
    out_ch = getattr(module, "out_channels", config.get("out_channels"))
    ctx = config.get("crossattn_emb_channels", 1024)
    patch_s = getattr(module, "patch_spatial", config.get("patch_spatial", 2))
    patch_t = getattr(module, "patch_temporal", config.get("patch_temporal", 1))
    if not (common.is_int(in_ch, 1) and common.is_int(out_ch, 1) and common.is_int(ctx, 1) and patch_s == 2 and patch_t == 1 and getattr(module, "blocks", None)):
        return None
    return dict(in_channels=int(in_ch), context_dim=int(ctx), adm_channels=0, multiple=8 * int(patch_s), kind="anima", downscale=8, latent_ndim=5)


def _head_dim_anima(module) -> int:
    if module is not None and getattr(module, "blocks", None):
        return int(getattr(getattr(module.blocks[0], "self_attn", None), "head_dim", 128))
    return 128


def _anima_engine_extra(arch, profile, module, batch) -> dict:
    rh = _head_dim_anima(module) // 2
    return {"rope": [[1, h // 16, w // 16, 1, rh, 2] for h, w in zip(profile.height, profile.width)]}


def _anima_call_extra(s, h, w, ctx_opt, module) -> dict:
    return {"rope": (1, h // 2, w // 2, 1, s["rope"][0][4], 2)} if "rope" in s else {}


def _anima_trace_inputs(arch, module, act_dtype, dev, side=None):
    rh = _head_dim_anima(module) // 2
    b = 1 if side is not None else 2
    h_p = (side // 2) if side is not None else 4
    w_p = h_p
    s_txt = 512 if side is not None else 8
    mk = torch.empty if torch.device(dev).type == "meta" else torch.randn
    mk_t = torch.empty if torch.device(dev).type == "meta" else torch.rand
    inputs = (
        mk(b, arch.in_channels, 1, h_p * 2, w_p * 2, dtype=act_dtype, device=dev),
        mk_t(b, device=dev, dtype=torch.float32),
        mk(b, s_txt, arch.context_dim, dtype=act_dtype, device=dev),
        mk(1, h_p, w_p, 1, rh, 2, dtype=torch.float32, device=dev),
    )
    axes = {**_base_axes(arch), "rope": {1: "patch_h", 2: "patch_w"}}
    return ["sample", "timesteps", "encoder_hidden_states", "rope"], inputs, axes


def _anima_runtime_feed(arch, module, feed, h, w, rope_cache, device):
    feed["rope"] = dit.anima_rope(module, h, w, device, rope_cache)


def _anima_extract_call(module, arch, x, timesteps, context, fps=None, padding_mask=None, **kwargs):
    if fps is not None or padding_mask is not None or _extra_kwargs_present(kwargs) or timesteps is None or context is None:
        return None
    if x.ndim != 5 or x.shape[2] != 1:
        return None
    return x, timesteps, context, None, None, kwargs.get("transformer_options")


# ---------------------------------------------------------------------------
# 2. MOSS-Image
# ---------------------------------------------------------------------------

def _detect_moss(module, config, ratio):
    if ratio not in (None, 16):
        return None
    in_ch = getattr(module, "latent_channels", config.get("latent_channels", 128))
    ctx = _linear_in(getattr(getattr(module, "text_embedder", None), "proj", None), config.get("text_dim", 4096))
    if not (common.is_int(in_ch, 1) and common.is_int(ctx, 1) and getattr(module, "layers", None)):
        return None
    return dict(in_channels=int(in_ch), context_dim=int(ctx), adm_channels=0, multiple=16, kind="moss_image", downscale=16, latent_ndim=4)


def _head_dim_moss(module) -> int:
    if module is not None and getattr(module, "layers", None):
        w = getattr(getattr(module.layers[0], "q_norm", None), "weight", None)
        if w is not None:
            return int(w.shape[0])
    return 128


def _moss_layers(module) -> int:
    layers = getattr(module, "layers", None) if module is not None else None
    return len(layers) if layers else 42


def _moss_engine_extra(arch, profile, module, batch) -> dict:
    rh = _head_dim_moss(module) // 2
    n_layers = _moss_layers(module)
    return {
        "rope_img": [[1, h // 16, w // 16, 1, rh, 2] for h, w in zip(profile.height, profile.width)],
        "rope_txt": [[1, t, 1, rh, 2] for t in profile.tokens],
        "skip": [[n_layers] for _ in range(3)],
    }


def _moss_call_extra(s, h, w, ctx_opt, module) -> dict:
    out = {}
    if "rope_img" in s:
        out["rope_img"] = (1, h, w, 1, s["rope_img"][0][4], 2)
    if "rope_txt" in s:
        out["rope_txt"] = (1, ctx_opt, 1, s["rope_txt"][0][3], 2)
    if "skip" in s:
        out["skip"] = tuple(s["skip"][0])
    return out


def _moss_trace_inputs(arch, module, act_dtype, dev, side=None):
    rh = _head_dim_moss(module) // 2
    n_layers = _moss_layers(module)
    b = 1 if side is not None else 2
    h_lat = side if side is not None else 4
    s_txt = 256 if side is not None else 6
    is_meta = torch.device(dev).type == "meta"
    mk = torch.empty if is_meta else torch.randn
    mk_t = torch.empty if is_meta else torch.rand
    skip = torch.empty(n_layers, dtype=torch.bool, device=dev) if is_meta else torch.zeros(n_layers, dtype=torch.bool, device=dev)
    inputs = (
        mk(b, arch.in_channels, h_lat, h_lat, dtype=act_dtype, device=dev),
        mk_t(b, device=dev, dtype=torch.float32),
        mk(b, s_txt, arch.context_dim, dtype=act_dtype, device=dev),
        mk(1, h_lat, h_lat, 1, rh, 2, dtype=torch.float32, device=dev),
        mk(1, s_txt, 1, rh, 2, dtype=torch.float32, device=dev),
        skip,
    )
    axes = {**_base_axes(arch), "rope_img": {1: "height", 2: "width"}, "rope_txt": {1: "context"}}
    return ["sample", "timesteps", "encoder_hidden_states", "rope_img", "rope_txt", "skip"], inputs, axes


def _moss_runtime_feed(arch, module, feed, h, w, rope_cache, device):
    feed["rope_img"], feed["rope_txt"] = dit.moss_rope(module, h, w, feed["encoder_hidden_states"].shape[1], device, rope_cache)
    feed["skip"] = dit.no_skip(_moss_layers(module), device, rope_cache)


def _moss_extract_call(module, arch, x, timestep, context, transformer_options={}, **kwargs):
    if kwargs.get("attention_mask") is not None or _extra_kwargs_present(kwargs) or timestep is None or context is None or x.ndim != 4:
        return None
    return x, timestep, context, None, None, transformer_options


# ---------------------------------------------------------------------------
# 3 & 4. Flux.1 & Flux.2 Klein (shared IntegratedFluxTransformer2DModel class)
# ---------------------------------------------------------------------------

def _detect_flux(module, config, ratio):
    ps = getattr(module, "patch_size", config.get("patch_size", 2))
    if ps != 2 or ratio not in (None, 8) or getattr(module, "global_modulation", False) or getattr(module, "txt_ids_dims", None):
        return None
    if not getattr(module, "double_blocks", None):
        return None
    raw_in = getattr(module, "in_channels", 0)
    raw_out = getattr(module, "out_channels", 0)
    if not (common.is_int(raw_in, 4) and raw_in % 4 == 0 and common.is_int(raw_out, 4) and raw_out % 4 == 0):
        return None
    ctx = _linear_in(getattr(module, "txt_in", None), config.get("context_in_dim", 4096))
    if not common.is_int(ctx, 1):
        return None
    adm = int(getattr(module, "vec_in_dim", 0) or 0)
    has_g = bool(getattr(module, "guidance_embed", False))
    return dict(
        in_channels=int(raw_in) // 4,
        context_dim=int(ctx),
        adm_channels=adm,
        multiple=16,
        kind="flux",
        downscale=8,
        latent_ndim=4,
        has_guidance=has_g,
    )


def _detect_flux2(module, config, ratio):
    ps = getattr(module, "patch_size", config.get("patch_size", 1))
    if ps != 1 or ratio not in (None, 16) or not getattr(module, "double_blocks", None):
        return None
    raw_in = getattr(module, "in_channels", 0)
    raw_out = getattr(module, "out_channels", 0)
    ctx = _linear_in(getattr(module, "txt_in", None), config.get("context_in_dim", 7680))
    if not (common.is_int(raw_in, 1) and common.is_int(raw_out, 1) and common.is_int(ctx, 1)):
        return None
    adm = int(getattr(module, "vec_in_dim", 0) or 0)
    has_g = bool(getattr(module, "guidance_embed", False))
    return dict(
        in_channels=int(raw_in),
        context_dim=int(ctx),
        adm_channels=adm,
        multiple=16,
        kind="flux2",
        downscale=16,
        latent_ndim=4,
        has_guidance=has_g,
    )


def _flux_input_names(arch, with_txt: bool) -> list:
    names = ["sample", "timesteps", "encoder_hidden_states"]
    if arch.adm_channels:
        names.append("y")
    if arch.has_guidance:
        names.append("guidance")
    names.append("rope_img")
    if with_txt:
        names.append("rope_txt")
    return names


def _flux_engine_extra(arch, profile, module, batch, with_txt: bool) -> dict:
    rh = _pe_head_dim(module) // 2
    out = {}
    if arch.adm_channels:
        out["y"] = [[b, arch.adm_channels] for b in batch]
    if arch.has_guidance:
        out["guidance"] = [[b] for b in batch]
    out["rope_img"] = [[1, h // 16, w // 16, 1, rh, 2] for h, w in zip(profile.height, profile.width)]
    if with_txt:
        out["rope_txt"] = [[1, t, 1, rh, 2] for t in profile.tokens]
    return out


def _flux_call_extra(s, h, w, ctx_opt, module, ps: int) -> dict:
    out = {}
    if "rope_img" in s:
        out["rope_img"] = (1, h // ps, w // ps, 1, s["rope_img"][0][4], 2)
    if "rope_txt" in s:
        out["rope_txt"] = (1, ctx_opt, 1, s["rope_txt"][0][3], 2)
    return out


def _flux_trace_inputs(arch, module, act_dtype, dev, side, ps: int, with_txt: bool):
    rh = _pe_head_dim(module) // 2
    b = 1 if side is not None else 2
    h_p = (side // ps) if side is not None else 4
    s_txt = 256 if side is not None else 6
    mk = torch.empty if torch.device(dev).type == "meta" else torch.randn
    mk_t = torch.empty if torch.device(dev).type == "meta" else torch.rand
    names = ["sample", "timesteps", "encoder_hidden_states"]
    tensors = [
        mk(b, arch.in_channels, h_p * ps, h_p * ps, dtype=act_dtype, device=dev),
        mk_t(b, device=dev, dtype=torch.float32),
        mk(b, s_txt, arch.context_dim, dtype=act_dtype, device=dev),
    ]
    axes = _base_axes(arch)
    if arch.adm_channels:
        names.append("y")
        tensors.append(mk(b, arch.adm_channels, dtype=act_dtype, device=dev))
        axes["y"] = {0: "batch"}
    if arch.has_guidance:
        names.append("guidance")
        tensors.append(mk_t(b, device=dev, dtype=torch.float32))
        axes["guidance"] = {0: "batch"}
    names.append("rope_img")
    tensors.append(mk(1, h_p, h_p, 1, rh, 2, dtype=torch.float32, device=dev))
    axes["rope_img"] = {1: "patch_h" if ps > 1 else "height", 2: "patch_w" if ps > 1 else "width"}
    if with_txt:
        names.append("rope_txt")
        tensors.append(mk(1, s_txt, 1, rh, 2, dtype=torch.float32, device=dev))
        axes["rope_txt"] = {1: "context"}
    return names, tuple(tensors), axes


def _make_flux_trace_forward(with_txt: bool):
    def _fwd(module, *inputs, fp32_residual: bool = False, attn_fn=None):
        idx = 3
        x, timesteps, context = inputs[0], inputs[1], inputs[2]
        y = guidance = None
        if hasattr(module, "vec_in_dim"):
            y = inputs[idx]
            idx += 1
        if getattr(module, "guidance_embed", False):
            guidance = inputs[idx]
            idx += 1
        rope_img = inputs[idx]
        rope_txt = inputs[idx + 1] if with_txt else None
        return dit.flux_traceable_forward(
            module, x, timesteps, context, y=y, guidance=guidance, rope_img=rope_img, rope_txt=rope_txt,
            fp32_residual=fp32_residual, attn_fn=attn_fn,
        )

    return _fwd


def _flux_runtime_feed(with_txt: bool):
    def _feed(arch, module, feed, h, w, rope_cache, device):
        if with_txt:
            feed["rope_img"], feed["rope_txt"] = dit.flux_rope(module, h, w, feed["encoder_hidden_states"].shape[1], device, rope_cache, with_txt=True)
        else:
            feed["rope_img"] = dit.flux_rope(module, h, w, 0, device, rope_cache, with_txt=False)

    return _feed


def _flux_extract_call(module, arch, x, timestep, context, y=None, guidance=None, control=None, transformer_options={}, **kwargs):
    if control is not None or kwargs.get("attention_mask") is not None or _extra_kwargs_present(kwargs, ("ref_latents_method",)):
        return None
    if timestep is None or context is None or x.ndim != 4:
        return None
    b = x.shape[0]
    if arch.has_guidance and (guidance is None or guidance.numel() not in (1, b)):
        return None
    if arch.adm_channels:
        if y is None:
            y = torch.zeros((b, arch.adm_channels), device=x.device, dtype=x.dtype)
        else:
            if y.ndim != 2 or y.shape[1] < arch.adm_channels or y.shape[0] not in (1, b):
                return None
            if y.shape[1] > arch.adm_channels:
                y = y[:, :arch.adm_channels]
    extra = {"guidance": guidance} if arch.has_guidance else None
    return x, timestep, context, y if arch.adm_channels else None, extra, transformer_options


# ---------------------------------------------------------------------------
# 5. Chroma
# ---------------------------------------------------------------------------

def _detect_chroma(module, config, ratio):
    ps = getattr(module, "patch_size", config.get("patch_size", 2))
    if ps != 2 or ratio not in (None, 8) or not getattr(module, "double_blocks", None) or not hasattr(module, "final_layer"):
        return None
    raw_in = getattr(module, "in_channels", 0)
    raw_out = getattr(module, "out_channels", 0)
    ctx = _linear_in(getattr(module, "txt_in", None), config.get("context_in_dim", 4096))
    if not (common.is_int(raw_in, 4) and raw_in % 4 == 0 and common.is_int(raw_out, 4) and raw_out % 4 == 0 and common.is_int(ctx, 1)):
        return None
    return dict(
        in_channels=int(raw_in) // 4,
        context_dim=int(ctx),
        adm_channels=0,
        multiple=16,
        kind="chroma",
        downscale=8,
        latent_ndim=4,
        has_guidance=True,
    )


def _chroma_engine_extra(arch, profile, module, batch) -> dict:
    rh = _pe_head_dim(module) // 2
    return {
        "guidance": [[b] for b in batch],
        "rope_img": [[1, h // 16, w // 16, 1, rh, 2] for h, w in zip(profile.height, profile.width)],
    }


def _chroma_call_extra(s, h, w, ctx_opt, module) -> dict:
    return {"rope_img": (1, h // 2, w // 2, 1, s["rope_img"][0][4], 2)} if "rope_img" in s else {}


def _chroma_trace_inputs(arch, module, act_dtype, dev, side=None):
    rh = _pe_head_dim(module) // 2
    b = 1 if side is not None else 2
    h_p = (side // 2) if side is not None else 4
    s_txt = 256 if side is not None else 6
    mk = torch.empty if torch.device(dev).type == "meta" else torch.randn
    mk_t = torch.empty if torch.device(dev).type == "meta" else torch.rand
    inputs = (
        mk(b, arch.in_channels, h_p * 2, h_p * 2, dtype=act_dtype, device=dev),
        mk_t(b, device=dev, dtype=torch.float32),
        mk(b, s_txt, arch.context_dim, dtype=act_dtype, device=dev),
        mk_t(b, device=dev, dtype=torch.float32),
        mk(1, h_p, h_p, 1, rh, 2, dtype=torch.float32, device=dev),
    )
    axes = {**_base_axes(arch), "guidance": {0: "batch"}, "rope_img": {1: "patch_h", 2: "patch_w"}}
    return ["sample", "timesteps", "encoder_hidden_states", "guidance", "rope_img"], inputs, axes


def _chroma_runtime_feed(arch, module, feed, h, w, rope_cache, device):
    feed["rope_img"] = dit.chroma_rope(module, h, w, device, rope_cache)


def _chroma_extract_call(module, arch, x, timestep, context, guidance=None, control=None, transformer_options={}, **kwargs):
    if control is not None or kwargs.get("attention_mask") is not None or _extra_kwargs_present(kwargs):
        return None
    if timestep is None or context is None or x.ndim != 4:
        return None
    if guidance is not None and guidance.numel() not in (1, x.shape[0]):
        return None
    g = guidance if guidance is not None else torch.zeros_like(timestep)
    return x, timestep, context, None, {"guidance": g}, transformer_options


# ---------------------------------------------------------------------------
# 6. Lumina2 & Z-Image (NextDiT)
# ---------------------------------------------------------------------------

def _detect_lumina2(module, config, ratio):
    ps = getattr(module, "patch_size", config.get("patch_size", 2))
    if ps != 2 or ratio not in (None, 8) or not getattr(module, "layers", None):
        return None
    if getattr(module, "clip_text_pooled_proj", None) is not None:
        return None
    in_ch = getattr(module, "in_channels", config.get("in_channels", 16))
    cap_emb = getattr(module, "cap_embedder", None)
    cap_lin = cap_emb[1] if cap_emb is not None and len(cap_emb) >= 2 else None
    ctx = _linear_in(cap_lin, config.get("cap_feat_dim", 2304))
    if not (common.is_int(in_ch, 1) and common.is_int(ctx, 1)):
        return None
    return dict(in_channels=int(in_ch), context_dim=int(ctx), adm_channels=0, multiple=16, kind="lumina2", downscale=8, latent_ndim=4)


def _lumina2_pad_m(arch, module):
    if module is not None:
        return getattr(module, "pad_tokens_multiple", None)
    return 32 if getattr(arch, "family", None) == "ZImage" else None


def _head_dim_lumina2(module) -> int:
    return _pe_head_dim(module, attr="rope_embedder", default=128)


def _lumina2_engine_extra(arch, profile, module, batch) -> dict:
    rh = _head_dim_lumina2(module) // 2
    pad_m = _lumina2_pad_m(arch, module)
    return {
        "rope_cap": [[1, dit._pad_mult(t, pad_m), 1, rh, 2] for t in profile.tokens],
        "rope_img": [[1, dit._pad_mult((h // 16) * (w // 16), pad_m), 1, rh, 2] for h, w in zip(profile.height, profile.width)],
    }


def _lumina2_call_extra(s, h, w, ctx_opt, module) -> dict:
    pad_m = getattr(module, "pad_tokens_multiple", None) if module is not None else (
        32 if "rope_cap" in s and s["rope_cap"][0][1] > s["encoder_hidden_states"][0][1] else None
    )
    out = {}
    if "rope_cap" in s:
        out["rope_cap"] = (1, dit._pad_mult(ctx_opt, pad_m), 1, s["rope_cap"][0][3], 2)
    if "rope_img" in s:
        out["rope_img"] = (1, dit._pad_mult((h // 2) * (w // 2), pad_m), 1, s["rope_img"][0][3], 2)
    return out


def _lumina2_trace_inputs(arch, module, act_dtype, dev, side=None):
    rh = _head_dim_lumina2(module) // 2
    pad_m = _lumina2_pad_m(arch, module)
    b = 1 if side is not None else 2
    h_p = (side // 2) if side is not None else 4
    s_txt = 256 if side is not None else 6
    cap_pad = dit._pad_mult(s_txt, pad_m)
    img_pad = dit._pad_mult(h_p * h_p, pad_m)
    mk = torch.empty if torch.device(dev).type == "meta" else torch.randn
    mk_t = torch.empty if torch.device(dev).type == "meta" else torch.rand
    inputs = (
        mk(b, arch.in_channels, h_p * 2, h_p * 2, dtype=act_dtype, device=dev),
        mk_t(b, device=dev, dtype=torch.float32),
        mk(b, s_txt, arch.context_dim, dtype=act_dtype, device=dev),
        mk(1, cap_pad, 1, rh, 2, dtype=torch.float32, device=dev),
        mk(1, img_pad, 1, rh, 2, dtype=torch.float32, device=dev),
    )
    axes = {**_base_axes(arch), "rope_cap": {1: "cap_pad"}, "rope_img": {1: "img_pad"}}
    return ["sample", "timesteps", "encoder_hidden_states", "rope_cap", "rope_img"], inputs, axes


def _lumina2_runtime_feed(arch, module, feed, h, w, rope_cache, device):
    feed["rope_cap"], feed["rope_img"] = dit.lumina2_rope(module, h, w, feed["encoder_hidden_states"].shape[1], device, rope_cache)


def _lumina2_extract_call(module, arch, x, timesteps, context, num_tokens=None, attention_mask=None, transformer_options={}, **kwargs):
    if attention_mask is not None or _extra_kwargs_present(kwargs) or timesteps is None or context is None or x.ndim != 4:
        return None
    return x, timesteps, context, None, None, transformer_options


# ---------------------------------------------------------------------------
# 7. Qwen-Image (20B)
# ---------------------------------------------------------------------------

def _detect_qwen(module, config, ratio):
    ps = getattr(module, "patch_size", config.get("patch_size", 2))
    if ps != 2 or ratio not in (None, 8) or not getattr(module, "transformer_blocks", None):
        return None
    if not (hasattr(module, "norm_out") and hasattr(module, "proj_out")):
        return None
    raw_in = getattr(module, "in_channels", 0)
    out_ch = getattr(module, "out_channels", 0)
    ctx = _linear_in(getattr(module, "txt_in", None), config.get("joint_attention_dim", 3584))
    if not (common.is_int(raw_in, 4) and raw_in % 4 == 0 and common.is_int(out_ch, 1) and common.is_int(ctx, 1)):
        return None
    return dict(in_channels=int(raw_in) // 4, context_dim=int(ctx), adm_channels=0, multiple=16, kind="qwen", downscale=8, latent_ndim=5)


def _qwen_engine_extra(arch, profile, module, batch) -> dict:
    rh = _pe_head_dim(module) // 2
    return {
        "rope_img": [[1, h // 16, w // 16, 1, rh, 2] for h, w in zip(profile.height, profile.width)],
        "rope_txt": [[1, t, 1, rh, 2] for t in profile.tokens],
    }


def _qwen_call_extra(s, h, w, ctx_opt, module) -> dict:
    out = {}
    if "rope_img" in s:
        out["rope_img"] = (1, h // 2, w // 2, 1, s["rope_img"][0][4], 2)
    if "rope_txt" in s:
        out["rope_txt"] = (1, ctx_opt, 1, s["rope_txt"][0][3], 2)
    return out


def _qwen_trace_inputs(arch, module, act_dtype, dev, side=None):
    rh = _pe_head_dim(module) // 2
    b = 1 if side is not None else 2
    h_p = (side // 2) if side is not None else 4
    s_txt = 256 if side is not None else 6
    mk = torch.empty if torch.device(dev).type == "meta" else torch.randn
    mk_t = torch.empty if torch.device(dev).type == "meta" else torch.rand
    inputs = (
        mk(b, arch.in_channels, 1, h_p * 2, h_p * 2, dtype=act_dtype, device=dev),
        mk_t(b, device=dev, dtype=torch.float32),
        mk(b, s_txt, arch.context_dim, dtype=act_dtype, device=dev),
        mk(1, h_p, h_p, 1, rh, 2, dtype=torch.float32, device=dev),
        mk(1, s_txt, 1, rh, 2, dtype=torch.float32, device=dev),
    )
    axes = {**_base_axes(arch), "rope_img": {1: "patch_h", 2: "patch_w"}, "rope_txt": {1: "context"}}
    return ["sample", "timesteps", "encoder_hidden_states", "rope_img", "rope_txt"], inputs, axes


def _qwen_runtime_feed(arch, module, feed, h, w, rope_cache, device):
    feed["rope_img"], feed["rope_txt"] = dit.qwen_rope(module, h, w, feed["encoder_hidden_states"].shape[1], device, rope_cache)


def _qwen_extract_call(module, arch, x, timesteps, context, attention_mask=None, guidance=None, transformer_options={}, control=None, **kwargs):
    if attention_mask is not None or guidance is not None or control is not None or _extra_kwargs_present(kwargs, ("ref_latents_method",)):
        return None
    if timesteps is None or context is None or x.ndim != 5 or x.shape[2] != 1:
        return None
    return x, timesteps, context, None, None, transformer_options


# ---------------------------------------------------------------------------
# 8. Qwen-Image 2.1 (7B)
# ---------------------------------------------------------------------------

def _detect_qwen21(module, config, ratio):
    if ratio not in (None, 16) or not getattr(module, "transformer_blocks", None):
        return None
    in_ch = _linear_in(getattr(module, "img_in", None), config.get("in_channels", 64))
    ctx = _linear_in(getattr(getattr(module, "txt_in", None), "in_layer", None), config.get("context_in_dim", 4096))
    if not (common.is_int(in_ch, 1) and common.is_int(ctx, 1)):
        return None
    return dict(in_channels=int(in_ch), context_dim=int(ctx), adm_channels=0, multiple=16, kind="qwen21", downscale=16, latent_ndim=4)


def _qwen21_engine_extra(arch, profile, module, batch) -> dict:
    rh = _pe_head_dim(module) // 2
    return {
        "rope_img": [[1, h // 16, w // 16, 1, rh, 2] for h, w in zip(profile.height, profile.width)],
        "rope_txt": [[1, t, 1, rh, 2] for t in profile.tokens],
    }


def _qwen21_trace_inputs(arch, module, act_dtype, dev, side=None):
    rh = _pe_head_dim(module) // 2
    b = 1 if side is not None else 2
    h_lat = side if side is not None else 4
    s_txt = 256 if side is not None else 6
    mk = torch.empty if torch.device(dev).type == "meta" else torch.randn
    mk_t = torch.empty if torch.device(dev).type == "meta" else torch.rand
    inputs = (
        mk(b, arch.in_channels, h_lat, h_lat, dtype=act_dtype, device=dev),
        mk_t(b, device=dev, dtype=torch.float32),
        mk(b, s_txt, arch.context_dim, dtype=act_dtype, device=dev),
        mk(1, h_lat, h_lat, 1, rh, 2, dtype=torch.float32, device=dev),
        mk(1, s_txt, 1, rh, 2, dtype=torch.float32, device=dev),
    )
    axes = {**_base_axes(arch), "rope_img": {1: "height", 2: "width"}, "rope_txt": {1: "context"}}
    return ["sample", "timesteps", "encoder_hidden_states", "rope_img", "rope_txt"], inputs, axes


def _qwen21_runtime_feed(arch, module, feed, h, w, rope_cache, device):
    feed["rope_img"], feed["rope_txt"] = dit.qwen21_rope(module, h, w, feed["encoder_hidden_states"].shape[1], device, rope_cache)


def _qwen21_extract_call(module, arch, x, timesteps, context, ref_latents=None, image_slots=None, transformer_options={}, **kwargs):
    if ref_latents or image_slots or _extra_kwargs_present(kwargs) or timesteps is None or context is None or x.ndim != 4:
        return None
    return x, timesteps, context, None, None, transformer_options


# ---------------------------------------------------------------------------
# 9. Krea 2 (16B)
# ---------------------------------------------------------------------------

def _detect_krea2(module, config, ratio):
    ps = getattr(module, "patch", config.get("patch", 2))
    if ps != 2 or ratio not in (None, 8) or not getattr(module, "blocks", None) or not hasattr(module, "txtfusion"):
        return None
    in_ch = getattr(module, "channels", config.get("channels", 16))
    ctx = getattr(module, "txtdim", config.get("txtdim", 2560))
    txt_layers = getattr(module, "txtlayers", config.get("txtlayers", 12))
    if not (common.is_int(in_ch, 1) and common.is_int(ctx, 1) and common.is_int(txt_layers, 1)):
        return None
    return dict(
        in_channels=int(in_ch),
        context_dim=int(ctx),
        adm_channels=0,
        multiple=16,
        kind="krea2",
        downscale=8,
        latent_ndim=5,
        context_extra=(int(txt_layers),),
    )


def _krea2_engine_extra(arch, profile, module, batch) -> dict:
    rh = _pe_head_dim(module) // 2
    return {"rope_img": [[1, h // 16, w // 16, 1, rh, 2] for h, w in zip(profile.height, profile.width)]}


def _krea2_call_extra(s, h, w, ctx_opt, module) -> dict:
    return {"rope_img": (1, h // 2, w // 2, 1, s["rope_img"][0][4], 2)} if "rope_img" in s else {}


def _krea2_trace_inputs(arch, module, act_dtype, dev, side=None):
    rh = _pe_head_dim(module) // 2
    b = 1 if side is not None else 2
    h_p = (side // 2) if side is not None else 4
    s_txt = 256 if side is not None else 6
    mk = torch.empty if torch.device(dev).type == "meta" else torch.randn
    mk_t = torch.empty if torch.device(dev).type == "meta" else torch.rand
    inputs = (
        mk(b, arch.in_channels, 1, h_p * 2, h_p * 2, dtype=act_dtype, device=dev),
        mk_t(b, device=dev, dtype=torch.float32),
        mk(b, s_txt, *arch.context_extra, arch.context_dim, dtype=act_dtype, device=dev),
        mk(1, h_p, h_p, 1, rh, 2, dtype=torch.float32, device=dev),
    )
    axes = {**_base_axes(arch, context_ndim=4), "rope_img": {1: "patch_h", 2: "patch_w"}}
    return ["sample", "timesteps", "encoder_hidden_states", "rope_img"], inputs, axes


def _krea2_runtime_feed(arch, module, feed, h, w, rope_cache, device):
    feed["rope_img"] = dit.krea2_rope(module, h, w, device, rope_cache)


def _krea2_extract_call(module, arch, x, timesteps, context, attention_mask=None, transformer_options={}, **kwargs):
    if attention_mask is not None or _extra_kwargs_present(kwargs) or timesteps is None or context is None:
        return None
    if x.ndim != 5 or x.shape[2] != 1 or context.ndim != 4:
        return None
    return x, timesteps, context, None, None, transformer_options


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

SPECS = {
    s.kind: s
    for s in (
        DitSpec(
            kind="anima",
            cls_path=("backend.nn.anima", "Anima"),
            families={"Anima": "Anima"},
            downscale=8,
            latent_ndim=5,
            patch_spatial=2,
            allow_context_repeat=True,
            opt_batch_mult=2,
            preset_name="Anima",
            preset_portrait=(832, 1216),
            preset_tokens=(1, 512, 1024),
            quant_prefixes=("blocks.",),
            int8_skip_substrings=("mlp.layer2",),
            fp4_fp8_fallback_suffixes=(".v_proj.weight",),
            sibling_groups=(("self_attn", ("q_proj", "k_proj", "v_proj")), ("cross_attn", ("k_proj", "v_proj"))),
            calib_shape=(16, 16, 16, 0.25),
            extra_input_ranks={"rope": 6},
            no_batch_repeat=frozenset({"rope"}),
            detect=_detect_anima,
            head_dim=_head_dim_anima,
            input_names=lambda a: ["sample", "timesteps", "encoder_hidden_states", "rope"],
            engine_extra_shapes=_anima_engine_extra,
            call_extra_shapes=_anima_call_extra,
            trace_inputs=_anima_trace_inputs,
            trace_forward=lambda *a, **kw: dit.anima_traceable_forward(*a, **kw),
            runtime_extra_feed=_anima_runtime_feed,
            extract_call=_anima_extract_call,
        ),
        DitSpec(
            kind="moss_image",
            cls_path=("backend.nn.moss_image", "MOSSImage"),
            families={"MOSSImage": "MOSS-Image"},
            downscale=16,
            latent_ndim=4,
            patch_spatial=1,
            allow_context_repeat=False,
            opt_batch_mult=1,
            preset_name="MOSS-Image",
            preset_portrait=(896, 1152),
            preset_tokens=(1, 256, 1024),
            quant_prefixes=("layers.", "text_embedder.blocks."),
            int8_skip_substrings=("ffn_down",),
            fp4_fp8_fallback_suffixes=(".proj.v.weight",),
            sibling_groups=(("proj", ("q", "k", "v")), ("*", ("ffn_up", "ffn_gate"))),
            calib_shape=(8, 8, 32, 2.0),
            extra_input_ranks={"rope_img": 6, "rope_txt": 5, "skip": 1},
            no_batch_repeat=frozenset({"rope_img", "rope_txt", "skip"}),
            skip_blocks=("dit", "single_block"),
            detect=_detect_moss,
            head_dim=_head_dim_moss,
            input_names=lambda a: ["sample", "timesteps", "encoder_hidden_states", "rope_img", "rope_txt", "skip"],
            engine_extra_shapes=_moss_engine_extra,
            call_extra_shapes=_moss_call_extra,
            trace_inputs=_moss_trace_inputs,
            trace_forward=lambda *a, **kw: dit.moss_traceable_forward(*a, **kw),
            runtime_extra_feed=_moss_runtime_feed,
            extract_call=_moss_extract_call,
        ),
        DitSpec(
            kind="flux",
            cls_path=("backend.nn.flux", "IntegratedFluxTransformer2DModel"),
            families={"Flux": "Flux.1", "FluxSchnell": "Flux.1 Schnell"},
            downscale=8,
            latent_ndim=4,
            patch_spatial=2,
            preset_name="Flux.1",
            preset_portrait=(832, 1216),
            preset_tokens=(1, 256, 1024),
            quant_prefixes=("double_blocks.", "single_blocks."),
            int8_skip_substrings=("img_mlp.2", "txt_mlp.2", "down_proj", "linear2"),
            fp4_fp8_fallback_suffixes=(),
            sibling_groups=(("*", ("gate_proj", "up_proj")),),
            calib_shape=(16, 16, 16, 1.0),
            extra_input_ranks={"y": 2, "guidance": 1, "rope_img": 6},
            no_batch_repeat=frozenset({"rope_img"}),
            detect=_detect_flux,
            head_dim=lambda m: _pe_head_dim(m),
            input_names=lambda a: _flux_input_names(a, with_txt=False),
            engine_extra_shapes=lambda a, p, m, b: _flux_engine_extra(a, p, m, b, with_txt=False),
            call_extra_shapes=lambda s, h, w, c, m: _flux_call_extra(s, h, w, c, m, ps=2),
            trace_inputs=lambda a, m, dt, dev, side=None: _flux_trace_inputs(a, m, dt, dev, side, ps=2, with_txt=False),
            trace_forward=_make_flux_trace_forward(with_txt=False),
            runtime_extra_feed=_flux_runtime_feed(with_txt=False),
            extract_call=_flux_extract_call,
        ),
        DitSpec(
            kind="flux2",
            cls_path=("backend.nn.flux", "IntegratedFluxTransformer2DModel"),
            families={"Flux2K4B": "Flux.2 Klein 4B", "Flux2K9B": "Flux.2 Klein 9B"},
            downscale=16,
            latent_ndim=4,
            patch_spatial=1,
            preset_name="Flux.2",
            preset_portrait=(896, 1152),
            preset_tokens=(1, 256, 1024),
            quant_prefixes=("double_blocks.", "single_blocks."),
            int8_skip_substrings=("img_mlp.2", "txt_mlp.2", "down_proj", "linear2"),
            fp4_fp8_fallback_suffixes=(),
            sibling_groups=(("*", ("gate_proj", "up_proj")),),
            calib_shape=(8, 8, 32, 1.0),
            extra_input_ranks={"y": 2, "guidance": 1, "rope_img": 6, "rope_txt": 5},
            no_batch_repeat=frozenset({"rope_img", "rope_txt"}),
            detect=_detect_flux2,
            head_dim=lambda m: _pe_head_dim(m),
            input_names=lambda a: _flux_input_names(a, with_txt=True),
            engine_extra_shapes=lambda a, p, m, b: _flux_engine_extra(a, p, m, b, with_txt=True),
            call_extra_shapes=lambda s, h, w, c, m: _flux_call_extra(s, h, w, c, m, ps=1),
            trace_inputs=lambda a, m, dt, dev, side=None: _flux_trace_inputs(a, m, dt, dev, side, ps=1, with_txt=True),
            trace_forward=_make_flux_trace_forward(with_txt=True),
            runtime_extra_feed=_flux_runtime_feed(with_txt=True),
            extract_call=_flux_extract_call,
        ),
        DitSpec(
            kind="chroma",
            cls_path=("backend.nn.chroma", "IntegratedChromaTransformer2DModel"),
            families={"Chroma": "Chroma"},
            downscale=8,
            latent_ndim=4,
            patch_spatial=2,
            preset_name="Chroma",
            preset_portrait=(832, 1216),
            preset_tokens=(1, 256, 1024),
            quant_prefixes=("double_blocks.", "single_blocks."),
            int8_skip_substrings=("img_mlp.2", "txt_mlp.2", "linear2"),
            fp4_fp8_fallback_suffixes=(),
            calib_shape=(16, 16, 16, 1.0),
            extra_input_ranks={"guidance": 1, "rope_img": 6},
            no_batch_repeat=frozenset({"rope_img"}),
            detect=_detect_chroma,
            head_dim=lambda m: _pe_head_dim(m),
            input_names=lambda a: ["sample", "timesteps", "encoder_hidden_states", "guidance", "rope_img"],
            engine_extra_shapes=_chroma_engine_extra,
            call_extra_shapes=_chroma_call_extra,
            trace_inputs=_chroma_trace_inputs,
            trace_forward=lambda *a, **kw: dit.chroma_traceable_forward(*a, **kw),
            runtime_extra_feed=_chroma_runtime_feed,
            extract_call=_chroma_extract_call,
        ),
        DitSpec(
            kind="lumina2",
            cls_path=("backend.nn.lumina", "NextDiT"),
            families={"Lumina2": "Lumina2", "ZImage": "Z-Image"},
            downscale=8,
            latent_ndim=4,
            patch_spatial=2,
            preset_name="Lumina2 / Z-Image",
            preset_portrait=(832, 1216),
            preset_tokens=(1, 256, 1024),
            quant_prefixes=("layers.", "noise_refiner.", "context_refiner."),
            int8_skip_substrings=("feed_forward.w2",),
            fp4_fp8_fallback_suffixes=(),
            sibling_groups=(("feed_forward", ("w1", "w3")),),
            calib_shape=(16, 16, 32, 1.0),
            extra_input_ranks={"rope_cap": 5, "rope_img": 5},
            no_batch_repeat=frozenset({"rope_cap", "rope_img"}),
            detect=_detect_lumina2,
            head_dim=_head_dim_lumina2,
            input_names=lambda a: ["sample", "timesteps", "encoder_hidden_states", "rope_cap", "rope_img"],
            engine_extra_shapes=_lumina2_engine_extra,
            call_extra_shapes=_lumina2_call_extra,
            trace_inputs=_lumina2_trace_inputs,
            trace_forward=lambda *a, **kw: dit.lumina2_traceable_forward(*a, **kw),
            runtime_extra_feed=_lumina2_runtime_feed,
            extract_call=_lumina2_extract_call,
        ),
        DitSpec(
            kind="qwen",
            cls_path=("backend.nn.qwen", "QwenImageTransformer2DModel"),
            families={"QwenImage": "Qwen-Image"},
            downscale=8,
            latent_ndim=5,
            patch_spatial=2,
            preset_name="Qwen-Image",
            preset_portrait=(928, 1152),
            preset_tokens=(1, 256, 1024),
            quant_prefixes=("transformer_blocks.",),
            int8_skip_substrings=("mlp.net.2",),
            fp4_fp8_fallback_suffixes=(".to_v.weight", ".add_v_proj.weight"),
            sibling_groups=(("attn", ("to_q", "to_k", "to_v")), ("attn", ("add_q_proj", "add_k_proj", "add_v_proj"))),
            calib_shape=(16, 16, 16, 1.0),
            extra_input_ranks={"rope_img": 6, "rope_txt": 5},
            no_batch_repeat=frozenset({"rope_img", "rope_txt"}),
            detect=_detect_qwen,
            head_dim=lambda m: _pe_head_dim(m),
            input_names=lambda a: ["sample", "timesteps", "encoder_hidden_states", "rope_img", "rope_txt"],
            engine_extra_shapes=_qwen_engine_extra,
            call_extra_shapes=_qwen_call_extra,
            trace_inputs=_qwen_trace_inputs,
            trace_forward=lambda *a, **kw: dit.qwen_traceable_forward(*a, **kw),
            runtime_extra_feed=_qwen_runtime_feed,
            extract_call=_qwen_extract_call,
        ),
        DitSpec(
            kind="qwen21",
            cls_path=("backend.nn.qwen21", "QwenImage21Transformer2DModel"),
            families={"QwenImage21": "Qwen-Image 2.1"},
            downscale=16,
            latent_ndim=4,
            patch_spatial=1,
            preset_name="Qwen-Image 2.1",
            preset_portrait=(896, 1152),
            preset_tokens=(1, 256, 1024),
            quant_prefixes=("transformer_blocks.",),
            int8_skip_substrings=("img_mlp.out",),
            fp4_fp8_fallback_suffixes=(".to_v.weight",),
            sibling_groups=(("attn", ("to_q", "to_k", "to_v")), ("img_mlp", ("proj", "gate_layer"))),
            calib_shape=(8, 8, 32, 1.0),
            extra_input_ranks={"rope_img": 6, "rope_txt": 5},
            no_batch_repeat=frozenset({"rope_img", "rope_txt"}),
            detect=_detect_qwen21,
            head_dim=lambda m: _pe_head_dim(m),
            input_names=lambda a: ["sample", "timesteps", "encoder_hidden_states", "rope_img", "rope_txt"],
            engine_extra_shapes=_qwen21_engine_extra,
            call_extra_shapes=_moss_call_extra,
            trace_inputs=_qwen21_trace_inputs,
            trace_forward=lambda *a, **kw: dit.qwen21_traceable_forward(*a, **kw),
            runtime_extra_feed=_qwen21_runtime_feed,
            extract_call=_qwen21_extract_call,
        ),
        DitSpec(
            kind="krea2",
            cls_path=("backend.nn.krea", "SingleStreamDiT"),
            families={"Krea2": "Krea 2"},
            downscale=8,
            latent_ndim=5,
            patch_spatial=2,
            context_ndim=4,
            preset_name="Krea 2",
            preset_portrait=(832, 1216),
            preset_tokens=(1, 256, 1024),
            quant_prefixes=("blocks.", "txtfusion.layerwise_blocks.", "txtfusion.refiner_blocks."),
            int8_skip_substrings=("mlp.down",),
            fp4_fp8_fallback_suffixes=(".wv.weight",),
            sibling_groups=(("attn", ("wq", "wk", "wv", "gate")), ("mlp", ("gate", "up"))),
            calib_shape=(16, 16, 16, 1.0),
            extra_input_ranks={"rope_img": 6},
            no_batch_repeat=frozenset({"rope_img"}),
            detect=_detect_krea2,
            head_dim=lambda m: _pe_head_dim(m),
            input_names=lambda a: ["sample", "timesteps", "encoder_hidden_states", "rope_img"],
            engine_extra_shapes=_krea2_engine_extra,
            call_extra_shapes=_krea2_call_extra,
            trace_inputs=_krea2_trace_inputs,
            trace_forward=lambda *a, **kw: dit.krea2_traceable_forward(*a, **kw),
            runtime_extra_feed=_krea2_runtime_feed,
            extract_call=_krea2_extract_call,
        ),
    )
}


def spec_for(kind: str):
    return SPECS.get(kind)


def all_specs() -> tuple:
    return tuple(SPECS.values())


def out_channels(module, arch) -> int:
    if module is None:
        return arch.in_channels
    if arch.kind in ("flux", "chroma"):
        ps = int(getattr(module, "patch_size", 2) or 2)
        raw_out = getattr(module, "out_channels", None)
        if common.is_int(raw_out, 1) and raw_out % (ps * ps) == 0:
            return int(raw_out) // (ps * ps)
    for attr in ("out_channels", "channels", "latent_channels"):
        val = getattr(module, attr, None)
        if common.is_int(val, 1):
            return int(val)
    return arch.in_channels
