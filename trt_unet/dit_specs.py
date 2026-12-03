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
    edit_mode: str = ""  # "", "flat_tokens", "prefix_gather", "ref_kv"
    allow_replicate_conv: bool = False
    max_tokens: int = 0
    detect: Callable = None
    head_dim: Callable = None
    input_names: Callable = None
    engine_extra_shapes: Callable = None
    call_extra_shapes: Callable = None
    trace_inputs: Callable = None
    trace_forward: Callable = None
    runtime_extra_feed: Callable = None
    extract_call: Callable = None
    unpack_output: Callable = None


# ---------------------------------------------------------------------------
# Shared helper builders
# ---------------------------------------------------------------------------

def _base_axes(arch, context_ndim: int = 3, *, flat: bool = False) -> dict:
    if flat:
        s_axes = {0: "batch", 1: "img_tokens"}
    elif arch.latent_ndim == 5:
        s_axes = {0: "batch", 3: "height", 4: "width"}
    else:
        s_axes = {0: "batch", 2: "height", 3: "width"}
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
    tok_dim = arch.in_channels * 4
    ns = _flat_token_bounds(profile, arch.downscale * 2)
    return {
        "sample": [[b, n, tok_dim] for b, n in zip(batch, ns)],
        "rope": [[1, n, 1, rh, 2] for n in ns],
    }


def _anima_call_extra(s, h, w, ctx_opt, module, *, img_tokens: int = None) -> dict:
    if "rope" not in s:
        return {}
    n = img_tokens if img_tokens is not None else (h // 2) * (w // 2)
    if len(s["rope"][0]) == 5:
        return {"rope": (1, n, 1, s["rope"][0][3], 2)}
    return {"rope": (1, h // 2, w // 2, 1, s["rope"][0][4], 2)}


def _anima_trace_inputs(arch, module, act_dtype, dev, side=None):
    rh = _head_dim_anima(module) // 2
    b = 1 if side is not None else 2
    h_p = (side // 2) if side is not None else 4
    w_p = h_p
    n_tok = h_p * w_p
    s_txt = 512 if side is not None else 8
    mk = torch.empty if torch.device(dev).type == "meta" else torch.randn
    mk_t = torch.empty if torch.device(dev).type == "meta" else torch.rand
    inputs = (
        mk(b, n_tok, arch.in_channels * 4, dtype=act_dtype, device=dev),
        mk_t(b, device=dev, dtype=torch.float32),
        mk(b, s_txt, arch.context_dim, dtype=act_dtype, device=dev),
        mk(1, n_tok, 1, rh, 2, dtype=torch.float32, device=dev),
    )
    axes = {**_base_axes(arch, flat=True), "rope": {1: "img_tokens"}}
    return ["sample", "timesteps", "encoder_hidden_states", "rope"], inputs, axes


def _anima_runtime_feed(arch, module, feed, h, w, rope_cache, device, extra_conds=None):
    refs = (extra_conds or {}).get("ref_latents") or ()
    img_all, rope = dit.anima_pack_and_rope(module, feed["sample"], refs, device, rope_cache)
    feed["sample"] = img_all
    feed["rope"] = rope


def _anima_unpack(module, arch, out, h, w):
    ps = int(getattr(module, "patch_spatial", 2) or 2)
    return dit.anima_unpack(out, h, w, ps, out_channels(module, arch))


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


def _moss_hidden_dim(module) -> int:
    if module is not None and getattr(module, "layers", None):
        return int(getattr(module.layers[0], "num_heads", 32)) * _head_dim_moss(module)
    return 3072


def _moss_engine_extra(arch, profile, module, batch) -> dict:
    rh = _head_dim_moss(module) // 2
    n_layers = _moss_layers(module)
    hidden_dim = _moss_hidden_dim(module)
    max_ref = max(4096, (profile.height[2] // 16) * (profile.width[2] // 16))
    return {
        "rope_img": [[1, h // 16, w // 16, 1, rh, 2] for h, w in zip(profile.height, profile.width)],
        "rope_txt": [[1, t, 1, rh, 2] for t in profile.tokens],
        "skip": [[n_layers] for _ in range(3)],
        "ref_kv": [[1, n_layers, 2, 0, hidden_dim], [1, n_layers, 2, 0, hidden_dim], [batch[2], n_layers, 2, max_ref, hidden_dim]],
    }


def _moss_call_extra(s, h, w, ctx_opt, module, *, ref_tokens: int = 0) -> dict:
    out = {}
    if "rope_img" in s:
        out["rope_img"] = (1, h, w, 1, s["rope_img"][0][4], 2)
    if "rope_txt" in s:
        out["rope_txt"] = (1, ctx_opt, 1, s["rope_txt"][0][3], 2)
    if "skip" in s:
        out["skip"] = tuple(s["skip"][0])
    if "ref_kv" in s:
        rk = s["ref_kv"][0]
        out["ref_kv"] = (1, rk[1], 2, int(ref_tokens), rk[4])
    return out


def _moss_trace_inputs(arch, module, act_dtype, dev, side=None):
    rh = _head_dim_moss(module) // 2
    n_layers = _moss_layers(module)
    hidden_dim = _moss_hidden_dim(module)
    b = 1 if side is not None else 2
    h_lat = side if side is not None else 4
    s_txt = 256 if side is not None else 6
    n_ref = 0 if side is not None else 2
    is_meta = torch.device(dev).type == "meta"
    mk = torch.empty if is_meta else torch.randn
    mk_t = torch.empty if is_meta else torch.rand
    skip = torch.empty(n_layers, dtype=torch.bool, device=dev) if is_meta else torch.zeros(n_layers, dtype=torch.bool, device=dev)
    ref_kv = torch.empty(1, n_layers, 2, n_ref, hidden_dim, dtype=act_dtype, device=dev) if (is_meta or n_ref == 0) else torch.randn(1, n_layers, 2, n_ref, hidden_dim, dtype=act_dtype, device=dev)
    inputs = (
        mk(b, arch.in_channels, h_lat, h_lat, dtype=act_dtype, device=dev),
        mk_t(b, device=dev, dtype=torch.float32),
        mk(b, s_txt, arch.context_dim, dtype=act_dtype, device=dev),
        mk(1, h_lat, h_lat, 1, rh, 2, dtype=torch.float32, device=dev),
        mk(1, s_txt, 1, rh, 2, dtype=torch.float32, device=dev),
        skip,
        ref_kv,
    )
    axes = {**_base_axes(arch), "rope_img": {1: "height", 2: "width"}, "rope_txt": {1: "context"}, "ref_kv": {0: "ref_b", 3: "ref_tokens"}}
    return ["sample", "timesteps", "encoder_hidden_states", "rope_img", "rope_txt", "skip", "ref_kv"], inputs, axes


def _moss_runtime_feed(arch, module, feed, h, w, rope_cache, device, extra_conds=None):
    ec = extra_conds or {}
    f_offset = int(ec.get("f_offset", 0))
    feed["rope_img"], feed["rope_txt"] = dit.moss_rope(module, h, w, feed["encoder_hidden_states"].shape[1], device, rope_cache, f_offset=f_offset)
    feed["skip"] = dit.no_skip(_moss_layers(module), device, rope_cache)
    rkv = ec.get("ref_kv")
    if rkv is not None:
        feed["ref_kv"] = rkv
    else:
        feed["ref_kv"] = dit.moss_empty_ref_kv(_moss_layers(module), _moss_hidden_dim(module), feed["sample"].dtype, device, rope_cache)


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


def _flat_token_bounds(profile, stride: int = 16) -> tuple:
    ns = [(h // stride) * (w // stride) for h, w in zip(profile.height, profile.width)]
    # Widen max_N to 2x profile max while keeping opt_N untouched for zero standard-mode latency regression.
    return (ns[0], ns[1], ns[2] * 2)


def _flux_engine_extra(arch, profile, module, batch, with_txt: bool) -> dict:
    rh = _pe_head_dim(module) // 2
    ps = 1 if with_txt else 2
    tok_dim = arch.in_channels * ps * ps
    ns = _flat_token_bounds(profile, arch.downscale * ps)
    out = {
        "sample": [[b, n, tok_dim] for b, n in zip(batch, ns)],
        "rope_img": [[1, n, 1, rh, 2] for n in ns],
    }
    if arch.adm_channels:
        out["y"] = [[b, arch.adm_channels] for b in batch]
    if arch.has_guidance:
        out["guidance"] = [[b] for b in batch]
    if with_txt:
        out["rope_txt"] = [[1, t, 1, rh, 2] for t in profile.tokens]
    return out


def _flux_call_extra(s, h, w, ctx_opt, module, ps: int, *, img_tokens: int = None) -> dict:
    out = {}
    n = img_tokens if img_tokens is not None else (h // ps) * (w // ps)
    if "rope_img" in s:
        if len(s["rope_img"][0]) == 5:
            out["rope_img"] = (1, n, 1, s["rope_img"][0][3], 2)
        else:
            out["rope_img"] = (1, h // ps, w // ps, 1, s["rope_img"][0][4], 2)
    if "rope_txt" in s:
        out["rope_txt"] = (1, ctx_opt, 1, s["rope_txt"][0][3], 2)
    return out


def _flux_trace_inputs(arch, module, act_dtype, dev, side, ps: int, with_txt: bool):
    rh = _pe_head_dim(module) // 2
    b = 1 if side is not None else 2
    h_p = (side // ps) if side is not None else 4
    n_tok = h_p * h_p
    s_txt = 256 if side is not None else 6
    mk = torch.empty if torch.device(dev).type == "meta" else torch.randn
    mk_t = torch.empty if torch.device(dev).type == "meta" else torch.rand
    names = ["sample", "timesteps", "encoder_hidden_states"]
    tensors = [
        mk(b, n_tok, arch.in_channels * ps * ps, dtype=act_dtype, device=dev),
        mk_t(b, device=dev, dtype=torch.float32),
        mk(b, s_txt, arch.context_dim, dtype=act_dtype, device=dev),
    ]
    axes = _base_axes(arch, flat=True)
    if arch.adm_channels:
        names.append("y")
        tensors.append(mk(b, arch.adm_channels, dtype=act_dtype, device=dev))
        axes["y"] = {0: "batch"}
    if arch.has_guidance:
        names.append("guidance")
        tensors.append(mk_t(b, device=dev, dtype=torch.float32))
        axes["guidance"] = {0: "batch"}
    names.append("rope_img")
    tensors.append(mk(1, n_tok, 1, rh, 2, dtype=torch.float32, device=dev))
    axes["rope_img"] = {1: "img_tokens"}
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
        if getattr(module, "vec_in_dim", 0):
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
    def _feed(arch, module, feed, h, w, rope_cache, device, extra_conds=None):
        ec = extra_conds or {}
        refs = ec.get("ref_latents") or ()
        method = ec.get("ref_latents_method")
        img_all, rope_img, rope_txt = dit.flux_pack_and_rope(
            module, feed["sample"], refs, feed["encoder_hidden_states"].shape[1], device, rope_cache,
            with_txt=with_txt, ref_method=method,
        )
        feed["sample"] = img_all
        feed["rope_img"] = rope_img
        if with_txt:
            feed["rope_txt"] = rope_txt

    return _feed


def _flux_unpack(module, arch, out, h, w):
    ps = int(getattr(module, "patch_size", 2) or 2)
    return dit.flux_unpack(out, h, w, ps, out_channels(module, arch))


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
    extra = {}
    if arch.has_guidance:
        extra["guidance"] = guidance
    if "ref_latents_method" in kwargs and kwargs["ref_latents_method"] is not None:
        extra["ref_latents_method"] = kwargs["ref_latents_method"]
    return x, timestep, context, y if arch.adm_channels else None, extra or None, transformer_options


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


def _chroma_runtime_feed(arch, module, feed, h, w, rope_cache, device, extra_conds=None):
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


def _lumina2_runtime_feed(arch, module, feed, h, w, rope_cache, device, extra_conds=None):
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
    tok_dim = arch.in_channels * 4
    ns = _flat_token_bounds(profile, 16)
    return {
        "sample": [[b, n, tok_dim] for b, n in zip(batch, ns)],
        "rope_img": [[1, n, 1, rh, 2] for n in ns],
        "rope_txt": [[1, t, 1, rh, 2] for t in profile.tokens],
    }


def _qwen_call_extra(s, h, w, ctx_opt, module, *, img_tokens: int = None) -> dict:
    out = {}
    n = img_tokens if img_tokens is not None else (h // 2) * (w // 2)
    if "rope_img" in s:
        if len(s["rope_img"][0]) == 5:
            out["rope_img"] = (1, n, 1, s["rope_img"][0][3], 2)
        else:
            out["rope_img"] = (1, h // 2, w // 2, 1, s["rope_img"][0][4], 2)
    if "rope_txt" in s:
        out["rope_txt"] = (1, ctx_opt, 1, s["rope_txt"][0][3], 2)
    return out


def _qwen_trace_inputs(arch, module, act_dtype, dev, side=None):
    rh = _pe_head_dim(module) // 2
    b = 1 if side is not None else 2
    h_p = (side // 2) if side is not None else 4
    n_tok = h_p * h_p
    s_txt = 256 if side is not None else 6
    mk = torch.empty if torch.device(dev).type == "meta" else torch.randn
    mk_t = torch.empty if torch.device(dev).type == "meta" else torch.rand
    inputs = (
        mk(b, n_tok, arch.in_channels * 4, dtype=act_dtype, device=dev),
        mk_t(b, device=dev, dtype=torch.float32),
        mk(b, s_txt, arch.context_dim, dtype=act_dtype, device=dev),
        mk(1, n_tok, 1, rh, 2, dtype=torch.float32, device=dev),
        mk(1, s_txt, 1, rh, 2, dtype=torch.float32, device=dev),
    )
    axes = {**_base_axes(arch, flat=True), "rope_img": {1: "img_tokens"}, "rope_txt": {1: "context"}}
    return ["sample", "timesteps", "encoder_hidden_states", "rope_img", "rope_txt"], inputs, axes


def _qwen_runtime_feed(arch, module, feed, h, w, rope_cache, device, extra_conds=None):
    ec = extra_conds or {}
    refs = ec.get("ref_latents") or ()
    method = ec.get("ref_latents_method")
    img_all, rope_img, rope_txt = dit.qwen_pack_and_rope(
        module, feed["sample"], refs, feed["encoder_hidden_states"].shape[1], device, rope_cache, ref_method=method,
    )
    feed["sample"] = img_all
    feed["rope_img"] = rope_img
    feed["rope_txt"] = rope_txt


def _qwen_unpack(module, arch, out, h, w):
    ps = int(getattr(module, "patch_size", 2) or 2)
    return dit.qwen_unpack(out, h, w, ps, out_channels(module, arch))


def _qwen_extract_call(module, arch, x, timesteps, context, attention_mask=None, guidance=None, transformer_options={}, control=None, **kwargs):
    if attention_mask is not None or guidance is not None or control is not None or _extra_kwargs_present(kwargs, ("ref_latents_method",)):
        return None
    if timesteps is None or context is None or x.ndim != 5 or x.shape[2] != 1:
        return None
    extra = {}
    if "ref_latents_method" in kwargs and kwargs["ref_latents_method"] is not None:
        extra["ref_latents_method"] = kwargs["ref_latents_method"]
    return x, timesteps, context, None, extra or None, transformer_options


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
    max_ref = max(4096, (profile.height[2] // 16) * (profile.width[2] // 16))
    t_lo, t_opt, t_hi = profile.tokens
    l_hi = t_hi + max_ref
    return {
        "rope_img": [[1, h // 16, w // 16, 1, rh, 2] for h, w in zip(profile.height, profile.width)],
        "rope_txt": [[1, t_lo, 1, rh, 2], [1, t_opt, 1, rh, 2], [1, l_hi, 1, rh, 2]],
        "ref_tokens": [[1, 1, arch.in_channels], [1, 1, arch.in_channels], [batch[2], max_ref, arch.in_channels]],
        "prefix_gather": [[t_lo], [t_opt], [l_hi]],
        "prefix_mask": [[1, 1, t_lo, t_lo], [1, 1, t_opt, t_opt], [1, 1, l_hi, l_hi]],
    }


def _qwen21_call_extra(s, h, w, ctx_opt, module, *, ref_tokens: int = 0) -> dict:
    out = {}
    nr = max(1, int(ref_tokens))
    l_pref = ctx_opt + int(ref_tokens)
    if "rope_img" in s:
        out["rope_img"] = (1, h, w, 1, s["rope_img"][0][4], 2)
    if "rope_txt" in s:
        out["rope_txt"] = (1, l_pref, 1, s["rope_txt"][0][3], 2)
    if "ref_tokens" in s:
        out["ref_tokens"] = (1, nr, s["ref_tokens"][0][2])
    if "prefix_gather" in s:
        out["prefix_gather"] = (l_pref,)
    if "prefix_mask" in s:
        out["prefix_mask"] = (1, 1, l_pref, l_pref)
    return out


def _qwen21_trace_inputs(arch, module, act_dtype, dev, side=None):
    rh = _pe_head_dim(module) // 2
    b = 1 if side is not None else 2
    h_lat = side if side is not None else 4
    s_txt = 256 if side is not None else 6
    n_ref = 1 if side is not None else 2
    l_pref = s_txt if side is not None else (s_txt + n_ref)
    is_meta = torch.device(dev).type == "meta"
    mk = torch.empty if is_meta else torch.randn
    mk_t = torch.empty if is_meta else torch.rand
    gather = torch.empty(l_pref, dtype=torch.int64, device=dev) if is_meta else torch.arange(l_pref, dtype=torch.int64, device=dev)
    mask = torch.empty(1, 1, l_pref, l_pref, dtype=act_dtype, device=dev) if is_meta else torch.zeros(1, 1, l_pref, l_pref, dtype=act_dtype, device=dev)
    inputs = (
        mk(b, arch.in_channels, h_lat, h_lat, dtype=act_dtype, device=dev),
        mk_t(b, device=dev, dtype=torch.float32),
        mk(b, s_txt, arch.context_dim, dtype=act_dtype, device=dev),
        mk(1, h_lat, h_lat, 1, rh, 2, dtype=torch.float32, device=dev),
        mk(1, l_pref, 1, rh, 2, dtype=torch.float32, device=dev),
        mk(1, n_ref, arch.in_channels, dtype=act_dtype, device=dev),
        gather,
        mask,
    )
    axes = {
        **_base_axes(arch),
        "rope_img": {1: "height", 2: "width"},
        "rope_txt": {1: "prefix_len"},
        "ref_tokens": {0: "ref_b", 1: "ref_tokens"},
        "prefix_gather": {0: "prefix_len"},
        "prefix_mask": {2: "prefix_len", 3: "prefix_len"},
    }
    return ["sample", "timesteps", "encoder_hidden_states", "rope_img", "rope_txt", "ref_tokens", "prefix_gather", "prefix_mask"], inputs, axes


def _qwen21_runtime_feed(arch, module, feed, h, w, rope_cache, device, extra_conds=None):
    ec = extra_conds or {}
    refs = ec.get("ref_latents") or ()
    slots = ec.get("image_slots")
    feed.update(
        dit.qwen21_edit_inputs(
            module, h, w, feed["encoder_hidden_states"].shape[1], refs, slots, arch.in_channels, feed["sample"].dtype, device, rope_cache,
        )
    )


def _qwen21_extract_call(module, arch, x, timesteps, context, ref_latents=None, image_slots=None, transformer_options={}, **kwargs):
    if _extra_kwargs_present(kwargs) or timesteps is None or context is None or x.ndim != 4:
        return None
    extra = {}
    if ref_latents:
        extra["ref_latents"] = list(ref_latents)
    if image_slots:
        extra["image_slots"] = list(image_slots)
    return x, timesteps, context, None, extra or None, transformer_options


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
    tok_dim = arch.in_channels * 4
    ns = _flat_token_bounds(profile, 16)
    return {
        "sample": [[b, n, tok_dim] for b, n in zip(batch, ns)],
        "rope_img": [[1, n, 1, rh, 2] for n in ns],
    }


def _krea2_call_extra(s, h, w, ctx_opt, module, *, img_tokens: int = None) -> dict:
    n = img_tokens if img_tokens is not None else (h // 2) * (w // 2)
    if "rope_img" not in s:
        return {}
    if len(s["rope_img"][0]) == 5:
        return {"rope_img": (1, n, 1, s["rope_img"][0][3], 2)}
    return {"rope_img": (1, h // 2, w // 2, 1, s["rope_img"][0][4], 2)}


def _krea2_trace_inputs(arch, module, act_dtype, dev, side=None):
    rh = _pe_head_dim(module) // 2
    b = 1 if side is not None else 2
    h_p = (side // 2) if side is not None else 4
    n_tok = h_p * h_p
    s_txt = 256 if side is not None else 6
    mk = torch.empty if torch.device(dev).type == "meta" else torch.randn
    mk_t = torch.empty if torch.device(dev).type == "meta" else torch.rand
    inputs = (
        mk(b, n_tok, arch.in_channels * 4, dtype=act_dtype, device=dev),
        mk_t(b, device=dev, dtype=torch.float32),
        mk(b, s_txt, *arch.context_extra, arch.context_dim, dtype=act_dtype, device=dev),
        mk(1, n_tok, 1, rh, 2, dtype=torch.float32, device=dev),
    )
    axes = {**_base_axes(arch, context_ndim=4, flat=True), "rope_img": {1: "img_tokens"}}
    return ["sample", "timesteps", "encoder_hidden_states", "rope_img"], inputs, axes


def _krea2_runtime_feed(arch, module, feed, h, w, rope_cache, device, extra_conds=None):
    refs = (extra_conds or {}).get("ref_latents") or ()
    img_all, rope_img = dit.krea2_pack_and_rope(module, feed["sample"], refs, device, rope_cache)
    feed["sample"] = img_all
    feed["rope_img"] = rope_img


def _krea2_unpack(module, arch, out, h, w):
    ps = int(getattr(module, "patch", 2) or 2)
    return dit.krea2_unpack(out, h, w, ps, out_channels(module, arch))


def _krea2_extract_call(module, arch, x, timesteps, context, attention_mask=None, transformer_options={}, **kwargs):
    if attention_mask is not None or _extra_kwargs_present(kwargs) or timesteps is None or context is None:
        return None
    if x.ndim != 5 or x.shape[2] != 1 or context.ndim != 4:
        return None
    return x, timesteps, context, None, None, transformer_options


# ---------------------------------------------------------------------------
# 10. PixelDiT (PidNet)
# ---------------------------------------------------------------------------

def _detect_pid(module, config, ratio):
    if ratio not in (None, 1):
        return None
    if not (hasattr(module, "lq_proj") and getattr(module, "patch_blocks", None) and getattr(module, "pixel_blocks", None) and hasattr(module, "pixel_embedder")):
        return None
    in_ch = getattr(module, "in_channels", config.get("in_channels", 3))
    out_ch = getattr(module, "out_channels", config.get("out_channels", in_ch))
    ps = getattr(module, "patch_size", config.get("patch_size", 16))
    ctx = _linear_in(getattr(getattr(module, "y_embedder", None), "proj", None), config.get("txt_embed_dim", 2304))
    if not (common.is_int(in_ch, 1) and common.is_int(out_ch, 1) and common.is_int(ps, 1) and common.is_int(ctx, 1)):
        return None
    return dict(
        in_channels=int(in_ch),
        out_channels=int(out_ch),
        context_dim=int(ctx),
        adm_channels=0,
        multiple=int(ps),
        kind="pid",
        downscale=1,
        latent_ndim=4,
    )


def _pid_patch_size(module) -> int:
    return int(getattr(module, "patch_size", 16) or 16)


def _head_dim_pid(module) -> int:
    if module is not None and getattr(module, "hidden_size", None) and getattr(module, "num_groups", None):
        return int(module.hidden_size) // int(module.num_groups)
    return 64


def _pit_head_dim_pid(module) -> int:
    if module is not None and getattr(module, "pixel_blocks", None):
        return int(getattr(getattr(module.pixel_blocks[0], "attn", None), "head_dim", 72))
    return 72


def _pid_pixel_dim(module) -> int:
    return int(getattr(module, "pixel_hidden_size", 16) or 16)


def _pid_lq_in_ch(module) -> int:
    lp = getattr(getattr(module, "lq_proj", None), "latent_proj", None)
    if lp is not None and len(lp) > 0:
        in_c = getattr(lp[0], "in_channels", None)
        if common.is_int(in_c, 1):
            return int(in_c)
        w = getattr(lp[0], "weight", None)
        if w is not None and len(w.shape) >= 2:
            return int(w.shape[1])
    return 16


def _pid_engine_extra(arch, profile, module, batch) -> dict:
    ps = _pid_patch_size(module)
    hs = [h // ps for h in profile.height]
    ws = [w // ps for w in profile.width]
    ls = [hi * wi for hi, wi in zip(hs, ws)]
    rh_p = _head_dim_pid(module) // 2
    rh_pit = _pit_head_dim_pid(module) // 2
    half_pix = _pid_pixel_dim(module) // 2
    lq_ch = _pid_lq_in_ch(module)
    txt_max = int(getattr(module, "txt_max_length", 300) or 300)
    return {
        "lq_aligned": [[b, lq_ch, h_s, w_s] for b, h_s, w_s in zip(batch, hs, ws)],
        "degrade_sigma": [[b] for b in batch],
        "rope_patch": [[1, l, 1, rh_p, 2] for l in ls],
        "rope_pit": [[1, l, 1, rh_pit, 2] for l in ls],
        "rope_txt": [[1, min(t, txt_max), 1, rh_p, 2] for t in profile.tokens],
        "pix_pos_w": [[1, 1, w, half_pix] for w in profile.width],
        "pix_pos_h": [[1, h, 1, half_pix] for h in profile.height],
    }


def _pid_call_extra(s, h, w, ctx_opt, module) -> dict:
    ps = _pid_patch_size(module)
    hs, ws = h // ps, w // ps
    l = hs * ws
    out = {}
    if "lq_aligned" in s:
        out["lq_aligned"] = (1, s["lq_aligned"][0][1], hs, ws)
    if "degrade_sigma" in s:
        out["degrade_sigma"] = (1,)
    if "rope_patch" in s:
        out["rope_patch"] = (1, l, 1, s["rope_patch"][0][3], 2)
    if "rope_pit" in s:
        out["rope_pit"] = (1, l, 1, s["rope_pit"][0][3], 2)
    if "rope_txt" in s:
        out["rope_txt"] = (1, ctx_opt, 1, s["rope_txt"][0][3], 2)
    if "pix_pos_w" in s:
        out["pix_pos_w"] = (1, 1, w, s["pix_pos_w"][0][3])
    if "pix_pos_h" in s:
        out["pix_pos_h"] = (1, h, 1, s["pix_pos_h"][0][3])
    return out


def _pid_trace_inputs(arch, module, act_dtype, dev, side=None):
    ps = _pid_patch_size(module)
    b = 1 if side is not None else 2
    h = side if side is not None else ps * 4
    w = side if side is not None else ps * 5
    hs, ws = h // ps, w // ps
    l_img = hs * ws
    txt_max = int(getattr(module, "txt_max_length", 300) or 300)
    l_txt = min(128, txt_max) if side is not None else min(8, txt_max)
    rh_p = _head_dim_pid(module) // 2
    rh_pit = _pit_head_dim_pid(module) // 2
    half_pix = _pid_pixel_dim(module) // 2
    lq_ch = _pid_lq_in_ch(module)
    mk = torch.empty if torch.device(dev).type == "meta" else torch.randn
    mk_t = torch.empty if torch.device(dev).type == "meta" else torch.rand
    inputs = (
        mk(b, arch.in_channels, h, w, dtype=act_dtype, device=dev),
        mk_t(b, device=dev, dtype=torch.float32),
        mk(b, l_txt, arch.context_dim, dtype=act_dtype, device=dev),
        mk(b, lq_ch, hs, ws, dtype=act_dtype, device=dev),
        mk_t(b, device=dev, dtype=torch.float32),
        mk(1, l_img, 1, rh_p, 2, dtype=torch.float32, device=dev),
        mk(1, l_img, 1, rh_pit, 2, dtype=torch.float32, device=dev),
        mk(1, l_txt, 1, rh_p, 2, dtype=torch.float32, device=dev),
        mk(1, 1, w, half_pix, dtype=act_dtype, device=dev),
        mk(1, h, 1, half_pix, dtype=act_dtype, device=dev),
    )
    axes = {
        **_base_axes(arch),
        "lq_aligned": {0: "batch", 2: "patch_h", 3: "patch_w"},
        "degrade_sigma": {0: "batch"},
        "rope_patch": {1: "img_tokens"},
        "rope_pit": {1: "img_tokens"},
        "rope_txt": {1: "context"},
        "pix_pos_w": {2: "width"},
        "pix_pos_h": {1: "height"},
    }
    names = ["sample", "timesteps", "encoder_hidden_states", "lq_aligned", "degrade_sigma", "rope_patch", "rope_pit", "rope_txt", "pix_pos_w", "pix_pos_h"]
    return names, inputs, axes


def _pid_runtime_feed(arch, module, feed, h, w, rope_cache, device, extra_conds=None):
    x = feed["sample"]
    b, dt = x.shape[0], x.dtype
    ps = _pid_patch_size(module)
    hs, ws = h // ps, w // ps
    l_txt = int(feed["encoder_hidden_states"].shape[1])
    ec = extra_conds or {}
    lq = ec.get("lq_latent")
    ds = ec.get("degrade_sigma")
    if lq is not None and ds is not None:
        lq_al = dit.pid_align_lq(module.lq_proj, lq.to(device=device, dtype=dt), hs, ws)
        if lq_al.shape[0] == 1 and b > 1:
            lq_al = lq_al.expand(b, *lq_al.shape[1:])
        elif lq_al.shape[0] != b and b % lq_al.shape[0] == 0:
            lq_al = lq_al.repeat(b // lq_al.shape[0], 1, 1, 1)
        ds_t = torch.as_tensor(ds, device=device, dtype=torch.float32).reshape(-1)
        if ds_t.numel() == 1 and b > 1:
            ds_t = ds_t.expand(b)
        elif ds_t.numel() != b and b % ds_t.numel() == 0:
            ds_t = ds_t.repeat(b // ds_t.numel())
    else:
        lq_al = torch.randn((b, _pid_lq_in_ch(module), hs, ws), device=device, dtype=dt)
        ds_t = torch.full((b,), 0.5, device=device, dtype=torch.float32)
    r_patch, r_pit, r_txt = dit.pid_ropes(module, hs, ws, l_txt, device, rope_cache)
    pix_w, pix_h = dit.pid_pixel_pos(module, h, w, dt, device, rope_cache)
    feed["lq_aligned"] = lq_al.contiguous()
    feed["degrade_sigma"] = ds_t.contiguous()
    feed["rope_patch"] = r_patch
    feed["rope_pit"] = r_pit
    feed["rope_txt"] = r_txt
    feed["pix_pos_w"] = pix_w
    feed["pix_pos_h"] = pix_h


def _pid_extract_call(module, arch, x, timesteps, context=None, attention_mask=None, transformer_options={}, **kwargs):
    if attention_mask is not None or _extra_kwargs_present(kwargs) or timesteps is None or context is None:
        return None
    if x.ndim != 4 or context.ndim != 3:
        return None
    try:
        from backend.args import dynamic_args

        lq_pair = getattr(dynamic_args, "lq_latent", None)
    except Exception:
        lq_pair = None
    if not isinstance(lq_pair, (list, tuple)) or len(lq_pair) < 2 or lq_pair[0] is None or lq_pair[1] is None:
        return None
    lq_latent, degrade_sigma = lq_pair[0], lq_pair[1]
    if not isinstance(lq_latent, torch.Tensor) or lq_latent.ndim != 4 or lq_latent.shape[1] != int(module.lq_proj.latent_channels):
        return None
    if lq_latent.numel() < 1 or (lq_latent.shape[0] != 1 and x.shape[0] % lq_latent.shape[0] != 0):
        return None
    if isinstance(degrade_sigma, torch.Tensor):
        if degrade_sigma.numel() < 1 or (degrade_sigma.numel() != 1 and x.shape[0] % degrade_sigma.numel() != 0):
            return None
    elif isinstance(degrade_sigma, bool) or not isinstance(degrade_sigma, (int, float)):
        return None
    txt_max = int(getattr(module, "txt_max_length", 300) or 300)
    if context.shape[1] > txt_max:
        context = context[:, :txt_max, :]
    return x, timesteps, context, None, {"lq_latent": lq_latent, "degrade_sigma": degrade_sigma}, transformer_options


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
            extra_input_ranks={"rope": 5},
            no_batch_repeat=frozenset({"rope"}),
            edit_mode="flat_tokens",
            detect=_detect_anima,
            head_dim=_head_dim_anima,
            input_names=lambda a: ["sample", "timesteps", "encoder_hidden_states", "rope"],
            engine_extra_shapes=_anima_engine_extra,
            call_extra_shapes=_anima_call_extra,
            trace_inputs=_anima_trace_inputs,
            trace_forward=lambda *a, **kw: dit.anima_traceable_forward(*a, **kw),
            runtime_extra_feed=_anima_runtime_feed,
            extract_call=_anima_extract_call,
            unpack_output=_anima_unpack,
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
            extra_input_ranks={"rope_img": 6, "rope_txt": 5, "skip": 1, "ref_kv": 5},
            no_batch_repeat=frozenset({"rope_img", "rope_txt", "skip"}),
            skip_blocks=("dit", "single_block"),
            edit_mode="ref_kv",
            detect=_detect_moss,
            head_dim=_head_dim_moss,
            input_names=lambda a: ["sample", "timesteps", "encoder_hidden_states", "rope_img", "rope_txt", "skip", "ref_kv"],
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
            extra_input_ranks={"y": 2, "guidance": 1, "rope_img": 5},
            no_batch_repeat=frozenset({"rope_img"}),
            edit_mode="flat_tokens",
            detect=_detect_flux,
            head_dim=lambda m: _pe_head_dim(m),
            input_names=lambda a: _flux_input_names(a, with_txt=False),
            engine_extra_shapes=lambda a, p, m, b: _flux_engine_extra(a, p, m, b, with_txt=False),
            call_extra_shapes=lambda s, h, w, c, m, **kw: _flux_call_extra(s, h, w, c, m, ps=2, **kw),
            trace_inputs=lambda a, m, dt, dev, side=None: _flux_trace_inputs(a, m, dt, dev, side, ps=2, with_txt=False),
            trace_forward=_make_flux_trace_forward(with_txt=False),
            runtime_extra_feed=_flux_runtime_feed(with_txt=False),
            extract_call=_flux_extract_call,
            unpack_output=_flux_unpack,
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
            extra_input_ranks={"y": 2, "guidance": 1, "rope_img": 5, "rope_txt": 5},
            no_batch_repeat=frozenset({"rope_img", "rope_txt"}),
            edit_mode="flat_tokens",
            detect=_detect_flux2,
            head_dim=lambda m: _pe_head_dim(m),
            input_names=lambda a: _flux_input_names(a, with_txt=True),
            engine_extra_shapes=lambda a, p, m, b: _flux_engine_extra(a, p, m, b, with_txt=True),
            call_extra_shapes=lambda s, h, w, c, m, **kw: _flux_call_extra(s, h, w, c, m, ps=1, **kw),
            trace_inputs=lambda a, m, dt, dev, side=None: _flux_trace_inputs(a, m, dt, dev, side, ps=1, with_txt=True),
            trace_forward=_make_flux_trace_forward(with_txt=True),
            runtime_extra_feed=_flux_runtime_feed(with_txt=True),
            extract_call=_flux_extract_call,
            unpack_output=_flux_unpack,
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
            extra_input_ranks={"rope_img": 5, "rope_txt": 5},
            no_batch_repeat=frozenset({"rope_img", "rope_txt"}),
            edit_mode="flat_tokens",
            detect=_detect_qwen,
            head_dim=lambda m: _pe_head_dim(m),
            input_names=lambda a: ["sample", "timesteps", "encoder_hidden_states", "rope_img", "rope_txt"],
            engine_extra_shapes=_qwen_engine_extra,
            call_extra_shapes=_qwen_call_extra,
            trace_inputs=_qwen_trace_inputs,
            trace_forward=lambda *a, **kw: dit.qwen_traceable_forward(*a, **kw),
            runtime_extra_feed=_qwen_runtime_feed,
            extract_call=_qwen_extract_call,
            unpack_output=_qwen_unpack,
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
            extra_input_ranks={"rope_img": 6, "rope_txt": 5, "ref_tokens": 3, "prefix_gather": 1, "prefix_mask": 4},
            no_batch_repeat=frozenset({"rope_img", "rope_txt", "prefix_gather", "prefix_mask"}),
            edit_mode="prefix_gather",
            detect=_detect_qwen21,
            head_dim=lambda m: _pe_head_dim(m),
            input_names=lambda a: ["sample", "timesteps", "encoder_hidden_states", "rope_img", "rope_txt", "ref_tokens", "prefix_gather", "prefix_mask"],
            engine_extra_shapes=_qwen21_engine_extra,
            call_extra_shapes=_qwen21_call_extra,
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
            extra_input_ranks={"rope_img": 5},
            no_batch_repeat=frozenset({"rope_img"}),
            edit_mode="flat_tokens",
            detect=_detect_krea2,
            head_dim=lambda m: _pe_head_dim(m),
            input_names=lambda a: ["sample", "timesteps", "encoder_hidden_states", "rope_img"],
            engine_extra_shapes=_krea2_engine_extra,
            call_extra_shapes=_krea2_call_extra,
            trace_inputs=_krea2_trace_inputs,
            trace_forward=lambda *a, **kw: dit.krea2_traceable_forward(*a, **kw),
            runtime_extra_feed=_krea2_runtime_feed,
            extract_call=_krea2_extract_call,
            unpack_output=_krea2_unpack,
        ),
        DitSpec(
            kind="pid",
            cls_path=("backend.nn.pixeldit.pid", "PidNet"),
            families={"PiD": "PixelDiT"},
            downscale=1,
            latent_ndim=4,
            patch_spatial=16,
            allow_context_repeat=False,
            opt_batch_mult=1,
            preset_name="PixelDiT",
            preset_portrait=(1024, 1536),
            preset_tokens=(1, 128, 300),
            quant_prefixes=("patch_blocks.", "pixel_blocks."),
            int8_skip_substrings=("mlp_x.w2", "mlp_y.w2", "mlp.fc2", "expand_from_attn"),
            fp4_fp8_fallback_suffixes=(),
            sibling_groups=(("*", ("w1", "w3")),),
            calib_shape=(256, 256, 32, 1.0),
            extra_input_ranks={
                "lq_aligned": 4,
                "degrade_sigma": 1,
                "rope_patch": 5,
                "rope_pit": 5,
                "rope_txt": 5,
                "pix_pos_w": 4,
                "pix_pos_h": 4,
            },
            no_batch_repeat=frozenset({"rope_patch", "rope_pit", "rope_txt", "pix_pos_w", "pix_pos_h"}),
            allow_replicate_conv=True,
            max_tokens=300,
            detect=_detect_pid,
            head_dim=_head_dim_pid,
            input_names=lambda a: ["sample", "timesteps", "encoder_hidden_states", "lq_aligned", "degrade_sigma", "rope_patch", "rope_pit", "rope_txt", "pix_pos_w", "pix_pos_h"],
            engine_extra_shapes=_pid_engine_extra,
            call_extra_shapes=_pid_call_extra,
            trace_inputs=_pid_trace_inputs,
            trace_forward=lambda *a, **kw: dit.pid_traceable_forward(*a, **kw),
            runtime_extra_feed=_pid_runtime_feed,
            extract_call=_pid_extract_call,
        ),
    )
}


def spec_for(kind: str):
    return SPECS.get(kind)


def all_specs() -> tuple:
    return tuple(SPECS.values())


def edit_dims(spec, h: int, w: int, refs=()) -> dict:
    if spec is None or not spec.edit_mode:
        return {}
    if spec.edit_mode == "flat_tokens":
        ps = spec.patch_spatial
        n = (h // ps) * (w // ps)
        for ref in refs:
            if spec.kind == "anima":
                n += max(1, int(ref.shape[2]) if ref.ndim == 5 else 1) * (h // ps) * (w // ps)
            elif spec.kind == "krea2":
                n += (h // ps) * (w // ps)
            else:
                rh, rw = int(ref.shape[-2]), int(ref.shape[-1])
                n += ((rh + (-rh) % ps) // ps) * ((rw + (-rw) % ps) // ps)
        return {"img_tokens": n}
    if spec.edit_mode in ("prefix_gather", "ref_kv"):
        n_ref = sum(int(ref.shape[-2]) * int(ref.shape[-1]) for ref in refs)
        return {"ref_tokens": n_ref}
    return {}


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
