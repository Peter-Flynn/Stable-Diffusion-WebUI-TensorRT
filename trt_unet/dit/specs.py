# Single-source-of-truth registry of supported Forge Neo DiT architectures.
# Each DitSpec describes detection, shapes, ONNX tracing, quantization policy, and runtime dispatch.
from dataclasses import dataclass, field
from typing import Callable

import torch

from . import models as dit
from .. import common


_BATCH_INPUTS = frozenset({"y", "guidance", "ref_kv", "ref_tokens", "lq_aligned", "degrade_sigma"})


@dataclass(frozen=True)
class DitSpec:
    kind: str
    cls_path: tuple
    families: dict
    downscale: int
    latent_ndim: int
    patch_spatial: int
    context_ndim: int = 3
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
    bcv_corrector: bool = False
    detect: Callable = None
    input_names: Callable = None
    engine_extra_shapes: Callable = None
    call_extra_shapes: Callable = None
    trace_inputs: Callable = None
    trace_forward: Callable = None
    runtime_extra_feed: Callable = None
    extract_call: Callable = None
    unpack_output: Callable = None

    def __post_init__(self):
        if self.input_names is None:
            ks = tuple(self.extra_input_ranks)

            def _names(arch, _ks=ks):
                return ["sample", "timesteps", "encoder_hidden_states", *(k for k in _ks if (k != "y" or arch.adm_channels) and (k != "guidance" or arch.has_guidance))]

            object.__setattr__(self, "input_names", _names)
        if not self.no_batch_repeat and self.extra_input_ranks:
            object.__setattr__(self, "no_batch_repeat", frozenset(self.extra_input_ranks) - _BATCH_INPUTS)

    def detect_arch(self, module, config, ratio):
        if ratio not in (None, self.downscale):
            return None
        found = self.detect(module, config)
        if found is None:
            return None
        return {
            "adm_channels": 0,
            "multiple": self.downscale * self.patch_spatial,
            "kind": self.kind,
            "downscale": self.downscale,
            "latent_ndim": self.latent_ndim,
            **found,
        }


def _base_axes(arch, *, flat: bool = False) -> dict:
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


def _trace_makers(dev) -> tuple:
    is_meta = torch.device(dev).type == "meta"
    return (torch.empty if is_meta else torch.randn), (torch.empty if is_meta else torch.rand), is_meta


def _base_trace_inputs(arch, act_dtype, dev, b: int, sample_shape: tuple, s_txt: int, *, flat: bool = False):
    mk, mk_t, is_meta = _trace_makers(dev)
    names = ["sample", "timesteps", "encoder_hidden_states"]
    tensors = [
        mk(*sample_shape, dtype=act_dtype, device=dev),
        mk_t(b, device=dev, dtype=torch.float32),
        mk(b, s_txt, *arch.context_extra, arch.context_dim, dtype=act_dtype, device=dev),
    ]
    return names, tensors, _base_axes(arch, flat=flat), mk, mk_t, is_meta


def _append_trace(names: list, tensors: list, axes: dict, items):
    for name, tensor, dyn in items:
        names.append(name)
        tensors.append(tensor)
        if dyn:
            axes[name] = dyn
    return names, tuple(tensors), axes


def _rope5(lengths, rh: int) -> list:
    return [[1, n, 1, rh, 2] for n in lengths]


def _rope6(heights, widths, rh: int, div: int = 16) -> list:
    return [[1, h // div, w // div, 1, rh, 2] for h, w in zip(heights, widths)]


def _max_ref_tokens(profile) -> int:
    return max(4096, (profile.height[2] // 16) * (profile.width[2] // 16))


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
    return int(sum(axes)) if axes else default


def _extra_kwargs_present(kwargs: dict, allowed=()) -> bool:
    return any(v is not None for k, v in kwargs.items() if k != "transformer_options" and k not in allowed)


def _valid_base_call(x, timesteps, context, kwargs: dict, *, ndim: int, ctx_ndim: int = 3, allowed=()) -> bool:
    if timesteps is None or context is None or _extra_kwargs_present(kwargs, allowed):
        return False
    if x.ndim != ndim or (ndim == 5 and x.shape[2] != 1):
        return False
    return ctx_ndim == 3 or context.ndim == ctx_ndim


def _make_extract_call(ndim: int, *, ctx_ndim: int = 3, t_name: str = "timesteps", pos_names=(), ignore=(), extra_keys=()):
    all_names = ("x", t_name, "context", *pos_names)
    allowed = set(ignore) | set(extra_keys)

    def _extract(module, arch, *args, **kwargs):
        if len(args) > len(all_names):
            return None
        for name, val in zip(all_names, args):
            if name in kwargs:
                return None
            kwargs[name] = val
        x = kwargs.pop("x", None)
        timesteps = kwargs.pop(t_name, None)
        context = kwargs.pop("context", None)
        if x is None or not _valid_base_call(x, timesteps, context, kwargs, ndim=ndim, ctx_ndim=ctx_ndim, allowed=allowed):
            return None
        extra = {k: v for k in extra_keys if (v := kwargs.get(k)) is not None and (isinstance(v, torch.Tensor) or bool(v))} or None
        return x, timesteps, context, None, extra, kwargs.get("transformer_options")

    return _extract


def _flat_token_bounds(profile, stride: int = 16) -> tuple:
    ns = [(h // stride) * (w // stride) for h, w in zip(profile.height, profile.width)]
    # Widen max_N to 2x profile max while keeping opt_N untouched for zero standard-mode latency regression.
    return (ns[0], ns[1], ns[2] * 2)


def _flat_ops(
    *,
    ps: int,
    head_dim_fn: Callable,
    rope_name: str,
    unpack_fn: Callable,
    ps_attr: str = "patch_size",
    with_txt: bool = False,
    default_s_txt: int = 256,
    tiny_s_txt: int = 6,
) -> dict:
    def _engine_extra(arch, profile, module, batch) -> dict:
        rh = head_dim_fn(module) // 2
        ns = _flat_token_bounds(profile, arch.downscale * ps)
        out = {
            "sample": [[b, n, arch.in_channels * ps * ps] for b, n in zip(batch, ns)],
            rope_name: _rope5(ns, rh),
        }
        if arch.adm_channels:
            out["y"] = [[b, arch.adm_channels] for b in batch]
        if arch.has_guidance:
            out["guidance"] = [[b] for b in batch]
        if with_txt:
            out["rope_txt"] = _rope5(profile.tokens, rh)
        return out

    def _call_extra(s, h, w, ctx_opt, module, *, arch=None, batch: int = 1, img_tokens: int = None) -> dict:
        n = img_tokens if img_tokens is not None else (h // ps) * (w // ps)
        out = {rope_name: (1, n, 1, s[rope_name][0][3], 2)}
        if with_txt:
            out["rope_txt"] = (1, ctx_opt, 1, s["rope_txt"][0][3], 2)
        return out

    def _trace_inputs(arch, module, act_dtype, dev, side=None):
        rh = head_dim_fn(module) // 2
        b = 1 if side is not None else 2
        h_p = (side // ps) if side is not None else 4
        n_tok = h_p * h_p
        s_txt = default_s_txt if side is not None else tiny_s_txt
        names, tensors, axes, mk, mk_t, _ = _base_trace_inputs(arch, act_dtype, dev, b, (b, n_tok, arch.in_channels * ps * ps), s_txt, flat=True)
        items = []
        if arch.adm_channels:
            items.append(("y", mk(b, arch.adm_channels, dtype=act_dtype, device=dev), {0: "batch"}))
        if arch.has_guidance:
            items.append(("guidance", mk_t(b, device=dev, dtype=torch.float32), {0: "batch"}))
        items.append((rope_name, mk(1, n_tok, 1, rh, 2, dtype=torch.float32, device=dev), {1: "img_tokens"}))
        if with_txt:
            items.append(("rope_txt", mk(1, s_txt, 1, rh, 2, dtype=torch.float32, device=dev), {1: "context"}))
        return _append_trace(names, tensors, axes, items)

    def _unpack(module, arch, out, h, w):
        return unpack_fn(out, h, w, int(getattr(module, ps_attr, ps) or ps), out_channels(module, arch))

    return dict(
        engine_extra_shapes=_engine_extra,
        call_extra_shapes=_call_extra,
        trace_inputs=_trace_inputs,
        unpack_output=_unpack,
    )


def _out_ch_extra(in_c: int, out_c: int) -> dict:
    return {"out_channels": out_c} if out_c != in_c else {}


def _detect_anima(module, config):
    in_ch = getattr(module, "in_channels", config.get("in_channels"))
    out_ch = getattr(module, "out_channels", config.get("out_channels"))
    ctx = config.get("crossattn_emb_channels", 1024)
    patch_s = getattr(module, "patch_spatial", config.get("patch_spatial", 2))
    patch_t = getattr(module, "patch_temporal", config.get("patch_temporal", 1))
    if not (common.is_int(in_ch, 1) and common.is_int(out_ch, 1) and common.is_int(ctx, 1) and patch_s == 2 and patch_t == 1 and getattr(module, "blocks", None)):
        return None
    return dict(in_channels=int(in_ch), context_dim=int(ctx), **_out_ch_extra(int(in_ch), int(out_ch)))


def _head_dim_anima(module) -> int:
    if module is not None and getattr(module, "blocks", None):
        return int(getattr(getattr(module.blocks[0], "self_attn", None), "head_dim", 128))
    return 128


def _anima_runtime_feed(arch, module, feed, h, w, rope_cache, device, extra_conds=None, *, dtype=None):
    refs = (extra_conds or {}).get("ref_latents") or ()
    x = feed["sample"]
    if dtype is not None and (x.dtype != dtype or x.device != device):
        x = x.to(device=device, dtype=dtype)
    feed["sample"], feed["rope"] = dit.anima_pack_and_rope(module, x, refs, device, rope_cache)


def _detect_moss(module, config):
    in_ch = getattr(module, "latent_channels", config.get("latent_channels", 128))
    ctx = _linear_in(getattr(getattr(module, "text_embedder", None), "proj", None), config.get("text_dim", 4096))
    if not (common.is_int(in_ch, 1) and common.is_int(ctx, 1) and getattr(module, "layers", None)):
        return None
    return dict(in_channels=int(in_ch), context_dim=int(ctx))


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
        return int(getattr(module.layers[0], "num_heads", 24)) * _head_dim_moss(module)
    return 3072


def _moss_engine_extra(arch, profile, module, batch) -> dict:
    rh, n_layers, hidden_dim = _head_dim_moss(module) // 2, _moss_layers(module), _moss_hidden_dim(module)
    return {
        "rope_img": _rope6(profile.height, profile.width, rh),
        "rope_txt": _rope5(profile.tokens, rh),
        "skip": [[n_layers] for _ in range(3)],
        "ref_kv": [[1, n_layers, 2, 0, hidden_dim], [1, n_layers, 2, 0, hidden_dim], [batch[2], n_layers, 2, _max_ref_tokens(profile), hidden_dim]],
    }


def _moss_call_extra(s, h, w, ctx_opt, module, *, arch=None, batch: int = 1, ref_tokens: int = 0) -> dict:
    rk = s["ref_kv"][0]
    return {
        "rope_img": (1, h, w, 1, s["rope_img"][0][4], 2),
        "rope_txt": (1, ctx_opt, 1, s["rope_txt"][0][3], 2),
        "skip": tuple(s["skip"][0]),
        "ref_kv": (1, rk[1], 2, int(ref_tokens), rk[4]),
    }


def _moss_trace_inputs(arch, module, act_dtype, dev, side=None):
    rh, n_layers, hidden_dim = _head_dim_moss(module) // 2, _moss_layers(module), _moss_hidden_dim(module)
    b, h_lat, s_txt, n_ref = (1, side, 256, 0) if side is not None else (2, 4, 6, 2)
    names, tensors, axes, mk, _, is_meta = _base_trace_inputs(arch, act_dtype, dev, b, (b, arch.in_channels, h_lat, h_lat), s_txt)
    return _append_trace(names, tensors, axes, (
        ("rope_img", mk(1, h_lat, h_lat, 1, rh, 2, dtype=torch.float32, device=dev), {1: "height", 2: "width"}),
        ("rope_txt", mk(1, s_txt, 1, rh, 2, dtype=torch.float32, device=dev), {1: "context"}),
        ("skip", (torch.empty if is_meta else torch.zeros)(n_layers, dtype=torch.bool, device=dev), None),
        ("ref_kv", (torch.empty if (is_meta or n_ref == 0) else torch.randn)(1, n_layers, 2, n_ref, hidden_dim, dtype=act_dtype, device=dev), {0: "ref_b", 3: "ref_tokens"}),
    ))


def _moss_runtime_feed(arch, module, feed, h, w, rope_cache, device, extra_conds=None, *, dtype=None):
    ec = extra_conds or {}
    dt = dtype or feed["sample"].dtype
    feed["rope_img"], feed["rope_txt"] = dit.moss_rope(module, h, w, feed["encoder_hidden_states"].shape[1], device, rope_cache, f_offset=int(ec.get("f_offset", 0)))
    feed["skip"] = dit.no_skip(_moss_layers(module), device, rope_cache)
    rkv = ec.get("ref_kv")
    if rkv is not None and rkv.shape[0] > 1:
        rkv = dit.match_batch(rkv, feed["sample"].shape[0])
    feed["ref_kv"] = rkv if rkv is not None else dit.moss_empty_ref_kv(_moss_layers(module), _moss_hidden_dim(module), dt, device, rope_cache)


def _make_detect_flux(ps: int, default_ctx: int, *, check_flux1: bool = False, is_chroma: bool = False):
    p2 = ps * ps

    def _detect(module, config):
        if getattr(module, "patch_size", config.get("patch_size", ps)) != ps or not getattr(module, "double_blocks", None):
            return None
        if is_chroma and not hasattr(module, "final_layer"):
            return None
        if check_flux1 and (getattr(module, "global_modulation", False) or getattr(module, "txt_ids_dims", None)):
            return None
        raw_in, raw_out = getattr(module, "in_channels", 0), getattr(module, "out_channels", 0)
        ctx = _linear_in(getattr(module, "txt_in", None), config.get("context_in_dim", default_ctx))
        if not (common.is_int(raw_in, p2) and raw_in % p2 == 0 and common.is_int(raw_out, p2) and raw_out % p2 == 0 and common.is_int(ctx, 1)):
            return None
        in_c, out_c = int(raw_in) // p2, int(raw_out) // p2
        return dict(
            in_channels=in_c,
            context_dim=int(ctx),
            adm_channels=0 if is_chroma else int(getattr(module, "vec_in_dim", 0) or 0),
            has_guidance=True if is_chroma else bool(getattr(module, "guidance_embed", False)),
            **_out_ch_extra(in_c, out_c),
        )

    return _detect


def _make_flux_trace_forward(with_txt: bool):
    def _fwd(module, *inputs, attn_fn=None, core_mode=None, core_delta=None):
        idx = 3
        x, timesteps, context = inputs[0], inputs[1], inputs[2]
        y = guidance = None
        if getattr(module, "vec_in_dim", 0):
            y, idx = inputs[idx], idx + 1
        if getattr(module, "guidance_embed", False):
            guidance, idx = inputs[idx], idx + 1
        return dit.flux_traceable_forward(
            module, x, timesteps, context, y=y, guidance=guidance,
            rope_img=inputs[idx], rope_txt=inputs[idx + 1] if with_txt else None,
            attn_fn=attn_fn, core_mode=core_mode, core_delta=core_delta,
        )

    return _fwd


def _flux_runtime_feed(with_txt: bool):
    def _feed(arch, module, feed, h, w, rope_cache, device, extra_conds=None, *, dtype=None):
        ec = extra_conds or {}
        x = feed["sample"]
        if dtype is not None and (x.dtype != dtype or x.device != device):
            x = x.to(device=device, dtype=dtype)
        img_all, rope_img, rope_txt = dit.flux_pack_and_rope(
            module, x, ec.get("ref_latents") or (), feed["encoder_hidden_states"].shape[1], device, rope_cache,
            with_txt=with_txt, ref_method=ec.get("ref_latents_method"),
        )
        feed["sample"], feed["rope_img"] = img_all, rope_img
        if with_txt:
            feed["rope_txt"] = rope_txt

    return _feed


def _flux_extract_call(module, arch, x, timestep, context, y=None, guidance=None, control=None, transformer_options={}, **kwargs):
    if control is not None or not _valid_base_call(x, timestep, context, kwargs, ndim=4, allowed=("ref_latents_method",)):
        return None
    b = x.shape[0]
    if arch.has_guidance and (guidance is None or guidance.numel() not in (1, b)):
        return None
    if arch.adm_channels:
        if y is None:
            y = torch.zeros((b, arch.adm_channels), device=x.device, dtype=x.dtype)
        elif y.ndim != 2 or y.shape[1] < arch.adm_channels or y.shape[0] not in (1, b):
            return None
        elif y.shape[1] > arch.adm_channels:
            y = y[:, : arch.adm_channels]
    extra = {}
    if arch.has_guidance:
        extra["guidance"] = guidance
    if kwargs.get("ref_latents_method") is not None:
        extra["ref_latents_method"] = kwargs["ref_latents_method"]
    return x, timestep, context, y if arch.adm_channels else None, extra or None, transformer_options


def _chroma_engine_extra(arch, profile, module, batch) -> dict:
    return {
        "guidance": [[b] for b in batch],
        "rope_img": _rope6(profile.height, profile.width, _pe_head_dim(module) // 2),
    }


def _chroma_call_extra(s, h, w, ctx_opt, module, *, arch=None, batch: int = 1) -> dict:
    return {"rope_img": (1, h // 2, w // 2, 1, s["rope_img"][0][4], 2)}


def _chroma_trace_inputs(arch, module, act_dtype, dev, side=None):
    rh = _pe_head_dim(module) // 2
    b, h_p, s_txt = (1, side // 2, 256) if side is not None else (2, 4, 6)
    names, tensors, axes, mk, mk_t, _ = _base_trace_inputs(arch, act_dtype, dev, b, (b, arch.in_channels, h_p * 2, h_p * 2), s_txt)
    return _append_trace(names, tensors, axes, (
        ("guidance", mk_t(b, device=dev, dtype=torch.float32), {0: "batch"}),
        ("rope_img", mk(1, h_p, h_p, 1, rh, 2, dtype=torch.float32, device=dev), {1: "patch_h", 2: "patch_w"}),
    ))


def _chroma_runtime_feed(arch, module, feed, h, w, rope_cache, device, extra_conds=None, *, dtype=None):
    feed["rope_img"] = dit.chroma_rope(module, h, w, device, rope_cache)


def _chroma_extract_call(module, arch, x, timestep, context, guidance=None, control=None, transformer_options={}, **kwargs):
    if control is not None or not _valid_base_call(x, timestep, context, kwargs, ndim=4):
        return None
    if guidance is not None and guidance.numel() not in (1, x.shape[0]):
        return None
    return x, timestep, context, None, {"guidance": guidance if guidance is not None else torch.zeros_like(timestep)}, transformer_options


def _detect_lumina2(module, config):
    if getattr(module, "patch_size", config.get("patch_size", 2)) != 2 or not getattr(module, "layers", None) or getattr(module, "clip_text_pooled_proj", None) is not None:
        return None
    in_ch = getattr(module, "in_channels", config.get("in_channels", 16))
    cap_emb = getattr(module, "cap_embedder", None)
    ctx = _linear_in(cap_emb[1] if cap_emb is not None and len(cap_emb) >= 2 else None, config.get("cap_feat_dim", 2304))
    if not (common.is_int(in_ch, 1) and common.is_int(ctx, 1)):
        return None
    return dict(in_channels=int(in_ch), context_dim=int(ctx))


def _lumina2_pad_m(arch, module, s: dict = None):
    if module is not None:
        return getattr(module, "pad_tokens_multiple", None)
    if s is not None:
        padded = any(
            s["rope_cap"][i][1] != s["encoder_hidden_states"][i][1]
            or s["rope_img"][i][1] != (s["sample"][i][-2] // 2) * (s["sample"][i][-1] // 2)
            for i in range(3)
        )
        return 32 if padded else None
    return 32 if getattr(arch, "family", None) == "ZImage" else None


def _head_dim_lumina2(module) -> int:
    return _pe_head_dim(module, attr="rope_embedder", default=128)


def _lumina2_engine_extra(arch, profile, module, batch) -> dict:
    rh, pad_m = _head_dim_lumina2(module) // 2, _lumina2_pad_m(arch, module)
    return {
        "rope_cap": _rope5((dit._pad_mult(t, pad_m) for t in profile.tokens), rh),
        "rope_img": _rope5((dit._pad_mult((h // 16) * (w // 16), pad_m) for h, w in zip(profile.height, profile.width)), rh),
    }


def _lumina2_call_extra(s, h, w, ctx_opt, module, *, arch=None, batch: int = 1) -> dict:
    pad_m = _lumina2_pad_m(arch, module, s)
    return {
        "rope_cap": (1, dit._pad_mult(ctx_opt, pad_m), 1, s["rope_cap"][0][3], 2),
        "rope_img": (1, dit._pad_mult((h // 2) * (w // 2), pad_m), 1, s["rope_img"][0][3], 2),
    }


def _lumina2_trace_inputs(arch, module, act_dtype, dev, side=None):
    rh, pad_m = _head_dim_lumina2(module) // 2, _lumina2_pad_m(arch, module)
    b, h_p, s_txt = (1, side // 2, 256) if side is not None else (2, 4, 6)
    names, tensors, axes, mk, _, _ = _base_trace_inputs(arch, act_dtype, dev, b, (b, arch.in_channels, h_p * 2, h_p * 2), s_txt)
    return _append_trace(names, tensors, axes, (
        ("rope_cap", mk(1, dit._pad_mult(s_txt, pad_m), 1, rh, 2, dtype=torch.float32, device=dev), {1: "cap_pad"}),
        ("rope_img", mk(1, dit._pad_mult(h_p * h_p, pad_m), 1, rh, 2, dtype=torch.float32, device=dev), {1: "img_pad"}),
    ))


def _lumina2_runtime_feed(arch, module, feed, h, w, rope_cache, device, extra_conds=None, *, dtype=None):
    feed["rope_cap"], feed["rope_img"] = dit.lumina2_rope(module, h, w, feed["encoder_hidden_states"].shape[1], device, rope_cache)


def _detect_qwen(module, config):
    if getattr(module, "patch_size", config.get("patch_size", 2)) != 2 or not getattr(module, "transformer_blocks", None) or not (hasattr(module, "norm_out") and hasattr(module, "proj_out")):
        return None
    raw_in, out_ch = getattr(module, "in_channels", 0), getattr(module, "out_channels", 0)
    ctx = _linear_in(getattr(module, "txt_in", None), config.get("joint_attention_dim", 3584))
    if not (common.is_int(raw_in, 4) and raw_in % 4 == 0 and common.is_int(out_ch, 1) and common.is_int(ctx, 1)):
        return None
    in_c = int(raw_in) // 4
    return dict(in_channels=in_c, context_dim=int(ctx), **_out_ch_extra(in_c, int(out_ch)))


def _qwen_runtime_feed(arch, module, feed, h, w, rope_cache, device, extra_conds=None, *, dtype=None):
    ec = extra_conds or {}
    x = feed["sample"]
    if dtype is not None and (x.dtype != dtype or x.device != device):
        x = x.to(device=device, dtype=dtype)
    feed["sample"], feed["rope_img"], feed["rope_txt"] = dit.qwen_pack_and_rope(
        module, x, ec.get("ref_latents") or (), feed["encoder_hidden_states"].shape[1], device, rope_cache, ref_method=ec.get("ref_latents_method"),
    )


def _detect_qwen21(module, config):
    if not getattr(module, "transformer_blocks", None):
        return None
    in_ch = _linear_in(getattr(module, "img_in", None), config.get("in_channels", 64))
    out_ch = getattr(module, "out_channels", config.get("out_channels", in_ch))
    ctx = _linear_in(getattr(getattr(module, "txt_in", None), "in_layer", None), config.get("context_in_dim", 4096))
    if not (common.is_int(in_ch, 1) and common.is_int(out_ch, 1) and common.is_int(ctx, 1)):
        return None
    return dict(in_channels=int(in_ch), context_dim=int(ctx), **_out_ch_extra(int(in_ch), int(out_ch)))


def _qwen21_engine_extra(arch, profile, module, batch) -> dict:
    rh = _pe_head_dim(module) // 2
    max_ref = _max_ref_tokens(profile)
    t_lo, t_opt, t_hi = profile.tokens
    l_hi = t_hi + max_ref
    return {
        "rope_img": _rope6(profile.height, profile.width, rh),
        "rope_txt": _rope5((t_lo, t_opt, l_hi), rh),
        "ref_tokens": [[1, 1, arch.in_channels], [1, 1, arch.in_channels], [batch[2], max_ref, arch.in_channels]],
        "prefix_gather": [[t_lo], [t_opt], [l_hi]],
        "prefix_mask": [[1, 1, t_lo, t_lo], [1, 1, t_opt, t_opt], [1, 1, l_hi, l_hi]],
    }


def _qwen21_call_extra(s, h, w, ctx_opt, module, *, arch=None, batch: int = 1, ref_tokens: int = 0) -> dict:
    l_pref = ctx_opt + int(ref_tokens)
    return {
        "rope_img": (1, h, w, 1, s["rope_img"][0][4], 2),
        "rope_txt": (1, l_pref, 1, s["rope_txt"][0][3], 2),
        "ref_tokens": (1, max(1, int(ref_tokens)), s["ref_tokens"][0][2]),
        "prefix_gather": (l_pref,),
        "prefix_mask": (1, 1, l_pref, l_pref),
    }


def _qwen21_trace_inputs(arch, module, act_dtype, dev, side=None):
    rh = _pe_head_dim(module) // 2
    b, h_lat, s_txt, n_ref = (1, side, 256, 1) if side is not None else (2, 4, 6, 2)
    l_pref = s_txt if side is not None else (s_txt + n_ref)
    names, tensors, axes, mk, _, is_meta = _base_trace_inputs(arch, act_dtype, dev, b, (b, arch.in_channels, h_lat, h_lat), s_txt)
    return _append_trace(names, tensors, axes, (
        ("rope_img", mk(1, h_lat, h_lat, 1, rh, 2, dtype=torch.float32, device=dev), {1: "height", 2: "width"}),
        ("rope_txt", mk(1, l_pref, 1, rh, 2, dtype=torch.float32, device=dev), {1: "prefix_len"}),
        ("ref_tokens", mk(1, n_ref, arch.in_channels, dtype=act_dtype, device=dev), {0: "ref_b", 1: "ref_tokens"}),
        ("prefix_gather", torch.empty(l_pref, dtype=torch.int64, device=dev) if is_meta else torch.arange(l_pref, dtype=torch.int64, device=dev), {0: "prefix_len"}),
        ("prefix_mask", (torch.empty if is_meta else torch.zeros)(1, 1, l_pref, l_pref, dtype=act_dtype, device=dev), {2: "prefix_len", 3: "prefix_len"}),
    ))


def _qwen21_runtime_feed(arch, module, feed, h, w, rope_cache, device, extra_conds=None, *, dtype=None):
    ec = extra_conds or {}
    out = dit.qwen21_edit_inputs(
        module, h, w, feed["encoder_hidden_states"].shape[1], ec.get("ref_latents") or (), ec.get("image_slots"),
        arch.in_channels, dtype or feed["sample"].dtype, device, rope_cache,
    )
    if out["ref_tokens"].shape[0] > 1:
        out["ref_tokens"] = dit.match_batch(out["ref_tokens"], feed["sample"].shape[0])
    feed.update(out)


def _detect_krea2(module, config):
    if getattr(module, "patch", config.get("patch", 2)) != 2 or not getattr(module, "blocks", None) or not hasattr(module, "txtfusion"):
        return None
    in_ch = getattr(module, "channels", config.get("channels", 16))
    ctx = getattr(module, "txtdim", config.get("txtdim", 2560))
    txt_layers = getattr(module, "txtlayers", config.get("txtlayers", 12))
    if not (common.is_int(in_ch, 1) and common.is_int(ctx, 1) and common.is_int(txt_layers, 1)):
        return None
    return dict(in_channels=int(in_ch), context_dim=int(ctx), context_extra=(int(txt_layers),))


def _krea2_runtime_feed(arch, module, feed, h, w, rope_cache, device, extra_conds=None, *, dtype=None):
    refs = (extra_conds or {}).get("ref_latents") or ()
    x = feed["sample"]
    if dtype is not None and (x.dtype != dtype or x.device != device):
        x = x.to(device=device, dtype=dtype)
    feed["sample"], feed["rope_img"] = dit.krea2_pack_and_rope(module, x, refs, device, rope_cache)


def _detect_pid(module, config):
    if not (hasattr(module, "lq_proj") and getattr(module, "patch_blocks", None) and getattr(module, "pixel_blocks", None) and hasattr(module, "pixel_embedder")):
        return None
    in_ch = getattr(module, "in_channels", config.get("in_channels", 3))
    out_ch = getattr(module, "out_channels", config.get("out_channels", in_ch))
    ps = getattr(module, "patch_size", config.get("patch_size", 16))
    ctx = _linear_in(getattr(getattr(module, "y_embedder", None), "proj", None), config.get("txt_embed_dim", 2304))
    if not (common.is_int(in_ch, 1) and common.is_int(out_ch, 1) and common.is_int(ps, 1) and common.is_int(ctx, 1)):
        return None
    return dict(in_channels=int(in_ch), context_dim=int(ctx), multiple=int(ps), **_out_ch_extra(int(in_ch), int(out_ch)))


def _pid_patch_size(module, arch=None) -> int:
    return int(getattr(module, "patch_size", None) or (arch.multiple if arch is not None else 16))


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
    ps = _pid_patch_size(module, arch)
    hs, ws = [h // ps for h in profile.height], [w // ps for w in profile.width]
    ls = [hi * wi for hi, wi in zip(hs, ws)]
    rh_p, rh_pit, half_pix, lq_ch = _head_dim_pid(module) // 2, _pit_head_dim_pid(module) // 2, _pid_pixel_dim(module) // 2, _pid_lq_in_ch(module)
    txt_max = int(getattr(module, "txt_max_length", 300) or 300)
    return {
        "lq_aligned": [[b, lq_ch, h_s, w_s] for b, h_s, w_s in zip(batch, hs, ws)],
        "degrade_sigma": [[b] for b in batch],
        "rope_patch": _rope5(ls, rh_p),
        "rope_pit": _rope5(ls, rh_pit),
        "rope_txt": _rope5((min(t, txt_max) for t in profile.tokens), rh_p),
        "pix_pos_w": [[1, 1, w, half_pix] for w in profile.width],
        "pix_pos_h": [[1, h, 1, half_pix] for h in profile.height],
    }


def _pid_call_extra(s, h, w, ctx_opt, module, *, arch=None, batch: int = 1) -> dict:
    ps = _pid_patch_size(module, arch)
    hs, ws = h // ps, w // ps
    l = hs * ws
    return {
        "lq_aligned": (batch, s["lq_aligned"][0][1], hs, ws),
        "degrade_sigma": (batch,),
        "rope_patch": (1, l, 1, s["rope_patch"][0][3], 2),
        "rope_pit": (1, l, 1, s["rope_pit"][0][3], 2),
        "rope_txt": (1, ctx_opt, 1, s["rope_txt"][0][3], 2),
        "pix_pos_w": (1, 1, w, s["pix_pos_w"][0][3]),
        "pix_pos_h": (1, h, 1, s["pix_pos_h"][0][3]),
    }


def _pid_trace_inputs(arch, module, act_dtype, dev, side=None):
    ps = _pid_patch_size(module, arch)
    b, h, w = (1, side, side) if side is not None else (2, ps * 4, ps * 5)
    hs, ws = h // ps, w // ps
    l_img = hs * ws
    txt_max = int(getattr(module, "txt_max_length", 300) or 300)
    l_txt = min(128 if side is not None else 8, txt_max)
    rh_p, rh_pit, half_pix, lq_ch = _head_dim_pid(module) // 2, _pit_head_dim_pid(module) // 2, _pid_pixel_dim(module) // 2, _pid_lq_in_ch(module)
    names, tensors, axes, mk, mk_t, _ = _base_trace_inputs(arch, act_dtype, dev, b, (b, arch.in_channels, h, w), l_txt)
    return _append_trace(names, tensors, axes, (
        ("lq_aligned", mk(b, lq_ch, hs, ws, dtype=act_dtype, device=dev), {0: "batch", 2: "patch_h", 3: "patch_w"}),
        ("degrade_sigma", mk_t(b, device=dev, dtype=torch.float32), {0: "batch"}),
        ("rope_patch", mk(1, l_img, 1, rh_p, 2, dtype=torch.float32, device=dev), {1: "img_tokens"}),
        ("rope_pit", mk(1, l_img, 1, rh_pit, 2, dtype=torch.float32, device=dev), {1: "img_tokens"}),
        ("rope_txt", mk(1, l_txt, 1, rh_p, 2, dtype=torch.float32, device=dev), {1: "context"}),
        ("pix_pos_w", mk(1, 1, w, half_pix, dtype=act_dtype, device=dev), {2: "width"}),
        ("pix_pos_h", mk(1, h, 1, half_pix, dtype=act_dtype, device=dev), {1: "height"}),
    ))


def _pid_runtime_feed(arch, module, feed, h, w, rope_cache, device, extra_conds=None, *, dtype=None):
    x = feed["sample"]
    b, dt = x.shape[0], dtype or x.dtype
    ps = _pid_patch_size(module, arch)
    hs, ws = h // ps, w // ps
    l_txt = int(feed["encoder_hidden_states"].shape[1])
    ec = extra_conds or {}
    lq, ds = ec.get("lq_latent"), ec.get("degrade_sigma")
    if lq is not None and ds is not None:
        if isinstance(ds, torch.Tensor):
            lq_base, ds_base = dit._cached_tensors(
                rope_cache, "pid_lq", (lq, ds), (id(module.lq_proj), hs, ws, str(dt), str(device)),
                lambda: (dit.pid_align_lq(module.lq_proj, lq.to(device=device, dtype=dt), hs, ws).contiguous(), ds.to(device=device, dtype=torch.float32).reshape(-1).contiguous()),
            )
        else:
            lq_base, ds_base = dit._cached_tensors(
                rope_cache, "pid_lq", (lq,), (id(module.lq_proj), hs, ws, float(ds), str(dt), str(device)),
                lambda: (dit.pid_align_lq(module.lq_proj, lq.to(device=device, dtype=dt), hs, ws).contiguous(), torch.tensor([float(ds)], device=device, dtype=torch.float32)),
            )
        lq_al = dit.match_batch(lq_base, b)
        ds_t = dit.match_batch(ds_base, b)
    else:
        gen = torch.Generator(device=device).manual_seed(0)
        lq_al = torch.randn((b, _pid_lq_in_ch(module), hs, ws), generator=gen, device=device, dtype=dt)
        ds_t = torch.full((b,), 0.5, device=device, dtype=torch.float32)
    r_patch, r_pit, r_txt = dit.pid_ropes(module, hs, ws, l_txt, device, rope_cache)
    pix_w, pix_h = dit.pid_pixel_pos(module, h, w, dt, device, rope_cache)
    feed.update(lq_aligned=lq_al, degrade_sigma=ds_t, rope_patch=r_patch, rope_pit=r_pit, rope_txt=r_txt, pix_pos_w=pix_w, pix_pos_h=pix_h)


def _pid_extract_call(module, arch, x, timesteps, context=None, attention_mask=None, transformer_options={}, **kwargs):
    if attention_mask is not None or (transformer_options or {}).get("rope_options") or not _valid_base_call(x, timesteps, context, kwargs, ndim=4) or context.ndim != 3:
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
            bcv_corrector=True,
            preset_name="Anima",
            preset_tokens=(1, 512, 1024),
            quant_prefixes=("blocks.",),
            int8_skip_substrings=("mlp.layer2",),
            fp4_fp8_fallback_suffixes=(".v_proj.weight",),
            calib_shape=(16, 16, 16, 0.25),
            extra_input_ranks={"rope": 5},
            edit_mode="flat_tokens",
            detect=_detect_anima,
            trace_forward=dit.anima_traceable_forward,
            runtime_extra_feed=_anima_runtime_feed,
            extract_call=_make_extract_call(5, pos_names=("padding_mask",)),
            **_flat_ops(ps=2, head_dim_fn=_head_dim_anima, rope_name="rope", unpack_fn=dit.anima_unpack, ps_attr="patch_spatial", default_s_txt=512, tiny_s_txt=8),
        ),
        DitSpec(
            kind="moss_image",
            cls_path=("backend.nn.moss_image", "MOSSImage"),
            families={"MOSSImage": "MOSS-Image"},
            downscale=16,
            latent_ndim=4,
            patch_spatial=1,
            preset_name="MOSS-Image",
            preset_portrait=(896, 1152),
            quant_prefixes=("layers.", "text_embedder.blocks."),
            int8_skip_substrings=("ffn_down",),
            fp4_fp8_fallback_suffixes=(".proj.v.weight",),
            sibling_groups=(("proj", ("q", "k", "v")), ("*", ("ffn_up", "ffn_gate"))),
            calib_shape=(8, 8, 32, 2.0),
            extra_input_ranks={"rope_img": 6, "rope_txt": 5, "skip": 1, "ref_kv": 5},
            skip_blocks=("dit", "single_block"),
            edit_mode="ref_kv",
            detect=_detect_moss,
            engine_extra_shapes=_moss_engine_extra,
            call_extra_shapes=_moss_call_extra,
            trace_inputs=_moss_trace_inputs,
            trace_forward=dit.moss_traceable_forward,
            runtime_extra_feed=_moss_runtime_feed,
            extract_call=_make_extract_call(4, t_name="timestep", pos_names=("transformer_options",)),
        ),
        DitSpec(
            kind="flux",
            cls_path=("backend.nn.flux", "IntegratedFluxTransformer2DModel"),
            families={"Flux": "Flux.1", "FluxSchnell": "Flux.1 Schnell"},
            downscale=8,
            latent_ndim=4,
            patch_spatial=2,
            preset_name="Flux.1",
            quant_prefixes=("double_blocks.", "single_blocks."),
            int8_skip_substrings=("img_mlp.2", "txt_mlp.2", "down_proj", "linear2"),
            sibling_groups=(("*", ("gate_proj", "up_proj")),),
            calib_shape=(16, 16, 16, 1.0),
            extra_input_ranks={"y": 2, "guidance": 1, "rope_img": 5},
            edit_mode="flat_tokens",
            detect=_make_detect_flux(2, 4096, check_flux1=True),
            trace_forward=_make_flux_trace_forward(with_txt=False),
            runtime_extra_feed=_flux_runtime_feed(with_txt=False),
            extract_call=_flux_extract_call,
            **_flat_ops(ps=2, head_dim_fn=_pe_head_dim, rope_name="rope_img", unpack_fn=dit.unpack_flat_2d, with_txt=False),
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
            quant_prefixes=("double_blocks.", "single_blocks."),
            int8_skip_substrings=("img_mlp.2", "txt_mlp.2", "down_proj", "linear2"),
            sibling_groups=(("*", ("gate_proj", "up_proj")),),
            calib_shape=(8, 8, 32, 1.0),
            extra_input_ranks={"y": 2, "guidance": 1, "rope_img": 5, "rope_txt": 5},
            edit_mode="flat_tokens",
            detect=_make_detect_flux(1, 7680),
            trace_forward=_make_flux_trace_forward(with_txt=True),
            runtime_extra_feed=_flux_runtime_feed(with_txt=True),
            extract_call=_flux_extract_call,
            **_flat_ops(ps=1, head_dim_fn=_pe_head_dim, rope_name="rope_img", unpack_fn=dit.unpack_flat_2d, with_txt=True),
        ),
        DitSpec(
            kind="chroma",
            cls_path=("backend.nn.chroma", "IntegratedChromaTransformer2DModel"),
            families={"Chroma": "Chroma"},
            downscale=8,
            latent_ndim=4,
            patch_spatial=2,
            preset_name="Chroma",
            quant_prefixes=("double_blocks.", "single_blocks."),
            int8_skip_substrings=("img_mlp.2", "txt_mlp.2", "linear2"),
            calib_shape=(16, 16, 16, 1.0),
            extra_input_ranks={"guidance": 1, "rope_img": 6},
            detect=_make_detect_flux(2, 4096, is_chroma=True),
            engine_extra_shapes=_chroma_engine_extra,
            call_extra_shapes=_chroma_call_extra,
            trace_inputs=_chroma_trace_inputs,
            trace_forward=dit.chroma_traceable_forward,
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
            quant_prefixes=("layers.", "noise_refiner.", "context_refiner."),
            int8_skip_substrings=("feed_forward.w2",),
            sibling_groups=(("feed_forward", ("w1", "w3")),),
            calib_shape=(16, 16, 32, 1.0),
            extra_input_ranks={"rope_cap": 5, "rope_img": 5},
            detect=_detect_lumina2,
            engine_extra_shapes=_lumina2_engine_extra,
            call_extra_shapes=_lumina2_call_extra,
            trace_inputs=_lumina2_trace_inputs,
            trace_forward=dit.lumina2_traceable_forward,
            runtime_extra_feed=_lumina2_runtime_feed,
            extract_call=_make_extract_call(4, pos_names=("num_tokens", "attention_mask", "transformer_options"), ignore=("num_tokens",)),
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
            quant_prefixes=("transformer_blocks.",),
            int8_skip_substrings=("mlp.net.2",),
            fp4_fp8_fallback_suffixes=(".to_v.weight", ".add_v_proj.weight"),
            sibling_groups=(("attn", ("add_q_proj", "add_k_proj", "add_v_proj")),),
            calib_shape=(16, 16, 16, 1.0),
            extra_input_ranks={"rope_img": 5, "rope_txt": 5},
            edit_mode="flat_tokens",
            detect=_detect_qwen,
            trace_forward=dit.qwen_traceable_forward,
            runtime_extra_feed=_qwen_runtime_feed,
            extract_call=_make_extract_call(5, pos_names=("attention_mask", "guidance", "transformer_options", "control"), extra_keys=("ref_latents_method",)),
            **_flat_ops(ps=2, head_dim_fn=_pe_head_dim, rope_name="rope_img", unpack_fn=lambda *a: dit.unpack_flat_2d(*a, unsqueeze_t=True), with_txt=True),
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
            quant_prefixes=("transformer_blocks.",),
            int8_skip_substrings=("img_mlp.out",),
            fp4_fp8_fallback_suffixes=(".to_v.weight",),
            sibling_groups=(("img_mlp", ("proj", "gate_layer")),),
            calib_shape=(8, 8, 32, 1.0),
            extra_input_ranks={"rope_img": 6, "rope_txt": 5, "ref_tokens": 3, "prefix_gather": 1, "prefix_mask": 4},
            edit_mode="prefix_gather",
            detect=_detect_qwen21,
            engine_extra_shapes=_qwen21_engine_extra,
            call_extra_shapes=_qwen21_call_extra,
            trace_inputs=_qwen21_trace_inputs,
            trace_forward=dit.qwen21_traceable_forward,
            runtime_extra_feed=_qwen21_runtime_feed,
            extract_call=_make_extract_call(4, pos_names=("ref_latents", "image_slots", "transformer_options"), extra_keys=("ref_latents", "image_slots")),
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
            quant_prefixes=("blocks.", "txtfusion.layerwise_blocks.", "txtfusion.refiner_blocks."),
            int8_skip_substrings=("mlp.down",),
            fp4_fp8_fallback_suffixes=(".wv.weight",),
            sibling_groups=(("attn", ("wq", "wk", "wv", "gate")), ("mlp", ("gate", "up"))),
            calib_shape=(16, 16, 16, 1.0),
            extra_input_ranks={"rope_img": 5},
            edit_mode="flat_tokens",
            detect=_detect_krea2,
            trace_forward=dit.krea2_traceable_forward,
            runtime_extra_feed=_krea2_runtime_feed,
            extract_call=_make_extract_call(5, ctx_ndim=4, pos_names=("attention_mask", "transformer_options")),
            **_flat_ops(ps=2, head_dim_fn=_pe_head_dim, rope_name="rope_img", unpack_fn=lambda *a: dit.unpack_flat_2d(*a, unsqueeze_t=True, trailing=True), ps_attr="patch"),
        ),
        DitSpec(
            kind="pid",
            cls_path=("backend.nn.pixeldit.pid", "PidNet"),
            families={"PiD": "PixelDiT"},
            downscale=1,
            latent_ndim=4,
            patch_spatial=16,
            preset_name="PixelDiT",
            preset_portrait=(1024, 1536),
            preset_tokens=(1, 128, 300),
            quant_prefixes=("patch_blocks.", "pixel_blocks."),
            int8_skip_substrings=("mlp_x.w2", "mlp_y.w2", "mlp.fc2", "expand_from_attn"),
            sibling_groups=(("*", ("w1", "w3")),),
            calib_shape=(256, 256, 32, 1.0),
            extra_input_ranks={"lq_aligned": 4, "degrade_sigma": 1, "rope_patch": 5, "rope_pit": 5, "rope_txt": 5, "pix_pos_w": 4, "pix_pos_h": 4},
            allow_replicate_conv=True,
            max_tokens=300,
            detect=_detect_pid,
            engine_extra_shapes=_pid_engine_extra,
            call_extra_shapes=_pid_call_extra,
            trace_inputs=_pid_trace_inputs,
            trace_forward=dit.pid_traceable_forward,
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
        return {"ref_tokens": sum(int(ref.shape[-2]) * int(ref.shape[-1]) for ref in refs)}
    return {}


def out_channels(module, arch) -> int:
    return arch.out_channels or arch.in_channels


def supports_core_split(kind: str, module) -> bool:
    if module is None or kind == "pid":
        return False
    if kind in ("anima", "krea2"):
        blocks = getattr(module, "blocks", None)
        return bool(blocks) and dit.core_bounds(len(blocks)) is not None
    if kind == "moss_image":
        layers = getattr(module, "layers", None)
        return bool(layers) and dit.core_bounds(len(layers)) is not None
    if kind == "lumina2":
        layers = getattr(module, "layers", None)
        return bool(layers) and dit.core_bounds(len(layers), k1=1) is not None
    if kind in ("qwen", "qwen21"):
        blocks = getattr(module, "transformer_blocks", None)
        return bool(blocks) and dit.core_bounds(len(blocks)) is not None
    if kind in ("flux", "flux2", "chroma"):
        d = getattr(module, "double_blocks", None)
        s = getattr(module, "single_blocks", None)
        if not (d and s):
            return False
        if kind == "chroma":
            skip_d = set(getattr(module, "skip_mmdit", ()) or ())
            skip_s = set(getattr(module, "skip_dit", ()) or ())
            nd = sum(1 for i in range(len(d)) if i not in skip_d)
            ns = sum(1 for i in range(len(s)) if i not in skip_s)
        else:
            nd, ns = len(d), len(s)
        return nd >= 2 and ns >= 4 and (nd + ns) >= 12
    return False


def _core_tokens(kind: str, shapes: dict) -> int:
    s = shapes["sample"]
    if kind == "anima":
        return int(s[1])
    if kind == "moss_image":
        return int(s[2]) * int(s[3]) + int(shapes["encoder_hidden_states"][1])
    if kind in ("flux", "flux2", "qwen", "krea2"):
        return int(shapes["encoder_hidden_states"][1]) + int(s[1])
    if kind == "chroma":
        r = shapes["rope_img"]
        return int(shapes["encoder_hidden_states"][1]) + int(r[1]) * int(r[2])
    if kind == "lumina2":
        return int(shapes["rope_cap"][1]) + int(shapes["rope_img"][1])
    if kind == "qwen21":
        return int(shapes["rope_txt"][1]) + int(s[2]) * int(s[3])
    return 0


def dit_shallow_shapes(kind: str, unet_shapes: dict, hidden_dim: int) -> dict:
    s = unet_shapes["sample"]
    lens = [_core_tokens(kind, {k: v[i] for k, v in unet_shapes.items()}) for i in range(3)]
    if not all(lens):
        raise ValueError(f"Unsupported split-depth DiT kind {kind!r}")
    return {**unet_shapes, "core_delta": [[s[i][0], lens[i], int(hidden_dim)] for i in range(3)]}


def dit_core_tokens(kind: str, feed: dict) -> int:
    return _core_tokens(kind, {k: v.shape for k, v in feed.items()})

