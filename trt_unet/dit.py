# Traceable ONNX forward wrappers, exact pure-PyTorch FP32 norm/RoPE/activation ops, and cached runtime RoPE helpers
# for Forge Neo DiT architectures (Anima, MOSS-Image, Flux.1, Flux.2, Chroma, Lumina2/Z-Image, Qwen-Image, Qwen2.1, Krea 2).
import math

import torch
import torch.nn.functional as F

_FP32_EPS = float(torch.finfo(torch.float32).eps)


def _clamp_fp16(y: torch.Tensor) -> torch.Tensor:
    # Clamp finite/Inf values beyond FP16 range without masking NaN (CUDA fminf(NaN, 65504) would hide NaN as 65504).
    return torch.where(y.abs() > 65504.0, torch.sign(y) * 65504.0, y)


def _to_dtype(y: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if y.dtype == dtype:
        return y
    if dtype == torch.float16:
        y = _clamp_fp16(y)
    return y.to(dtype)


def _norm_eps(norm, default: float = _FP32_EPS) -> float:
    eps = getattr(norm, "eps", None)
    return float(eps) if eps is not None else default


def _rms_norm_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, out_dtype: torch.dtype = None, *, add_one: bool = False) -> torch.Tensor:
    y = x.float()
    y = y * torch.rsqrt((y * y).mean(dim=-1, keepdim=True) + (eps if eps is not None else _FP32_EPS))
    if weight is not None:
        w = weight.float()
        y = y * (w + 1.0 if add_one else w)
    return _to_dtype(y, x.dtype if out_dtype is None else out_dtype)


def _layer_norm_no_affine_fp32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    y = x.float()
    diff = y - y.mean(dim=-1, keepdim=True)
    return diff * torch.rsqrt((diff * diff).mean(dim=-1, keepdim=True) + eps)


def _adaln_layer_norm_fp32(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor = None,
    eps: float = 1e-6,
    out_dtype: torch.dtype = None,
) -> torch.Tensor:
    y = _layer_norm_no_affine_fp32(x, eps) * (1.0 + scale.float())
    if shift is not None:
        y = y + shift.float()
    return _to_dtype(y, x.dtype if out_dtype is None else out_dtype)


def _modulated_rms_norm_fp32(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor = None,
    eps: float = 1e-6,
    out_dtype: torch.dtype = None,
    *,
    add_one: bool = False,
    scale_is_plus_one: bool = False,
) -> torch.Tensor:
    # Matches moss_image.modulated_rms_norm and krea.RMSNorm.modulated:
    # rms_norm(x) * (eff_weight * (1 + scale)) + shift.
    y = x.float()
    y = y * torch.rsqrt((y * y).mean(dim=-1, keepdim=True) + (eps if eps is not None else _FP32_EPS))
    w = weight.float()
    if add_one:
        w = w + 1.0
    sc = (scale if scale.dtype == torch.float32 else scale.float()) if scale_is_plus_one else (1.0 + scale.float())
    y = y * (w * sc)
    if shift is not None:
        y = y + (shift if shift.dtype == torch.float32 else shift.float())
    return _to_dtype(y, x.dtype if out_dtype is None else out_dtype)


def _rope_pair(rope_cs):
    if rope_cs is None:
        return None
    return rope_cs if isinstance(rope_cs, tuple) else (rope_cs[..., 0], rope_cs[..., 1])


def _apply_rope_split_half(x: torch.Tensor, rope_cs, out_dtype: torch.dtype = None) -> torch.Tensor:
    # Matches comfy_kitchen.backends.eager.rope.apply_rope_split_half1:
    # x: (B, L, H, D), rope_cs: (1, L, 1, D//2, 2) FP32 or pre-unbound (cos, sin) pair.
    target = x.dtype if out_dtype is None else out_dtype
    xf = x if x.dtype == torch.float32 else x.float()
    half = xf.shape[-1] // 2
    x1 = xf[..., :half]
    x2 = xf[..., half:]
    cos, sin = _rope_pair(rope_cs)
    out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return _to_dtype(out, target)


def _apply_rope_interleaved(x: torch.Tensor, rope_cs, out_dtype: torch.dtype = None) -> torch.Tensor:
    # Matches comfy_kitchen.apply_rope and qwen.apply_rotary_emb on EmbedND matrices:
    # x: (B, L, H, D), rope_cs: (1, L, 1, D//2, 2) FP32 or pre-unbound (cos, sin) pair.
    target = x.dtype if out_dtype is None else out_dtype
    xf = x if x.dtype == torch.float32 else x.float()
    b, l, h, d = xf.shape
    pairs = xf.reshape(b, l, h, d // 2, 2)
    x0, x1 = pairs[..., 0], pairs[..., 1]
    cos, sin = _rope_pair(rope_cs)
    out = torch.stack([x0 * cos - x1 * sin, x1 * cos + x0 * sin], dim=-1).reshape(b, l, h, d)
    return _to_dtype(out, target)


def _gqa_repeat(t: torch.Tensor, n_rep: int) -> torch.Tensor:
    # t: (B, L, H_kv, D) -> (B, L, H_kv * n_rep, D)
    if n_rep <= 1:
        return t
    b, l, h_kv, d = t.shape
    return t.unsqueeze(3).expand(b, l, h_kv, n_rep, d).reshape(b, l, h_kv * n_rep, d)


def _situ_fp32(hidden: torch.Tensor, gate: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    # Matches operations_mixed_precision._situ_eager and moss_image.situ:
    # (4.0 * tanh(gate / 4.0) * sigmoid(gate)) * (25.0 * tanh(hidden / 25.0)).
    h = hidden.float()
    g = gate.float()
    out = (4.0 * torch.tanh(g * 0.25) * torch.sigmoid(g)) * (25.0 * torch.tanh(h * 0.04))
    return _to_dtype(out, out_dtype)


def _attn_bhsd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_fn=None, *, mask=None, is_causal: bool = False) -> torch.Tensor:
    # q, k, v: (B, H, L, D) -> returns (B, L, H * D).
    b, h, _, d = q.shape
    if attn_fn is not None:
        if v.dtype == torch.float16:
            # TensorRT 11's FP16 FlashAttention (_gemm_mha_v2) overflows its unnormalized FP16 P@V accumulator on long
            # DiT sequences (L>=4096) when |v| is large, and algebraically hoists static V scales past MHA.
            # Per-head dynamic amax scaling keeps |v_s| <= 2.0 inside _gemm_mha_v2 (0 NaN/Inf, fast MHA, ~64 MB ws).
            v_scale = (v.float().abs().amax(dim=(-2, -1), keepdim=True) * 0.5).clamp_min(1.0)
            v_scaled = (v.float() / v_scale).to(v.dtype)
            out = attn_fn(q, k, v_scaled, h, mask=mask, skip_reshape=True, skip_output_reshape=True)
            out = _to_dtype(out.float() * v_scale, v.dtype)
            return out.transpose(1, 2).reshape(b, -1, h * d)
        return attn_fn(q, k, v, h, mask=mask, skip_reshape=True)
    if is_causal and mask is None:
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    else:
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return out.transpose(1, 2).reshape(b, -1, h * d)


def _sinusoidal_emb(t_scaled: torch.Tensor, half_dim: int) -> torch.Tensor:
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half_dim, dtype=torch.float32, device=t_scaled.device) / float(half_dim))
    args = t_scaled[:, None] * freqs[None, :]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def _qk_attn(q, k, v, b, n_heads, head_dim, q_norm, k_norm, compute_dtype, rope_cs=None, attn_fn=None, ref_kv=None) -> torch.Tensor:
    norm_dt = torch.float32 if rope_cs is not None else compute_dtype
    q = _rms_norm_fp32(q.reshape(b, -1, n_heads, head_dim), q_norm.weight, _norm_eps(q_norm, 1e-6), out_dtype=norm_dt)
    k = _rms_norm_fp32(k.reshape(b, -1, n_heads, head_dim), k_norm.weight, _norm_eps(k_norm, 1e-6), out_dtype=norm_dt)
    if rope_cs is not None:
        q = _apply_rope_split_half(q, rope_cs, out_dtype=compute_dtype)
        k = _apply_rope_split_half(k, rope_cs, out_dtype=compute_dtype)
    v = v.reshape(b, -1, n_heads, head_dim)
    if ref_kv is not None:
        rk, rv = ref_kv
        rk = rk.reshape(rk.shape[0], -1, n_heads, head_dim).expand(b, -1, n_heads, head_dim)
        rv = rv.reshape(rv.shape[0], -1, n_heads, head_dim).expand(b, -1, n_heads, head_dim)
        k = torch.cat((k, rk), dim=1)
        v = torch.cat((v, rv), dim=1)
    return _attn_bhsd(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_fn)


# ---------------------------------------------------------------------------
# Anima
# ---------------------------------------------------------------------------

def _anima_adaln(mod, t_emb: torch.Tensor, t_silu: torch.Tensor) -> torch.Tensor:
    if isinstance(mod, torch.nn.Sequential) and len(mod) >= 2 and isinstance(mod[0], torch.nn.SiLU):
        y = t_silu
        for layer in mod[1:]:
            y = layer(y)
        return y
    return mod(t_emb)


def _anima_block(block, x_res: torch.Tensor, t_emb: torch.Tensor, t_silu: torch.Tensor, adaln_lora: torch.Tensor, context: torch.Tensor, rope_seq: torch.Tensor, compute_dtype: torch.dtype, attn_fn=None) -> torch.Tensor:
    b, res_dtype = x_res.shape[0], x_res.dtype
    shift_sa, scale_sa, gate_sa = (_anima_adaln(block.adaln_modulation_self_attn, t_emb, t_silu) + adaln_lora).chunk(3, dim=-1)
    shift_ca, scale_ca, gate_ca = (_anima_adaln(block.adaln_modulation_cross_attn, t_emb, t_silu) + adaln_lora).chunk(3, dim=-1)
    shift_ml, scale_ml, gate_ml = (_anima_adaln(block.adaln_modulation_mlp, t_emb, t_silu) + adaln_lora).chunk(3, dim=-1)

    sa = block.self_attn
    h = _adaln_layer_norm_fp32(x_res, scale_sa, shift_sa, 1e-6, compute_dtype)
    res_sa = sa.output_proj(_qk_attn(sa.q_proj(h), sa.k_proj(h), sa.v_proj(h), b, sa.n_heads, sa.head_dim, sa.q_norm, sa.k_norm, compute_dtype, rope_seq, attn_fn))
    x_res = x_res + gate_sa.to(res_dtype) * res_sa.to(res_dtype)

    ca = block.cross_attn
    h = _adaln_layer_norm_fp32(x_res, scale_ca, shift_ca, 1e-6, compute_dtype)
    res_ca = ca.output_proj(_qk_attn(ca.q_proj(h), ca.k_proj(context), ca.v_proj(context), b, ca.n_heads, ca.head_dim, ca.q_norm, ca.k_norm, compute_dtype, attn_fn=attn_fn))
    x_res = x_res + gate_ca.to(res_dtype) * res_ca.to(res_dtype)

    h = _adaln_layer_norm_fp32(x_res, scale_ml, shift_ml, 1e-6, compute_dtype)
    return x_res + gate_ml.to(res_dtype) * block.mlp(h).to(res_dtype)


def anima_traceable_forward(
    module,
    x: torch.Tensor,
    timesteps: torch.Tensor,
    context: torch.Tensor,
    rope: torch.Tensor,
    *,
    fp32_residual: bool = False,
    attn_fn=None,
):
    b = x.shape[0]
    compute_dtype = x.dtype
    ps, pt = module.patch_spatial, module.patch_temporal
    pad_c = module.x_embedder.dim - module.in_channels * ps * ps * pt
    x_in = F.pad(x, (0, pad_c)) if pad_c > 0 else x
    x_seq = module.x_embedder.proj[1](x_in)

    t_sin = _sinusoidal_emb(timesteps.reshape(-1).float(), module.t_embedder[0].num_channels // 2).reshape(b, 1, -1).to(compute_dtype)
    t_emb, adaln_lora = module.t_embedder[1](t_sin)
    t_emb = _rms_norm_fp32(t_emb, module.t_embedding_norm.weight, _norm_eps(module.t_embedding_norm, 1e-6), out_dtype=compute_dtype)
    t_silu = F.silu(t_emb)
    rope_seq = _rope_pair(rope)

    x_res = x_seq.float() if (fp32_residual or compute_dtype == torch.float16) else x_seq
    for block in module.blocks:
        x_res = _anima_block(block, x_res, t_emb, t_silu, adaln_lora, context, rope_seq, compute_dtype, attn_fn=attn_fn)

    fl = module.final_layer
    shift_f, scale_f = (_anima_adaln(fl.adaln_modulation, t_emb, t_silu) + adaln_lora[:, :, : 2 * fl.hidden_size]).chunk(2, dim=-1)
    return fl.linear(_adaln_layer_norm_fp32(x_res, scale_f, shift_f, 1e-6, compute_dtype))


# ---------------------------------------------------------------------------
# MOSS-Image
# ---------------------------------------------------------------------------

def _moss_block(block, x_res: torch.Tensor, mod_f: tuple, rope_all, head_dim: int, compute_dtype: torch.dtype, attn_fn=None, ref_kv=None) -> torch.Tensor:
    b, res_dtype = x_res.shape[0], x_res.dtype
    y = _modulated_rms_norm_fp32(x_res, block.norm1.weight, mod_f[1], mod_f[0], _norm_eps(block.norm1, 1e-6), compute_dtype, scale_is_plus_one=True)
    q, k, v = block.proj["qkv"](y).chunk(3, dim=-1) if block.fused_qkv else (block.proj["q"](y), block.proj["k"](y), block.proj["v"](y))
    attn_out = _qk_attn(q, k, v, b, block.num_heads, head_dim, block.q_norm, block.k_norm, compute_dtype, rope_all, attn_fn, ref_kv=ref_kv)
    x_res = x_res + block.proj["o"](attn_out).to(res_dtype) * mod_f[2]

    y2 = _modulated_rms_norm_fp32(x_res, block.norm2.weight, mod_f[4], mod_f[3], _norm_eps(block.norm2, 1e-6), compute_dtype, scale_is_plus_one=True)
    hidden, gate = block.proj["ffn_up_gate"](y2).chunk(2, dim=-1)
    return x_res + block.proj["ffn_down"](_situ_fp32(hidden, gate, compute_dtype)).to(res_dtype) * mod_f[5]


def moss_traceable_forward(
    module,
    x: torch.Tensor,
    timesteps: torch.Tensor,
    context: torch.Tensor,
    rope_img: torch.Tensor,
    rope_txt: torch.Tensor,
    skip: torch.Tensor = None,
    ref_kv: torch.Tensor = None,
    *,
    fp32_residual: bool = False,
    attn_fn=None,
):
    b, c, h, w = x.shape
    compute_dtype = x.dtype
    res_dtype = torch.float32 if (fp32_residual or compute_dtype == torch.float16) else compute_dtype

    vec = module.time_embedding(_sinusoidal_emb(1000.0 * timesteps.reshape(-1).float(), 128).to(compute_dtype))
    mod = module.shared_block_modulation(vec).reshape(b, 6, 1, -1).unbind(1)
    mod_f = (mod[0].float(), 1.0 + mod[1].float(), mod[2].to(res_dtype), mod[3].float(), 1.0 + mod[4].float(), mod[5].to(res_dtype))
    head_shift, head_scale = module.video_head_modulation(vec).reshape(b, 2, 1, -1).unbind(1)

    head_dim = rope_img.shape[-2] * 2
    rope_txt_pair = _rope_pair(rope_txt)
    txt_res = module.text_embedder.proj(context).to(res_dtype)
    for tb in module.text_embedder.blocks:
        h1 = _rms_norm_fp32(txt_res, tb.norm1.weight, _norm_eps(tb.norm1, 1e-6), out_dtype=compute_dtype)
        q, k, v = tb.qkv(h1).chunk(3, dim=-1)
        txt_res = txt_res + tb.proj(_qk_attn(q, k, v, b, tb.num_heads, head_dim, tb.q_norm, tb.k_norm, compute_dtype, rope_txt_pair, attn_fn)).to(res_dtype)
        h2 = _rms_norm_fp32(txt_res, tb.norm2.weight, _norm_eps(tb.norm2, 1e-6), out_dtype=compute_dtype)
        txt_res = txt_res + tb.ffn_down(_situ_fp32(tb.ffn_up(h2), tb.ffn_gate(h2), compute_dtype)).to(res_dtype)

    vid = module.video_embedder(x.reshape(b, c, -1).transpose(1, 2))
    x_res = torch.cat([vid.to(res_dtype), txt_res], dim=1)
    rope_all = _rope_pair(torch.cat([rope_img.reshape(1, -1, 1, rope_img.shape[-2], 2), rope_txt], dim=1))
    for i, block in enumerate(module.layers):
        rkv_i = (ref_kv[:, i, 0], ref_kv[:, i, 1]) if ref_kv is not None else None
        out = _moss_block(block, x_res, mod_f, rope_all, head_dim, compute_dtype, attn_fn=attn_fn, ref_kv=rkv_i)
        # skip[i]: Forge Neo's Skip Layer Guidance bypasses block i on uncond calls.
        x_res = out if skip is None else torch.where(skip[i], x_res, out)

    hf = _modulated_rms_norm_fp32(x_res[:, : h * w], module.final_norm_video.weight, head_scale, head_shift, _norm_eps(module.final_norm_video, 1e-6), compute_dtype)
    return module.final_linear_video(hf).transpose(1, 2).reshape(b, module.latent_channels, h, w)


# ---------------------------------------------------------------------------
# Flux.1, Flux.2 Klein, and Chroma (shared double/single stream block helpers)
# ---------------------------------------------------------------------------

def _flux_qkv_norm_rope(qkv: torch.Tensor, b: int, n_heads: int, head_dim: int, qk_norm, compute_dtype: torch.dtype, rope_cs=None):
    # qkv: (B, L, 3 * H * D) -> q, k, v: (B, H, L, D)
    q, k, v = qkv.reshape(b, -1, 3, n_heads, head_dim).unbind(2)
    norm_dt = torch.float32 if rope_cs is not None else compute_dtype
    q = _rms_norm_fp32(q, qk_norm.query_norm.weight, _norm_eps(qk_norm.query_norm), out_dtype=norm_dt)
    k = _rms_norm_fp32(k, qk_norm.key_norm.weight, _norm_eps(qk_norm.key_norm), out_dtype=norm_dt)
    if rope_cs is not None:
        q = _apply_rope_interleaved(q, rope_cs, out_dtype=compute_dtype)
        k = _apply_rope_interleaved(k, rope_cs, out_dtype=compute_dtype)
    return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)


def _flux_double_block(
    block,
    img_res: torch.Tensor,
    txt_res: torch.Tensor,
    vec,
    rope_img_seq,
    rope_txt_seq,
    head_dim: int,
    compute_dtype: torch.dtype,
    attn_fn=None,
):
    b, res_dtype = img_res.shape[0], img_res.dtype
    txt_len = txt_res.shape[1]
    if block.modulation:
        img_mod1, img_mod2 = block.img_mod(vec)
        txt_mod1, txt_mod2 = block.txt_mod(vec)
    else:
        (img_mod1, img_mod2), (txt_mod1, txt_mod2) = vec

    img_h = _adaln_layer_norm_fp32(img_res, img_mod1.scale, img_mod1.shift, 1e-6, compute_dtype)
    img_q, img_k, img_v = _flux_qkv_norm_rope(block.img_attn.qkv(img_h), b, block.num_heads, head_dim, block.img_attn.norm, compute_dtype, rope_img_seq)

    txt_h = _adaln_layer_norm_fp32(txt_res, txt_mod1.scale, txt_mod1.shift, 1e-6, compute_dtype)
    txt_q, txt_k, txt_v = _flux_qkv_norm_rope(block.txt_attn.qkv(txt_h), b, block.num_heads, head_dim, block.txt_attn.norm, compute_dtype, rope_txt_seq)

    attn = _attn_bhsd(torch.cat((txt_q, img_q), dim=2), torch.cat((txt_k, img_k), dim=2), torch.cat((txt_v, img_v), dim=2), attn_fn)
    txt_attn, img_attn = attn[:, :txt_len], attn[:, txt_len:]

    img_res = img_res + img_mod1.gate.to(res_dtype) * block.img_attn.proj(img_attn).to(res_dtype)
    img_h2 = _adaln_layer_norm_fp32(img_res, img_mod2.scale, img_mod2.shift, 1e-6, compute_dtype)
    img_res = img_res + img_mod2.gate.to(res_dtype) * block.img_mlp(img_h2).to(res_dtype)

    txt_res = txt_res + txt_mod1.gate.to(res_dtype) * block.txt_attn.proj(txt_attn).to(res_dtype)
    txt_h2 = _adaln_layer_norm_fp32(txt_res, txt_mod2.scale, txt_mod2.shift, 1e-6, compute_dtype)
    txt_res = txt_res + txt_mod2.gate.to(res_dtype) * block.txt_mlp(txt_h2).to(res_dtype)
    if res_dtype == torch.float16:
        txt_res = _to_dtype(txt_res, torch.float16)
    return img_res, txt_res


def _flux_single_rope_all(txt_res: torch.Tensor, rope_img_pair: tuple, rope_txt_seq) -> tuple:
    if rope_txt_seq is not None:
        tc, ts = _rope_pair(rope_txt_seq)
        return torch.cat((tc, rope_img_pair[0]), dim=1), torch.cat((ts, rope_img_pair[1]), dim=1)
    # txt_ids == 0 (identity rotation [cos=1, sin=0]): build prefix once before all 38 single blocks.
    half_d = rope_img_pair[0].shape[-1]
    zeros = (txt_res[:1, :, :1].float().unsqueeze(-1) * 0.0).expand(1, -1, 1, half_d)
    ones = zeros + 1.0
    return torch.cat((ones, rope_img_pair[0]), dim=1), torch.cat((zeros, rope_img_pair[1]), dim=1)


def _flux_single_block(
    block,
    x_res: torch.Tensor,
    vec,
    rope_all_pair: tuple,
    head_dim: int,
    compute_dtype: torch.dtype,
    attn_fn=None,
):
    b, res_dtype = x_res.shape[0], x_res.dtype
    mod = block.modulation(vec)[0] if block.modulation is not None else vec

    h = _adaln_layer_norm_fp32(x_res, mod.scale, mod.shift, 1e-6, compute_dtype)
    qkv, mlp = torch.split(block.linear1(h), [3 * block.hidden_size, block.mlp_hidden_dim_first], dim=-1)
    q, k, v = qkv.reshape(b, -1, 3, block.num_heads, head_dim).unbind(2)
    q_norm, k_norm = block.norm.query_norm, block.norm.key_norm
    q = _rms_norm_fp32(q, q_norm.weight, _norm_eps(q_norm), out_dtype=torch.float32)
    k = _rms_norm_fp32(k, k_norm.weight, _norm_eps(k_norm), out_dtype=torch.float32)
    q = _apply_rope_interleaved(q, rope_all_pair, out_dtype=compute_dtype)
    k = _apply_rope_interleaved(k, rope_all_pair, out_dtype=compute_dtype)
    attn = _attn_bhsd(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_fn)

    if getattr(block, "yak_mlp", False):
        half = block.mlp_hidden_dim_first // 2
        mlp = F.silu(mlp[..., half:]) * mlp[..., :half]
    else:
        mlp = block.mlp_act(mlp)
    out = block.linear2(torch.cat((attn, mlp), dim=2))
    x_res = x_res + mod.gate.to(res_dtype) * out.to(res_dtype)
    return _to_dtype(x_res, torch.float16) if res_dtype == torch.float16 else x_res


def flux_traceable_forward(
    module,
    x: torch.Tensor,
    timesteps: torch.Tensor,
    context: torch.Tensor,
    *,
    y: torch.Tensor = None,
    guidance: torch.Tensor = None,
    rope_img: torch.Tensor = None,
    rope_txt: torch.Tensor = None,
    fp32_residual: bool = False,
    attn_fn=None,
):
    is_flat = x.ndim == 3
    ps = module.patch_size
    compute_dtype = x.dtype
    res_dtype = torch.float32 if (fp32_residual or compute_dtype == torch.float16) else compute_dtype
    head_dim = rope_img.shape[-2] * 2

    if is_flat:
        b = x.shape[0]
        img = x
    else:
        b, c, _, _ = x.shape
        h_p, w_p = rope_img.shape[1], rope_img.shape[2]
        if ps > 1:
            img = x.reshape(b, c, h_p, ps, w_p, ps).permute(0, 2, 4, 1, 3, 5).reshape(b, -1, c * ps * ps)
        else:
            img = x.reshape(b, c, -1).transpose(1, 2)
    img_res = module.img_in(img).to(res_dtype)

    vec = module.time_in(_sinusoidal_emb(1000.0 * timesteps.reshape(-1).float(), 128).to(compute_dtype))
    if getattr(module, "guidance_embed", False) and guidance is not None:
        vec = vec + module.guidance_in(_sinusoidal_emb(1000.0 * guidance.reshape(-1).float(), 128).to(compute_dtype))
    if hasattr(module, "vec_in_dim"):
        if y is None:
            y = torch.zeros((b, module.vec_in_dim), device=x.device, dtype=compute_dtype)
        vec = vec + module.vector_in(y[:, : module.vec_in_dim])

    txt_in_x = _rms_norm_fp32(context, module.txt_norm.weight, _norm_eps(module.txt_norm), out_dtype=compute_dtype) if getattr(module, "txt_norm", None) is not None else context
    txt_res = module.txt_in(txt_in_x).to(res_dtype)

    vec_orig = vec
    double_vec = (module.double_stream_modulation_img(vec_orig), module.double_stream_modulation_txt(vec_orig)) if getattr(module, "global_modulation", False) else vec_orig
    rope_img_pair = _rope_pair(rope_img.reshape(1, -1, 1, rope_img.shape[-2], 2))
    rope_txt_pair = _rope_pair(rope_txt)

    for block in module.double_blocks:
        img_res, txt_res = _flux_double_block(block, img_res, txt_res, double_vec, rope_img_pair, rope_txt_pair, head_dim, compute_dtype, attn_fn=attn_fn)

    txt_len = txt_res.shape[1]
    x_res = torch.cat((txt_res, img_res), dim=1)
    rope_all_pair = _flux_single_rope_all(txt_res, rope_img_pair, rope_txt_pair)
    single_vec = module.single_stream_modulation(vec_orig)[0] if getattr(module, "global_modulation", False) else vec_orig
    for block in module.single_blocks:
        x_res = _flux_single_block(block, x_res, single_vec, rope_all_pair, head_dim, compute_dtype, attn_fn=attn_fn)

    fl = module.final_layer
    vec_f = vec_orig[:, None, :] if vec_orig.ndim == 2 else vec_orig
    shift_f, scale_f = fl.adaLN_modulation(vec_f).chunk(2, dim=-1)
    out = fl.linear(_adaln_layer_norm_fp32(x_res[:, txt_len:], scale_f, shift_f, 1e-6, compute_dtype))
    if is_flat:
        return out
    out_c = module.out_channels // (ps * ps)
    if ps > 1:
        return out.reshape(b, h_p, w_p, out_c, ps, ps).permute(0, 3, 1, 4, 2, 5).reshape(b, out_c, h_p * ps, w_p * ps)
    return out.transpose(1, 2).reshape(b, out_c, h_p, w_p)


def chroma_traceable_forward(
    module,
    x: torch.Tensor,
    timesteps: torch.Tensor,
    context: torch.Tensor,
    guidance: torch.Tensor,
    rope_img: torch.Tensor,
    *,
    fp32_residual: bool = False,
    attn_fn=None,
):
    b, c, _, _ = x.shape
    ps = module.patch_size
    compute_dtype = x.dtype
    res_dtype = torch.float32 if (fp32_residual or compute_dtype == torch.float16) else compute_dtype
    h_p, w_p = rope_img.shape[1], rope_img.shape[2]
    head_dim = rope_img.shape[-2] * 2

    img = x.reshape(b, c, h_p, ps, w_p, ps).permute(0, 2, 4, 1, 3, 5).reshape(b, -1, c * ps * ps)
    img_res = module.img_in(img).to(res_dtype)

    mod_len = 344
    d_t = _sinusoidal_emb(1000.0 * timesteps.reshape(-1).float(), 8).to(compute_dtype)
    d_g = _sinusoidal_emb(1000.0 * guidance.reshape(-1).float(), 8).to(compute_dtype)
    mod_idx = _sinusoidal_emb(1000.0 * torch.arange(mod_len, device=x.device, dtype=torch.float32), 16).to(compute_dtype)
    mod_idx = mod_idx.unsqueeze(0).expand(b, mod_len, 32)
    tg = torch.cat((d_t, d_g), dim=1).unsqueeze(1).expand(b, mod_len, 32)
    approx = module.distilled_guidance_layer
    mv = approx.in_proj(torch.cat((tg, mod_idx), dim=-1))
    for layer, norm in zip(approx.layers, approx.norms):
        mv = mv + layer(_rms_norm_fp32(mv, norm.weight, _norm_eps(norm), out_dtype=compute_dtype))
    mod_vectors = approx.out_proj(mv)

    txt_res = module.txt_in(context).to(res_dtype)
    rope_img_pair = _rope_pair(rope_img.reshape(1, -1, 1, rope_img.shape[-2], 2))
    skip_mmdit = set(getattr(module, "skip_mmdit", ()) or ())
    skip_dit = set(getattr(module, "skip_dit", ()) or ())

    for i, block in enumerate(module.double_blocks):
        if i in skip_mmdit:
            continue
        double_mod = (module.get_modulations(mod_vectors, "double_img", idx=i), module.get_modulations(mod_vectors, "double_txt", idx=i))
        img_res, txt_res = _flux_double_block(block, img_res, txt_res, double_mod, rope_img_pair, None, head_dim, compute_dtype, attn_fn=attn_fn)

    txt_len = txt_res.shape[1]
    x_res = torch.cat((txt_res, img_res), dim=1)
    rope_all_pair = _flux_single_rope_all(txt_res, rope_img_pair, None)
    for i, block in enumerate(module.single_blocks):
        if i in skip_dit:
            continue
        single_mod = module.get_modulations(mod_vectors, "single", idx=i)
        x_res = _flux_single_block(block, x_res, single_mod, rope_all_pair, head_dim, compute_dtype, attn_fn=attn_fn)

    shift_f, scale_f = module.get_modulations(mod_vectors, "final")
    fl = module.final_layer
    out = fl.linear(_adaln_layer_norm_fp32(x_res[:, txt_len:], scale_f, shift_f, 1e-6, compute_dtype))
    out_c = module.out_channels // (ps * ps)
    return out.reshape(b, h_p, w_p, out_c, ps, ps).permute(0, 3, 1, 4, 2, 5).reshape(b, out_c, h_p * ps, w_p * ps)


# ---------------------------------------------------------------------------
# Lumina2 & Z-Image (NextDiT)
# ---------------------------------------------------------------------------

def _lumina2_block(block, x_res: torch.Tensor, rope_seq: torch.Tensor, adaln_input, compute_dtype: torch.dtype, attn_fn=None) -> torch.Tensor:
    b, res_dtype = x_res.shape[0], x_res.dtype
    attn = block.attention
    n_h, n_kv, hd = attn.n_local_heads, attn.n_local_kv_heads, attn.head_dim

    if block.modulation:
        scale_msa, gate_msa, scale_mlp, gate_mlp = block.adaLN_modulation(adaln_input).chunk(4, dim=1)
        h1 = _modulated_rms_norm_fp32(x_res, block.attention_norm1.weight, scale_msa.unsqueeze(1), None, _norm_eps(block.attention_norm1, 1e-5), compute_dtype)
    else:
        h1 = _rms_norm_fp32(x_res, block.attention_norm1.weight, _norm_eps(block.attention_norm1, 1e-5), out_dtype=compute_dtype)

    q, k, v = torch.split(attn.qkv(h1), [n_h * hd, n_kv * hd, n_kv * hd], dim=-1)
    q = q.reshape(b, -1, n_h, hd)
    k = k.reshape(b, -1, n_kv, hd)
    v = v.reshape(b, -1, n_kv, hd)
    if attn.qk_norm:
        q = _rms_norm_fp32(q, attn.q_norm.weight, _norm_eps(attn.q_norm), out_dtype=torch.float32)
        k = _rms_norm_fp32(k, attn.k_norm.weight, _norm_eps(attn.k_norm), out_dtype=torch.float32)
    q = _apply_rope_interleaved(q, rope_seq, out_dtype=compute_dtype)
    k = _apply_rope_interleaved(k, rope_seq, out_dtype=compute_dtype)
    if n_h != n_kv:
        rep = n_h // n_kv
        k, v = _gqa_repeat(k, rep), _gqa_repeat(v, rep)
    a_out = attn.out(_attn_bhsd(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_fn))
    if compute_dtype == torch.float16:
        a_out = _clamp_fp16(a_out.float())
    a_norm = _rms_norm_fp32(a_out, block.attention_norm2.weight, _norm_eps(block.attention_norm2, 1e-5), out_dtype=res_dtype)
    x_res = x_res + (gate_msa.unsqueeze(1).tanh().to(res_dtype) * a_norm if block.modulation else a_norm)

    ff = block.feed_forward
    if block.modulation:
        h2 = _modulated_rms_norm_fp32(x_res, block.ffn_norm1.weight, scale_mlp.unsqueeze(1), None, _norm_eps(block.ffn_norm1, 1e-5), compute_dtype)
    else:
        h2 = _rms_norm_fp32(x_res, block.ffn_norm1.weight, _norm_eps(block.ffn_norm1, 1e-5), out_dtype=compute_dtype)
    if compute_dtype == torch.float16:
        ff_act = _to_dtype(F.silu(ff.w1(h2).float()) * ff.w3(h2).float(), torch.float16)
    else:
        ff_act = F.silu(ff.w1(h2)) * ff.w3(h2)
    ff_out = ff.w2(ff_act)
    if compute_dtype == torch.float16:
        ff_out = _clamp_fp16(ff_out.float())
    ff_norm = _rms_norm_fp32(ff_out, block.ffn_norm2.weight, _norm_eps(block.ffn_norm2, 1e-5), out_dtype=res_dtype)
    return x_res + (gate_mlp.unsqueeze(1).tanh().to(res_dtype) * ff_norm if block.modulation else ff_norm)


def lumina2_traceable_forward(
    module,
    x: torch.Tensor,
    timesteps: torch.Tensor,
    context: torch.Tensor,
    rope_cap: torch.Tensor,
    rope_img: torch.Tensor,
    *,
    fp32_residual: bool = False,
    attn_fn=None,
):
    b, c, h, w = x.shape
    ps = module.patch_size
    h_p, w_p = h // ps, w // ps
    compute_dtype = x.dtype
    res_dtype = torch.float32 if (fp32_residual or compute_dtype == torch.float16) else compute_dtype

    t_in = (1.0 - timesteps.reshape(-1).float()) * float(module.time_scale)
    t_emb = module.t_embedder.mlp(_sinusoidal_emb(t_in, module.t_embedder.frequency_embedding_size // 2).to(compute_dtype))

    cap_norm, cap_lin = module.cap_embedder[0], module.cap_embedder[1]
    cap = cap_lin(_rms_norm_fp32(context, cap_norm.weight, _norm_eps(cap_norm, 1e-5), out_dtype=compute_dtype))

    # NextDiT patchify puts channels LAST: (B, hp, wp, ps, ps, C)
    x_tok = module.x_embedder(x.reshape(b, c, h_p, ps, w_p, ps).permute(0, 2, 4, 3, 5, 1).reshape(b, -1, ps * ps * c))

    pad_m = getattr(module, "pad_tokens_multiple", None)
    if pad_m is not None:
        # Zero-free dynamic pad slice: avoids empty 0-len concat and modulo ops in ONNX/TRT.
        cap_pad = module.cap_pad_token.to(compute_dtype).unsqueeze(0).expand(b, pad_m - 1, -1)
        x_pad = module.x_pad_token.to(compute_dtype).unsqueeze(0).expand(b, pad_m - 1, -1)
        cap = torch.cat((cap, cap_pad), dim=1)[:, : rope_cap.shape[1]]
        x_tok = torch.cat((x_tok, x_pad), dim=1)[:, : rope_img.shape[1]]

    cap_res = cap.to(res_dtype)
    for layer in module.context_refiner:
        cap_res = _lumina2_block(layer, cap_res, rope_cap, None, compute_dtype, attn_fn=attn_fn)

    img_res = x_tok.to(res_dtype)
    for layer in module.noise_refiner:
        img_res = _lumina2_block(layer, img_res, rope_img, t_emb, compute_dtype, attn_fn=attn_fn)

    cap_len = rope_cap.shape[1]
    x_res = torch.cat((cap_res, img_res), dim=1)
    rope_all = torch.cat((rope_cap, rope_img), dim=1)
    for layer in module.layers:
        x_res = _lumina2_block(layer, x_res, rope_all, t_emb, compute_dtype, attn_fn=attn_fn)

    fl = module.final_layer
    scale_f = fl.adaLN_modulation(t_emb).unsqueeze(1)
    out = fl.linear(_adaln_layer_norm_fp32(x_res[:, cap_len : cap_len + h_p * w_p], scale_f, None, 1e-6, compute_dtype))
    out = out.reshape(b, h_p, w_p, ps, ps, module.out_channels).permute(0, 5, 1, 3, 2, 4).reshape(b, module.out_channels, h, w)
    return -out


# ---------------------------------------------------------------------------
# Qwen-Image (20B)
# ---------------------------------------------------------------------------

def _qwen_block(block, img_res: torch.Tensor, txt_res: torch.Tensor, temb: torch.Tensor, rope_all: torch.Tensor, compute_dtype: torch.dtype, attn_fn=None):
    b, res_dtype = img_res.shape[0], img_res.dtype
    txt_len = txt_res.shape[1]
    img_mod1, img_mod2 = block.img_mod(temb).chunk(2, dim=-1)
    txt_mod1, txt_mod2 = block.txt_mod(temb).chunk(2, dim=-1)
    img_sh1, img_sc1, img_g1 = (t.unsqueeze(1) for t in img_mod1.chunk(3, dim=-1))
    img_sh2, img_sc2, img_g2 = (t.unsqueeze(1) for t in img_mod2.chunk(3, dim=-1))
    txt_sh1, txt_sc1, txt_g1 = (t.unsqueeze(1) for t in txt_mod1.chunk(3, dim=-1))
    txt_sh2, txt_sc2, txt_g2 = (t.unsqueeze(1) for t in txt_mod2.chunk(3, dim=-1))

    img_h = _adaln_layer_norm_fp32(img_res, img_sc1, img_sh1, 1e-6, compute_dtype)
    txt_h = _adaln_layer_norm_fp32(txt_res, txt_sc1, txt_sh1, 1e-6, compute_dtype)

    attn = block.attn
    heads, hd = attn.heads, attn.dim_head
    img_q = _rms_norm_fp32(attn.to_q(img_h).reshape(b, -1, heads, hd), attn.norm_q.weight, _norm_eps(attn.norm_q, 1e-6), out_dtype=torch.float32)
    img_k = _rms_norm_fp32(attn.to_k(img_h).reshape(b, -1, heads, hd), attn.norm_k.weight, _norm_eps(attn.norm_k, 1e-6), out_dtype=torch.float32)
    img_v = attn.to_v(img_h).reshape(b, -1, heads, hd)

    txt_q = _rms_norm_fp32(attn.add_q_proj(txt_h).reshape(b, -1, heads, hd), attn.norm_added_q.weight, _norm_eps(attn.norm_added_q, 1e-6), out_dtype=torch.float32)
    txt_k = _rms_norm_fp32(attn.add_k_proj(txt_h).reshape(b, -1, heads, hd), attn.norm_added_k.weight, _norm_eps(attn.norm_added_k, 1e-6), out_dtype=torch.float32)
    txt_v = attn.add_v_proj(txt_h).reshape(b, -1, heads, hd)

    q = _apply_rope_interleaved(torch.cat((txt_q, img_q), dim=1), rope_all, out_dtype=compute_dtype)
    k = _apply_rope_interleaved(torch.cat((txt_k, img_k), dim=1), rope_all, out_dtype=compute_dtype)
    v = torch.cat((txt_v, img_v), dim=1)
    joint = _attn_bhsd(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_fn)

    img_out = attn.to_out[0](joint[:, txt_len:])
    txt_out = attn.to_add_out(joint[:, :txt_len])
    img_res = img_res + img_g1.to(res_dtype) * img_out.to(res_dtype)
    txt_res = txt_res + txt_g1.to(res_dtype) * txt_out.to(res_dtype)

    img_h2 = _adaln_layer_norm_fp32(img_res, img_sc2, img_sh2, 1e-6, compute_dtype)
    img_res = img_res + img_g2.to(res_dtype) * block.img_mlp(img_h2).to(res_dtype)
    txt_h2 = _adaln_layer_norm_fp32(txt_res, txt_sc2, txt_sh2, 1e-6, compute_dtype)
    txt_res = txt_res + txt_g2.to(res_dtype) * block.txt_mlp(txt_h2).to(res_dtype)
    return img_res, txt_res


def qwen_traceable_forward(
    module,
    x: torch.Tensor,
    timesteps: torch.Tensor,
    context: torch.Tensor,
    rope_img: torch.Tensor,
    rope_txt: torch.Tensor,
    *,
    fp32_residual: bool = False,
    attn_fn=None,
):
    is_flat = x.ndim == 3
    ps = module.patch_size
    compute_dtype = x.dtype
    res_dtype = torch.float32 if (fp32_residual or compute_dtype == torch.float16) else compute_dtype

    if is_flat:
        b = x.shape[0]
        img = x
    else:
        b, c, _, _, _ = x.shape
        h_p, w_p = rope_img.shape[1], rope_img.shape[2]
        img = x.reshape(b, c, h_p, ps, w_p, ps).permute(0, 2, 4, 1, 3, 5).reshape(b, -1, c * ps * ps)
    img_res = module.img_in(img).to(res_dtype)
    txt_res = module.txt_in(_rms_norm_fp32(context, module.txt_norm.weight, _norm_eps(module.txt_norm, 1e-6), out_dtype=compute_dtype)).to(res_dtype)

    t_sin = _sinusoidal_emb(1000.0 * timesteps.reshape(-1).float(), 128).to(compute_dtype)
    temb = module.time_text_embed.timestep_embedder(t_sin)
    rope_all = torch.cat((rope_txt, rope_img.reshape(1, -1, 1, rope_img.shape[-2], 2)), dim=1)

    for block in module.transformer_blocks:
        img_res, txt_res = _qwen_block(block, img_res, txt_res, temb, rope_all, compute_dtype, attn_fn=attn_fn)

    # Note: Qwen-Image LastLayer chunks (scale, shift) — opposite of Flux/Anima!
    no = module.norm_out
    scale_f, shift_f = no.linear(F.silu(temb)).chunk(2, dim=1)
    out = module.proj_out(_adaln_layer_norm_fp32(img_res, scale_f.unsqueeze(1), shift_f.unsqueeze(1), 1e-6, compute_dtype))
    if is_flat:
        return out
    out_c = module.out_channels
    return out.reshape(b, h_p, w_p, out_c, ps, ps).permute(0, 3, 1, 4, 2, 5).reshape(b, out_c, 1, h_p * ps, w_p * ps)


# ---------------------------------------------------------------------------
# Qwen-Image 2.1 (7B — block-causal attention, dual [t, 0] modulation)
# ---------------------------------------------------------------------------

def _qwen21_mod_norm(x_res: torch.Tensor, scale_pair: tuple, prefix_len, eps: float, compute_dtype: torch.dtype) -> torch.Tensor:
    s_prefix, s_target = scale_pair
    yn = _layer_norm_no_affine_fp32(x_res, eps)
    y_txt = yn[:, :prefix_len] * (1.0 + s_prefix.float())
    y_img = yn[:, prefix_len:] * (1.0 + s_target.float())
    return _to_dtype(torch.cat((y_txt, y_img), dim=1), compute_dtype)


def _qwen21_gated_add(x_res: torch.Tensor, y: torch.Tensor, gate_pair: tuple, prefix_len) -> torch.Tensor:
    g_prefix, g_target = gate_pair
    res_dtype = x_res.dtype
    y_r = y.to(res_dtype)
    out_txt = x_res[:, :prefix_len] + y_r[:, :prefix_len] * g_prefix.to(res_dtype)
    out_img = x_res[:, prefix_len:] + y_r[:, prefix_len:] * g_target.to(res_dtype)
    return torch.cat((out_txt, out_img), dim=1)


def _qwen21_block(block, x_res: torch.Tensor, mod: tuple, rope_all: torch.Tensor, prefix_len, causal_mask, compute_dtype: torch.dtype, attn_fn=None) -> torch.Tensor:
    b = x_res.shape[0]
    scale1, gate1, scale2, gate2 = mod
    attn = block.attn
    heads = attn.heads
    hd = rope_all.shape[-2] * 2

    h1 = _qwen21_mod_norm(x_res, scale1, prefix_len, _norm_eps(block.img_norm1, 1e-6), compute_dtype)
    q = _rms_norm_fp32(attn.to_q(h1).reshape(b, -1, heads, hd), attn.norm_q.weight, _norm_eps(attn.norm_q, 1e-6), out_dtype=torch.float32)
    k = _rms_norm_fp32(attn.to_k(h1).reshape(b, -1, heads, hd), attn.norm_k.weight, _norm_eps(attn.norm_k, 1e-6), out_dtype=torch.float32)
    v = attn.to_v(h1).reshape(b, -1, heads, hd)
    q = _apply_rope_interleaved(q, rope_all, out_dtype=compute_dtype).transpose(1, 2)
    k = _apply_rope_interleaved(k, rope_all, out_dtype=compute_dtype).transpose(1, 2)
    v = v.transpose(1, 2)

    # Block-causal attention: masked self-attention on prefix (text + any ref images), full attention from target image.
    out_txt = _attn_bhsd(q[:, :, :prefix_len], k[:, :, :prefix_len], v[:, :, :prefix_len], attn_fn, mask=causal_mask, is_causal=causal_mask is None)
    out_img = _attn_bhsd(q[:, :, prefix_len:], k, v, attn_fn)
    x_res = _qwen21_gated_add(x_res, attn.to_out[0](torch.cat((out_txt, out_img), dim=1)), gate1, prefix_len)

    h2 = _qwen21_mod_norm(x_res, scale2, prefix_len, _norm_eps(block.img_norm2, 1e-6), compute_dtype)
    mlp = block.img_mlp
    if mlp.fused:
        g, u = mlp.gate_up(h2).chunk(2, dim=-1)
        mlp_out = mlp.out(F.silu(g) * u)
    else:
        mlp_out = mlp.out(F.silu(mlp.gate_layer(h2)) * mlp.proj(h2))
    x_res = _qwen21_gated_add(x_res, mlp_out, gate2, prefix_len)
    return _to_dtype(x_res, torch.float16) if x_res.dtype == torch.float16 else x_res


def qwen21_traceable_forward(
    module,
    x: torch.Tensor,
    timesteps: torch.Tensor,
    context: torch.Tensor,
    rope_img: torch.Tensor,
    rope_txt: torch.Tensor,
    ref_tokens: torch.Tensor = None,
    prefix_gather: torch.Tensor = None,
    prefix_mask: torch.Tensor = None,
    *,
    fp32_residual: bool = False,
    attn_fn=None,
):
    b, c, h, w = x.shape
    compute_dtype = x.dtype
    res_dtype = torch.float32 if (fp32_residual or compute_dtype == torch.float16) else compute_dtype

    ti = module.txt_in
    txt = ti.out_layer(F.gelu(ti.in_layer(_rms_norm_fp32(context, ti.text_norm.weight, _norm_eps(ti.text_norm, 1e-6), out_dtype=compute_dtype, add_one=True)), approximate="tanh"))
    img = module.img_in(x.reshape(b, c, -1).transpose(1, 2))
    if ref_tokens is not None and prefix_gather is not None:
        ref_emb = module.img_in(ref_tokens).expand(b, -1, -1)
        prefix = torch.cat((txt, ref_emb), dim=1).index_select(1, prefix_gather)
    else:
        prefix = txt
    prefix_len = prefix.shape[1]
    x_res = torch.cat((prefix, img), dim=1).to(res_dtype)

    # Match qwen21.py:223-226 exact timestep rounding and [t, 0] dual modulation.
    t = ((timesteps.reshape(-1) * 1000.0).to(compute_dtype) / 1000.0).to(compute_dtype)
    t_cat = torch.cat((t, torch.zeros((1,), device=x.device, dtype=compute_dtype)), dim=0)
    temb = module.time_text_embed.timestep_embedder(_sinusoidal_emb(1000.0 * t_cat.float(), 128).to(compute_dtype))
    s1, g1, s2, g2 = module.modulation(temb).chunk(4, dim=-1)
    g1, g2 = g1.tanh(), g2.tanh()
    split = lambda p: (p[-1:].unsqueeze(1), p[:-1].unsqueeze(1))
    mod = (split(s1), split(g1), split(s2), split(g2))

    rope_all = torch.cat((rope_txt, rope_img.reshape(1, -1, 1, rope_img.shape[-2], 2)), dim=1)
    if prefix_mask is not None:
        causal_mask = prefix_mask
    elif attn_fn is not None:
        idx = torch.arange(prefix_len, device=x.device)
        causal_mask = idx.unsqueeze(0) <= idx.unsqueeze(1)
    else:
        causal_mask = None

    for block in module.transformer_blocks:
        x_res = _qwen21_block(block, x_res, mod, rope_all, prefix_len, causal_mask, compute_dtype, attn_fn=attn_fn)

    no = module.norm_out
    scale_f = no.linear(F.silu(temb[:-1])).unsqueeze(1)
    out = module.proj_out(_adaln_layer_norm_fp32(x_res[:, prefix_len:], scale_f, None, _norm_eps(no.norm, 1e-6), compute_dtype))
    return out.transpose(1, 2).reshape(b, module.out_channels, h, w)


# ---------------------------------------------------------------------------
# Krea 2 (16B — 4D context TextFusionTransformer, gated 4x GQA, .scale + 1 RMSNorm)
# ---------------------------------------------------------------------------

def _krea2_attn(attn, h: torch.Tensor, compute_dtype: torch.dtype, rope_img_seq=None, txt_len=0, attn_fn=None) -> torch.Tensor:
    b = h.shape[0]
    nh, nkv, hd = attn.heads, attn.kvheads, attn.headdim
    q = attn.wq(h).reshape(b, -1, nh, hd)
    k = attn.wk(h).reshape(b, -1, nkv, hd)
    v = attn.wv(h).reshape(b, -1, nkv, hd)
    gate = attn.gate(h)

    qn, kn = attn.qknorm.qnorm, attn.qknorm.knorm
    norm_dt = torch.float32 if rope_img_seq is not None else compute_dtype
    q = _rms_norm_fp32(q, qn.scale, _norm_eps(qn, 1e-5), out_dtype=norm_dt, add_one=True)
    k = _rms_norm_fp32(k, kn.scale, _norm_eps(kn, 1e-5), out_dtype=norm_dt, add_one=True)
    if rope_img_seq is not None:
        q = torch.cat((_to_dtype(q[:, :txt_len], compute_dtype), _apply_rope_interleaved(q[:, txt_len:], rope_img_seq, out_dtype=compute_dtype)), dim=1)
        k = torch.cat((_to_dtype(k[:, :txt_len], compute_dtype), _apply_rope_interleaved(k[:, txt_len:], rope_img_seq, out_dtype=compute_dtype)), dim=1)
    if nh != nkv:
        rep = nh // nkv
        k, v = _gqa_repeat(k, rep), _gqa_repeat(v, rep)
    a_out = _attn_bhsd(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_fn)
    return attn.wo(a_out * torch.sigmoid(gate))


def _krea2_swiglu(mlp, h: torch.Tensor) -> torch.Tensor:
    return mlp.down(F.silu(mlp.gate(h)) * mlp.up(h))


def _krea2_text_block(block, x_res: torch.Tensor, compute_dtype: torch.dtype, attn_fn=None) -> torch.Tensor:
    res_dtype = x_res.dtype
    h1 = _rms_norm_fp32(x_res, block.prenorm.scale, _norm_eps(block.prenorm, 1e-5), out_dtype=compute_dtype, add_one=True)
    x_res = x_res + _krea2_attn(block.attn, h1, compute_dtype, attn_fn=attn_fn).to(res_dtype)
    h2 = _rms_norm_fp32(x_res, block.postnorm.scale, _norm_eps(block.postnorm, 1e-5), out_dtype=compute_dtype, add_one=True)
    return x_res + _krea2_swiglu(block.mlp, h2).to(res_dtype)


def krea2_traceable_forward(
    module,
    x: torch.Tensor,
    timesteps: torch.Tensor,
    context: torch.Tensor,
    rope_img: torch.Tensor,
    *,
    fp32_residual: bool = False,
    attn_fn=None,
):
    is_flat = x.ndim == 3
    ps = module.patch
    compute_dtype = x.dtype
    res_dtype = torch.float32 if (fp32_residual or compute_dtype == torch.float16) else compute_dtype

    if is_flat:
        b = x.shape[0]
        img = x
    else:
        b, c, _, _, _ = x.shape
        h_p, w_p = rope_img.shape[1], rope_img.shape[2]
        img = x.reshape(b, c, h_p, ps, w_p, ps).permute(0, 2, 4, 1, 3, 5).reshape(b, -1, c * ps * ps)
    img_res = module.first(img).to(res_dtype)

    t = module.tmlp(_sinusoidal_emb(1000.0 * timesteps.reshape(-1).float(), module.tdim // 2).unsqueeze(1).to(compute_dtype))
    tvec = module.tproj(t)

    # TextFusionTransformer on 4D context (B, L, N_layers, D_txt)
    tf = module.txtfusion
    l_txt, n_layers, d_txt = context.shape[1], context.shape[2], context.shape[3]
    ctx_res = context.reshape(b * l_txt, n_layers, d_txt).to(res_dtype)
    for blk in tf.layerwise_blocks:
        ctx_res = _krea2_text_block(blk, ctx_res, compute_dtype, attn_fn=attn_fn)
    ctx_proj = tf.projector(_to_dtype(ctx_res, compute_dtype).reshape(b, l_txt, n_layers, d_txt).transpose(2, 3)).squeeze(-1).to(res_dtype)
    for blk in tf.refiner_blocks:
        ctx_proj = _krea2_text_block(blk, ctx_proj, compute_dtype, attn_fn=attn_fn)

    tm0 = module.txtmlp[0]
    ctx_h = _rms_norm_fp32(ctx_proj, tm0.scale, _norm_eps(tm0, 1e-5), out_dtype=compute_dtype, add_one=True)
    ctx_emb = module.txtmlp[3](module.txtmlp[2](module.txtmlp[1](ctx_h))).to(res_dtype)

    x_res = torch.cat((ctx_emb, img_res), dim=1)
    rope_img_seq = rope_img.reshape(1, -1, 1, rope_img.shape[-2], 2)

    for block in module.blocks:
        prescale, preshift, pregate, postscale, postshift, postgate = (tvec + block.mod.lin.to(compute_dtype)).chunk(6, dim=-1)
        h1 = _modulated_rms_norm_fp32(x_res, block.prenorm.scale, prescale, preshift, _norm_eps(block.prenorm, 1e-5), compute_dtype, add_one=True)
        x_res = x_res + pregate.to(res_dtype) * _krea2_attn(block.attn, h1, compute_dtype, rope_img_seq, l_txt, attn_fn=attn_fn).to(res_dtype)
        h2 = _modulated_rms_norm_fp32(x_res, block.postnorm.scale, postscale, postshift, _norm_eps(block.postnorm, 1e-5), compute_dtype, add_one=True)
        x_res = x_res + postgate.to(res_dtype) * _krea2_swiglu(block.mlp, h2).to(res_dtype)

    last = module.last
    scale_f, shift_f = (t + last.modulation.lin.to(compute_dtype).unsqueeze(0)).chunk(2, dim=1)
    out = last.linear(_modulated_rms_norm_fp32(x_res[:, l_txt:], last.norm.scale, scale_f, shift_f, _norm_eps(last.norm, 1e-5), compute_dtype, add_one=True))
    if is_flat:
        return out
    return out.reshape(b, h_p, w_p, module.channels, ps, ps).permute(0, 3, 1, 4, 2, 5).reshape(b, module.channels, 1, h_p * ps, w_p * ps)


# ---------------------------------------------------------------------------
# Cached runtime RoPE builders & Edit Mode token packing / unpacking helpers
# ---------------------------------------------------------------------------

def _rope_cache_put(cache, key, val):
    if cache is not None:
        if len(cache) >= 32:
            cache.clear()
        cache[key] = val
    return val


def no_skip(n: int, device, cache: dict = None) -> torch.Tensor:
    key = ("no_skip", int(n), str(device))
    if cache is not None and key in cache:
        return cache[key]
    return _rope_cache_put(cache, key, torch.zeros((int(n),), device=device, dtype=torch.bool))


def _embed_nd_cs(pe_embedder, ids: torch.Tensor) -> torch.Tensor:
    # pe_embedder(ids): (1, 1, L, D//2, 2, 2) -> (1, L, 1, D//2, 2) FP32 [cos, sin].
    pe = pe_embedder(ids)
    return torch.stack([pe[..., 0, 0], pe[..., 1, 0]], dim=-1).transpose(1, 2).contiguous()


def _pad_to_patch(x: torch.Tensor, ps: int, mode: str = "circular") -> torch.Tensor:
    if ps <= 1:
        return x
    h, w = x.shape[-2], x.shape[-1]
    pad_h, pad_w = (-h) % ps, (-w) % ps
    if not (pad_h or pad_w):
        return x
    spec = (0, pad_w, 0, pad_h, 0, 0) if x.ndim == 5 else (0, pad_w, 0, pad_h)
    return F.pad(x, spec, mode=mode)


def _patchify_2d(x: torch.Tensor, ps: int) -> tuple:
    # x: (B, C, H, W) already padded to ps -> returns (tokens: (B, h_p*w_p, C*ps*ps), h_p, w_p)
    b, c, h, w = x.shape
    h_p, w_p = h // ps, w // ps
    if ps > 1:
        toks = x.reshape(b, c, h_p, ps, w_p, ps).permute(0, 2, 4, 1, 3, 5).reshape(b, h_p * w_p, c * ps * ps)
    else:
        toks = x.reshape(b, c, h_p * w_p).transpose(1, 2).contiguous()
    return toks, h_p, w_p


def _unpatchify_2d(toks: torch.Tensor, h: int, w: int, ps: int, out_c: int) -> torch.Tensor:
    b = toks.shape[0]
    h_p, w_p = h // ps, w // ps
    if ps > 1:
        return toks.reshape(b, h_p, w_p, out_c, ps, ps).permute(0, 3, 1, 4, 2, 5).reshape(b, out_c, h, w)
    return toks.transpose(1, 2).reshape(b, out_c, h, w)


def anima_rope(module, h_lat: int, w_lat: int, device, cache: dict = None, *, n_frames: int = 1) -> torch.Tensor:
    ps = module.patch_spatial
    h_p, w_p = h_lat // ps, w_lat // ps
    key = ("anima_flat", int(n_frames), h_p, w_p, str(device))
    if cache is not None and key in cache:
        return cache[key]
    dummy = torch.empty((1, int(n_frames), h_p, w_p, 1), device=device, dtype=torch.float32)
    pe = module.pos_embedder(dummy, device=device)
    rope = torch.stack([pe[..., 0, 0], pe[..., 1, 0]], dim=-1).reshape(1, int(n_frames) * h_p * w_p, 1, -1, 2).contiguous()
    return _rope_cache_put(cache, key, rope)


def _anima_patchify_5d(x: torch.Tensor, ps: int) -> torch.Tensor:
    b, c, t, h, w = x.shape
    h_p, w_p = h // ps, w // ps
    return x.reshape(b, c, t, h_p, ps, w_p, ps).permute(0, 2, 3, 5, 1, 4, 6).reshape(b, t * h_p * w_p, c * ps * ps)


def anima_pack_and_rope(module, x: torch.Tensor, refs, device, cache: dict = None) -> tuple:
    # x: (B, C, 1, h_pad, w_pad) already circular-padded to patch_spatial by Pass.run.
    ps = int(getattr(module, "patch_spatial", 2) or 2)
    b, _, t0, h_lat, w_lat = x.shape
    parts = [_anima_patchify_5d(x, ps)]
    total_t = t0
    for ref in refs or ():
        rt = ref.to(device=x.device, dtype=x.dtype)
        if rt.shape[0] == 1 and b > 1:
            rt = rt.expand(b, *rt.shape[1:])
        elif rt.shape[0] != b and rt.shape[0] > 0 and b % rt.shape[0] == 0:
            rt = rt.repeat(b // rt.shape[0], 1, 1, 1, 1)
        rt = _pad_to_patch(rt, ps, mode="circular")
        parts.append(_anima_patchify_5d(rt, ps))
        total_t += int(rt.shape[2])
    img_all = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
    rope = anima_rope(module, h_lat, w_lat, device, cache, n_frames=total_t)
    return img_all.contiguous(), rope


def anima_unpack(out: torch.Tensor, h_lat: int, w_lat: int, ps: int, out_c: int) -> torch.Tensor:
    b = out.shape[0]
    h_p, w_p = h_lat // ps, w_lat // ps
    n_img = h_p * w_p
    return out[:, :n_img].reshape(b, h_p, w_p, ps, ps, 1, out_c).permute(0, 6, 5, 1, 3, 2, 4).reshape(b, out_c, 1, h_lat, w_lat)


def moss_rope(module, h: int, w: int, text_len: int, device, cache: dict = None, *, f_offset: int = 0) -> tuple:
    key = ("moss", h, w, text_len, int(f_offset), str(device))
    if cache is not None and key in cache:
        return cache[key]
    pe = module.rope(h, w, text_len, device=device, f_offset=f_offset) if f_offset else module.rope(h, w, text_len, device=device)
    cs = torch.stack([pe[..., 0, 0], pe[..., 1, 0]], dim=-1)
    n_img = h * w
    return _rope_cache_put(cache, key, (cs[:, :n_img].reshape(1, h, w, 1, -1, 2).contiguous(), cs[:, n_img:].contiguous()))


def moss_empty_ref_kv(n_layers: int, hidden_dim: int, dtype: torch.dtype, device, cache: dict = None) -> torch.Tensor:
    key = ("moss_empty_ref_kv", int(n_layers), int(hidden_dim), str(dtype), str(device))
    if cache is not None and key in cache:
        return cache[key]
    t = torch.empty((1, int(n_layers), 2, 0, int(hidden_dim)), dtype=dtype, device=device)
    t._trt_static_zero = True
    return _rope_cache_put(cache, key, t)


def moss_preprocess_refs(module, refs: list, dtype: torch.dtype, device, *, proxy=None) -> torch.Tensor:
    # Mirrors forge-neo backend/nn/moss_image.py:160-169 (runs through streaming proxy or module directly).
    mod_ref = proxy if proxy is not None else module
    batch = max(r.shape[0] for r in refs)
    parts = []
    ref_shapes = []
    for r in refs:
        rt = r.to(device=device, dtype=dtype)
        if rt.shape[0] != batch:
            rt = rt.expand(batch, *rt.shape[1:]) if rt.shape[0] == 1 else rt[:batch]
        ref_shapes.append(rt.shape[-2:])
        parts.append(mod_ref.video_embedder(rt.flatten(2).transpose(1, 2)))
    x = torch.cat(parts, dim=1)
    pe_raw = module.rope(0, 0, 0, device=device, ref_shapes=ref_shapes)
    rope_cs = _rope_pair(torch.stack([pe_raw[..., 0, 0], pe_raw[..., 1, 0]], dim=-1))
    vec = mod_ref.time_embedding(_sinusoidal_emb(torch.zeros((1,), device=device, dtype=torch.float32), 128).to(dtype))
    mod = mod_ref.shared_block_modulation(vec).reshape(1, 6, 1, -1).unbind(1)
    mod_f = (mod[0].float(), 1.0 + mod[1].float(), mod[2].to(dtype), mod[3].float(), 1.0 + mod[4].float(), mod[5].to(dtype))
    n_layers = len(module.layers)
    head_dim = pe_raw.shape[-3] * 2
    kv = torch.empty((x.shape[0], n_layers, 2, x.shape[1], x.shape[2]), dtype=dtype, device=device)
    for i in range(n_layers):
        blk = mod_ref.layers[i]
        real_blk = module.layers[i]
        y = _modulated_rms_norm_fp32(x, blk.norm1.weight, mod_f[1], mod_f[0], _norm_eps(real_blk.norm1, 1e-6), dtype, scale_is_plus_one=True)
        q, k, v = blk.proj["qkv"](y).chunk(3, dim=-1) if real_blk.fused_qkv else (blk.proj["q"](y), blk.proj["k"](y), blk.proj["v"](y))
        q = _rms_norm_fp32(q.reshape(batch, -1, real_blk.num_heads, head_dim), blk.q_norm.weight, _norm_eps(real_blk.q_norm, 1e-6), out_dtype=torch.float32)
        k = _rms_norm_fp32(k.reshape(batch, -1, real_blk.num_heads, head_dim), blk.k_norm.weight, _norm_eps(real_blk.k_norm, 1e-6), out_dtype=torch.float32)
        q = _apply_rope_split_half(q, rope_cs, out_dtype=dtype)
        k = _apply_rope_split_half(k, rope_cs, out_dtype=dtype)
        kv[:, i, 0].copy_(k.flatten(2))
        kv[:, i, 1].copy_(v)
        v4 = v.reshape(batch, -1, real_blk.num_heads, head_dim)
        attn_out = _attn_bhsd(q.transpose(1, 2), k.transpose(1, 2), v4.transpose(1, 2))
        x = _to_dtype(x + blk.proj["o"](attn_out).to(dtype) * mod_f[2], dtype)
        y2 = _modulated_rms_norm_fp32(x, blk.norm2.weight, mod_f[4], mod_f[3], _norm_eps(real_blk.norm2, 1e-6), dtype, scale_is_plus_one=True)
        hidden, gate = blk.proj["ffn_up_gate"](y2).chunk(2, dim=-1)
        x = _to_dtype(x + blk.proj["ffn_down"](_situ_fp32(hidden, gate, dtype)).to(dtype) * mod_f[5], dtype)
    return kv


def moss_preprocess_refs_streaming(module, source, refs: list, dtype: torch.dtype, device) -> torch.Tensor:
    from . import quant

    dev = torch.device(device)
    staging = quant._calib_stager(source, dev)
    small = quant._calib_small_cache(source, dev)
    stats = {}
    proxy = quant._CalibProxy(module, "", source, dev, dtype, stats, staging=staging, small=small)
    try:
        with torch.inference_mode():
            return moss_preprocess_refs(module, refs, dtype, dev, proxy=proxy)
    finally:
        proxy._ctx[6].clear()
        stats.clear()
        small.clear()
        staging.release()


def _flux_ids_for(h_orig: int, w_orig: int, ps: int, n_axes: int, device, *, index=0, h_offset=0, w_offset=0) -> torch.Tensor:
    h_len = (h_orig + (ps // 2)) // ps
    w_len = (w_orig + (ps // 2)) // ps
    ho = (h_offset + (ps // 2)) // ps
    wo = (w_offset + (ps // 2)) // ps
    ids = torch.zeros((h_len, w_len, n_axes), device=device, dtype=torch.float32)
    ids[:, :, 0] = float(index)
    ids[:, :, 1] = torch.linspace(ho, h_len - 1 + ho, steps=h_len, device=device, dtype=torch.float32).unsqueeze(1)
    ids[:, :, 2] = torch.linspace(wo, w_len - 1 + wo, steps=w_len, device=device, dtype=torch.float32).unsqueeze(0)
    return ids.reshape(1, h_len * w_len, n_axes)


def flux_rope(module, h_lat: int, w_lat: int, text_len: int, device, cache: dict = None, *, with_txt: bool = False):
    ps = module.patch_size
    h_p, w_p = h_lat // ps, w_lat // ps
    n_axes = len(module.axes_dim)
    key_img = ("flux_img5", id(module.pe_embedder), h_p, w_p, n_axes, str(device))
    rope_img = cache.get(key_img) if cache is not None else None
    if rope_img is None:
        ids = _flux_ids_for(h_lat, w_lat, ps, n_axes, device)
        rope_img = _embed_nd_cs(module.pe_embedder, ids)
        _rope_cache_put(cache, key_img, rope_img)
    if not with_txt:
        return rope_img
    txt_dims = tuple(getattr(module, "txt_ids_dims", ()) or ())
    key_txt = ("flux_txt", id(module.pe_embedder), text_len, n_axes, txt_dims, str(device))
    rope_txt = cache.get(key_txt) if cache is not None else None
    if rope_txt is None:
        txt_ids = torch.zeros((1, text_len, n_axes), device=device, dtype=torch.float32)
        if txt_dims:
            pos = torch.linspace(0, text_len - 1, steps=text_len, device=device, dtype=torch.float32) if text_len > 1 else torch.zeros((text_len,), device=device, dtype=torch.float32)
            for ax in txt_dims:
                txt_ids[:, :, ax] = pos
        rope_txt = _embed_nd_cs(module.pe_embedder, txt_ids)
        _rope_cache_put(cache, key_txt, rope_txt)
    return rope_img, rope_txt


def flux_pack_and_rope(module, x: torch.Tensor, refs, text_len: int, device, cache: dict = None, *, with_txt: bool = False, ref_method=None):
    # Matches forge-neo backend/nn/flux.py:558-630. x is already padded to ps.
    ps = module.patch_size
    b, _, h_lat, w_lat = x.shape
    img_tok, h_p, w_p = _patchify_2d(x, ps)
    if not refs:
        res = flux_rope(module, h_lat, w_lat, text_len, device, cache, with_txt=with_txt)
        return (img_tok, res[0], res[1]) if with_txt else (img_tok, res, None)
    n_axes = len(module.axes_dim)
    method = ref_method if ref_method is not None else getattr(module, "default_ref_method", "offset")
    ref_scale = float(getattr(module, "ref_index_scale", 10.0))
    tok_parts = [img_tok]
    id_parts = [_flux_ids_for(h_lat, w_lat, ps, n_axes, device)]
    h_acc = w_acc = 0
    index = 0.0
    ref_sig = []
    for ref in refs:
        rh_orig, rw_orig = int(ref.shape[-2]), int(ref.shape[-1])
        if method == "index":
            index += ref_scale
            ho, wo = 0, 0
        elif method == "uxo":
            index = 0.0
            ho = h_p * ps + h_acc
            wo = w_p * ps + w_acc
            h_acc += rh_orig
            w_acc += rw_orig
        else:
            index = 1.0
            ho, wo = 0, 0
            if rh_orig + h_acc > rw_orig + w_acc:
                wo = w_acc
            else:
                ho = h_acc
            h_acc = max(h_acc, rh_orig + ho)
            w_acc = max(w_acc, rw_orig + wo)
        r_pad = _pad_to_patch(ref.to(device=x.device, dtype=x.dtype), ps, mode="circular")
        rtok, _, _ = _patchify_2d(r_pad, ps)
        if b > 1 and rtok.shape[0] == 1:
            rtok = rtok.expand(b, -1, -1)
        tok_parts.append(rtok)
        id_parts.append(_flux_ids_for(rh_orig, rw_orig, ps, n_axes, device, index=index, h_offset=ho, w_offset=wo))
        ref_sig.append((rh_orig, rw_orig, index, ho, wo))
    img_all = torch.cat(tok_parts, dim=1)
    key_img = ("flux_edit_img", id(module.pe_embedder), h_p, w_p, n_axes, tuple(ref_sig), str(device))
    rope_img = cache.get(key_img) if cache is not None else None
    if rope_img is None:
        rope_img = _embed_nd_cs(module.pe_embedder, torch.cat(id_parts, dim=1))
        _rope_cache_put(cache, key_img, rope_img)
    rope_txt = flux_rope(module, h_lat, w_lat, text_len, device, cache, with_txt=True)[1] if with_txt else None
    return img_all, rope_img, rope_txt


def flux_unpack(out: torch.Tensor, h_lat: int, w_lat: int, ps: int, out_c: int) -> torch.Tensor:
    n_img = (h_lat // ps) * (w_lat // ps)
    return _unpatchify_2d(out[:, :n_img], h_lat, w_lat, ps, out_c)


def chroma_rope(module, h_lat: int, w_lat: int, device, cache: dict = None) -> torch.Tensor:
    ps = module.patch_size
    h_p, w_p = h_lat // ps, w_lat // ps
    key = ("chroma", id(module.pe_embedder), h_p, w_p, str(device))
    if cache is not None and key in cache:
        return cache[key]
    img_ids = torch.zeros((h_p, w_p, 3), device=device, dtype=torch.float32)
    img_ids[:, :, 1] = torch.arange(h_p, device=device, dtype=torch.float32).unsqueeze(1)
    img_ids[:, :, 2] = torch.arange(w_p, device=device, dtype=torch.float32).unsqueeze(0)
    rope_img = _embed_nd_cs(module.pe_embedder, img_ids.reshape(1, h_p * w_p, 3)).reshape(1, h_p, w_p, 1, -1, 2).contiguous()
    return _rope_cache_put(cache, key, rope_img)


def _pad_mult(n: int, m) -> int:
    return n if not m else ((n + m - 1) // m) * m


def lumina2_rope(module, h_lat: int, w_lat: int, text_len: int, device, cache: dict = None) -> tuple:
    ps = module.patch_size
    pad_m = getattr(module, "pad_tokens_multiple", None)
    h_p, w_p = h_lat // ps, w_lat // ps
    cap_pad_len = _pad_mult(text_len, pad_m)
    img_pad_len = _pad_mult(h_p * w_p, pad_m)
    key = ("lumina2", id(module.rope_embedder), h_p, w_p, cap_pad_len, img_pad_len, str(device))
    if cache is not None and key in cache:
        return cache[key]
    cap_ids = torch.zeros((1, cap_pad_len, 3), device=device, dtype=torch.float32)
    cap_ids[:, :, 0] = torch.arange(cap_pad_len, device=device, dtype=torch.float32) + 1.0

    img_ids = torch.zeros((1, img_pad_len, 3), device=device, dtype=torch.float32)
    n_img = h_p * w_p
    img_ids[:, :n_img, 0] = float(cap_pad_len + 1)
    img_ids[:, :n_img, 1] = torch.arange(h_p, device=device, dtype=torch.float32).view(-1, 1).expand(h_p, w_p).reshape(-1)
    img_ids[:, :n_img, 2] = torch.arange(w_p, device=device, dtype=torch.float32).view(1, -1).expand(h_p, w_p).reshape(-1)

    rope_cap = _embed_nd_cs(module.rope_embedder, cap_ids)
    rope_img = _embed_nd_cs(module.rope_embedder, img_ids)
    return _rope_cache_put(cache, key, (rope_cap, rope_img))


def _qwen_ids_for(h_orig: int, w_orig: int, ps: int, device, *, index=0, h_offset=0, w_offset=0) -> torch.Tensor:
    h_len = (h_orig + (ps // 2)) // ps
    w_len = (w_orig + (ps // 2)) // ps
    ho = (h_offset + (ps // 2)) // ps
    wo = (w_offset + (ps // 2)) // ps
    ids = torch.zeros((h_len, w_len, 3), device=device, dtype=torch.float32)
    ids[:, :, 0] = float(index)
    ids[:, :, 1] = torch.linspace(ho, h_len - 1 + ho, steps=h_len, device=device, dtype=torch.float32).unsqueeze(1) - (h_len // 2)
    ids[:, :, 2] = torch.linspace(wo, w_len - 1 + wo, steps=w_len, device=device, dtype=torch.float32).unsqueeze(0) - (w_len // 2)
    return ids.reshape(1, h_len * w_len, 3)


def qwen_rope(module, h_lat: int, w_lat: int, text_len: int, device, cache: dict = None) -> tuple:
    ps = module.patch_size
    h_p, w_p = h_lat // ps, w_lat // ps
    txt_start = max(h_p // 2, w_p // 2)
    key_img = ("qwen_img5", id(module.pe_embedder), h_p, w_p, str(device))
    rope_img = cache.get(key_img) if cache is not None else None
    if rope_img is None:
        rope_img = _embed_nd_cs(module.pe_embedder, _qwen_ids_for(h_lat, w_lat, ps, device))
        _rope_cache_put(cache, key_img, rope_img)
    key_txt = ("qwen_txt", id(module.pe_embedder), txt_start, text_len, str(device))
    rope_txt = cache.get(key_txt) if cache is not None else None
    if rope_txt is None:
        txt_ids = torch.arange(txt_start, txt_start + text_len, device=device, dtype=torch.float32).reshape(1, -1, 1).expand(1, text_len, 3)
        rope_txt = _embed_nd_cs(module.pe_embedder, txt_ids)
        _rope_cache_put(cache, key_txt, rope_txt)
    return rope_img, rope_txt


def qwen_pack_and_rope(module, x: torch.Tensor, refs, text_len: int, device, cache: dict = None, *, ref_method=None):
    # Matches forge-neo backend/nn/qwen.py:371-429. x is 5D (B, C, 1, H, W) padded to ps.
    ps = module.patch_size
    b, _, _, h_lat, w_lat = x.shape
    img_tok, h_p, w_p = _patchify_2d(x.squeeze(2), ps)
    if not refs:
        rope_img, rope_txt = qwen_rope(module, h_lat, w_lat, text_len, device, cache)
        return img_tok, rope_img, rope_txt
    index_method = (ref_method if ref_method is not None else "index") == "index"
    tok_parts = [img_tok]
    id_parts = [_qwen_ids_for(h_lat, w_lat, ps, device)]
    h_acc = w_acc = 0
    index = 0
    ref_sig = []
    for ref in refs:
        r5 = ref.unsqueeze(2) if ref.ndim == 4 else ref
        rh_orig, rw_orig = int(r5.shape[-2]), int(r5.shape[-1])
        if index_method:
            index += 1
            ho, wo = 0, 0
        else:
            index = 1
            ho, wo = 0, 0
            if rh_orig + h_acc > rw_orig + w_acc:
                wo = w_acc
            else:
                ho = h_acc
            h_acc = max(h_acc, rh_orig + ho)
            w_acc = max(w_acc, rw_orig + wo)
        r_pad = _pad_to_patch(r5.to(device=x.device, dtype=x.dtype), ps, mode="circular")
        rtok, _, _ = _patchify_2d(r_pad.squeeze(2), ps)
        if b > 1 and rtok.shape[0] == 1:
            rtok = rtok.expand(b, -1, -1)
        tok_parts.append(rtok)
        id_parts.append(_qwen_ids_for(rh_orig, rw_orig, ps, device, index=index, h_offset=ho, w_offset=wo))
        ref_sig.append((rh_orig, rw_orig, index, ho, wo))
    img_all = torch.cat(tok_parts, dim=1)
    key_img = ("qwen_edit_img", id(module.pe_embedder), h_p, w_p, tuple(ref_sig), str(device))
    rope_img = cache.get(key_img) if cache is not None else None
    if rope_img is None:
        rope_img = _embed_nd_cs(module.pe_embedder, torch.cat(id_parts, dim=1))
        _rope_cache_put(cache, key_img, rope_img)
    _, rope_txt = qwen_rope(module, h_lat, w_lat, text_len, device, cache)
    return img_all, rope_img, rope_txt


def qwen_unpack(out: torch.Tensor, h_lat: int, w_lat: int, ps: int, out_c: int) -> torch.Tensor:
    n_img = (h_lat // ps) * (w_lat // ps)
    return _unpatchify_2d(out[:, :n_img], h_lat, w_lat, ps, out_c).unsqueeze(2)


def qwen21_rope(module, h: int, w: int, text_len: int, device, cache: dict = None) -> tuple:
    key = ("qwen21", id(module.pe_embedder), h, w, text_len, str(device))
    if cache is not None and key in cache:
        return cache[key]
    txt_ids = torch.arange(text_len, device=device, dtype=torch.float32).reshape(1, -1, 1).expand(1, text_len, 3)
    hh = torch.arange(h, device=device, dtype=torch.float32) - (h - h // 2)
    ww = torch.arange(w, device=device, dtype=torch.float32) - (w - w // 2)
    img_ids = torch.stack(
        [torch.full((h, w), float(text_len), device=device, dtype=torch.float32), hh[:, None].expand(h, w), ww[None, :].expand(h, w)],
        dim=-1,
    ).reshape(1, h * w, 3)
    rope_txt = _embed_nd_cs(module.pe_embedder, txt_ids)
    rope_img = _embed_nd_cs(module.pe_embedder, img_ids).reshape(1, h, w, 1, -1, 2).contiguous()
    return _rope_cache_put(cache, key, (rope_img, rope_txt))


def qwen21_edit_inputs(module, h: int, w: int, text_len: int, refs, image_slots, in_channels: int, dtype: torch.dtype, device, cache: dict = None) -> dict:
    # Matches forge-neo backend/nn/qwen21.py:179-208.
    mask_neg = -1e4
    if not refs:
        rope_img, rope_txt = qwen21_rope(module, h, w, text_len, device, cache)
        zkey = ("qwen21_zero_ref", int(in_channels), str(dtype), str(device))
        ref_zero = cache.get(zkey) if cache is not None else None
        if ref_zero is None:
            ref_zero = torch.zeros((1, 1, int(in_channels)), dtype=dtype, device=device)
            ref_zero._trt_static_zero = True
            _rope_cache_put(cache, zkey, ref_zero)
        gkey = ("qwen21_t2i_prefix", text_len, str(dtype), str(device))
        cached = cache.get(gkey) if cache is not None else None
        if cached is None:
            gather = torch.arange(text_len, dtype=torch.int64, device=device)
            idx = torch.arange(text_len, device=device)
            allowed = idx.unsqueeze(0) <= idx.unsqueeze(1)
            mask = torch.where(allowed, 0.0, mask_neg).to(dtype=dtype).reshape(1, 1, text_len, text_len).contiguous()
            cached = (gather, mask)
            _rope_cache_put(cache, gkey, cached)
        return {
            "rope_img": rope_img,
            "rope_txt": rope_txt,
            "ref_tokens": ref_zero,
            "prefix_gather": cached[0],
            "prefix_mask": cached[1],
        }
    slots_in = list(image_slots or [])
    slots = (slots_in + [text_len] * len(refs))[: len(refs)]
    bounds = [0] + slots + [text_len]
    b_ref = max(r.shape[0] for r in refs)
    ref_parts = []
    ref_offsets = []
    cur_ref = 0
    for r in refs:
        rt = r.to(device=device, dtype=dtype)
        if rt.shape[0] != b_ref:
            rt = rt.expand(b_ref, *rt.shape[1:]) if rt.shape[0] == 1 else rt[:b_ref]
        toks = rt.flatten(2).transpose(1, 2)
        ref_parts.append(toks)
        ref_offsets.append((cur_ref, cur_ref + toks.shape[1], int(rt.shape[-2]), int(rt.shape[-1])))
        cur_ref += toks.shape[1]
    ref_tokens = torch.cat(ref_parts, dim=1).contiguous()

    # Build prefix_gather, prefix_mask, and running-cursor RoPE matching qwen21.py:184-207
    ref_sig = tuple((rh, rw) for _, _, rh, rw in ref_offsets)
    mkey = ("qwen21_edit_meta", id(module.pe_embedder), h, w, text_len, tuple(slots), ref_sig, str(dtype), str(device))
    meta = cache.get(mkey) if cache is not None else None
    if meta is None:
        gather_parts = []
        prefix_ids = []
        segs = []
        pos, length = 0, 0
        for seg_i, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
            s_c = max(0, min(int(start), text_len))
            e_c = max(0, min(int(end), text_len))
            n = e_c - s_c
            if n > 0:
                gather_parts.append(torch.arange(s_c, e_c, dtype=torch.int64, device=device))
                prefix_ids.append(torch.arange(pos, pos + n, device=device, dtype=torch.float32).unsqueeze(1).expand(n, 3))
                segs.append(("txt", length, length + n))
                pos += n
                length += n
            if seg_i < len(ref_offsets):
                r_off, r_end, rh, rw = ref_offsets[seg_i]
                nr = r_end - r_off
                gather_parts.append(torch.arange(text_len + r_off, text_len + r_end, dtype=torch.int64, device=device))
                hh = torch.arange(rh, device=device, dtype=torch.float32) - (rh - rh // 2) + 0.5 * (rh % 2 - h % 2)
                ww = torch.arange(rw, device=device, dtype=torch.float32) - (rw - rw // 2) + 0.5 * (rw % 2 - w % 2)
                prefix_ids.append(
                    torch.stack([torch.full((rh, rw), float(pos), device=device, dtype=torch.float32), hh[:, None].expand(rh, rw), ww[None, :].expand(rh, rw)], dim=-1).flatten(0, 1)
                )
                segs.append(("ref", length, length + nr))
                pos += max(rh, rw)
                length += nr
        # Target image RoPE at running cursor `pos`
        hh_t = torch.arange(h, device=device, dtype=torch.float32) - (h - h // 2)
        ww_t = torch.arange(w, device=device, dtype=torch.float32) - (w - w // 2)
        tgt_ids = torch.stack(
            [torch.full((h, w), float(pos), device=device, dtype=torch.float32), hh_t[:, None].expand(h, w), ww_t[None, :].expand(h, w)],
            dim=-1,
        ).reshape(1, h * w, 3)
        rope_prefix = _embed_nd_cs(module.pe_embedder, torch.cat(prefix_ids, dim=0).unsqueeze(0))
        rope_img = _embed_nd_cs(module.pe_embedder, tgt_ids).reshape(1, h, w, 1, -1, 2).contiguous()
        gather = torch.cat(gather_parts, dim=0)
        allowed = torch.zeros((length, length), dtype=torch.bool, device=device)
        for kind, s0, s1 in segs:
            if kind == "txt":
                allowed[s0:s1, :s1] = torch.ones((s1 - s0, s1), dtype=torch.bool, device=device).tril(s0)
            else:
                allowed[s0:s1, :s1] = True
        mask = torch.where(allowed, 0.0, mask_neg).to(dtype=dtype).reshape(1, 1, length, length).contiguous()
        meta = (rope_img, rope_prefix, gather, mask)
        _rope_cache_put(cache, mkey, meta)
    return {
        "rope_img": meta[0],
        "rope_txt": meta[1],
        "ref_tokens": ref_tokens,
        "prefix_gather": meta[2],
        "prefix_mask": meta[3],
    }


def _krea2_ids_for(index: int, gh: int, gw: int, device) -> torch.Tensor:
    ids = torch.zeros((gh, gw, 3), device=device, dtype=torch.float32)
    ids[:, :, 0] = float(index)
    ids[:, :, 1] = torch.arange(gh, device=device, dtype=torch.float32).unsqueeze(1)
    ids[:, :, 2] = torch.arange(gw, device=device, dtype=torch.float32).unsqueeze(0)
    return ids.reshape(1, gh * gw, 3)


def _adaptive_resize_area_center(t: torch.Tensor, target_w: int, target_h: int) -> torch.Tensor:
    # Matches forge-neo backend/utils.py:adaptive_resize(ref, W, H, "area", "center").
    oh, ow = int(t.shape[-2]), int(t.shape[-1])
    if oh == target_h and ow == target_w:
        return t
    old_aspect = ow / oh
    new_aspect = target_w / target_h
    if old_aspect > new_aspect:
        crop_w = round(ow - ow * (new_aspect / old_aspect))
        x0 = crop_w // 2
        t = t[:, :, :, x0 : ow - (crop_w - x0)]
    elif old_aspect < new_aspect:
        crop_h = round(oh - oh * (old_aspect / new_aspect))
        y0 = crop_h // 2
        t = t[:, :, y0 : oh - (crop_h - y0), :]
    return F.interpolate(t.float(), size=(target_h, target_w), mode="area").to(t.dtype)


def krea2_rope(module, h_lat: int, w_lat: int, device, cache: dict = None) -> torch.Tensor:
    ps = module.patch
    h_p, w_p = h_lat // ps, w_lat // ps
    key = ("krea2_5", id(module.pe_embedder), h_p, w_p, str(device))
    if cache is not None and key in cache:
        return cache[key]
    rope_img = _embed_nd_cs(module.pe_embedder, _krea2_ids_for(0, h_p, w_p, device))
    return _rope_cache_put(cache, key, rope_img)


def krea2_pack_and_rope(module, x: torch.Tensor, refs, device, cache: dict = None):
    # Matches forge-neo backend/nn/krea.py:248-304. x is 5D (B, C, 1, H, W) padded to ps.
    ps = module.patch
    x4 = x.squeeze(2)
    b, _, h_lat, w_lat = x4.shape
    img_tok, h_p, w_p = _patchify_2d(x4, ps)
    if not refs:
        return img_tok, krea2_rope(module, h_lat, w_lat, device, cache)
    tok_parts = []
    id_parts = []
    ref_grids = []
    for i, ref in enumerate(refs):
        r4 = ref.squeeze(2) if ref.ndim == 5 else ref
        r4 = r4.to(device=x4.device, dtype=x4.dtype)
        if r4.shape[-2] != h_lat or r4.shape[-1] != w_lat:
            r4 = _adaptive_resize_area_center(r4, w_lat, h_lat)
        r4 = _pad_to_patch(r4, ps, mode="replicate")
        rtok, gh, gw = _patchify_2d(r4, ps)
        if b > 1 and rtok.shape[0] == 1:
            rtok = rtok.expand(b, -1, -1)
        tok_parts.append(rtok)
        id_parts.append(_krea2_ids_for(i + 1, gh, gw, device))
        ref_grids.append((gh, gw))
    # Krea 2 sequence order is (context, *refs, img)
    tok_parts.append(img_tok)
    id_parts.append(_krea2_ids_for(0, h_p, w_p, device))
    img_all = torch.cat(tok_parts, dim=1)
    key = ("krea2_edit", id(module.pe_embedder), h_p, w_p, tuple(ref_grids), str(device))
    rope_img = cache.get(key) if cache is not None else None
    if rope_img is None:
        rope_img = _embed_nd_cs(module.pe_embedder, torch.cat(id_parts, dim=1))
        _rope_cache_put(cache, key, rope_img)
    return img_all, rope_img


def krea2_unpack(out: torch.Tensor, h_lat: int, w_lat: int, ps: int, out_c: int) -> torch.Tensor:
    n_img = (h_lat // ps) * (w_lat // ps)
    # Krea 2 appends noisy img AFTER refs: slice trailing n_img tokens.
    return _unpatchify_2d(out[:, -n_img:], h_lat, w_lat, ps, out_c).unsqueeze(2)


# ---------------------------------------------------------------------------
# PixelDiT (PidNet)
# ---------------------------------------------------------------------------

def _pid_sincos_1d(embed_dim: int, length: int, device, dtype: torch.dtype) -> torch.Tensor:
    half = embed_dim // 2
    omega = torch.arange(half, device=device, dtype=torch.float32) / float(half)
    omega = 1.0 / (10000.0 ** omega)
    pos = torch.arange(length, device=device, dtype=torch.float32)
    out = pos[:, None] * omega[None, :]
    return torch.cat([torch.sin(out), torch.cos(out)], dim=1).to(dtype=dtype)


def _pid_timestep_emb(t_embedder, timesteps: torch.Tensor, compute_dtype: torch.dtype) -> torch.Tensor:
    dim = int(getattr(t_embedder, "frequency_embedding_size", 256))
    max_period = float(getattr(t_embedder, "max_period", 10))
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=timesteps.device) / float(half))
    args = timesteps.reshape(-1, 1).float() * freqs[None, :]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return t_embedder.mlp(emb.to(compute_dtype))


def _pid_gate(gate, x: torch.Tensor, lq: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    content_logit = gate.content_proj(torch.cat([x, lq], dim=-1))
    log_alpha = gate.log_alpha.reshape(1, 1, 1).float()
    sigma_offset = -log_alpha.exp() * sigma.float().reshape(-1, 1, 1)
    g = torch.sigmoid(content_logit.float() + sigma_offset)
    return x + (g * lq.float()).to(x.dtype)


def _pid_is_identity(mod) -> bool:
    return isinstance(getattr(mod, "_mod", mod), torch.nn.Identity)


def pid_traceable_forward(
    module,
    x: torch.Tensor,
    timesteps: torch.Tensor,
    context: torch.Tensor,
    lq_aligned: torch.Tensor,
    degrade_sigma: torch.Tensor,
    rope_patch: torch.Tensor,
    rope_pit: torch.Tensor,
    rope_txt: torch.Tensor,
    pix_pos_w: torch.Tensor,
    pix_pos_h: torch.Tensor,
    *,
    fp32_residual: bool = False,
    attn_fn=None,
):
    b, c, h, w = x.shape
    ps = int(module.patch_size)
    hs, ws = h // ps, w // ps
    l_img = hs * ws
    compute_dtype = x.dtype
    res_dtype = torch.float32 if (fp32_residual or compute_dtype == torch.float16) else compute_dtype

    feat = module.lq_proj.latent_proj(lq_aligned)
    tokens_lq = feat.permute(0, 2, 3, 1).reshape(b, l_img, feat.shape[1])
    lq_features = [head(tokens_lq) for head in module.lq_proj.output_heads]
    pit_lq_feature = module.lq_proj.pit_head(tokens_lq) if module.lq_proj.pit_head is not None else None

    x_patches = x.reshape(b, c, hs, ps, ws, ps).permute(0, 2, 4, 1, 3, 5).reshape(b, l_img, c * ps * ps)
    t_emb = _pid_timestep_emb(module.t_embedder, timesteps, compute_dtype).reshape(b, 1, module.hidden_size)

    l_txt = context.shape[1]
    y_emb = module.y_embedder.proj(context)
    if not _pid_is_identity(module.y_embedder.norm):
        y_emb = _rms_norm_fp32(y_emb, module.y_embedder.norm.weight, _norm_eps(module.y_embedder.norm, 1e-6), out_dtype=compute_dtype)
    y_emb = (y_emb + module.y_pos_embedding[:, :l_txt, :].to(compute_dtype)).to(res_dtype)
    condition = F.silu(t_emb)

    s = module.s_embedder.proj(x_patches)
    if not _pid_is_identity(module.s_embedder.norm):
        s = _rms_norm_fp32(s, module.s_embedder.norm.weight, _norm_eps(module.s_embedder.norm, 1e-6), out_dtype=compute_dtype)
    s = s.to(res_dtype)

    h_p = int(module.num_groups)
    d_p = int(module.hidden_size) // h_p
    rope_p = _rope_pair(rope_patch)
    rope_t = _rope_pair(rope_txt)
    use_txt_rope = bool(getattr(module, "use_text_rope", True))

    for i, blk in enumerate(module.patch_blocks):
        if module.lq_proj.is_gate_active(i):
            oi = module.lq_proj.output_index(i)
            if oi < len(lq_features):
                s = _pid_gate(module.lq_proj.gate_modules[oi], _to_dtype(s, compute_dtype), lq_features[oi], degrade_sigma).to(res_dtype)
        sm_x, sc_x, gm_x, sml_x, scl_x, gml_x = blk.adaLN_modulation_img(condition).chunk(6, dim=-1)
        sm_y, sc_y, gm_y, sml_y, scl_y, gml_y = blk.adaLN_modulation_txt(condition).chunk(6, dim=-1)

        xn = _rms_norm_fp32(s, blk.norm_x1.weight, _norm_eps(blk.norm_x1, 1e-6), out_dtype=compute_dtype)
        xn = xn * (1 + sc_x) + sm_x
        yn = _rms_norm_fp32(y_emb, blk.norm_y1.weight, _norm_eps(blk.norm_y1, 1e-6), out_dtype=compute_dtype)
        yn = yn * (1 + sc_y) + sm_y

        attn = blk.attn
        qx, kx, vx = attn.qkv_x(xn).reshape(b, l_img, 3, h_p, d_p).unbind(2)
        qx = _apply_rope_interleaved(_rms_norm_fp32(qx, attn.q_norm_x.weight, _norm_eps(attn.q_norm_x, 1e-6), out_dtype=torch.float32), rope_p, out_dtype=compute_dtype)
        kx = _apply_rope_interleaved(_rms_norm_fp32(kx, attn.k_norm_x.weight, _norm_eps(attn.k_norm_x, 1e-6), out_dtype=torch.float32), rope_p, out_dtype=compute_dtype)

        qy, ky, vy = attn.qkv_y(yn).reshape(b, l_txt, 3, h_p, d_p).unbind(2)
        if use_txt_rope:
            qy = _apply_rope_interleaved(_rms_norm_fp32(qy, attn.q_norm_y.weight, _norm_eps(attn.q_norm_y, 1e-6), out_dtype=torch.float32), rope_t, out_dtype=compute_dtype)
            ky = _apply_rope_interleaved(_rms_norm_fp32(ky, attn.k_norm_y.weight, _norm_eps(attn.k_norm_y, 1e-6), out_dtype=torch.float32), rope_t, out_dtype=compute_dtype)
        else:
            qy = _rms_norm_fp32(qy, attn.q_norm_y.weight, _norm_eps(attn.q_norm_y, 1e-6), out_dtype=compute_dtype)
            ky = _rms_norm_fp32(ky, attn.k_norm_y.weight, _norm_eps(attn.k_norm_y, 1e-6), out_dtype=compute_dtype)

        q_j = torch.cat([qy, qx], dim=1).transpose(1, 2)
        k_j = torch.cat([ky, kx], dim=1).transpose(1, 2)
        v_j = torch.cat([vy, vx], dim=1).transpose(1, 2)
        out_j = _attn_bhsd(q_j, k_j, v_j, attn_fn)
        out_y, out_x = out_j[:, :l_txt, :], out_j[:, l_txt:, :]

        s = s + (gm_x * attn.proj_x(out_x)).to(res_dtype)
        y_emb = y_emb + (gm_y * attn.proj_y(out_y)).to(res_dtype)
        s = s + (gml_x * blk.mlp_x(_rms_norm_fp32(s, blk.norm_x2.weight, _norm_eps(blk.norm_x2, 1e-6), out_dtype=compute_dtype) * (1 + scl_x) + sml_x)).to(res_dtype)
        y_emb = y_emb + (gml_y * blk.mlp_y(_rms_norm_fp32(y_emb, blk.norm_y2.weight, _norm_eps(blk.norm_y2, 1e-6), out_dtype=compute_dtype) * (1 + scl_y) + sml_y)).to(res_dtype)

    s = F.silu(t_emb + _to_dtype(s, compute_dtype))
    if pit_lq_feature is not None and module.pit_lq_gate is not None:
        s = _pid_gate(module.pit_lq_gate, s, pit_lq_feature, degrade_sigma)

    s_cond = s.reshape(b * l_img, module.hidden_size)
    p2 = ps * ps
    pix_d = int(module.pixel_hidden_size)
    half = pix_d // 2
    xp = module.pixel_embedder.proj(x.permute(0, 2, 3, 1))
    xp = torch.cat([xp[..., :half] + pix_pos_w, xp[..., half:] + pix_pos_h], dim=-1)
    x_pixels = xp.reshape(b, hs, ps, ws, ps, pix_d).permute(0, 1, 3, 2, 4, 5).reshape(b * l_img, p2, pix_d).to(res_dtype)

    rope_pit_pair = _rope_pair(rope_pit)
    for blk in module.pixel_blocks:
        sm_m, sc_m, gm_m = blk.adaLN_modulation_msa(s_cond).reshape(b * l_img, p2, 3 * pix_d).chunk(3, dim=-1)
        xn = _rms_norm_fp32(x_pixels, blk.norm1.weight, _norm_eps(blk.norm1, 1e-6), out_dtype=compute_dtype) * (1 + sc_m) + sm_m
        x_comp = blk.compress_to_attn(xn.reshape(b * l_img, p2 * pix_d)).reshape(b, l_img, blk.attn_dim)
        pa = blk.attn
        hq, dq = int(pa.num_heads), int(pa.head_dim)
        qp, kp, vp = pa.qkv(x_comp).reshape(b, l_img, 3, hq, dq).unbind(2)
        qp = _apply_rope_interleaved(_rms_norm_fp32(qp, pa.q_norm.weight, _norm_eps(pa.q_norm, 1e-6), out_dtype=torch.float32), rope_pit_pair, out_dtype=compute_dtype)
        kp = _apply_rope_interleaved(_rms_norm_fp32(kp, pa.k_norm.weight, _norm_eps(pa.k_norm, 1e-6), out_dtype=torch.float32), rope_pit_pair, out_dtype=compute_dtype)
        ao = pa.proj(_attn_bhsd(qp.transpose(1, 2), kp.transpose(1, 2), vp.transpose(1, 2), attn_fn))
        ae = blk.expand_from_attn(ao.reshape(b * l_img, blk.attn_dim)).reshape(b * l_img, p2, pix_d)
        x_pixels = x_pixels + (gm_m * ae).to(res_dtype)

        sm_l, sc_l, gm_l = blk.adaLN_modulation_mlp(s_cond).reshape(b * l_img, p2, 3 * pix_d).chunk(3, dim=-1)
        ml_in = _rms_norm_fp32(x_pixels, blk.norm2.weight, _norm_eps(blk.norm2, 1e-6), out_dtype=compute_dtype) * (1 + sc_l) + sm_l
        x_pixels = x_pixels + (gm_l * blk.mlp(ml_in)).to(res_dtype)

    x_pixels = module.final_layer.linear(_rms_norm_fp32(x_pixels, module.final_layer.norm.weight, _norm_eps(module.final_layer.norm, 1e-6), out_dtype=compute_dtype))
    out_c = int(module.out_channels)
    return x_pixels.reshape(b, hs, ws, ps, ps, out_c).permute(0, 5, 1, 3, 2, 4).reshape(b, out_c, h, w)


def pid_align_lq(lq_proj, lq_latent: torch.Tensor, hs: int, ws: int) -> torch.Tensor:
    f = int(getattr(lq_proj, "latent_unpatchify_factor", 1) or 1)
    if f > 1:
        b, c, h, w = lq_latent.shape
        lq_latent = lq_latent.reshape(b, c // (f * f), f, f, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // (f * f), h * f, w * f)
    b, z_dim = lq_latent.shape[:2]
    if float(getattr(lq_proj, "z_to_patch_ratio", 1.0)) >= 1.0:
        if lq_latent.shape[2] != hs or lq_latent.shape[3] != ws:
            return F.interpolate(lq_latent, size=(hs, ws), mode="nearest")
        return lq_latent
    ff = int(lq_proj.latent_fold_factor)
    zh, zw = hs * ff, ws * ff
    if lq_latent.shape[2] != zh or lq_latent.shape[3] != zw:
        lq_latent = F.interpolate(lq_latent, size=(zh, zw), mode="nearest")
    return lq_latent.reshape(b, z_dim, hs, ff, ws, ff).permute(0, 1, 3, 5, 2, 4).reshape(b, z_dim * ff * ff, hs, ws)


def _pid_pe_to_cs(pe: torch.Tensor) -> torch.Tensor:
    # pe: (L, D//2, 2, 2) -> (1, L, 1, D//2, 2) FP32 (cos, sin)
    return torch.stack([pe[..., 0, 0], pe[..., 1, 0]], dim=-1).float().reshape(1, pe.shape[0], 1, pe.shape[1], 2).contiguous()


def pid_ropes(module, hs: int, ws: int, l_txt: int, device, cache: dict = None) -> tuple:
    kp = ("pid_rope_p", id(module), hs, ws, str(device))
    kt = ("pid_rope_t", id(module), l_txt, str(device))
    pair = cache.get(kp) if cache is not None else None
    if pair is None:
        pe_patch = module._fetch_patch_pos(hs, ws, device, torch.float32)
        pe_pit = module.pixel_blocks[0]._fetch_pos(hs, ws, device, torch.float32)
        pair = (_pid_pe_to_cs(pe_patch), _pid_pe_to_cs(pe_pit))
        _rope_cache_put(cache, kp, pair)
    r_txt = cache.get(kt) if cache is not None else None
    if r_txt is None:
        pe_txt = module._fetch_text_pos(l_txt, device, torch.float32)
        r_txt = _pid_pe_to_cs(pe_txt)
        _rope_cache_put(cache, kt, r_txt)
    return pair[0], pair[1], r_txt


def pid_pixel_pos(module, h: int, w: int, dtype: torch.dtype, device, cache: dict = None) -> tuple:
    half = int(module.pixel_hidden_size) // 2
    kw = ("pid_pix_w", half, w, str(dtype), str(device))
    kh = ("pid_pix_h", half, h, str(dtype), str(device))
    pw = cache.get(kw) if cache is not None else None
    if pw is None:
        pw = _pid_sincos_1d(half, w, device, dtype).reshape(1, 1, w, half).contiguous()
        _rope_cache_put(cache, kw, pw)
    ph = cache.get(kh) if cache is not None else None
    if ph is None:
        ph = _pid_sincos_1d(half, h, device, dtype).reshape(1, h, 1, half).contiguous()
        _rope_cache_put(cache, kh, ph)
    return pw, ph

