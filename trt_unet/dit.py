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


def _qk_attn(q, k, v, b, n_heads, head_dim, q_norm, k_norm, compute_dtype, rope_cs=None, attn_fn=None) -> torch.Tensor:
    norm_dt = torch.float32 if rope_cs is not None else compute_dtype
    q = _rms_norm_fp32(q.reshape(b, -1, n_heads, head_dim), q_norm.weight, _norm_eps(q_norm, 1e-6), out_dtype=norm_dt)
    k = _rms_norm_fp32(k.reshape(b, -1, n_heads, head_dim), k_norm.weight, _norm_eps(k_norm, 1e-6), out_dtype=norm_dt)
    if rope_cs is not None:
        q = _apply_rope_split_half(q, rope_cs, out_dtype=compute_dtype)
        k = _apply_rope_split_half(k, rope_cs, out_dtype=compute_dtype)
    v = v.reshape(b, -1, n_heads, head_dim)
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
    b, c, t, _, _ = x.shape
    compute_dtype = x.dtype
    ps, pt = module.patch_spatial, module.patch_temporal
    if module.x_embedder.dim > module.in_channels * ps * ps * pt:
        x_in, c_in = torch.cat([x, torch.zeros_like(x[:, :1])], dim=1), c + 1
    else:
        x_in, c_in = x, c
    h_p, w_p = rope.shape[1], rope.shape[2]
    patches = x_in.reshape(b, c_in, t // pt, pt, h_p, ps, w_p, ps).permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(b, -1, c_in * pt * ps * ps)
    x_seq = module.x_embedder.proj[1](patches)

    t_sin = _sinusoidal_emb(timesteps.reshape(-1).float(), module.t_embedder[0].num_channels // 2).reshape(b, 1, -1).to(compute_dtype)
    t_emb, adaln_lora = module.t_embedder[1](t_sin)
    t_emb = _rms_norm_fp32(t_emb, module.t_embedding_norm.weight, _norm_eps(module.t_embedding_norm, 1e-6), out_dtype=compute_dtype)
    t_silu = F.silu(t_emb)
    rope_seq = _rope_pair(rope.reshape(1, -1, 1, rope.shape[-2], 2))

    x_res = x_seq.float() if (fp32_residual or compute_dtype == torch.float16) else x_seq
    for block in module.blocks:
        x_res = _anima_block(block, x_res, t_emb, t_silu, adaln_lora, context, rope_seq, compute_dtype, attn_fn=attn_fn)

    fl = module.final_layer
    shift_f, scale_f = (_anima_adaln(fl.adaln_modulation, t_emb, t_silu) + adaln_lora[:, :, : 2 * fl.hidden_size]).chunk(2, dim=-1)
    out = fl.linear(_adaln_layer_norm_fp32(x_res, scale_f, shift_f, 1e-6, compute_dtype))
    out_c = module.out_channels
    return out.reshape(b, 1, h_p, w_p, ps, ps, pt, out_c).permute(0, 7, 1, 6, 2, 4, 3, 5).reshape(b, out_c, pt, h_p * ps, w_p * ps)


# ---------------------------------------------------------------------------
# MOSS-Image
# ---------------------------------------------------------------------------

def _moss_block(block, x_res: torch.Tensor, mod_f: tuple, rope_all, head_dim: int, compute_dtype: torch.dtype, attn_fn=None) -> torch.Tensor:
    b, res_dtype = x_res.shape[0], x_res.dtype
    y = _modulated_rms_norm_fp32(x_res, block.norm1.weight, mod_f[1], mod_f[0], _norm_eps(block.norm1, 1e-6), compute_dtype, scale_is_plus_one=True)
    q, k, v = block.proj["qkv"](y).chunk(3, dim=-1) if block.fused_qkv else (block.proj["q"](y), block.proj["k"](y), block.proj["v"](y))
    attn_out = _qk_attn(q, k, v, b, block.num_heads, head_dim, block.q_norm, block.k_norm, compute_dtype, rope_all, attn_fn)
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
        out = _moss_block(block, x_res, mod_f, rope_all, head_dim, compute_dtype, attn_fn=attn_fn)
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
    b, c, h, w = x.shape
    ps = module.patch_size
    compute_dtype = x.dtype
    res_dtype = torch.float32 if (fp32_residual or compute_dtype == torch.float16) else compute_dtype
    h_p, w_p = rope_img.shape[1], rope_img.shape[2]
    head_dim = rope_img.shape[-2] * 2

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
    b, c, _, _, _ = x.shape
    ps = module.patch_size
    h_p, w_p = rope_img.shape[1], rope_img.shape[2]
    compute_dtype = x.dtype
    res_dtype = torch.float32 if (fp32_residual or compute_dtype == torch.float16) else compute_dtype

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

    # 2-segment block-causal attention: causal self-attention on text prefix, full attention from image to [text, image].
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
    *,
    fp32_residual: bool = False,
    attn_fn=None,
):
    b, c, h, w = x.shape
    compute_dtype = x.dtype
    res_dtype = torch.float32 if (fp32_residual or compute_dtype == torch.float16) else compute_dtype
    prefix_len = context.shape[1]

    ti = module.txt_in
    txt = ti.out_layer(F.gelu(ti.in_layer(_rms_norm_fp32(context, ti.text_norm.weight, _norm_eps(ti.text_norm, 1e-6), out_dtype=compute_dtype, add_one=True)), approximate="tanh"))
    img = module.img_in(x.reshape(b, c, -1).transpose(1, 2))
    x_res = torch.cat((txt, img), dim=1).to(res_dtype)

    # Match qwen21.py:223-226 exact timestep rounding and [t, 0] dual modulation.
    t = ((timesteps.reshape(-1) * 1000.0).to(compute_dtype) / 1000.0).to(compute_dtype)
    t_cat = torch.cat((t, torch.zeros((1,), device=x.device, dtype=compute_dtype)), dim=0)
    temb = module.time_text_embed.timestep_embedder(_sinusoidal_emb(1000.0 * t_cat.float(), 128).to(compute_dtype))
    s1, g1, s2, g2 = module.modulation(temb).chunk(4, dim=-1)
    g1, g2 = g1.tanh(), g2.tanh()
    split = lambda p: (p[-1:].unsqueeze(1), p[:-1].unsqueeze(1))
    mod = (split(s1), split(g1), split(s2), split(g2))

    rope_all = torch.cat((rope_txt, rope_img.reshape(1, -1, 1, rope_img.shape[-2], 2)), dim=1)
    if attn_fn is not None:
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
    b, c, _, _, _ = x.shape
    ps = module.patch
    h_p, w_p = rope_img.shape[1], rope_img.shape[2]
    compute_dtype = x.dtype
    res_dtype = torch.float32 if (fp32_residual or compute_dtype == torch.float16) else compute_dtype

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
    return out.reshape(b, h_p, w_p, module.channels, ps, ps).permute(0, 3, 1, 4, 2, 5).reshape(b, module.channels, 1, h_p * ps, w_p * ps)


# ---------------------------------------------------------------------------
# Cached runtime RoPE builders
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


def anima_rope(module, h_lat: int, w_lat: int, device, cache: dict = None) -> torch.Tensor:
    ps = module.patch_spatial
    h_p, w_p = h_lat // ps, w_lat // ps
    key = ("anima", h_p, w_p, str(device))
    if cache is not None and key in cache:
        return cache[key]
    dummy = torch.empty((1, 1, h_p, w_p, 1), device=device, dtype=torch.float32)
    pe = module.pos_embedder(dummy, device=device)
    rope = torch.stack([pe[..., 0, 0], pe[..., 1, 0]], dim=-1).reshape(1, h_p, w_p, 1, -1, 2).contiguous()
    return _rope_cache_put(cache, key, rope)


def moss_rope(module, h: int, w: int, text_len: int, device, cache: dict = None) -> tuple:
    key = ("moss", h, w, text_len, str(device))
    if cache is not None and key in cache:
        return cache[key]
    pe = module.rope(h, w, text_len, device=device)
    cs = torch.stack([pe[..., 0, 0], pe[..., 1, 0]], dim=-1)
    n_img = h * w
    return _rope_cache_put(cache, key, (cs[:, :n_img].reshape(1, h, w, 1, -1, 2).contiguous(), cs[:, n_img:].contiguous()))


def flux_rope(module, h_lat: int, w_lat: int, text_len: int, device, cache: dict = None, *, with_txt: bool = False):
    ps = module.patch_size
    h_p, w_p = h_lat // ps, w_lat // ps
    n_axes = len(module.axes_dim)
    key_img = ("flux_img", id(module.pe_embedder), h_p, w_p, n_axes, str(device))
    rope_img = cache.get(key_img) if cache is not None else None
    if rope_img is None:
        img_ids = torch.zeros((h_p, w_p, n_axes), device=device, dtype=torch.float32)
        img_ids[:, :, 1] = torch.arange(h_p, device=device, dtype=torch.float32).unsqueeze(1)
        img_ids[:, :, 2] = torch.arange(w_p, device=device, dtype=torch.float32).unsqueeze(0)
        rope_img = _embed_nd_cs(module.pe_embedder, img_ids.reshape(1, h_p * w_p, n_axes)).reshape(1, h_p, w_p, 1, -1, 2).contiguous()
        _rope_cache_put(cache, key_img, rope_img)
    if not with_txt:
        return rope_img
    txt_dims = tuple(getattr(module, "txt_ids_dims", ()) or ())
    key_txt = ("flux_txt", id(module.pe_embedder), text_len, n_axes, txt_dims, str(device))
    rope_txt = cache.get(key_txt) if cache is not None else None
    if rope_txt is None:
        txt_ids = torch.zeros((1, text_len, n_axes), device=device, dtype=torch.float32)
        if txt_dims:
            pos = torch.arange(text_len, device=device, dtype=torch.float32)
            for ax in txt_dims:
                txt_ids[:, :, ax] = pos
        rope_txt = _embed_nd_cs(module.pe_embedder, txt_ids)
        _rope_cache_put(cache, key_txt, rope_txt)
    return rope_img, rope_txt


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


def qwen_rope(module, h_lat: int, w_lat: int, text_len: int, device, cache: dict = None) -> tuple:
    ps = module.patch_size
    h_p, w_p = h_lat // ps, w_lat // ps
    txt_start = max(h_p // 2, w_p // 2)
    key_img = ("qwen_img", id(module.pe_embedder), h_p, w_p, str(device))
    rope_img = cache.get(key_img) if cache is not None else None
    if rope_img is None:
        img_ids = torch.zeros((h_p, w_p, 3), device=device, dtype=torch.float32)
        img_ids[:, :, 1] = torch.arange(h_p, device=device, dtype=torch.float32).unsqueeze(1) - (h_p // 2)
        img_ids[:, :, 2] = torch.arange(w_p, device=device, dtype=torch.float32).unsqueeze(0) - (w_p // 2)
        rope_img = _embed_nd_cs(module.pe_embedder, img_ids.reshape(1, h_p * w_p, 3)).reshape(1, h_p, w_p, 1, -1, 2).contiguous()
        _rope_cache_put(cache, key_img, rope_img)
    key_txt = ("qwen_txt", id(module.pe_embedder), txt_start, text_len, str(device))
    rope_txt = cache.get(key_txt) if cache is not None else None
    if rope_txt is None:
        txt_ids = torch.arange(txt_start, txt_start + text_len, device=device, dtype=torch.float32).reshape(1, -1, 1).expand(1, text_len, 3)
        rope_txt = _embed_nd_cs(module.pe_embedder, txt_ids)
        _rope_cache_put(cache, key_txt, rope_txt)
    return rope_img, rope_txt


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


def krea2_rope(module, h_lat: int, w_lat: int, device, cache: dict = None) -> torch.Tensor:
    ps = module.patch
    h_p, w_p = h_lat // ps, w_lat // ps
    key = ("krea2", id(module.pe_embedder), h_p, w_p, str(device))
    if cache is not None and key in cache:
        return cache[key]
    img_ids = torch.zeros((h_p, w_p, 3), device=device, dtype=torch.float32)
    img_ids[:, :, 1] = torch.arange(h_p, device=device, dtype=torch.float32).unsqueeze(1)
    img_ids[:, :, 2] = torch.arange(w_p, device=device, dtype=torch.float32).unsqueeze(0)
    rope_img = _embed_nd_cs(module.pe_embedder, img_ids.reshape(1, h_p * w_p, 3)).reshape(1, h_p, w_p, 1, -1, 2).contiguous()
    return _rope_cache_put(cache, key, rope_img)
