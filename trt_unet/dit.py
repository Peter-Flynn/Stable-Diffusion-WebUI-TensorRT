# Traceable ONNX forward wrappers, exact pure-PyTorch FP32 norm/RoPE/SiTU ops, and cached runtime RoPE helpers
# for Forge Neo DiT architectures (Anima and MOSS-Image).
import math

import torch
import torch.nn.functional as F


def _to_dtype(y: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if y.dtype == dtype:
        return y
    if dtype == torch.float16:
        # Clamp finite values beyond FP16 range without masking NaN (CUDA fminf(NaN, 65504) would hide NaN as 65504).
        y = torch.where(y.abs() > 65504.0, torch.sign(y) * 65504.0, y)
    return y.to(dtype)


def _rms_norm_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, out_dtype: torch.dtype = None) -> torch.Tensor:
    y = x.float()
    y = y * torch.rsqrt((y * y).mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        y = y * weight.float()
    return _to_dtype(y, x.dtype if out_dtype is None else out_dtype)


def _adaln_layer_norm_fp32(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
    out_dtype: torch.dtype = None,
) -> torch.Tensor:
    y = x.float()
    mean = y.mean(dim=-1, keepdim=True)
    diff = y - mean
    var = (diff * diff).mean(dim=-1, keepdim=True)
    y = diff * torch.rsqrt(var + eps)
    y = y * (1.0 + scale.float()) + shift.float()
    return _to_dtype(y, x.dtype if out_dtype is None else out_dtype)


def _modulated_rms_norm_fp32(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
    out_dtype: torch.dtype = None,
) -> torch.Tensor:
    # Matches moss_image.py modulated_rms_norm: ck.rms_adaln(x, weight * (1 + scale) - 1, shift, eps)
    # == rms_norm(x) * (weight * (1 + scale)) + shift.
    y = x.float()
    y = y * torch.rsqrt((y * y).mean(dim=-1, keepdim=True) + eps)
    y = y * (weight.float() * (1.0 + scale.float())) + shift.float()
    return _to_dtype(y, x.dtype if out_dtype is None else out_dtype)


def _apply_rope_split_half(x: torch.Tensor, rope_cs: torch.Tensor, out_dtype: torch.dtype = None) -> torch.Tensor:
    # Matches comfy_kitchen.backends.eager.rope.apply_rope_split_half1:
    # x: (B, L, H, D), rope_cs: (1, L, 1, D//2, 2) FP32 where [..., 0]=cos, [..., 1]=sin.
    target = x.dtype if out_dtype is None else out_dtype
    xf = x if x.dtype == torch.float32 else x.float()
    half = xf.shape[-1] // 2
    x1 = xf[..., :half]
    x2 = xf[..., half:]
    cos = rope_cs[..., 0]
    sin = rope_cs[..., 1]
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    out = torch.cat([out1, out2], dim=-1)
    return _to_dtype(out, target)


def _situ_fp32(hidden: torch.Tensor, gate: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    # Matches operations_mixed_precision._situ_eager and moss_image.situ:
    # (4.0 * tanh(gate / 4.0) * sigmoid(gate)) * (25.0 * tanh(hidden / 25.0)).
    h = hidden.float()
    g = gate.float()
    out = (4.0 * torch.tanh(g * 0.25) * torch.sigmoid(g)) * (25.0 * torch.tanh(h * 0.04))
    return _to_dtype(out, out_dtype)


def _attn_bhsd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_fn=None) -> torch.Tensor:
    # q, k, v: (B, H, L, D) -> returns (B, L, H * D).
    b, h, _, d = q.shape
    if attn_fn is not None:
        if v.dtype == torch.float16:
            # TensorRT 11's FP16 FlashAttention (_gemm_mha_v2) overflows its unnormalized FP16 P@V accumulator on long
            # DiT sequences (L>=4096) when |v| is large, and algebraically hoists static V scales past MHA.
            # Per-head dynamic amax scaling keeps |v_s| <= 2.0 inside _gemm_mha_v2 (0 NaN/Inf, fast MHA, ~64 MB ws).
            v_scale = (v.float().abs().amax(dim=(-2, -1), keepdim=True) * 0.5).clamp_min(1.0)
            v_scaled = (v.float() / v_scale).to(v.dtype)
            out = attn_fn(q, k, v_scaled, h, skip_reshape=True, skip_output_reshape=True)
            out = _to_dtype(out.float() * v_scale, v.dtype)
            return out.transpose(1, 2).reshape(b, -1, h * d)
        return attn_fn(q, k, v, h, skip_reshape=True)
    out = F.scaled_dot_product_attention(q, k, v)
    return out.transpose(1, 2).reshape(b, -1, h * d)


def _sinusoidal_emb(t_scaled: torch.Tensor, half_dim: int) -> torch.Tensor:
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half_dim, dtype=torch.float32, device=t_scaled.device) / float(half_dim))
    args = t_scaled[:, None] * freqs[None, :]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def _qk_attn(q, k, v, b, n_heads, head_dim, q_norm, k_norm, compute_dtype, rope_cs=None, attn_fn=None) -> torch.Tensor:
    norm_dt = torch.float32 if rope_cs is not None else compute_dtype
    q = _rms_norm_fp32(q.reshape(b, -1, n_heads, head_dim), q_norm.weight, q_norm.eps, out_dtype=norm_dt)
    k = _rms_norm_fp32(k.reshape(b, -1, n_heads, head_dim), k_norm.weight, k_norm.eps, out_dtype=norm_dt)
    if rope_cs is not None:
        q = _apply_rope_split_half(q, rope_cs, out_dtype=compute_dtype)
        k = _apply_rope_split_half(k, rope_cs, out_dtype=compute_dtype)
    v = v.reshape(b, -1, n_heads, head_dim)
    return _attn_bhsd(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_fn)


def _anima_block(block, x_res: torch.Tensor, t_emb: torch.Tensor, adaln_lora: torch.Tensor, context: torch.Tensor, rope_seq: torch.Tensor, compute_dtype: torch.dtype, attn_fn=None) -> torch.Tensor:
    b, res_dtype = x_res.shape[0], x_res.dtype
    shift_sa, scale_sa, gate_sa = (block.adaln_modulation_self_attn(t_emb) + adaln_lora).chunk(3, dim=-1)
    shift_ca, scale_ca, gate_ca = (block.adaln_modulation_cross_attn(t_emb) + adaln_lora).chunk(3, dim=-1)
    shift_ml, scale_ml, gate_ml = (block.adaln_modulation_mlp(t_emb) + adaln_lora).chunk(3, dim=-1)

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
    t_emb = _rms_norm_fp32(t_emb, module.t_embedding_norm.weight, module.t_embedding_norm.eps, out_dtype=compute_dtype)
    rope_seq = rope.reshape(1, -1, 1, rope.shape[-2], 2)

    x_res = x_seq.float() if (fp32_residual or compute_dtype == torch.float16) else x_seq
    for block in module.blocks:
        x_res = _anima_block(block, x_res, t_emb, adaln_lora, context, rope_seq, compute_dtype, attn_fn=attn_fn)

    fl = module.final_layer
    shift_f, scale_f = (fl.adaln_modulation(t_emb) + adaln_lora[:, :, : 2 * fl.hidden_size]).chunk(2, dim=-1)
    out = fl.linear(_adaln_layer_norm_fp32(x_res, scale_f, shift_f, 1e-6, compute_dtype))
    out_c = module.out_channels
    return out.reshape(b, 1, h_p, w_p, ps, ps, pt, out_c).permute(0, 7, 1, 6, 2, 4, 3, 5).reshape(b, out_c, pt, h_p * ps, w_p * ps)


def _moss_block(block, x_res: torch.Tensor, mod: tuple, rope_all: torch.Tensor, head_dim: int, compute_dtype: torch.dtype, attn_fn=None) -> torch.Tensor:
    b, res_dtype = x_res.shape[0], x_res.dtype
    y = _modulated_rms_norm_fp32(x_res, block.norm1.weight, mod[1], mod[0], block.norm1.eps, compute_dtype)
    q, k, v = block.proj["qkv"](y).chunk(3, dim=-1) if block.fused_qkv else (block.proj["q"](y), block.proj["k"](y), block.proj["v"](y))
    attn_out = _qk_attn(q, k, v, b, block.num_heads, head_dim, block.q_norm, block.k_norm, compute_dtype, rope_all, attn_fn)
    x_res = x_res + block.proj["o"](attn_out).to(res_dtype) * mod[2].to(res_dtype)

    y2 = _modulated_rms_norm_fp32(x_res, block.norm2.weight, mod[4], mod[3], block.norm2.eps, compute_dtype)
    hidden, gate = block.proj["ffn_up_gate"](y2).chunk(2, dim=-1)
    return x_res + block.proj["ffn_down"](_situ_fp32(hidden, gate, compute_dtype)).to(res_dtype) * mod[5].to(res_dtype)


def moss_traceable_forward(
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

    vec = module.time_embedding(_sinusoidal_emb(1000.0 * timesteps.reshape(-1).float(), 128).to(compute_dtype))
    mod = module.shared_block_modulation(vec).reshape(b, 6, 1, -1).unbind(1)
    head_shift, head_scale = module.video_head_modulation(vec).reshape(b, 2, 1, -1).unbind(1)

    head_dim = rope_img.shape[-2] * 2
    txt_res = module.text_embedder.proj(context).to(res_dtype)
    for tb in module.text_embedder.blocks:
        h1 = _rms_norm_fp32(txt_res, tb.norm1.weight, tb.norm1.eps, out_dtype=compute_dtype)
        q, k, v = tb.qkv(h1).chunk(3, dim=-1)
        txt_res = txt_res + tb.proj(_qk_attn(q, k, v, b, tb.num_heads, head_dim, tb.q_norm, tb.k_norm, compute_dtype, rope_txt, attn_fn)).to(res_dtype)
        h2 = _rms_norm_fp32(txt_res, tb.norm2.weight, tb.norm2.eps, out_dtype=compute_dtype)
        txt_res = txt_res + tb.ffn_down(_situ_fp32(tb.ffn_up(h2), tb.ffn_gate(h2), compute_dtype)).to(res_dtype)

    vid = module.video_embedder(x.reshape(b, c, -1).transpose(1, 2))
    x_res = torch.cat([vid.to(res_dtype), txt_res], dim=1)
    rope_all = torch.cat([rope_img.reshape(1, -1, 1, rope_img.shape[-2], 2), rope_txt], dim=1)
    for block in module.layers:
        x_res = _moss_block(block, x_res, mod, rope_all, head_dim, compute_dtype, attn_fn=attn_fn)

    hf = _modulated_rms_norm_fp32(x_res[:, : h * w], module.final_norm_video.weight, head_scale, head_shift, module.final_norm_video.eps, compute_dtype)
    return module.final_linear_video(hf).transpose(1, 2).reshape(b, module.latent_channels, h, w)


def _rope_cache_put(cache, key, val):
    if cache is not None:
        if len(cache) >= 32:
            cache.clear()
        cache[key] = val
    return val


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
