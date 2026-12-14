# Traceable ONNX forward wrappers, exact pure-PyTorch FP32 norm/RoPE/activation ops, and cached runtime RoPE helpers
# for Forge Neo DiT architectures (Anima, MOSS-Image, Flux.1, Flux.2, Chroma, Lumina2/Z-Image, Qwen-Image, Qwen2.1, Krea 2, PixelDiT).
import contextlib
import math

import torch
import torch.nn.functional as F

_FP32_EPS = float(torch.finfo(torch.float32).eps)
_OPSET23_DIT = False


@contextlib.contextmanager
def opset23_context(enabled: bool):
    global _OPSET23_DIT
    prev = _OPSET23_DIT
    _OPSET23_DIT = bool(enabled)
    try:
        yield
    finally:
        _OPSET23_DIT = prev


class _OnnxRMS23(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps: float):
        y = x.float()
        y = y * torch.rsqrt((y * y).mean(dim=-1, keepdim=True) + eps)
        return _to_dtype(y * w.float(), x.dtype)

    @staticmethod
    def symbolic(g, x, w, eps: float):
        out = g.op("trt_ext::RMSNormalization", x, w, axis_i=-1, epsilon_f=float(eps))
        out.setType(x.type())
        return out


class _OnnxRoPE23(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin, interleaved: int):
        c, s = cos.unsqueeze(1).float(), sin.unsqueeze(1).float()
        xf = x.float()
        if interleaved:
            b, h, l, d = xf.shape
            pairs = xf.reshape(b, h, l, d // 2, 2)
            x0, x1 = pairs[..., 0], pairs[..., 1]
            out = torch.stack([x0 * c - x1 * s, x1 * c + x0 * s], dim=-1).reshape(b, h, l, d)
        else:
            half = xf.shape[-1] // 2
            x1, x2 = xf[..., :half], xf[..., half:]
            out = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)
        return _to_dtype(out, x.dtype)

    @staticmethod
    def symbolic(g, x, cos, sin, interleaved: int):
        out = g.op("trt_ext::RotaryEmbedding", x, cos, sin, interleaved_i=int(interleaved))
        out.setType(x.type())
        return out


class _OnnxAtt23(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, scale: float):
        return F.scaled_dot_product_attention(q, k, v, scale=scale)

    @staticmethod
    def symbolic(g, q, k, v, scale: float):
        out = g.op("trt_ext::Attention", q, k, v, scale_f=float(scale))
        out.setType(q.type())
        return out


def _clamp_fp16(y: torch.Tensor) -> torch.Tensor:
    # Clamp finite/Inf values beyond FP16 range without masking NaN (CUDA fminf(NaN, 65504) would hide NaN as 65504).
    return torch.where(y.abs() > 65504.0, torch.sign(y) * 65504.0, y)


def _to_dtype(y: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if y.dtype == dtype:
        return y
    if dtype == torch.float16:
        y = _clamp_fp16(y)
    return y.to(dtype)


def _res_dtype(compute_dtype: torch.dtype) -> torch.dtype:
    return torch.float32 if compute_dtype == torch.float16 else compute_dtype


def core_bounds(n: int, k1: int = 2, k2_tail: int = 4):
    k2 = n - k2_tail
    return (k1, k2) if (n >= k1 + k2_tail + 4 and k2 > k1) else None


def can_split_dual(nd: int, ns: int) -> bool:
    return nd >= 2 and ns >= 4 and (nd + ns) >= 12


def _run_split_blocks(
    blocks,
    x_res: torch.Tensor,
    step_fn,
    compute_dtype: torch.dtype,
    core_mode: str = None,
    core_delta: torch.Tensor = None,
    *,
    k1: int = 2,
    k2_tail: int = 4,
) -> tuple:
    bounds = core_bounds(len(blocks), k1=k1, k2_tail=k2_tail) if core_mode else None
    if bounds is None:
        for i, blk in enumerate(blocks):
            x_res = step_fn(i, blk, x_res)
        return x_res, None
    b1, b2 = bounds
    for i in range(b1):
        x_res = step_fn(i, blocks[i], x_res)
    if core_mode == "shallow":
        x_res = x_res + core_delta.to(x_res.dtype)
        cd_out = None
    else:
        x_k1 = x_res
        for i in range(b1, b2):
            x_res = step_fn(i, blocks[i], x_res)
        cd_out = _to_dtype(x_res - x_k1, compute_dtype)
    for i in range(b2, len(blocks)):
        x_res = step_fn(i, blocks[i], x_res)
    return x_res, cd_out


def _norm_eps(norm, default: float = _FP32_EPS) -> float:
    eps = getattr(getattr(norm, "_mod", norm), "eps", None)
    return float(eps) if eps is not None else default


def _norm_weight(norm):
    raw = getattr(norm, "_mod", norm)
    if hasattr(raw, "scale"):
        return norm.scale
    return norm.weight if getattr(raw, "weight", None) is not None else None


def _rms_norm(
    x: torch.Tensor,
    norm,
    default_eps: float = _FP32_EPS,
    out_dtype: torch.dtype = None,
    *,
    add_one: bool = False,
    scale: torch.Tensor = None,
    shift: torch.Tensor = None,
    scale_is_plus_one: bool = False,
) -> torch.Tensor:
    y = x.float()
    y = y * torch.rsqrt((y * y).mean(dim=-1, keepdim=True) + _norm_eps(norm, default_eps))
    weight = _norm_weight(norm)
    w = (weight.float() + 1.0 if add_one else weight.float()) if weight is not None else None
    if scale is not None:
        sc = (scale if scale.dtype == torch.float32 else scale.float()) if scale_is_plus_one else (1.0 + scale.float())
        y = y * (sc if w is None else w * sc)
    elif w is not None:
        y = y * w
    if shift is not None:
        y = y + (shift if shift.dtype == torch.float32 else shift.float())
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


def _mod_rms_norm(
    x: torch.Tensor,
    norm,
    scale: torch.Tensor,
    shift: torch.Tensor = None,
    default_eps: float = 1e-6,
    out_dtype: torch.dtype = None,
    *,
    add_one: bool = False,
    scale_is_plus_one: bool = False,
) -> torch.Tensor:
    return _rms_norm(x, norm, default_eps, out_dtype, add_one=add_one, scale=scale, shift=shift, scale_is_plus_one=scale_is_plus_one)


def _gated_add(x_res: torch.Tensor, gate: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    dt = x_res.dtype
    return x_res + gate.to(dt) * y.to(dt)


def _swiglu(gate: torch.Tensor, up: torch.Tensor, compute_dtype: torch.dtype) -> torch.Tensor:
    if compute_dtype == torch.float16:
        return _to_dtype(F.silu(gate.float()) * up.float(), torch.float16)
    return F.silu(gate) * up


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
    x1, x2 = xf[..., :half], xf[..., half:]
    cos, sin = _rope_pair(rope_cs)
    return _to_dtype(torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1), target)


def _apply_rope_interleaved(x: torch.Tensor, rope_cs, out_dtype: torch.dtype = None) -> torch.Tensor:
    # Matches comfy_kitchen.apply_rope and qwen.apply_rotary_emb on EmbedND matrices:
    # x: (B, L, H, D), rope_cs: (1, L, 1, D//2, 2) FP32 or pre-unbound (cos, sin) pair.
    target = x.dtype if out_dtype is None else out_dtype
    xf = x if x.dtype == torch.float32 else x.float()
    b, l, h, d = xf.shape
    pairs = xf.reshape(b, l, h, d // 2, 2)
    x0, x1 = pairs[..., 0], pairs[..., 1]
    cos, sin = _rope_pair(rope_cs)
    return _to_dtype(torch.stack([x0 * cos - x1 * sin, x1 * cos + x0 * sin], dim=-1).reshape(b, l, h, d), target)


def _qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm,
    k_norm,
    rope_cs,
    compute_dtype: torch.dtype,
    *,
    split_half: bool = False,
    default_eps: float = _FP32_EPS,
) -> tuple:
    norm_dt = torch.float32 if rope_cs is not None else compute_dtype
    q = _rms_norm(q, q_norm, default_eps, out_dtype=norm_dt)
    k = _rms_norm(k, k_norm, default_eps, out_dtype=norm_dt)
    if rope_cs is not None:
        apply = _apply_rope_split_half if split_half else _apply_rope_interleaved
        q = apply(q, rope_cs, out_dtype=compute_dtype)
        k = apply(k, rope_cs, out_dtype=compute_dtype)
    return q, k


def _gqa_repeat(t: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep <= 1:
        return t
    b, l, h_kv, d = t.shape
    return t.unsqueeze(3).expand(b, l, h_kv, n_rep, d).reshape(b, l, h_kv * n_rep, d)


def _situ_fp32(hidden: torch.Tensor, gate: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    h, g = hidden.float(), gate.float()
    return _to_dtype((4.0 * torch.tanh(g * 0.25) * torch.sigmoid(g)) * (25.0 * torch.tanh(h * 0.04)), out_dtype)


def _attn_bhsd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_fn=None, *, mask=None) -> torch.Tensor:
    # q, k, v: (B, H, L, D) -> returns (B, L, H * D).
    b, h, _, d = q.shape
    if attn_fn is not None:
        if _OPSET23_DIT and mask is None and v.dtype == torch.bfloat16 and torch.onnx.is_in_onnx_export():
            return _OnnxAtt23.apply(q, k, v, 1.0 / math.sqrt(d)).transpose(1, 2).reshape(b, -1, h * d)
        if v.dtype == torch.float16:
            # TensorRT 11's FP16 FlashAttention (_gemm_mha_v2) overflows its unnormalized FP16 P@V accumulator on long
            # DiT sequences (L>=4096) when |v| is large, and algebraically hoists static V scales past MHA.
            # Per-head dynamic amax scaling keeps |v_s| <= 2.0 inside _gemm_mha_v2 (0 NaN/Inf, fast MHA, ~64 MB ws).
            v_scale = (v.float().abs().amax(dim=(-2, -1), keepdim=True) * 0.5).clamp_min(1.0)
            v_scaled = (v.float() / v_scale).to(v.dtype)
            out = attn_fn(q, k, v_scaled, h, mask=mask, skip_reshape=True, skip_output_reshape=True)
            return _to_dtype(out.float() * v_scale, v.dtype).transpose(1, 2).reshape(b, -1, h * d)
        return attn_fn(q, k, v, h, mask=mask, skip_reshape=True)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(b, -1, h * d)


def _sinusoidal_emb(t_scaled: torch.Tensor, half_dim: int, max_period: float = 10000.0) -> torch.Tensor:
    freqs = torch.exp(-math.log(max_period) * torch.arange(half_dim, dtype=torch.float32, device=t_scaled.device) / float(half_dim))
    args = t_scaled[:, None] * freqs[None, :]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def _qk_attn(q, k, v, b, n_heads, head_dim, q_norm, k_norm, compute_dtype, rope_cs=None, attn_fn=None, ref_kv=None, *, kv_out=None) -> torch.Tensor:
    # Transposing before RMSNorm on unrotated projections (cross-attn) lets Myelin fuse Transpose+RMSNorm into one
    # warp-reduction pass on both BF16 and FP8; on BF16, opset-23 RMSNormalization+RotaryEmbedding+Attention fuses
    # self-attention too (avoided on FP8 where Split->Transpose breaks FP8 QKV and opset-23 Attention crashes Myelin).
    use_op23 = _OPSET23_DIT and compute_dtype == torch.bfloat16 and kv_out is None and torch.onnx.is_in_onnx_export()
    if rope_cs is None and ref_kv is None and kv_out is None:
        qt = q.reshape(b, -1, n_heads, head_dim).transpose(1, 2)
        kt = k.reshape(b, -1, n_heads, head_dim).transpose(1, 2)
        vt = v.reshape(b, -1, n_heads, head_dim).transpose(1, 2)
        if use_op23:
            qw, kw = _norm_weight(q_norm), _norm_weight(k_norm)
            if qw is not None and kw is not None:
                qt = _OnnxRMS23.apply(qt, qw.to(compute_dtype), _norm_eps(q_norm, 1e-6))
                kt = _OnnxRMS23.apply(kt, kw.to(compute_dtype), _norm_eps(k_norm, 1e-6))
                return _attn_bhsd(qt, kt, vt, attn_fn)
        qt = _rms_norm(qt, q_norm, 1e-6, out_dtype=compute_dtype)
        kt = _rms_norm(kt, k_norm, 1e-6, out_dtype=compute_dtype)
        return _attn_bhsd(qt, kt, vt, attn_fn)
    if use_op23:
        qw, kw = _norm_weight(q_norm), _norm_weight(k_norm)
        if qw is not None and kw is not None:
            qt = _OnnxRMS23.apply(q.reshape(b, -1, n_heads, head_dim).transpose(1, 2), qw.to(compute_dtype), _norm_eps(q_norm, 1e-6))
            kt = _OnnxRMS23.apply(k.reshape(b, -1, n_heads, head_dim).transpose(1, 2), kw.to(compute_dtype), _norm_eps(k_norm, 1e-6))
            if rope_cs is not None:
                cos, sin = _rope_pair(rope_cs)
                # TRT 11.5 RotaryEmbedding requires cosCache/sinCache batch dim to match X's dynamic batch B.
                c_b = cos.squeeze(2).to(compute_dtype).expand(b, -1, -1)
                s_b = sin.squeeze(2).to(compute_dtype).expand(b, -1, -1)
                qt = _OnnxRoPE23.apply(qt, c_b, s_b, 0)
                kt = _OnnxRoPE23.apply(kt, c_b, s_b, 0)
            vt = v.reshape(b, -1, n_heads, head_dim).transpose(1, 2)
            if ref_kv is not None:
                rk, rv = ref_kv
                rk = rk.reshape(rk.shape[0], -1, n_heads, head_dim).expand(b, -1, n_heads, head_dim).transpose(1, 2)
                rv = rv.reshape(rv.shape[0], -1, n_heads, head_dim).expand(b, -1, n_heads, head_dim).transpose(1, 2)
                kt = torch.cat((kt, rk), dim=2)
                vt = torch.cat((vt, rv), dim=2)
            return _attn_bhsd(qt, kt, vt, attn_fn)
    q, k = _qk_norm_rope(
        q.reshape(b, -1, n_heads, head_dim),
        k.reshape(b, -1, n_heads, head_dim),
        q_norm, k_norm, rope_cs, compute_dtype, split_half=True, default_eps=1e-6,
    )
    if kv_out is not None:
        kv_buf, layer_idx = kv_out
        kv_buf[:, layer_idx, 0].copy_(k.flatten(2))
        kv_buf[:, layer_idx, 1].copy_(v)
    v = v.reshape(b, -1, n_heads, head_dim)
    if ref_kv is not None:
        rk, rv = ref_kv
        rk = rk.reshape(rk.shape[0], -1, n_heads, head_dim).expand(b, -1, n_heads, head_dim)
        rv = rv.reshape(rv.shape[0], -1, n_heads, head_dim).expand(b, -1, n_heads, head_dim)
        k = torch.cat((k, rk), dim=1)
        v = torch.cat((v, rv), dim=1)
    return _attn_bhsd(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_fn)


def _anima_adaln(mod, t_emb: torch.Tensor, t_silu: torch.Tensor) -> torch.Tensor:
    raw = getattr(mod, "_mod", mod)
    if isinstance(raw, torch.nn.Sequential) and len(raw) >= 2 and isinstance(raw[0], torch.nn.SiLU):
        y = t_silu
        for i in range(1, len(raw)):
            y = mod[i](y)
        return y
    return mod(t_emb)


def _anima_block(block, x_res: torch.Tensor, t_emb: torch.Tensor, t_silu: torch.Tensor, adaln_lora: torch.Tensor, context: torch.Tensor, rope_seq, compute_dtype: torch.dtype, attn_fn=None) -> torch.Tensor:
    b = x_res.shape[0]
    shift_sa, scale_sa, gate_sa = (_anima_adaln(block.adaln_modulation_self_attn, t_emb, t_silu) + adaln_lora).chunk(3, dim=-1)
    shift_ca, scale_ca, gate_ca = (_anima_adaln(block.adaln_modulation_cross_attn, t_emb, t_silu) + adaln_lora).chunk(3, dim=-1)
    shift_ml, scale_ml, gate_ml = (_anima_adaln(block.adaln_modulation_mlp, t_emb, t_silu) + adaln_lora).chunk(3, dim=-1)

    sa = block.self_attn
    h = _adaln_layer_norm_fp32(x_res, scale_sa, shift_sa, 1e-6, compute_dtype)
    x_res = _gated_add(x_res, gate_sa, sa.output_proj(_qk_attn(sa.q_proj(h), sa.k_proj(h), sa.v_proj(h), b, sa.n_heads, sa.head_dim, sa.q_norm, sa.k_norm, compute_dtype, rope_seq, attn_fn)))

    ca = block.cross_attn
    h = _adaln_layer_norm_fp32(x_res, scale_ca, shift_ca, 1e-6, compute_dtype)
    x_res = _gated_add(x_res, gate_ca, ca.output_proj(_qk_attn(ca.q_proj(h), ca.k_proj(context), ca.v_proj(context), b, ca.n_heads, ca.head_dim, ca.q_norm, ca.k_norm, compute_dtype, attn_fn=attn_fn)))

    h = _adaln_layer_norm_fp32(x_res, scale_ml, shift_ml, 1e-6, compute_dtype)
    return _gated_add(x_res, gate_ml, block.mlp(h))


def anima_traceable_forward(
    module,
    x: torch.Tensor,
    timesteps: torch.Tensor,
    context: torch.Tensor,
    rope: torch.Tensor,
    *,
    attn_fn=None,
    core_mode: str = None,
    core_delta: torch.Tensor = None,
):
    b, compute_dtype = x.shape[0], x.dtype
    ps, pt = module.patch_spatial, module.patch_temporal
    pad_c = module.x_embedder.dim - module.in_channels * ps * ps * pt
    x_seq = module.x_embedder.proj[1](F.pad(x, (0, pad_c)) if pad_c > 0 else x)

    t_sin = _sinusoidal_emb(timesteps.reshape(-1).float(), module.t_embedder[0].num_channels // 2).reshape(b, 1, -1).to(compute_dtype)
    t_emb, adaln_lora = module.t_embedder[1](t_sin)
    t_emb = _rms_norm(t_emb, module.t_embedding_norm, 1e-6, out_dtype=compute_dtype)
    t_silu = F.silu(t_emb)
    rope_seq = _rope_pair(rope)

    x_res, cd_out = _run_split_blocks(
        module.blocks,
        x_seq.to(_res_dtype(compute_dtype)),
        lambda _, blk, h: _anima_block(blk, h, t_emb, t_silu, adaln_lora, context, rope_seq, compute_dtype, attn_fn=attn_fn),
        compute_dtype, core_mode, core_delta,
    )

    fl = module.final_layer
    shift_f, scale_f = (_anima_adaln(fl.adaln_modulation, t_emb, t_silu) + adaln_lora[:, :, : 2 * fl.hidden_size]).chunk(2, dim=-1)
    out = fl.linear(_adaln_layer_norm_fp32(x_res, scale_f, shift_f, 1e-6, compute_dtype))
    return (out, cd_out) if cd_out is not None else out


def _moss_block_mod(module, vec: torch.Tensor, b: int, res_dtype: torch.dtype) -> tuple:
    mod = module.shared_block_modulation(vec).reshape(b, 6, 1, -1).unbind(1)
    return (mod[0].float(), 1.0 + mod[1].float(), mod[2].to(res_dtype), mod[3].float(), 1.0 + mod[4].float(), mod[5].to(res_dtype))


def _moss_block(
    block,
    x_res: torch.Tensor,
    mod_f: tuple,
    rope_all,
    head_dim: int,
    compute_dtype: torch.dtype,
    attn_fn=None,
    ref_kv=None,
    *,
    kv_out=None,
) -> torch.Tensor:
    b, res_dtype = x_res.shape[0], x_res.dtype
    y = _mod_rms_norm(x_res, block.norm1, mod_f[1], mod_f[0], 1e-6, compute_dtype, scale_is_plus_one=True)
    q, k, v = block.proj["qkv"](y).chunk(3, dim=-1) if block.fused_qkv else (block.proj["q"](y), block.proj["k"](y), block.proj["v"](y))
    attn_out = _qk_attn(q, k, v, b, block.num_heads, head_dim, block.q_norm, block.k_norm, compute_dtype, rope_all, attn_fn, ref_kv=ref_kv, kv_out=kv_out)
    x_res = x_res + block.proj["o"](attn_out).to(res_dtype) * mod_f[2]

    y2 = _mod_rms_norm(x_res, block.norm2, mod_f[4], mod_f[3], 1e-6, compute_dtype, scale_is_plus_one=True)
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
    attn_fn=None,
    core_mode: str = None,
    core_delta: torch.Tensor = None,
):
    b, c, h, w = x.shape
    compute_dtype = x.dtype
    res_dtype = _res_dtype(compute_dtype)

    vec = module.time_embedding(_sinusoidal_emb(1000.0 * timesteps.reshape(-1).float(), 128).to(compute_dtype))
    mod_f = _moss_block_mod(module, vec, b, res_dtype)
    head_shift, head_scale = module.video_head_modulation(vec).reshape(b, 2, 1, -1).unbind(1)

    head_dim = rope_img.shape[-2] * 2
    rope_txt_pair = _rope_pair(rope_txt)
    txt_res = module.text_embedder.proj(context).to(res_dtype)
    for tb in module.text_embedder.blocks:
        h1 = _rms_norm(txt_res, tb.norm1, 1e-6, out_dtype=compute_dtype)
        q, k, v = tb.qkv(h1).chunk(3, dim=-1)
        txt_res = txt_res + tb.proj(_qk_attn(q, k, v, b, tb.num_heads, head_dim, tb.q_norm, tb.k_norm, compute_dtype, rope_txt_pair, attn_fn)).to(res_dtype)
        h2 = _rms_norm(txt_res, tb.norm2, 1e-6, out_dtype=compute_dtype)
        txt_res = txt_res + tb.ffn_down(_situ_fp32(tb.ffn_up(h2), tb.ffn_gate(h2), compute_dtype)).to(res_dtype)

    vid = module.video_embedder(x.reshape(b, c, -1).transpose(1, 2))
    x_res = torch.cat([vid.to(res_dtype), txt_res], dim=1)
    rope_all = _rope_pair(torch.cat([rope_img.reshape(1, -1, 1, rope_img.shape[-2], 2), rope_txt], dim=1))

    def _moss_step(i, block, h_in):
        rkv_i = (ref_kv[:, i, 0], ref_kv[:, i, 1]) if ref_kv is not None else None
        out = _moss_block(block, h_in, mod_f, rope_all, head_dim, compute_dtype, attn_fn=attn_fn, ref_kv=rkv_i)
        # skip[i]: Forge Neo's Skip Layer Guidance bypasses block i on uncond calls.
        return out if skip is None else torch.where(skip[i], h_in, out)

    x_res, cd_out = _run_split_blocks(module.layers, x_res, _moss_step, compute_dtype, core_mode, core_delta)

    hf = _mod_rms_norm(x_res[:, : h * w], module.final_norm_video, head_scale, head_shift, 1e-6, compute_dtype)
    out = module.final_linear_video(hf).transpose(1, 2).reshape(b, module.latent_channels, h, w)
    return (out, cd_out) if cd_out is not None else out


def _qkv_norm_rope(
    qkv: torch.Tensor,
    b: int,
    n_heads: int,
    head_dim: int,
    q_norm,
    k_norm,
    compute_dtype: torch.dtype,
    rope_cs=None,
    *,
    default_eps: float = _FP32_EPS,
):
    # qkv: (B, L, 3 * H * D) -> q, k, v: (B, H, L, D)
    q, k, v = qkv.reshape(b, -1, 3, n_heads, head_dim).unbind(2)
    q, k = _qk_norm_rope(q, k, q_norm, k_norm, rope_cs, compute_dtype, default_eps=default_eps)
    return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)


def _flux_mlp(mlp, h: torch.Tensor, compute_dtype: torch.dtype) -> torch.Tensor:
    raw = getattr(mlp, "_mod", mlp)
    if type(raw).__name__ == "YakMLP":
        return mlp.down_proj(_swiglu(mlp.gate_proj(h), mlp.up_proj(h), compute_dtype))
    if isinstance(raw, torch.nn.Sequential) and len(raw) == 3 and type(raw[1]).__name__ == "SiLUActivation":
        g, u = mlp[0](h).chunk(2, dim=-1)
        return mlp[2](_swiglu(g, u, compute_dtype))
    return mlp(h)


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
    b, txt_len = img_res.shape[0], txt_res.shape[1]
    if block.modulation:
        img_mod1, img_mod2 = block.img_mod(vec)
        txt_mod1, txt_mod2 = block.txt_mod(vec)
    else:
        (img_mod1, img_mod2), (txt_mod1, txt_mod2) = vec

    img_h = _adaln_layer_norm_fp32(img_res, img_mod1.scale, img_mod1.shift, 1e-6, compute_dtype)
    img_q, img_k, img_v = _qkv_norm_rope(
        block.img_attn.qkv(img_h), b, block.num_heads, head_dim,
        block.img_attn.norm.query_norm, block.img_attn.norm.key_norm, compute_dtype, rope_img_seq,
    )

    txt_h = _adaln_layer_norm_fp32(txt_res, txt_mod1.scale, txt_mod1.shift, 1e-6, compute_dtype)
    txt_q, txt_k, txt_v = _qkv_norm_rope(
        block.txt_attn.qkv(txt_h), b, block.num_heads, head_dim,
        block.txt_attn.norm.query_norm, block.txt_attn.norm.key_norm, compute_dtype, rope_txt_seq,
    )

    attn = _attn_bhsd(torch.cat((txt_q, img_q), dim=2), torch.cat((txt_k, img_k), dim=2), torch.cat((txt_v, img_v), dim=2), attn_fn)
    txt_attn, img_attn = attn[:, :txt_len], attn[:, txt_len:]

    img_res = _gated_add(img_res, img_mod1.gate, block.img_attn.proj(img_attn))
    img_res = _gated_add(img_res, img_mod2.gate, _flux_mlp(block.img_mlp, _adaln_layer_norm_fp32(img_res, img_mod2.scale, img_mod2.shift, 1e-6, compute_dtype), compute_dtype))

    txt_res = _gated_add(txt_res, txt_mod1.gate, block.txt_attn.proj(txt_attn))
    txt_res = _gated_add(txt_res, txt_mod2.gate, _flux_mlp(block.txt_mlp, _adaln_layer_norm_fp32(txt_res, txt_mod2.scale, txt_mod2.shift, 1e-6, compute_dtype), compute_dtype))
    return img_res, txt_res


def _flux_single_rope_all(txt_res: torch.Tensor, rope_img_pair: tuple, rope_txt_seq) -> tuple:
    if rope_txt_seq is not None:
        tc, ts = _rope_pair(rope_txt_seq)
        return torch.cat((tc, rope_img_pair[0]), dim=1), torch.cat((ts, rope_img_pair[1]), dim=1)
    # txt_ids == 0 (identity rotation [cos=1, sin=0]): build prefix once for all single blocks.
    zeros = torch.zeros((1, txt_res.shape[1], 1, rope_img_pair[0].shape[-1]), device=rope_img_pair[0].device, dtype=torch.float32)
    return torch.cat((zeros + 1.0, rope_img_pair[0]), dim=1), torch.cat((zeros, rope_img_pair[1]), dim=1)


def _flux_single_block(block, x_res: torch.Tensor, vec, rope_all_pair: tuple, head_dim: int, compute_dtype: torch.dtype, attn_fn=None):
    b = x_res.shape[0]
    mod = block.modulation(vec)[0] if block.modulation is not None else vec

    h = _adaln_layer_norm_fp32(x_res, mod.scale, mod.shift, 1e-6, compute_dtype)
    qkv, mlp = torch.split(block.linear1(h), [3 * block.hidden_size, block.mlp_hidden_dim_first], dim=-1)
    q, k, v = _qkv_norm_rope(qkv, b, block.num_heads, head_dim, block.norm.query_norm, block.norm.key_norm, compute_dtype, rope_all_pair)
    attn = _attn_bhsd(q, k, v, attn_fn)

    if getattr(block, "yak_mlp", False):
        half = block.mlp_hidden_dim_first // 2
        mlp = _swiglu(mlp[..., half:], mlp[..., :half], compute_dtype)
    elif type(getattr(block.mlp_act, "_mod", block.mlp_act)).__name__ == "SiLUActivation":
        g, u = mlp.chunk(2, dim=-1)
        mlp = _swiglu(g, u, compute_dtype)
    else:
        mlp = block.mlp_act(mlp)
    return _gated_add(x_res, mod.gate, block.linear2(torch.cat((attn, mlp), dim=2)))


def _flux_split_run(
    double_items: list,
    single_items: list,
    img_res: torch.Tensor,
    txt_res: torch.Tensor,
    double_fn,
    single_fn,
    compute_dtype: torch.dtype,
    core_mode: str = None,
    core_delta: torch.Tensor = None,
) -> tuple:
    can_split = bool(core_mode) and can_split_dual(len(double_items), len(single_items))
    if not can_split:
        for item in double_items:
            img_res, txt_res = double_fn(item, img_res, txt_res)
        x_res = torch.cat((txt_res, img_res), dim=1)
        for item in single_items:
            x_res = single_fn(item, x_res)
        return x_res, None
    for item in double_items[:2]:
        img_res, txt_res = double_fn(item, img_res, txt_res)
    x_k1 = torch.cat((txt_res, img_res), dim=1)
    if core_mode == "shallow":
        x_res = x_k1 + core_delta.to(x_k1.dtype)
        cd_out = None
    else:
        for item in double_items[2:]:
            img_res, txt_res = double_fn(item, img_res, txt_res)
        x_res = torch.cat((txt_res, img_res), dim=1)
        for item in single_items[:-4]:
            x_res = single_fn(item, x_res)
        cd_out = _to_dtype(x_res - x_k1, compute_dtype)
    for item in single_items[-4:]:
        x_res = single_fn(item, x_res)
    return x_res, cd_out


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
    attn_fn=None,
    core_mode: str = None,
    core_delta: torch.Tensor = None,
):
    b, compute_dtype = x.shape[0], x.dtype
    res_dtype = _res_dtype(compute_dtype)
    head_dim = rope_img.shape[-2] * 2
    img_res = module.img_in(x).to(res_dtype)

    vec = module.time_in(_sinusoidal_emb(1000.0 * timesteps.reshape(-1).float(), 128).to(compute_dtype))
    if getattr(module, "guidance_embed", False) and guidance is not None:
        vec = vec + module.guidance_in(_sinusoidal_emb(1000.0 * guidance.reshape(-1).float(), 128).to(compute_dtype))
    if getattr(module, "vec_in_dim", 0):
        if y is None:
            y = torch.zeros((b, module.vec_in_dim), device=x.device, dtype=compute_dtype)
        vec = vec + module.vector_in(y[:, : module.vec_in_dim])

    txt_in_x = _rms_norm(context, module.txt_norm, out_dtype=compute_dtype) if getattr(module, "txt_norm", None) is not None else context
    txt_res = module.txt_in(txt_in_x).to(res_dtype)

    vec_orig = vec
    double_vec = (module.double_stream_modulation_img(vec_orig), module.double_stream_modulation_txt(vec_orig)) if getattr(module, "global_modulation", False) else vec_orig
    rope_img_pair = _rope_pair(rope_img)
    rope_txt_pair = _rope_pair(rope_txt)
    txt_len = txt_res.shape[1]
    rope_all_pair = _flux_single_rope_all(txt_res, rope_img_pair, rope_txt_pair)
    single_vec = module.single_stream_modulation(vec_orig)[0] if getattr(module, "global_modulation", False) else vec_orig

    x_res, cd_out = _flux_split_run(
        list(module.double_blocks),
        list(module.single_blocks),
        img_res,
        txt_res,
        lambda blk, ir, tr: _flux_double_block(blk, ir, tr, double_vec, rope_img_pair, rope_txt_pair, head_dim, compute_dtype, attn_fn=attn_fn),
        lambda blk, xr: _flux_single_block(blk, xr, single_vec, rope_all_pair, head_dim, compute_dtype, attn_fn=attn_fn),
        compute_dtype, core_mode, core_delta,
    )

    fl = module.final_layer
    vec_f = vec_orig[:, None, :] if vec_orig.ndim == 2 else vec_orig
    shift_f, scale_f = fl.adaLN_modulation(vec_f).chunk(2, dim=-1)
    out = fl.linear(_adaln_layer_norm_fp32(x_res[:, txt_len:], scale_f, shift_f, 1e-6, compute_dtype))
    return (out, cd_out) if cd_out is not None else out


def chroma_traceable_forward(
    module,
    x: torch.Tensor,
    timesteps: torch.Tensor,
    context: torch.Tensor,
    guidance: torch.Tensor,
    rope_img: torch.Tensor,
    *,
    attn_fn=None,
    core_mode: str = None,
    core_delta: torch.Tensor = None,
):
    b, _, h, w = x.shape
    ps = module.patch_size
    compute_dtype = x.dtype
    res_dtype = _res_dtype(compute_dtype)
    head_dim = rope_img.shape[-2] * 2

    img, _, _ = _patchify_2d(x, ps)
    img_res = module.img_in(img).to(res_dtype)

    mod_len = int(getattr(module, "mod_index_length", 344) or 344)
    d_t = _sinusoidal_emb(1000.0 * timesteps.reshape(-1).float(), 8).to(compute_dtype)
    d_g = _sinusoidal_emb(1000.0 * guidance.reshape(-1).float(), 8).to(compute_dtype)
    mod_idx = _sinusoidal_emb(1000.0 * torch.arange(mod_len, device=x.device, dtype=torch.float32), 16).to(compute_dtype).unsqueeze(0).expand(b, mod_len, 32)
    tg = torch.cat((d_t, d_g), dim=1).unsqueeze(1).expand(b, mod_len, 32)
    approx = module.distilled_guidance_layer
    mv = approx.in_proj(torch.cat((tg, mod_idx), dim=-1)).to(res_dtype)
    for layer, norm in zip(approx.layers, approx.norms):
        mv = mv + layer(_rms_norm(mv, norm, out_dtype=compute_dtype)).to(res_dtype)
    mod_vectors = approx.out_proj(_to_dtype(mv, compute_dtype))

    txt_res = module.txt_in(context).to(res_dtype)
    rope_img_pair = _rope_pair(rope_img.reshape(1, -1, 1, rope_img.shape[-2], 2))
    skip_mmdit = set(getattr(module, "skip_mmdit", ()) or ())
    skip_dit = set(getattr(module, "skip_dit", ()) or ())
    txt_len = txt_res.shape[1]
    rope_all_pair = _flux_single_rope_all(txt_res, rope_img_pair, None)

    act_d = [(i, blk) for i, blk in enumerate(module.double_blocks) if i not in skip_mmdit]
    act_s = [(i, blk) for i, blk in enumerate(module.single_blocks) if i not in skip_dit]
    x_res, cd_out = _flux_split_run(
        act_d,
        act_s,
        img_res,
        txt_res,
        lambda item, ir, tr: _flux_double_block(
            item[1], ir, tr,
            (module.get_modulations(mod_vectors, "double_img", idx=item[0]), module.get_modulations(mod_vectors, "double_txt", idx=item[0])),
            rope_img_pair, None, head_dim, compute_dtype, attn_fn=attn_fn,
        ),
        lambda item, xr: _flux_single_block(
            item[1], xr, module.get_modulations(mod_vectors, "single", idx=item[0]),
            rope_all_pair, head_dim, compute_dtype, attn_fn=attn_fn,
        ),
        compute_dtype, core_mode, core_delta,
    )

    shift_f, scale_f = module.get_modulations(mod_vectors, "final")
    out = module.final_layer.linear(_adaln_layer_norm_fp32(x_res[:, txt_len:], scale_f, shift_f, 1e-6, compute_dtype))
    out = _unpatchify_2d(out, h, w, ps, module.out_channels // (ps * ps))
    return (out, cd_out) if cd_out is not None else out


def _lumina2_block(block, x_res: torch.Tensor, rope_pair: tuple, adaln_input, compute_dtype: torch.dtype, attn_fn=None) -> torch.Tensor:
    b, res_dtype = x_res.shape[0], x_res.dtype
    attn = block.attention
    n_h, n_kv, hd = attn.n_local_heads, attn.n_local_kv_heads, attn.head_dim

    if block.modulation:
        scale_msa, gate_msa, scale_mlp, gate_mlp = block.adaLN_modulation(adaln_input).chunk(4, dim=1)
        h1 = _mod_rms_norm(x_res, block.attention_norm1, scale_msa.unsqueeze(1), None, 1e-5, compute_dtype)
    else:
        h1 = _rms_norm(x_res, block.attention_norm1, 1e-5, out_dtype=compute_dtype)

    q, k, v = torch.split(attn.qkv(h1), [n_h * hd, n_kv * hd, n_kv * hd], dim=-1)
    q, k, v = q.reshape(b, -1, n_h, hd), k.reshape(b, -1, n_kv, hd), v.reshape(b, -1, n_kv, hd)
    if attn.qk_norm:
        q, k = _qk_norm_rope(q, k, attn.q_norm, attn.k_norm, rope_pair, compute_dtype)
    else:
        q = _apply_rope_interleaved(q, rope_pair, out_dtype=compute_dtype)
        k = _apply_rope_interleaved(k, rope_pair, out_dtype=compute_dtype)
    if n_h != n_kv:
        rep = n_h // n_kv
        k, v = _gqa_repeat(k, rep), _gqa_repeat(v, rep)
    a_out = attn.out(_attn_bhsd(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_fn))
    if compute_dtype == torch.float16:
        a_out = _clamp_fp16(a_out.float())
    a_norm = _rms_norm(a_out, block.attention_norm2, 1e-5, out_dtype=res_dtype)
    x_res = x_res + (gate_msa.unsqueeze(1).tanh().to(res_dtype) * a_norm if block.modulation else a_norm)

    ff = block.feed_forward
    if block.modulation:
        h2 = _mod_rms_norm(x_res, block.ffn_norm1, scale_mlp.unsqueeze(1), None, 1e-5, compute_dtype)
    else:
        h2 = _rms_norm(x_res, block.ffn_norm1, 1e-5, out_dtype=compute_dtype)
    ff_out = ff.w2(_swiglu(ff.w1(h2), ff.w3(h2), compute_dtype))
    if compute_dtype == torch.float16:
        ff_out = _clamp_fp16(ff_out.float())
    ff_norm = _rms_norm(ff_out, block.ffn_norm2, 1e-5, out_dtype=res_dtype)
    return x_res + (gate_mlp.unsqueeze(1).tanh().to(res_dtype) * ff_norm if block.modulation else ff_norm)


def lumina2_traceable_forward(
    module,
    x: torch.Tensor,
    timesteps: torch.Tensor,
    context: torch.Tensor,
    rope_cap: torch.Tensor,
    rope_img: torch.Tensor,
    *,
    attn_fn=None,
    core_mode: str = None,
    core_delta: torch.Tensor = None,
):
    b, c, h, w = x.shape
    ps = module.patch_size
    h_p, w_p = h // ps, w // ps
    compute_dtype = x.dtype
    res_dtype = _res_dtype(compute_dtype)

    t_in = (1.0 - timesteps.reshape(-1).float()) * float(module.time_scale)
    t_emb = module.t_embedder.mlp(_sinusoidal_emb(t_in, module.t_embedder.frequency_embedding_size // 2).to(compute_dtype))

    cap = module.cap_embedder[1](_rms_norm(context, module.cap_embedder[0], 1e-5, out_dtype=compute_dtype))

    # NextDiT patchify puts channels LAST: (B, hp, wp, ps, ps, C)
    x_tok = module.x_embedder(x.reshape(b, c, h_p, ps, w_p, ps).permute(0, 2, 4, 3, 5, 1).reshape(b, -1, ps * ps * c))

    pad_m = getattr(module, "pad_tokens_multiple", None)
    if pad_m and pad_m > 1:
        # Zero-free dynamic pad slice: avoids empty 0-len concat and modulo ops in ONNX/TRT.
        cap = torch.cat((cap, module.cap_pad_token.to(compute_dtype).unsqueeze(0).expand(b, pad_m - 1, -1)), dim=1)[:, : rope_cap.shape[1]]
        x_tok = torch.cat((x_tok, module.x_pad_token.to(compute_dtype).unsqueeze(0).expand(b, pad_m - 1, -1)), dim=1)[:, : rope_img.shape[1]]

    rope_cap_p = _rope_pair(rope_cap)
    rope_img_p = _rope_pair(rope_img)
    rope_all_p = (torch.cat((rope_cap_p[0], rope_img_p[0]), dim=1), torch.cat((rope_cap_p[1], rope_img_p[1]), dim=1))

    cap_res = cap.to(res_dtype)
    for layer in module.context_refiner:
        cap_res = _lumina2_block(layer, cap_res, rope_cap_p, None, compute_dtype, attn_fn=attn_fn)

    img_res = x_tok.to(res_dtype)
    for layer in module.noise_refiner:
        img_res = _lumina2_block(layer, img_res, rope_img_p, t_emb, compute_dtype, attn_fn=attn_fn)

    cap_len = rope_cap.shape[1]
    x_res, cd_out = _run_split_blocks(
        module.layers,
        torch.cat((cap_res, img_res), dim=1),
        lambda _, layer, h_in: _lumina2_block(layer, h_in, rope_all_p, t_emb, compute_dtype, attn_fn=attn_fn),
        compute_dtype, core_mode, core_delta, k1=1,
    )

    fl = module.final_layer
    scale_f = fl.adaLN_modulation(t_emb).unsqueeze(1)
    out = fl.linear(_adaln_layer_norm_fp32(x_res[:, cap_len : cap_len + h_p * w_p], scale_f, None, 1e-6, compute_dtype))
    out = -out.reshape(b, h_p, w_p, ps, ps, module.out_channels).permute(0, 5, 1, 3, 2, 4).reshape(b, module.out_channels, h, w)
    return (out, cd_out) if cd_out is not None else out


def _qwen_block(block, img_res: torch.Tensor, txt_res: torch.Tensor, temb: torch.Tensor, rope_all_pair: tuple, compute_dtype: torch.dtype, attn_fn=None):
    b, txt_len = img_res.shape[0], txt_res.shape[1]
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
    img_q = _rms_norm(attn.to_q(img_h).reshape(b, -1, heads, hd), attn.norm_q, 1e-6, out_dtype=torch.float32)
    img_k = _rms_norm(attn.to_k(img_h).reshape(b, -1, heads, hd), attn.norm_k, 1e-6, out_dtype=torch.float32)
    img_v = attn.to_v(img_h).reshape(b, -1, heads, hd)

    txt_q = _rms_norm(attn.add_q_proj(txt_h).reshape(b, -1, heads, hd), attn.norm_added_q, 1e-6, out_dtype=torch.float32)
    txt_k = _rms_norm(attn.add_k_proj(txt_h).reshape(b, -1, heads, hd), attn.norm_added_k, 1e-6, out_dtype=torch.float32)
    txt_v = attn.add_v_proj(txt_h).reshape(b, -1, heads, hd)

    q = _apply_rope_interleaved(torch.cat((txt_q, img_q), dim=1), rope_all_pair, out_dtype=compute_dtype)
    k = _apply_rope_interleaved(torch.cat((txt_k, img_k), dim=1), rope_all_pair, out_dtype=compute_dtype)
    v = torch.cat((txt_v, img_v), dim=1)
    joint = _attn_bhsd(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_fn)

    img_res = _gated_add(img_res, img_g1, attn.to_out[0](joint[:, txt_len:]))
    txt_res = _gated_add(txt_res, txt_g1, attn.to_add_out(joint[:, :txt_len]))

    img_res = _gated_add(img_res, img_g2, block.img_mlp(_adaln_layer_norm_fp32(img_res, img_sc2, img_sh2, 1e-6, compute_dtype)))
    txt_res = _gated_add(txt_res, txt_g2, block.txt_mlp(_adaln_layer_norm_fp32(txt_res, txt_sc2, txt_sh2, 1e-6, compute_dtype)))
    return img_res, txt_res


def qwen_traceable_forward(
    module,
    x: torch.Tensor,
    timesteps: torch.Tensor,
    context: torch.Tensor,
    rope_img: torch.Tensor,
    rope_txt: torch.Tensor,
    *,
    attn_fn=None,
    core_mode: str = None,
    core_delta: torch.Tensor = None,
):
    compute_dtype = x.dtype
    res_dtype = _res_dtype(compute_dtype)

    img_res = module.img_in(x).to(res_dtype)
    txt_res = module.txt_in(_rms_norm(context, module.txt_norm, 1e-6, out_dtype=compute_dtype)).to(res_dtype)

    temb = module.time_text_embed.timestep_embedder(_sinusoidal_emb(1000.0 * timesteps.reshape(-1).float(), 128).to(compute_dtype))
    rope_all_pair = _rope_pair(torch.cat((rope_txt, rope_img), dim=1))

    blocks = module.transformer_blocks
    bounds = core_bounds(len(blocks)) if core_mode else None
    cd_out = None
    if bounds is None:
        for block in blocks:
            img_res, txt_res = _qwen_block(block, img_res, txt_res, temb, rope_all_pair, compute_dtype, attn_fn=attn_fn)
    else:
        b1, b2 = bounds
        for block in blocks[:b1]:
            img_res, txt_res = _qwen_block(block, img_res, txt_res, temb, rope_all_pair, compute_dtype, attn_fn=attn_fn)
        txt_len = txt_res.shape[1]
        if core_mode == "shallow":
            txt_res = txt_res + core_delta[:, :txt_len].to(res_dtype)
            img_res = img_res + core_delta[:, txt_len:].to(res_dtype)
        else:
            txt_k1, img_k1 = txt_res, img_res
            for block in blocks[b1:b2]:
                img_res, txt_res = _qwen_block(block, img_res, txt_res, temb, rope_all_pair, compute_dtype, attn_fn=attn_fn)
            cd_out = _to_dtype(torch.cat((txt_res - txt_k1, img_res - img_k1), dim=1), compute_dtype)
        for block in blocks[b2:]:
            img_res, txt_res = _qwen_block(block, img_res, txt_res, temb, rope_all_pair, compute_dtype, attn_fn=attn_fn)

    # Note: Qwen-Image LastLayer chunks (scale, shift) — opposite of Flux/Anima!
    scale_f, shift_f = module.norm_out.linear(F.silu(temb)).chunk(2, dim=1)
    out = module.proj_out(_adaln_layer_norm_fp32(img_res, scale_f.unsqueeze(1), shift_f.unsqueeze(1), 1e-6, compute_dtype))
    return (out, cd_out) if cd_out is not None else out


def _qwen21_mod_norm(x_res: torch.Tensor, scale_pair: tuple, prefix_len, eps: float, compute_dtype: torch.dtype) -> torch.Tensor:
    s_prefix, s_target = scale_pair
    yn = _layer_norm_no_affine_fp32(x_res, eps)
    return _to_dtype(torch.cat((yn[:, :prefix_len] * s_prefix, yn[:, prefix_len:] * s_target), dim=1), compute_dtype)


def _qwen21_gated_add(x_res: torch.Tensor, y: torch.Tensor, gate_pair: tuple, prefix_len) -> torch.Tensor:
    g_prefix, g_target = gate_pair
    y_r = y.to(x_res.dtype)
    return torch.cat((x_res[:, :prefix_len] + y_r[:, :prefix_len] * g_prefix, x_res[:, prefix_len:] + y_r[:, prefix_len:] * g_target), dim=1)


def _qwen21_block(block, x_res: torch.Tensor, mod: tuple, rope_all_pair: tuple, prefix_len, causal_mask, compute_dtype: torch.dtype, attn_fn=None) -> torch.Tensor:
    b = x_res.shape[0]
    scale1, gate1, scale2, gate2 = mod
    attn = block.attn
    heads, hd = attn.heads, rope_all_pair[0].shape[-1] * 2

    h1 = _qwen21_mod_norm(x_res, scale1, prefix_len, _norm_eps(block.img_norm1, 1e-6), compute_dtype)
    q, k = _qk_norm_rope(
        attn.to_q(h1).reshape(b, -1, heads, hd),
        attn.to_k(h1).reshape(b, -1, heads, hd),
        attn.norm_q, attn.norm_k, rope_all_pair, compute_dtype, default_eps=1e-6,
    )
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), attn.to_v(h1).reshape(b, -1, heads, hd).transpose(1, 2)

    # Block-causal attention: masked self-attention on prefix (text + any ref images), full attention from target image.
    out_txt = _attn_bhsd(q[:, :, :prefix_len], k[:, :, :prefix_len], v[:, :, :prefix_len], attn_fn, mask=causal_mask)
    out_img = _attn_bhsd(q[:, :, prefix_len:], k, v, attn_fn)
    x_res = _qwen21_gated_add(x_res, attn.to_out[0](torch.cat((out_txt, out_img), dim=1)), gate1, prefix_len)

    h2 = _qwen21_mod_norm(x_res, scale2, prefix_len, _norm_eps(block.img_norm2, 1e-6), compute_dtype)
    mlp = block.img_mlp
    if mlp.fused:
        g, u = mlp.gate_up(h2).chunk(2, dim=-1)
        mlp_out = mlp.out(_swiglu(g, u, compute_dtype))
    else:
        mlp_out = mlp.out(_swiglu(mlp.gate_layer(h2), mlp.proj(h2), compute_dtype))
    return _qwen21_gated_add(x_res, mlp_out, gate2, prefix_len)


def qwen21_traceable_forward(
    module,
    x: torch.Tensor,
    timesteps: torch.Tensor,
    context: torch.Tensor,
    rope_img: torch.Tensor,
    rope_txt: torch.Tensor,
    ref_tokens: torch.Tensor,
    prefix_gather: torch.Tensor,
    prefix_mask: torch.Tensor,
    *,
    attn_fn=None,
    core_mode: str = None,
    core_delta: torch.Tensor = None,
):
    b, c, h, w = x.shape
    compute_dtype = x.dtype
    res_dtype = _res_dtype(compute_dtype)

    ti = module.txt_in
    txt = ti.out_layer(F.gelu(ti.in_layer(_rms_norm(context, ti.text_norm, 1e-6, out_dtype=compute_dtype, add_one=True)), approximate="tanh"))
    img = module.img_in(x.reshape(b, c, -1).transpose(1, 2))
    ref_emb = module.img_in(ref_tokens).expand(b, -1, -1)
    prefix = torch.cat((txt, ref_emb), dim=1).index_select(1, prefix_gather)
    prefix_len = prefix.shape[1]
    x_res = torch.cat((prefix, img), dim=1).to(res_dtype)

    # Match qwen21.py exact timestep rounding and [t, 0] dual modulation.
    t = ((timesteps.reshape(-1) * 1000.0).to(compute_dtype) / 1000.0).to(compute_dtype)
    t_cat = torch.cat((t, torch.zeros((1,), device=x.device, dtype=compute_dtype)), dim=0)
    temb = module.time_text_embed.timestep_embedder(_sinusoidal_emb(1000.0 * t_cat.float(), 128).to(compute_dtype))
    s1, g1, s2, g2 = module.modulation(temb).chunk(4, dim=-1)
    split = lambda p: (p[-1:].unsqueeze(1), p[:-1].unsqueeze(1))
    mod = (split(1.0 + s1.float()), split(g1.tanh().to(res_dtype)), split(1.0 + s2.float()), split(g2.tanh().to(res_dtype)))

    rope_all_pair = _rope_pair(torch.cat((rope_txt, rope_img.reshape(1, -1, 1, rope_img.shape[-2], 2)), dim=1))
    x_res, cd_out = _run_split_blocks(
        module.transformer_blocks,
        x_res,
        lambda _, blk, h_in: _qwen21_block(blk, h_in, mod, rope_all_pair, prefix_len, prefix_mask, compute_dtype, attn_fn=attn_fn),
        compute_dtype, core_mode, core_delta,
    )

    no = module.norm_out
    scale_f = no.linear(F.silu(temb[:-1])).unsqueeze(1)
    out = module.proj_out(_adaln_layer_norm_fp32(x_res[:, prefix_len:], scale_f, None, _norm_eps(no.norm, 1e-6), compute_dtype))
    out = out.transpose(1, 2).reshape(b, module.out_channels, h, w)
    return (out, cd_out) if cd_out is not None else out


def _krea2_attn(attn, h: torch.Tensor, compute_dtype: torch.dtype, rope_img_pair=None, txt_len=0, attn_fn=None) -> torch.Tensor:
    b = h.shape[0]
    nh, nkv, hd = attn.heads, attn.kvheads, attn.headdim
    q = attn.wq(h).reshape(b, -1, nh, hd)
    k = attn.wk(h).reshape(b, -1, nkv, hd)
    v = attn.wv(h).reshape(b, -1, nkv, hd)
    gate = attn.gate(h)

    norm_dt = torch.float32 if rope_img_pair is not None else compute_dtype
    q = _rms_norm(q, attn.qknorm.qnorm, 1e-5, out_dtype=norm_dt, add_one=True)
    k = _rms_norm(k, attn.qknorm.knorm, 1e-5, out_dtype=norm_dt, add_one=True)
    if rope_img_pair is not None:
        q = torch.cat((_to_dtype(q[:, :txt_len], compute_dtype), _apply_rope_interleaved(q[:, txt_len:], rope_img_pair, out_dtype=compute_dtype)), dim=1)
        k = torch.cat((_to_dtype(k[:, :txt_len], compute_dtype), _apply_rope_interleaved(k[:, txt_len:], rope_img_pair, out_dtype=compute_dtype)), dim=1)
    if nh != nkv:
        rep = nh // nkv
        k, v = _gqa_repeat(k, rep), _gqa_repeat(v, rep)
    return attn.wo(_attn_bhsd(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_fn) * torch.sigmoid(gate))


def _krea2_swiglu(mlp, h: torch.Tensor, compute_dtype: torch.dtype) -> torch.Tensor:
    return mlp.down(_swiglu(mlp.gate(h), mlp.up(h), compute_dtype))


def _krea2_text_block(block, x_res: torch.Tensor, compute_dtype: torch.dtype, attn_fn=None) -> torch.Tensor:
    res_dtype = x_res.dtype
    h1 = _rms_norm(x_res, block.prenorm, 1e-5, out_dtype=compute_dtype, add_one=True)
    x_res = x_res + _krea2_attn(block.attn, h1, compute_dtype, attn_fn=attn_fn).to(res_dtype)
    h2 = _rms_norm(x_res, block.postnorm, 1e-5, out_dtype=compute_dtype, add_one=True)
    return x_res + _krea2_swiglu(block.mlp, h2, compute_dtype).to(res_dtype)


def krea2_traceable_forward(
    module,
    x: torch.Tensor,
    timesteps: torch.Tensor,
    context: torch.Tensor,
    rope_img: torch.Tensor,
    *,
    attn_fn=None,
    core_mode: str = None,
    core_delta: torch.Tensor = None,
):
    b, compute_dtype = x.shape[0], x.dtype
    res_dtype = _res_dtype(compute_dtype)
    img_res = module.first(x).to(res_dtype)

    t = module.tmlp(_sinusoidal_emb(1000.0 * timesteps.reshape(-1).float(), module.tdim // 2).unsqueeze(1).to(compute_dtype))
    tvec = module.tproj(t)

    tf = module.txtfusion
    l_txt, n_layers, d_txt = context.shape[1], context.shape[2], context.shape[3]
    ctx_res = context.reshape(b * l_txt, n_layers, d_txt).to(res_dtype)
    for blk in tf.layerwise_blocks:
        ctx_res = _krea2_text_block(blk, ctx_res, compute_dtype, attn_fn=attn_fn)
    ctx_proj = tf.projector(_to_dtype(ctx_res, compute_dtype).reshape(b, l_txt, n_layers, d_txt).transpose(2, 3)).squeeze(-1).to(res_dtype)
    for blk in tf.refiner_blocks:
        ctx_proj = _krea2_text_block(blk, ctx_proj, compute_dtype, attn_fn=attn_fn)

    ctx_h = _rms_norm(ctx_proj, module.txtmlp[0], 1e-5, out_dtype=compute_dtype, add_one=True)
    ctx_emb = module.txtmlp[3](module.txtmlp[2](module.txtmlp[1](ctx_h))).to(res_dtype)

    x_res = torch.cat((ctx_emb, img_res), dim=1)
    rope_img_pair = _rope_pair(rope_img)

    def _krea2_step(_, block, h_in):
        prescale, preshift, pregate, postscale, postshift, postgate = (tvec + block.mod.lin.to(compute_dtype)).chunk(6, dim=-1)
        h1 = _mod_rms_norm(h_in, block.prenorm, prescale, preshift, 1e-5, compute_dtype, add_one=True)
        h_in = _gated_add(h_in, pregate, _krea2_attn(block.attn, h1, compute_dtype, rope_img_pair, l_txt, attn_fn=attn_fn))
        h2 = _mod_rms_norm(h_in, block.postnorm, postscale, postshift, 1e-5, compute_dtype, add_one=True)
        return _gated_add(h_in, postgate, _krea2_swiglu(block.mlp, h2, compute_dtype))

    x_res, cd_out = _run_split_blocks(module.blocks, x_res, _krea2_step, compute_dtype, core_mode, core_delta)

    last = module.last
    scale_f, shift_f = (t + last.modulation.lin.to(compute_dtype).unsqueeze(0)).chunk(2, dim=1)
    out = last.linear(_mod_rms_norm(x_res[:, l_txt:], last.norm, scale_f, shift_f, 1e-5, compute_dtype, add_one=True))
    return (out, cd_out) if cd_out is not None else out


def _cached(cache, key, fn):
    if cache is not None and key in cache:
        return cache[key]
    val = fn()
    if cache is not None:
        if len(cache) >= 32:
            cache.clear()
        cache[key] = val
    return val


def _cached_tensors(cache, tag: str, tensors, extra_key, fn):
    if cache is None:
        return fn()
    from .. import common

    sig = tuple((tuple(t.shape), tuple(t.stride()), t.dtype, t.data_ptr(), common.tensor_version(t)) for t in tensors)
    key = (tag, sig, extra_key)
    hit = cache.get(key)
    if hit is not None:
        return hit[1]
    val = fn()
    if len(cache) >= 32:
        cache.clear()
    # Retain input tensors alongside the cached result so freed inference tensors cannot ABA-reuse data_ptr.
    cache[key] = (tuple(tensors), val)
    return val


def match_batch(t: torch.Tensor, b: int) -> torch.Tensor:
    n = t.shape[0]
    if n == b:
        return t
    if n == 1:
        return t.expand(b, *t.shape[1:])
    if n > b:
        return t[:b]
    if n > 0:
        reps = (b + n - 1) // n
        tiled = t.repeat(reps, *([1] * (t.ndim - 1)))
        return tiled if b % n == 0 else tiled[:b]
    return t


def no_skip(n: int, device, cache: dict = None) -> torch.Tensor:
    return _cached(cache, ("no_skip", int(n), str(device)), lambda: torch.zeros((int(n),), device=device, dtype=torch.bool))


def _pe_cs(pe: torch.Tensor) -> torch.Tensor:
    return torch.stack([pe[..., 0, 0], pe[..., 1, 0]], dim=-1)


def _embed_nd_cs(pe_embedder, ids: torch.Tensor) -> torch.Tensor:
    # pe_embedder(ids): (1, 1, L, D//2, 2, 2) -> (1, L, 1, D//2, 2) FP32 [cos, sin].
    return _pe_cs(pe_embedder(ids)).transpose(1, 2).contiguous()


def _pad_to_patch(x: torch.Tensor, ps: int, mode: str = "circular") -> torch.Tensor:
    if ps <= 1:
        return x
    h, w = x.shape[-2], x.shape[-1]
    pad_h, pad_w = (-h) % ps, (-w) % ps
    if not (pad_h or pad_w):
        return x
    return F.pad(x, (0, pad_w, 0, pad_h, 0, 0) if x.ndim == 5 else (0, pad_w, 0, pad_h), mode=mode)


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


def unpack_flat_2d(out: torch.Tensor, h_lat: int, w_lat: int, ps: int, out_c: int, *, unsqueeze_t: bool = False, trailing: bool = False) -> torch.Tensor:
    n = (h_lat // ps) * (w_lat // ps)
    y = _unpatchify_2d(out[:, -n:] if trailing else out[:, :n], h_lat, w_lat, ps, out_c)
    return y.unsqueeze(2) if unsqueeze_t else y


def _grid_ids(h_orig: int, w_orig: int, ps: int, n_axes: int, device, *, index=0, h_offset=0, w_offset=0, center: bool = False) -> torch.Tensor:
    h_len, w_len = (h_orig + (ps // 2)) // ps, (w_orig + (ps // 2)) // ps
    ho, wo = (h_offset + (ps // 2)) // ps, (w_offset + (ps // 2)) // ps
    ids = torch.zeros((h_len, w_len, n_axes), device=device, dtype=torch.float32)
    ids[:, :, 0] = float(index)
    ys = torch.linspace(ho, h_len - 1 + ho, steps=h_len, device=device, dtype=torch.float32)
    xs = torch.linspace(wo, w_len - 1 + wo, steps=w_len, device=device, dtype=torch.float32)
    ids[:, :, 1] = (ys - (h_len // 2) if center else ys).unsqueeze(1)
    ids[:, :, 2] = (xs - (w_len // 2) if center else xs).unsqueeze(0)
    return ids.reshape(1, h_len * w_len, n_axes)


def anima_rope(module, h_lat: int, w_lat: int, device, cache: dict = None, *, n_frames: int = 1) -> torch.Tensor:
    ps = module.patch_spatial
    h_p, w_p = h_lat // ps, w_lat // ps

    def _build():
        pe = module.pos_embedder(torch.empty((1, int(n_frames), h_p, w_p, 1), device=device, dtype=torch.float32), device=device)
        return _pe_cs(pe).reshape(1, int(n_frames) * h_p * w_p, 1, -1, 2).contiguous()

    return _cached(cache, ("anima_flat", id(module.pos_embedder), int(n_frames), h_p, w_p, str(device)), _build)


def _anima_patchify_5d(x: torch.Tensor, ps: int) -> torch.Tensor:
    b, c, t, h, w = x.shape
    h_p, w_p = h // ps, w // ps
    return x.reshape(b, c, t, h_p, ps, w_p, ps).permute(0, 2, 3, 5, 1, 4, 6).reshape(b, t * h_p * w_p, c * ps * ps)


def _pack_cached_refs(cache: dict, tag: str, refs, extra_key: tuple, encode_ref, *, extra_meta=None):
    def _build():
        b_ref = math.lcm(*(int(r.shape[0]) for r in refs))
        parts = [encode_ref(r, b_ref) for r in refs]
        joined = (parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)).contiguous()
        return (joined, extra_meta(refs)) if extra_meta is not None else joined

    return _cached_tensors(cache, tag, refs, extra_key, _build)


def anima_pack_and_rope(module, x: torch.Tensor, refs, device, cache: dict = None) -> tuple:
    # x: (B, C, 1, h_pad, w_pad) already circular-padded to patch_spatial by Pass.run.
    ps = int(getattr(module, "patch_spatial", 2) or 2)
    b, _, t0, h_lat, w_lat = x.shape
    img_tok = _anima_patchify_5d(x, ps)
    if not refs:
        return img_tok.contiguous(), anima_rope(module, h_lat, w_lat, device, cache, n_frames=t0)

    ref_tok, ref_t = _pack_cached_refs(
        cache, "anima_refs", refs, (ps, str(x.dtype), str(x.device)),
        lambda ref, b_ref: _anima_patchify_5d(_pad_to_patch(match_batch(ref.to(device=x.device, dtype=x.dtype), b_ref), ps, mode="circular"), ps),
        extra_meta=lambda rs: sum(int(r.shape[2]) for r in rs),
    )
    return torch.cat((img_tok, match_batch(ref_tok, b)), dim=1).contiguous(), anima_rope(module, h_lat, w_lat, device, cache, n_frames=t0 + ref_t)


def anima_unpack(out: torch.Tensor, h_lat: int, w_lat: int, ps: int, out_c: int) -> torch.Tensor:
    b = out.shape[0]
    h_p, w_p = h_lat // ps, w_lat // ps
    return out[:, : h_p * w_p].reshape(b, h_p, w_p, ps, ps, 1, out_c).permute(0, 6, 5, 1, 3, 2, 4).reshape(b, out_c, 1, h_lat, w_lat)


def moss_rope(module, h: int, w: int, text_len: int, device, cache: dict = None, *, f_offset: int = 0) -> tuple:
    def _build():
        pe = module.rope(h, w, text_len, device=device, f_offset=f_offset) if f_offset else module.rope(h, w, text_len, device=device)
        cs = _pe_cs(pe)
        n_img = h * w
        return cs[:, :n_img].reshape(1, h, w, 1, -1, 2).contiguous(), cs[:, n_img:].contiguous()

    return _cached(cache, ("moss", id(module), h, w, text_len, int(f_offset), str(device)), _build)


def moss_empty_ref_kv(n_layers: int, hidden_dim: int, dtype: torch.dtype, device, cache: dict = None) -> torch.Tensor:
    def _build():
        t = torch.empty((1, int(n_layers), 2, 0, int(hidden_dim)), dtype=dtype, device=device)
        t._trt_static_zero = True
        return t

    return _cached(cache, ("moss_empty_ref_kv", int(n_layers), int(hidden_dim), str(dtype), str(device)), _build)


def moss_preprocess_refs(module, refs: list, dtype: torch.dtype, device, *, proxy=None) -> torch.Tensor:
    mod_ref = proxy if proxy is not None else module
    batch = math.lcm(*(r.shape[0] for r in refs))
    parts, ref_shapes = [], []
    for r in refs:
        rt = match_batch(r.to(device=device, dtype=dtype), batch)
        ref_shapes.append(rt.shape[-2:])
        parts.append(mod_ref.video_embedder(rt.flatten(2).transpose(1, 2)))
    res_dtype = _res_dtype(dtype)
    x = torch.cat(parts, dim=1).to(res_dtype)
    pe_raw = module.rope(0, 0, 0, device=device, ref_shapes=ref_shapes)
    rope_cs = _rope_pair(_pe_cs(pe_raw))
    vec = mod_ref.time_embedding(_sinusoidal_emb(torch.zeros((1,), device=device, dtype=torch.float32), 128).to(dtype))
    mod_f = _moss_block_mod(mod_ref, vec, 1, res_dtype)
    n_layers = len(module.layers)
    head_dim = pe_raw.shape[-3] * 2
    kv = torch.empty((x.shape[0], n_layers, 2, x.shape[1], x.shape[2]), dtype=dtype, device=device)
    for i in range(n_layers):
        x = _moss_block(mod_ref.layers[i], x, mod_f, rope_cs, head_dim, dtype, kv_out=(kv, i))
    return kv


def moss_preprocess_refs_streaming(module, source, refs: list, dtype: torch.dtype, device) -> torch.Tensor:
    from ..build import quant

    with quant.streaming_proxy(module, source, dtype, device) as proxy:
        return moss_preprocess_refs(module, refs, dtype, torch.device(device), proxy=proxy)


def _pack_offset_edit_refs(
    module,
    img_tok: torch.Tensor,
    h_lat: int,
    w_lat: int,
    h_p: int,
    w_p: int,
    ps: int,
    n_axes: int,
    refs,
    method: str,
    index_step: float,
    device,
    cache: dict,
    *,
    tag: str,
    center: bool = False,
    allow_uxo: bool = False,
) -> tuple:
    h_acc = w_acc = 0
    index = 0.0
    ref_sig = []
    for ref in refs:
        rh_orig, rw_orig = int(ref.shape[-2]), int(ref.shape[-1])
        if method == "index":
            index += index_step
            ho = wo = 0
        elif allow_uxo and method == "uxo":
            index = 0.0
            ho, wo = h_p * ps + h_acc, w_p * ps + w_acc
            h_acc += rh_orig
            w_acc += rw_orig
        else:
            index = 1.0
            ho, wo = (0, w_acc) if (rh_orig + h_acc > rw_orig + w_acc) else (h_acc, 0)
            h_acc, w_acc = max(h_acc, rh_orig + ho), max(w_acc, rw_orig + wo)
        ref_sig.append((rh_orig, rw_orig, index, ho, wo))

    def _build_rope():
        id_parts = [_grid_ids(h_lat, w_lat, ps, n_axes, device, center=center)]
        for rh, rw, idx, ho, wo in ref_sig:
            id_parts.append(_grid_ids(rh, rw, ps, n_axes, device, index=idx, h_offset=ho, w_offset=wo, center=center))
        return _embed_nd_cs(module.pe_embedder, torch.cat(id_parts, dim=1))

    ref_tok = _pack_cached_refs(
        cache, f"{tag}_refs", refs, (ps, str(img_tok.dtype), str(img_tok.device)),
        lambda ref, b_ref: match_batch(
            _patchify_2d(_pad_to_patch((ref.squeeze(2) if ref.ndim == 5 else ref).to(device=img_tok.device, dtype=img_tok.dtype), ps, mode="circular"), ps)[0],
            b_ref,
        ),
    )
    rope_img = _cached(cache, (tag, id(module.pe_embedder), h_p, w_p, n_axes, tuple(ref_sig), str(device)), _build_rope)
    return torch.cat((img_tok, match_batch(ref_tok, img_tok.shape[0])), dim=1), rope_img


def _flux_txt_rope(module, text_len: int, device, cache: dict = None) -> torch.Tensor:
    n_axes = len(module.axes_dim)
    txt_dims = tuple(getattr(module, "txt_ids_dims", ()) or ())

    def _build_txt():
        txt_ids = torch.zeros((1, text_len, n_axes), device=device, dtype=torch.float32)
        if txt_dims:
            pos = torch.arange(text_len, device=device, dtype=torch.float32)
            for ax in txt_dims:
                txt_ids[:, :, ax] = pos
        return _embed_nd_cs(module.pe_embedder, txt_ids)

    return _cached(cache, ("flux_txt", id(module.pe_embedder), text_len, n_axes, txt_dims, str(device)), _build_txt)


def flux_rope(module, h_lat: int, w_lat: int, text_len: int, device, cache: dict = None, *, with_txt: bool = False):
    ps = module.patch_size
    h_p, w_p = h_lat // ps, w_lat // ps
    n_axes = len(module.axes_dim)
    rope_img = _cached(
        cache,
        ("flux_img5", id(module.pe_embedder), h_p, w_p, n_axes, str(device)),
        lambda: _embed_nd_cs(module.pe_embedder, _grid_ids(h_lat, w_lat, ps, n_axes, device)),
    )
    return (rope_img, _flux_txt_rope(module, text_len, device, cache)) if with_txt else rope_img


def flux_pack_and_rope(module, x: torch.Tensor, refs, text_len: int, device, cache: dict = None, *, with_txt: bool = False, ref_method=None):
    ps = module.patch_size
    _, _, h_lat, w_lat = x.shape
    img_tok, h_p, w_p = _patchify_2d(x, ps)
    if not refs:
        res = flux_rope(module, h_lat, w_lat, text_len, device, cache, with_txt=with_txt)
        return (img_tok, res[0], res[1]) if with_txt else (img_tok, res, None)
    method = ref_method if ref_method is not None else getattr(module, "default_ref_method", "offset")
    img_all, rope_img = _pack_offset_edit_refs(
        module, img_tok, h_lat, w_lat, h_p, w_p, ps, len(module.axes_dim), refs, method,
        float(getattr(module, "ref_index_scale", 10.0)), device, cache, tag="flux_edit_img", allow_uxo=True,
    )
    rope_txt = _flux_txt_rope(module, text_len, device, cache) if with_txt else None
    return img_all, rope_img, rope_txt


def chroma_rope(module, h_lat: int, w_lat: int, device, cache: dict = None) -> torch.Tensor:
    ps = module.patch_size
    h_p, w_p = h_lat // ps, w_lat // ps
    return _cached(
        cache,
        ("chroma", id(module.pe_embedder), h_p, w_p, str(device)),
        lambda: _embed_nd_cs(module.pe_embedder, _grid_ids(h_p, w_p, 1, 3, device)).reshape(1, h_p, w_p, 1, -1, 2).contiguous(),
    )


def _pad_mult(n: int, m) -> int:
    return n if not m else ((n + m - 1) // m) * m


def lumina2_rope(module, h_lat: int, w_lat: int, text_len: int, device, cache: dict = None) -> tuple:
    ps = module.patch_size
    pad_m = getattr(module, "pad_tokens_multiple", None)
    h_p, w_p = h_lat // ps, w_lat // ps
    cap_pad_len = _pad_mult(text_len, pad_m)
    img_pad_len = _pad_mult(h_p * w_p, pad_m)

    def _build():
        cap_ids = torch.zeros((1, cap_pad_len, 3), device=device, dtype=torch.float32)
        cap_ids[:, :, 0] = torch.arange(cap_pad_len, device=device, dtype=torch.float32) + 1.0
        img_ids = torch.zeros((1, img_pad_len, 3), device=device, dtype=torch.float32)
        n_img = h_p * w_p
        img_ids[:, :n_img, 0] = float(cap_pad_len + 1)
        img_ids[:, :n_img, 1] = torch.arange(h_p, device=device, dtype=torch.float32).view(-1, 1).expand(h_p, w_p).reshape(-1)
        img_ids[:, :n_img, 2] = torch.arange(w_p, device=device, dtype=torch.float32).view(1, -1).expand(h_p, w_p).reshape(-1)
        return _embed_nd_cs(module.rope_embedder, cap_ids), _embed_nd_cs(module.rope_embedder, img_ids)

    return _cached(cache, ("lumina2", id(module.rope_embedder), h_p, w_p, cap_pad_len, img_pad_len, str(device)), _build)


def _qwen_txt_rope(module, h_p: int, w_p: int, text_len: int, device, cache: dict = None) -> torch.Tensor:
    txt_start = max(h_p // 2, w_p // 2)
    return _cached(
        cache,
        ("qwen_txt", id(module.pe_embedder), txt_start, text_len, str(device)),
        lambda: _embed_nd_cs(
            module.pe_embedder,
            torch.arange(txt_start, txt_start + text_len, device=device, dtype=torch.float32).reshape(1, -1, 1).expand(1, text_len, 3),
        ),
    )


def qwen_rope(module, h_lat: int, w_lat: int, text_len: int, device, cache: dict = None) -> tuple:
    ps = module.patch_size
    h_p, w_p = h_lat // ps, w_lat // ps
    rope_img = _cached(
        cache,
        ("qwen_img5", id(module.pe_embedder), h_p, w_p, str(device)),
        lambda: _embed_nd_cs(module.pe_embedder, _grid_ids(h_lat, w_lat, ps, 3, device, center=True)),
    )
    return rope_img, _qwen_txt_rope(module, h_p, w_p, text_len, device, cache)


def qwen_pack_and_rope(module, x: torch.Tensor, refs, text_len: int, device, cache: dict = None, *, ref_method=None):
    ps = module.patch_size
    _, _, _, h_lat, w_lat = x.shape
    img_tok, h_p, w_p = _patchify_2d(x.squeeze(2), ps)
    if not refs:
        rope_img, rope_txt = qwen_rope(module, h_lat, w_lat, text_len, device, cache)
        return img_tok, rope_img, rope_txt
    method = ref_method if ref_method is not None else "index"
    img_all, rope_img = _pack_offset_edit_refs(
        module, img_tok, h_lat, w_lat, h_p, w_p, ps, 3, refs, method, 1.0, device, cache, tag="qwen_edit_img", center=True,
    )
    return img_all, rope_img, _qwen_txt_rope(module, h_p, w_p, text_len, device, cache)


def _qwen21_grid_ids(pos: float, h: int, w: int, device, *, dh: float = 0.0, dw: float = 0.0) -> torch.Tensor:
    hh = torch.arange(h, device=device, dtype=torch.float32) - (h - h // 2) + dh
    ww = torch.arange(w, device=device, dtype=torch.float32) - (w - w // 2) + dw
    return torch.stack(
        [torch.full((h, w), float(pos), device=device, dtype=torch.float32), hh[:, None].expand(h, w), ww[None, :].expand(h, w)],
        dim=-1,
    ).reshape(h * w, 3)


def qwen21_rope(module, h: int, w: int, text_len: int, device, cache: dict = None) -> tuple:
    def _build():
        txt_ids = torch.arange(text_len, device=device, dtype=torch.float32).reshape(1, -1, 1).expand(1, text_len, 3)
        img_ids = _qwen21_grid_ids(text_len, h, w, device).unsqueeze(0)
        return _embed_nd_cs(module.pe_embedder, img_ids).reshape(1, h, w, 1, -1, 2).contiguous(), _embed_nd_cs(module.pe_embedder, txt_ids)

    return _cached(cache, ("qwen21", id(module.pe_embedder), h, w, text_len, str(device)), _build)


def qwen21_edit_inputs(module, h: int, w: int, text_len: int, refs, image_slots, in_channels: int, dtype: torch.dtype, device, cache: dict = None) -> dict:
    mask_neg = -1e4
    if not refs:
        rope_img, rope_txt = qwen21_rope(module, h, w, text_len, device, cache)

        def _zero_ref():
            t = torch.zeros((1, 1, int(in_channels)), dtype=dtype, device=device)
            t._trt_static_zero = True
            return t

        def _t2i_prefix():
            idx = torch.arange(text_len, device=device)
            mask = torch.where(idx.unsqueeze(0) <= idx.unsqueeze(1), 0.0, mask_neg).to(dtype=dtype).reshape(1, 1, text_len, text_len).contiguous()
            return torch.arange(text_len, dtype=torch.int64, device=device), mask

        ref_zero = _cached(cache, ("qwen21_zero_ref", int(in_channels), str(dtype), str(device)), _zero_ref)
        gather, mask = _cached(cache, ("qwen21_t2i_prefix", text_len, str(dtype), str(device)), _t2i_prefix)
        return {"rope_img": rope_img, "rope_txt": rope_txt, "ref_tokens": ref_zero, "prefix_gather": gather, "prefix_mask": mask}

    slots = (list(image_slots or []) + [text_len] * len(refs))[: len(refs)]
    bounds = [0] + slots + [text_len]
    ref_offsets, cur_ref = [], 0
    for r in refs:
        rh, rw = int(r.shape[-2]), int(r.shape[-1])
        ref_offsets.append((cur_ref, cur_ref + rh * rw, rh, rw))
        cur_ref += rh * rw
    ref_sig = tuple((rh, rw) for _, _, rh, rw in ref_offsets)

    ref_tokens = _pack_cached_refs(
        cache, "qwen21_refs", refs, (str(dtype), str(device)),
        lambda r, b_ref: match_batch(r.to(device=device, dtype=dtype), b_ref).flatten(2).transpose(1, 2),
    )

    def _build_edit():
        gather_parts, prefix_ids, segs = [], [], []
        pos = length = 0
        for seg_i, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
            s_c, e_c = max(0, min(int(start), text_len)), max(0, min(int(end), text_len))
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
                prefix_ids.append(_qwen21_grid_ids(pos, rh, rw, device, dh=0.5 * (rh % 2 - h % 2), dw=0.5 * (rw % 2 - w % 2)))
                segs.append(("ref", length, length + nr))
                pos += max(rh, rw)
                length += nr
        tgt_ids = _qwen21_grid_ids(pos, h, w, device).unsqueeze(0)
        rope_prefix = _embed_nd_cs(module.pe_embedder, torch.cat(prefix_ids, dim=0).unsqueeze(0))
        rope_img = _embed_nd_cs(module.pe_embedder, tgt_ids).reshape(1, h, w, 1, -1, 2).contiguous()
        gather = torch.cat(gather_parts, dim=0)
        allowed = torch.zeros((length, length), dtype=torch.bool, device=device)
        for kind, s0, s1 in segs:
            allowed[s0:s1, :s1] = torch.ones((s1 - s0, s1), dtype=torch.bool, device=device).tril(s0) if kind == "txt" else True
        mask = torch.where(allowed, 0.0, mask_neg).to(dtype=dtype).reshape(1, 1, length, length).contiguous()
        return rope_img, rope_prefix, gather, mask

    meta = _cached(cache, ("qwen21_edit_meta", id(module.pe_embedder), h, w, text_len, tuple(slots), ref_sig, str(dtype), str(device)), _build_edit)
    return {"rope_img": meta[0], "rope_txt": meta[1], "ref_tokens": ref_tokens, "prefix_gather": meta[2], "prefix_mask": meta[3]}


def _adaptive_resize_area_center(t: torch.Tensor, target_w: int, target_h: int) -> torch.Tensor:
    oh, ow = int(t.shape[-2]), int(t.shape[-1])
    if oh == target_h and ow == target_w:
        return t
    old_aspect, new_aspect = ow / oh, target_w / target_h
    if old_aspect > new_aspect:
        x0 = round((ow - ow * (new_aspect / old_aspect)) / 2)
        if 0 < x0 * 2 < ow:
            t = t[:, :, :, x0 : ow - x0]
    elif old_aspect < new_aspect:
        y0 = round((oh - oh * (old_aspect / new_aspect)) / 2)
        if 0 < y0 * 2 < oh:
            t = t[:, :, y0 : oh - y0, :]
    return F.interpolate(t.float(), size=(target_h, target_w), mode="area").to(t.dtype)


def krea2_rope(module, h_lat: int, w_lat: int, device, cache: dict = None) -> torch.Tensor:
    ps = module.patch
    h_p, w_p = h_lat // ps, w_lat // ps
    return _cached(
        cache,
        ("krea2_5", id(module.pe_embedder), h_p, w_p, str(device)),
        lambda: _embed_nd_cs(module.pe_embedder, _grid_ids(h_p, w_p, 1, 3, device)),
    )


def krea2_pack_and_rope(module, x: torch.Tensor, refs, device, cache: dict = None):
    ps = module.patch
    x4 = x.squeeze(2)
    b, _, h_lat, w_lat = x4.shape
    img_tok, h_p, w_p = _patchify_2d(x4, ps)
    if not refs:
        return img_tok, krea2_rope(module, h_lat, w_lat, device, cache)

    def _encode_krea_ref(ref, b_ref):
        r4 = (ref.squeeze(2) if ref.ndim == 5 else ref).to(device=x4.device, dtype=x4.dtype)
        if r4.shape[-2] != h_lat or r4.shape[-1] != w_lat:
            r4 = _adaptive_resize_area_center(r4, w_lat, h_lat)
        return match_batch(_patchify_2d(r4, ps)[0], b_ref)

    ref_tok = _pack_cached_refs(cache, "krea2_refs", refs, (ps, h_lat, w_lat, str(x4.dtype), str(x4.device)), _encode_krea_ref)
    n_refs = len(refs)
    rope_img = _cached(
        cache,
        ("krea2_edit", id(module.pe_embedder), h_p, w_p, n_refs, str(device)),
        lambda: _embed_nd_cs(
            module.pe_embedder,
            torch.cat([*(_grid_ids(h_p, w_p, 1, 3, device, index=i + 1) for i in range(n_refs)), _grid_ids(h_p, w_p, 1, 3, device, index=0)], dim=1),
        ),
    )
    # Krea 2 sequence order is (context, *refs, img)
    return torch.cat((match_batch(ref_tok, b), img_tok), dim=1), rope_img


def _pid_sincos_1d(embed_dim: int, length: int, device, dtype: torch.dtype) -> torch.Tensor:
    half = embed_dim // 2
    omega = 1.0 / (10000.0 ** (torch.arange(half, device=device, dtype=torch.float32) / float(half)))
    out = torch.arange(length, device=device, dtype=torch.float32)[:, None] * omega[None, :]
    return torch.cat([torch.sin(out), torch.cos(out)], dim=1).to(dtype=dtype)


def _pid_timestep_emb(t_embedder, timesteps: torch.Tensor, compute_dtype: torch.dtype) -> torch.Tensor:
    dim = int(getattr(t_embedder, "frequency_embedding_size", 256))
    emb = _sinusoidal_emb(timesteps.reshape(-1).float(), dim // 2, max_period=float(getattr(t_embedder, "max_period", 10)))
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return t_embedder.mlp(emb.to(compute_dtype))


def _pid_gate(gate, x: torch.Tensor, lq: torch.Tensor, sigma: torch.Tensor, compute_dtype: torch.dtype) -> torch.Tensor:
    content_logit = gate.content_proj(torch.cat([_to_dtype(x, compute_dtype), lq], dim=-1))
    sigma_offset = -gate.log_alpha.reshape(1, 1, 1).float().exp() * sigma.float().reshape(-1, 1, 1)
    return x + (torch.sigmoid(content_logit.float() + sigma_offset) * lq.float()).to(x.dtype)


def _pid_is_identity(mod) -> bool:
    return isinstance(getattr(mod, "_mod", mod), torch.nn.Identity)


def _pid_swiglu(mlp, h: torch.Tensor, compute_dtype: torch.dtype) -> torch.Tensor:
    return mlp.w2(_swiglu(mlp.w1(h), mlp.w3(h), compute_dtype))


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
    attn_fn=None,
):
    b, _, h, w = x.shape
    ps = int(module.patch_size)
    x_patches, hs, ws = _patchify_2d(x, ps)
    l_img = hs * ws
    compute_dtype = x.dtype
    res_dtype = _res_dtype(compute_dtype)

    feat = module.lq_proj.latent_proj(lq_aligned)
    tokens_lq = feat.permute(0, 2, 3, 1).reshape(b, l_img, feat.shape[1])
    lq_features = [head(tokens_lq) for head in module.lq_proj.output_heads]
    pit_lq_feature = module.lq_proj.pit_head(tokens_lq) if module.lq_proj.pit_head is not None else None

    t_emb = _pid_timestep_emb(module.t_embedder, timesteps, compute_dtype).reshape(b, 1, module.hidden_size)

    l_txt = context.shape[1]
    y_emb = module.y_embedder.proj(context)
    if not _pid_is_identity(module.y_embedder.norm):
        y_emb = _rms_norm(y_emb, module.y_embedder.norm, 1e-6, out_dtype=compute_dtype)
    y_emb = y_emb.to(res_dtype) + module.y_pos_embedding[:, :l_txt, :].to(res_dtype)
    condition = F.silu(t_emb)

    s = module.s_embedder.proj(x_patches)
    if not _pid_is_identity(module.s_embedder.norm):
        s = _rms_norm(s, module.s_embedder.norm, 1e-6, out_dtype=compute_dtype)
    s = s.to(res_dtype)

    h_p = int(module.num_groups)
    d_p = int(module.hidden_size) // h_p
    rope_p = _rope_pair(rope_patch)
    rope_t = _rope_pair(rope_txt) if bool(getattr(module, "use_text_rope", True)) else None

    for i, blk in enumerate(module.patch_blocks):
        if module.lq_proj.is_gate_active(i):
            oi = module.lq_proj.output_index(i)
            if oi < len(lq_features):
                s = _pid_gate(module.lq_proj.gate_modules[oi], s, lq_features[oi], degrade_sigma, compute_dtype)
        sm_x, sc_x, gm_x, sml_x, scl_x, gml_x = blk.adaLN_modulation_img(condition).chunk(6, dim=-1)
        sm_y, sc_y, gm_y, sml_y, scl_y, gml_y = blk.adaLN_modulation_txt(condition).chunk(6, dim=-1)

        xn = _mod_rms_norm(s, blk.norm_x1, sc_x, sm_x, 1e-6, compute_dtype)
        yn = _mod_rms_norm(y_emb, blk.norm_y1, sc_y, sm_y, 1e-6, compute_dtype)

        attn = blk.attn
        qx, kx, vx = _qkv_norm_rope(attn.qkv_x(xn), b, h_p, d_p, attn.q_norm_x, attn.k_norm_x, compute_dtype, rope_p, default_eps=1e-6)
        qy, ky, vy = _qkv_norm_rope(attn.qkv_y(yn), b, h_p, d_p, attn.q_norm_y, attn.k_norm_y, compute_dtype, rope_t, default_eps=1e-6)

        out_j = _attn_bhsd(torch.cat([qy, qx], dim=2), torch.cat([ky, kx], dim=2), torch.cat([vy, vx], dim=2), attn_fn)
        s = _gated_add(s, gm_x, attn.proj_x(out_j[:, l_txt:, :]))
        y_emb = _gated_add(y_emb, gm_y, attn.proj_y(out_j[:, :l_txt, :]))
        s = _gated_add(s, gml_x, _pid_swiglu(blk.mlp_x, _mod_rms_norm(s, blk.norm_x2, scl_x, sml_x, 1e-6, compute_dtype), compute_dtype))
        y_emb = _gated_add(y_emb, gml_y, _pid_swiglu(blk.mlp_y, _mod_rms_norm(y_emb, blk.norm_y2, scl_y, sml_y, 1e-6, compute_dtype), compute_dtype))

    s = F.silu(t_emb.to(res_dtype) + s)
    if pit_lq_feature is not None and module.pit_lq_gate is not None:
        s = _pid_gate(module.pit_lq_gate, s, pit_lq_feature, degrade_sigma, compute_dtype)

    s_cond = _to_dtype(s, compute_dtype).reshape(b * l_img, module.hidden_size)
    p2 = ps * ps
    pix_d = int(module.pixel_hidden_size)
    half = pix_d // 2
    xp = module.pixel_embedder.proj(x.permute(0, 2, 3, 1))
    xp = torch.cat([xp[..., :half] + pix_pos_w, xp[..., half:] + pix_pos_h], dim=-1)
    x_pixels = xp.reshape(b, hs, ps, ws, ps, pix_d).permute(0, 1, 3, 2, 4, 5).reshape(b * l_img, p2, pix_d).to(res_dtype)

    rope_pit_pair = _rope_pair(rope_pit)
    for blk in module.pixel_blocks:
        sm_m, sc_m, gm_m = blk.adaLN_modulation_msa(s_cond).reshape(b * l_img, p2, 3 * pix_d).chunk(3, dim=-1)
        xn = _mod_rms_norm(x_pixels, blk.norm1, sc_m, sm_m, 1e-6, compute_dtype)
        x_comp = blk.compress_to_attn(xn.reshape(b * l_img, p2 * pix_d)).reshape(b, l_img, blk.attn_dim)
        pa = blk.attn
        qp, kp, vp = _qkv_norm_rope(pa.qkv(x_comp), b, int(pa.num_heads), int(pa.head_dim), pa.q_norm, pa.k_norm, compute_dtype, rope_pit_pair, default_eps=1e-6)
        ao = pa.proj(_attn_bhsd(qp, kp, vp, attn_fn))
        x_pixels = _gated_add(x_pixels, gm_m, blk.expand_from_attn(ao.reshape(b * l_img, blk.attn_dim)).reshape(b * l_img, p2, pix_d))

        sm_l, sc_l, gm_l = blk.adaLN_modulation_mlp(s_cond).reshape(b * l_img, p2, 3 * pix_d).chunk(3, dim=-1)
        x_pixels = _gated_add(x_pixels, gm_l, blk.mlp(_mod_rms_norm(x_pixels, blk.norm2, sc_l, sm_l, 1e-6, compute_dtype)))

    x_pixels = module.final_layer.linear(_rms_norm(x_pixels, module.final_layer.norm, 1e-6, out_dtype=compute_dtype))
    out_c = int(module.out_channels)
    return x_pixels.reshape(b, hs, ws, ps, ps, out_c).permute(0, 5, 1, 3, 2, 4).reshape(b, out_c, h, w)


def pid_align_lq(lq_proj, lq_latent: torch.Tensor, hs: int, ws: int) -> torch.Tensor:
    f = int(getattr(lq_proj, "latent_unpatchify_factor", 1) or 1)
    if f > 1:
        b, c, h, w = lq_latent.shape
        lq_latent = lq_latent.reshape(b, c // (f * f), f, f, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // (f * f), h * f, w * f)
    b, z_dim = lq_latent.shape[:2]
    if float(getattr(lq_proj, "z_to_patch_ratio", 1.0)) >= 1.0:
        return F.interpolate(lq_latent, size=(hs, ws), mode="nearest") if (lq_latent.shape[2] != hs or lq_latent.shape[3] != ws) else lq_latent
    ff = int(lq_proj.latent_fold_factor)
    zh, zw = hs * ff, ws * ff
    if lq_latent.shape[2] != zh or lq_latent.shape[3] != zw:
        lq_latent = F.interpolate(lq_latent, size=(zh, zw), mode="nearest")
    return lq_latent.reshape(b, z_dim, hs, ff, ws, ff).permute(0, 1, 3, 5, 2, 4).reshape(b, z_dim * ff * ff, hs, ws)


def _pid_pe_to_cs(pe: torch.Tensor) -> torch.Tensor:
    # pe: (L, D//2, 2, 2) -> (1, L, 1, D//2, 2) FP32 (cos, sin)
    return _pe_cs(pe).float().reshape(1, pe.shape[0], 1, pe.shape[1], 2).contiguous()


def pid_ropes(module, hs: int, ws: int, l_txt: int, device, cache: dict = None) -> tuple:
    pair = _cached(
        cache,
        ("pid_rope_p", id(module), hs, ws, str(device)),
        lambda: (_pid_pe_to_cs(module._fetch_patch_pos(hs, ws, device, torch.float32)), _pid_pe_to_cs(module.pixel_blocks[0]._fetch_pos(hs, ws, device, torch.float32))),
    )
    r_txt = _cached(
        cache,
        ("pid_rope_t", id(module), l_txt, str(device)),
        lambda: _pid_pe_to_cs(module._fetch_text_pos(l_txt, device, torch.float32)),
    )
    return pair[0], pair[1], r_txt


def pid_pixel_pos(module, h: int, w: int, dtype: torch.dtype, device, cache: dict = None) -> tuple:
    half = int(module.pixel_hidden_size) // 2
    pw = _cached(cache, ("pid_pix_w", half, w, str(dtype), str(device)), lambda: _pid_sincos_1d(half, w, device, dtype).reshape(1, 1, w, half).contiguous())
    ph = _cached(cache, ("pid_pix_h", half, h, str(dtype), str(device)), lambda: _pid_sincos_1d(half, h, device, dtype).reshape(1, h, 1, half).contiguous())
    return pw, ph
