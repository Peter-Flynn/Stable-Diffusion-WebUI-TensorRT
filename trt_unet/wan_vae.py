# Single-frame (T == 1) 2D TensorRT adapter for WanVAE (Anima, Qwen-Image, Krea 2) and Qwen2DVAE.
# Maps both 3D CausalConv3d (T==1 last temporal slice) and native 2D Qwen2DVAE weights onto one canonical
# 2D architecture so both share TRT engines on disk and run bit-exact whole or overlapping halo-strip
# decode/encode through the exact same pre/post engine pair (zero extra strip .plan files).
import hashlib
import json
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import common


def is_wan_vae(vae) -> bool:
    fsm = getattr(vae, "first_stage_model", None)
    return fsm is not None and type(fsm).__name__ in ("WanVAE", "Qwen2DVAE")


def _is_3d(fsm) -> bool:
    return type(fsm).__name__ == "WanVAE"


def _has_norm_bias(mod) -> bool:
    for m in mod.modules():
        if type(m).__name__ == "RMS_norm" and getattr(m, "bias", None) is not None:
            return True
    return False


def _padding_map(fsm, encoding: bool = False, *, ignore_circular: bool = False) -> dict:
    sub = getattr(fsm, "encoder" if encoding else "decoder", None)
    roots = [(("encoder" if encoding else "decoder"), sub)]
    if _is_3d(fsm):
        roots.append(("conv1" if encoding else "conv2", getattr(fsm, "conv1" if encoding else "conv2", None)))
    else:
        roots.append(("quant_conv" if encoding else "post_quant_conv", getattr(fsm, "quant_conv" if encoding else "post_quant_conv", None)))
    out = {}
    for prefix, root in roots:
        if root is None:
            continue
        for name, m in root.named_modules():
            if isinstance(m, (nn.Conv2d, nn.Conv3d)) and m.padding_mode != "zeros":
                if ignore_circular and m.padding_mode == "circular":
                    continue
                full = f"{prefix}.{name}" if name else prefix
                out[full] = m.padding_mode
    return out


def unsupported(vae) -> str:
    fsm = getattr(vae, "first_stage_model", None)
    if fsm is None or type(fsm).__name__ not in ("WanVAE", "Qwen2DVAE"):
        return "not a WanVAE or Qwen2DVAE"
    dim_mult = list(getattr(fsm, "dim_mult", ()) or ())
    if len(dim_mult) != 4 or not all(common.is_int(x, 1) for x in dim_mult):
        return "not an 8x Wan/Qwen VAE"
    if list(getattr(fsm, "attn_scales", ()) or ()):
        return "attention outside the mid block"
    base_dim = getattr(fsm, "dim", None) if _is_3d(fsm) else getattr(fsm, "base_dim", None)
    if not (common.is_int(base_dim, 1) and common.is_int(getattr(fsm, "z_dim", None), 1) and common.is_int(getattr(fsm, "num_res_blocks", None), 1)):
        return "an unusual Wan/Qwen VAE"
    if any(k for k, v in (getattr(getattr(vae, "patcher", None), "patches", None) or {}).items() if v):
        return "patched VAE weights"
    d = getattr(fsm, "decoder", None)
    if d is None or _has_norm_bias(d):
        return "an unusual decoder"
    if _padding_map(fsm, encoding=False, ignore_circular=True):
        return "non-zero conv padding"
    if _is_3d(fsm):
        if not (hasattr(fsm, "conv2") and hasattr(d, "conv1") and hasattr(d, "middle") and hasattr(d, "upsamples") and hasattr(d, "head")):
            return "an unusual decoder"
        if len(d.middle) != 3 or len(d.head) != 3 or getattr(d.conv1.weight, "ndim", 0) != 5:
            return "an unusual decoder"
    else:
        if not (hasattr(fsm, "post_quant_conv") and hasattr(d, "conv_in") and hasattr(d, "mid_block") and hasattr(d, "up_blocks") and hasattr(d, "norm_out") and hasattr(d, "conv_out")):
            return "an unusual decoder"
        if len(getattr(d.mid_block, "attentions", ())) != 1 or len(getattr(d.mid_block, "resnets", ())) != 2:
            return "an unusual decoder"
    return ""


def encoder_unsupported(vae) -> str:
    reason = unsupported(vae)
    if reason:
        return reason
    fsm = vae.first_stage_model
    e = getattr(fsm, "encoder", None)
    if e is None or _has_norm_bias(e):
        return "an unusual encoder"
    if _padding_map(fsm, encoding=True, ignore_circular=True):
        return "non-zero conv padding"
    if _is_3d(fsm):
        if not (hasattr(fsm, "conv1") and hasattr(e, "conv1") and hasattr(e, "downsamples") and hasattr(e, "middle") and hasattr(e, "head")):
            return "an unusual encoder"
        if len(e.middle) != 3 or len(e.head) != 3 or getattr(e.conv1.weight, "ndim", 0) != 5:
            return "an unusual encoder"
        in_ch = int(e.conv1.in_channels)
    else:
        if not (hasattr(fsm, "quant_conv") and hasattr(e, "conv_in") and hasattr(e, "down_blocks") and hasattr(e, "mid_block") and hasattr(e, "norm_out") and hasattr(e, "conv_out")):
            return "an unusual encoder"
        if len(getattr(e.mid_block, "attentions", ())) != 1 or len(getattr(e.mid_block, "resnets", ())) != 2:
            return "an unusual encoder"
        in_ch = int(e.conv_in.in_channels)
    if in_ch not in (3, 4):
        return "an unusual encoder"
    return ""


def config(vae) -> dict:
    fsm = vae.first_stage_model
    d = fsm.decoder
    is_3d = _is_3d(fsm)
    base_dim = int(fsm.dim if is_3d else fsm.base_dim)
    dim_mult = [int(x) for x in fsm.dim_mult]
    out_ch = int(d.head[-1].out_channels if is_3d else d.conv_out.out_channels)
    return {
        "kind": "wan2d",
        "ch": base_dim,
        "ch_mult": dim_mult,
        "dim_mult": dim_mult,
        "num_res_blocks": int(fsm.num_res_blocks),
        "latent_channels": int(fsm.z_dim),
        "out_ch": out_ch,
        "mid_channels": base_dim * dim_mult[-1],
    }


def encoder_config(vae) -> dict:
    fsm = vae.first_stage_model
    e = fsm.encoder
    is_3d = _is_3d(fsm)
    base_dim = int(fsm.dim if is_3d else fsm.base_dim)
    dim_mult = [int(x) for x in fsm.dim_mult]
    z_dim = int(fsm.z_dim)
    in_ch = int(e.conv1.in_channels if is_3d else e.conv_in.in_channels)
    return {
        "kind": "wan2d",
        "ch": base_dim,
        "ch_mult": dim_mult,
        "dim_mult": dim_mult,
        "num_res_blocks": int(fsm.num_res_blocks),
        "in_channels": in_ch,
        "latent_channels": z_dim,
        "moments": z_dim * 2,
        "mid_channels": base_dim * dim_mult[-1],
    }


def decode_halo(num_res_blocks: int, num_levels: int = 4) -> int:
    # Exact vertical receptive field (latent rows) from Wan2DPost input to pixel output.
    m = 1  # conv_out 3x3
    for i in range(num_levels):
        m += 2 * (num_res_blocks + 1)
        if i < num_levels - 1:
            m = (m + 2) // 2  # +1 for upsample 3x3 conv, then ceil(/2) across 2x nearest upsample
    return m + 2  # mid_block.resnets[1]


def encode_halo(num_res_blocks: int, num_levels: int = 4) -> tuple:
    # Exact (top_lat, bot_lat) halo in latent rows for Wan2DEncodePre (asymmetric due to ZeroPad2d((0, 1, 0, 1))).
    top = bot = 2  # mid_block.resnets[0]
    for i in range(num_levels):
        top += 2 * num_res_blocks
        bot += 2 * num_res_blocks
        if i < num_levels - 1:
            top, bot = 2 * top, 2 * bot + 1
    top, bot = top + 1, bot + 1  # conv_in 3x3
    scale = 2 ** (num_levels - 1)
    return (top + scale - 1) // scale, (bot + scale - 1) // scale


# ---------------------------------------------------------------------------
# Pure-2D ONNX-traceable Wan2D modules (supports exact linear Scaled-FP16)
# ---------------------------------------------------------------------------

class Wan2DRMSNorm(nn.Module):
    def __init__(self, dim: int, eps_scale: float = 1.0):
        super().__init__()
        self.scale = dim ** 0.5
        self.eps_scale = float(eps_scale)
        self.gamma = nn.Parameter(torch.ones((dim, 1, 1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt((xf * xf).sum(dim=1, keepdim=True).clamp_min((1e-12 * self.eps_scale) ** 2))
        return (xf * (inv * (self.scale * self.gamma.float()))).to(x.dtype)


class Wan2DResample(nn.Module):
    def __init__(self, dim: int, mode: str):
        super().__init__()
        self.mode = mode
        if mode == "upsample2d":
            self.resample = nn.Sequential(nn.Identity(), nn.Conv2d(dim, dim // 2, 3, padding=1))
        elif mode == "downsample2d":
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
        else:
            self.resample = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "upsample2d":
            # Integer scale_factor=2.0: mode="nearest" is bit-exact with "nearest-exact" and clean in ONNX opset 17.
            x = F.interpolate(x, scale_factor=2.0, mode="nearest")
            return self.resample[1](x)
        return self.resample(x)


class Wan2DResidualBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, act_scale: float = 1.0):
        super().__init__()
        self.act_scale = float(act_scale)
        self.norm1 = Wan2DRMSNorm(in_dim, eps_scale=act_scale)
        self.conv1 = nn.Conv2d(in_dim, out_dim, 3, padding=1)
        self.norm2 = Wan2DRMSNorm(out_dim, eps_scale=act_scale)
        self.conv2 = nn.Conv2d(out_dim, out_dim, 3, padding=1)
        self.conv_shortcut = nn.Conv2d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def _act(self, h: torch.Tensor) -> torch.Tensor:
        h = F.silu(h)
        return h * self.act_scale if self.act_scale != 1.0 else h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_shortcut(x)
        x = self.conv1(self._act(self.norm1(x)))
        x = self.conv2(self._act(self.norm2(x)))
        return x + h


class Wan2DAttentionBlock(nn.Module):
    def __init__(self, dim: int, eps_scale: float = 1.0):
        super().__init__()
        self.norm = Wan2DRMSNorm(dim, eps_scale=eps_scale)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)


class Wan2DMidBlock(nn.Module):
    def __init__(self, dim: int, act_scale: float = 1.0):
        super().__init__()
        self.resnets = nn.ModuleList([Wan2DResidualBlock(dim, dim, act_scale), Wan2DResidualBlock(dim, dim, act_scale)])
        self.attentions = nn.ModuleList([Wan2DAttentionBlock(dim, eps_scale=act_scale)])


class Wan2DUpBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_res_blocks: int, upsample_mode: str = None, act_scale: float = 1.0):
        super().__init__()
        resnets = []
        cur = in_dim
        for _ in range(num_res_blocks + 1):
            resnets.append(Wan2DResidualBlock(cur, out_dim, act_scale))
            cur = out_dim
        self.resnets = nn.ModuleList(resnets)
        self.upsamplers = nn.ModuleList([Wan2DResample(out_dim, upsample_mode)]) if upsample_mode is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for r in self.resnets:
            x = r(x)
        if self.upsamplers is not None:
            x = self.upsamplers[0](x)
        return x


class Wan2DDecoder(nn.Module):
    def __init__(self, cfg: dict, act_scale: float = 1.0):
        super().__init__()
        dim, z_dim, mult, n_res = cfg["ch"], cfg["latent_channels"], cfg["dim_mult"], cfg["num_res_blocks"]
        dims = [dim * u for u in [mult[-1]] + mult[::-1]]
        self.conv_in = nn.Conv2d(z_dim, dims[0], 3, padding=1)
        self.mid_block = Wan2DMidBlock(dims[0], act_scale)
        blocks = []
        for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:])):
            if i > 0:
                in_d = in_d // 2
            mode = "upsample2d" if i != len(mult) - 1 else None
            blocks.append(Wan2DUpBlock(in_d, out_d, n_res, upsample_mode=mode, act_scale=act_scale))
        self.up_blocks = nn.ModuleList(blocks)
        self.norm_out = Wan2DRMSNorm(out_d, eps_scale=act_scale)
        self.conv_out = nn.Conv2d(out_d, cfg["out_ch"], 3, padding=1)


class Wan2DEncoder(nn.Module):
    def __init__(self, cfg: dict, act_scale: float = 1.0):
        super().__init__()
        dim, z_dim, mult, n_res = cfg["ch"], cfg["moments"], cfg["dim_mult"], cfg["num_res_blocks"]
        dims = [dim * u for u in [1] + mult]
        self.conv_in = nn.Conv2d(cfg["in_channels"], dims[0], 3, padding=1)
        layers = []
        for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:])):
            for _ in range(n_res):
                layers.append(Wan2DResidualBlock(in_d, out_d, act_scale))
                in_d = out_d
            if i != len(mult) - 1:
                layers.append(Wan2DResample(out_d, "downsample2d"))
        self.down_blocks = nn.ModuleList(layers)
        self.mid_block = Wan2DMidBlock(out_d, act_scale)
        self.norm_out = Wan2DRMSNorm(out_d, eps_scale=act_scale)
        self.conv_out = nn.Conv2d(out_d, z_dim, 3, padding=1)


class Wan2DPre(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.post_quant_conv = module.post_quant_conv
        self.decoder = module.decoder

    def forward(self, latent: torch.Tensor):
        d = self.decoder
        x = d.mid_block.resnets[0](d.conv_in(self.post_quant_conv(latent)))
        attn = d.mid_block.attentions[0]
        q, k, v = attn.to_qkv(attn.norm(x)).chunk(3, dim=1)
        return x, q, k, v


class Wan2DPost(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.decoder = module.decoder

    def forward(self, x: torch.Tensor, attention: torch.Tensor):
        d = self.decoder
        h = d.mid_block.resnets[1](x + d.mid_block.attentions[0].proj(attention))
        for blk in d.up_blocks:
            h = blk(h)
        h = d.norm_out(h)
        # Unscaled SiLU before conv_out so output RGB is unscaled [-1, 1] even under Scaled-FP16.
        return d.conv_out(h * torch.sigmoid(h))


class Wan2DEncodePre(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.encoder = module.encoder

    def forward(self, image: torch.Tensor):
        e = self.encoder
        h = e.conv_in(image)
        for layer in e.down_blocks:
            h = layer(h)
        x = e.mid_block.resnets[0](h)
        attn = e.mid_block.attentions[0]
        q, k, v = attn.to_qkv(attn.norm(x)).chunk(3, dim=1)
        return x, q, k, v


class Wan2DEncodePost(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.encoder = module.encoder
        self.quant_conv = module.quant_conv

    def forward(self, x: torch.Tensor, attention: torch.Tensor):
        e = self.encoder
        h = e.mid_block.resnets[1](x + e.mid_block.attentions[0].proj(attention))
        h = e.norm_out(h)
        h = e.conv_out(h * torch.sigmoid(h))
        return self.quant_conv(h)


def fresh_module(cfg: dict, device, dtype, *, encoding: bool = False, scale_exponent: int = 0) -> nn.Module:
    act_scale = 2.0 ** -scale_exponent if scale_exponent > 0 else 1.0
    m = nn.Module()
    if encoding:
        m.encoder = Wan2DEncoder(cfg, act_scale=act_scale)
        m.quant_conv = nn.Conv2d(cfg["moments"], cfg["moments"], 1)
    else:
        m.post_quant_conv = nn.Conv2d(cfg["latent_channels"], cfg["latent_channels"], 1)
        m.decoder = Wan2DDecoder(cfg, act_scale=act_scale)
    return m.to(device=device, dtype=dtype).eval()


# ---------------------------------------------------------------------------
# Weight mapping, canonical shapes/digest, Scaled-FP16 bias policy, & profiles
# ---------------------------------------------------------------------------

def _map_resblock(out: dict, dst_prefix: str, src_prefix: str, src_state: dict):
    out[f"{dst_prefix}.norm1.gamma"] = f"{src_prefix}.residual.0.gamma"
    out[f"{dst_prefix}.conv1.weight"] = f"{src_prefix}.residual.2.weight"
    out[f"{dst_prefix}.conv1.bias"] = f"{src_prefix}.residual.2.bias"
    out[f"{dst_prefix}.norm2.gamma"] = f"{src_prefix}.residual.3.gamma"
    out[f"{dst_prefix}.conv2.weight"] = f"{src_prefix}.residual.6.weight"
    out[f"{dst_prefix}.conv2.bias"] = f"{src_prefix}.residual.6.bias"
    if f"{src_prefix}.shortcut.weight" in src_state:
        out[f"{dst_prefix}.conv_shortcut.weight"] = f"{src_prefix}.shortcut.weight"
        out[f"{dst_prefix}.conv_shortcut.bias"] = f"{src_prefix}.shortcut.bias"


def _map_attn(out: dict, dst_prefix: str, src_prefix: str):
    for leaf in ("norm.gamma", "to_qkv.weight", "to_qkv.bias", "proj.weight", "proj.bias"):
        out[f"{dst_prefix}.{leaf}"] = f"{src_prefix}.{leaf}"


def weight_map(fsm, encoding: bool = False) -> dict:
    """Returns {canonical_2d_name: source_state_dict_name} for either WanVAE or Qwen2DVAE."""
    state = fsm.state_dict(keep_vars=True)
    if not _is_3d(fsm):
        prefixes = ("encoder.", "quant_conv.") if encoding else ("decoder.", "post_quant_conv.")
        return {k: k for k in state if k.startswith(prefixes)}
    out = {}
    mult = list(fsm.dim_mult)
    n_res = int(fsm.num_res_blocks)
    if encoding:
        out["encoder.conv_in.weight"] = "encoder.conv1.weight"
        out["encoder.conv_in.bias"] = "encoder.conv1.bias"
        idx = 0
        for i in range(len(mult)):
            for _ in range(n_res):
                _map_resblock(out, f"encoder.down_blocks.{idx}", f"encoder.downsamples.{idx}", state)
                idx += 1
            if i != len(mult) - 1:
                out[f"encoder.down_blocks.{idx}.resample.1.weight"] = f"encoder.downsamples.{idx}.resample.1.weight"
                out[f"encoder.down_blocks.{idx}.resample.1.bias"] = f"encoder.downsamples.{idx}.resample.1.bias"
                idx += 1
        _map_resblock(out, "encoder.mid_block.resnets.0", "encoder.middle.0", state)
        _map_attn(out, "encoder.mid_block.attentions.0", "encoder.middle.1")
        _map_resblock(out, "encoder.mid_block.resnets.1", "encoder.middle.2", state)
        out["encoder.norm_out.gamma"] = "encoder.head.0.gamma"
        out["encoder.conv_out.weight"] = "encoder.head.2.weight"
        out["encoder.conv_out.bias"] = "encoder.head.2.bias"
        out["quant_conv.weight"] = "conv1.weight"
        out["quant_conv.bias"] = "conv1.bias"
    else:
        out["post_quant_conv.weight"] = "conv2.weight"
        out["post_quant_conv.bias"] = "conv2.bias"
        out["decoder.conv_in.weight"] = "decoder.conv1.weight"
        out["decoder.conv_in.bias"] = "decoder.conv1.bias"
        _map_resblock(out, "decoder.mid_block.resnets.0", "decoder.middle.0", state)
        _map_attn(out, "decoder.mid_block.attentions.0", "decoder.middle.1")
        _map_resblock(out, "decoder.mid_block.resnets.1", "decoder.middle.2", state)
        u_idx = 0
        for i in range(len(mult)):
            for j in range(n_res + 1):
                _map_resblock(out, f"decoder.up_blocks.{i}.resnets.{j}", f"decoder.upsamples.{u_idx}", state)
                u_idx += 1
            if i != len(mult) - 1:
                out[f"decoder.up_blocks.{i}.upsamplers.0.resample.1.weight"] = f"decoder.upsamples.{u_idx}.resample.1.weight"
                out[f"decoder.up_blocks.{i}.upsamplers.0.resample.1.bias"] = f"decoder.upsamples.{u_idx}.resample.1.bias"
                u_idx += 1
        out["decoder.norm_out.gamma"] = "decoder.head.0.gamma"
        out["decoder.conv_out.weight"] = "decoder.head.2.weight"
        out["decoder.conv_out.bias"] = "decoder.head.2.bias"
    return {k: v for k, v in out.items() if v in state}


def canonical_shape(tensor: torch.Tensor, canonical_name: str) -> list:
    if tensor.ndim == 5:
        return [int(tensor.shape[0]), int(tensor.shape[1]), int(tensor.shape[3]), int(tensor.shape[4])]
    if canonical_name.endswith(".gamma") and tensor.ndim == 4:
        return [int(tensor.shape[0]), int(tensor.shape[1]), int(tensor.shape[2])]
    return [int(d) for d in tensor.shape]


def canonical_shapes(fsm, encoding: bool = False) -> dict:
    state = fsm.state_dict(keep_vars=True)
    return {k: canonical_shape(state[src], k) for k, src in weight_map(fsm, encoding).items()}


def digest(vae, encoding: bool = False, *, ignore_circular: bool = False) -> str:
    cfg = encoder_config(vae) if encoding else config(vae)
    shapes = sorted(canonical_shapes(vae.first_stage_model, encoding).items())
    payload = [sorted(cfg.items()), shapes]
    pad = _padding_map(vae.first_stage_model, encoding=encoding, ignore_circular=ignore_circular)
    if pad:
        payload.append(sorted(pad.items()))
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:10]


_UNSCALED_BIASES = ("decoder.conv_out.bias", "encoder.conv_out.bias", "quant_conv.bias")


def scaled_bias(canonical_name: str) -> bool:
    if not canonical_name.endswith(".bias"):
        return False
    return canonical_name not in _UNSCALED_BIASES and not canonical_name.endswith(".to_qkv.bias")


def extract_weight(tensor: torch.Tensor, canonical_name: str, device=None, scale: float = 1.0) -> torch.Tensor:
    t = tensor.data
    if t.ndim == 5:
        t = t[:, :, -1, :, :].contiguous()
    elif canonical_name.endswith(".gamma") and t.ndim == 4:
        t = t.squeeze(-1).contiguous()
    if device is not None:
        t = t.to(device)
    return t.float() * scale if scale != 1.0 and scaled_bias(canonical_name) else t


def weight_bytes(vae, names, dtype, encoding: bool = False) -> int:
    shapes = canonical_shapes(vae.first_stage_model, encoding)
    return sum(math.prod(shapes[n]) for n in names if n in shapes) * dtype.itemsize


def shapes_for(profiles: list, cfg: dict, dtype=None, vram=None, share: float = 1.0, encoding: bool = False) -> dict:
    from . import vae as vae_mod

    budget = vae_mod.vram_budget(dtype, vram, share)
    step = 8 if encoding else 1
    conv = (lambda v: v // 8 * 8) if encoding else (lambda v: v // 8)
    lo_h, lo_w = conv(min(p.height[0] for p in profiles)), conv(min(p.width[0] for p in profiles))
    full_h, full_w = conv(max(p.height[2] for p in profiles)), conv(max(p.width[2] for p in profiles))
    over = lambda h, w: vae_mod.excess(cfg, 1, h, w, budget, dtype, encoding)[0]

    if encoding:
        top_h, bot_h = encode_halo(cfg["num_res_blocks"], len(cfg["dim_mult"]))
        min_strip_h = max(28, top_h + bot_h + 4) * 8
        strip_floor_h = min(lo_h, 16 * 8)
    else:
        halo = decode_halo(cfg["num_res_blocks"], len(cfg["dim_mult"]))
        min_strip_h = max(36, 2 * halo + 4)
        strip_floor_h = min(lo_h, 16)

    # Keep full_w whenever possible so horizontal halo strips cover full width on the same engine.
    hi_h, hi_w = full_h, full_w
    if over(hi_h, hi_w) > 1:
        r = over(hi_h, hi_w)
        if r < math.inf:
            hi_h = max(min(full_h, min_strip_h), int(hi_h / r) // step * step)
        else:
            hi_h = min(full_h, min_strip_h)
        while over(hi_h, hi_w) > 1 and hi_h > min(full_h, min_strip_h):
            hi_h = max(min(full_h, min_strip_h), hi_h - step)
        if over(hi_h, hi_w) > 1:
            hi_h, hi_w = vae_mod._shrunk(full_h, full_w, over, step)

    fits = vae_mod.TENSOR_LIMIT // vae_mod._largest(cfg, 1, hi_h, hi_w, encoding)
    if budget is not None:
        fits = min(fits, int(budget / (vae_mod._peak(cfg, 1, hi_h, hi_w, encoding) * vae_mod._planned(dtype, encoding))))
    batch = max(1, min(vae_mod.MAX_BATCH, max(p.batch[2] for p in profiles), fits))
    c = cfg["mid_channels"]

    def side(ch, top_h, top_w, opt_top_h=None, opt_top_w=None, div=1, floor_h=None):
        cap_h = top_h if opt_top_h is None else opt_top_h
        cap_w = top_w if opt_top_w is None else opt_top_w
        low_h = min(lo_h if floor_h is None else floor_h, cap_h)
        low_w = min(lo_w, cap_w)
        opt_h = min(max(conv(profiles[0].height[1]), low_h), cap_h)
        opt_w = min(max(conv(profiles[0].width[1]), low_w), cap_w)
        return [[1, ch, low_h // div, low_w // div], [1, ch, opt_h // div, opt_w // div], [batch, ch, top_h // div, top_w // div]]

    if encoding:
        mid = side(c, full_h, full_w, hi_h, hi_w, div=8, floor_h=strip_floor_h)
        return {
            vae_mod.ENCODE_PRE: {"image": side(cfg["in_channels"], hi_h, hi_w, floor_h=strip_floor_h)},
            vae_mod.ENCODE_POST: {"x": mid, "attention": [list(s) for s in mid]},
        }
    return {
        vae_mod.PRE: {"latent": side(cfg["latent_channels"], full_h, full_w, hi_h, hi_w, floor_h=strip_floor_h)},
        vae_mod.POST: {"x": side(c, hi_h, hi_w, floor_h=strip_floor_h), "attention": side(c, hi_h, hi_w, floor_h=strip_floor_h)},
    }
