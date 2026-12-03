# Single-frame (T == 1) 2D TensorRT adapter for WanVAE (Anima, Qwen-Image, Krea 2) and Qwen2DVAE.
# Maps both 3D CausalConv3d (T==1 last temporal slice) and native 2D Qwen2DVAE weights onto one canonical
# 2D architecture so both share TRT engines on disk and run bit-exact whole or overlapping halo-strip
# decode/encode through the exact same pre/post engine pair (zero extra strip .plan files).
import contextlib
import hashlib
import json
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import common


_WAN_CLASSES = ("WanVAE", "Qwen2DVAE", "Wan22VAE")


def is_wan_vae(vae) -> bool:
    fsm = getattr(vae, "first_stage_model", None)
    return fsm is not None and type(fsm).__name__ in _WAN_CLASSES


def accepts_4d(fsm) -> bool:
    return type(fsm).__name__ in ("Qwen2DVAE", "Wan22VAE")


def _is_wan22(fsm) -> bool:
    return type(fsm).__name__ == "Wan22VAE"


def _is_3d(fsm) -> bool:
    return type(fsm).__name__ in ("WanVAE", "Wan22VAE")


def _has_norm_bias(mod) -> bool:
    return any(type(m).__name__ == "RMS_norm" and getattr(m, "bias", None) is not None for m in mod.modules())


def _padding_map(fsm, encoding: bool = False, *, ignore_circular: bool = False) -> dict:
    sub = getattr(fsm, "encoder" if encoding else "decoder", None)
    roots = [("encoder" if encoding else "decoder", sub)]
    if _is_3d(fsm):
        c_name = "conv1" if encoding else "conv2"
    else:
        c_name = "quant_conv" if encoding else "post_quant_conv"
    roots.append((c_name, getattr(fsm, c_name, None)))
    out = {}
    for prefix, root in roots:
        if root is None:
            continue
        for name, m in root.named_modules():
            if isinstance(m, (nn.Conv2d, nn.Conv3d)) and m.padding_mode != "zeros":
                if ignore_circular and m.padding_mode == "circular":
                    continue
                out[f"{prefix}.{name}" if name else prefix] = m.padding_mode
    return out


def _check_side(fsm, sub, dim_mult: list, base_dim, encoding: bool) -> str:
    role = "encoder" if encoding else "decoder"
    err = f"an unusual {role}"
    is_w22 = _is_wan22(fsm)
    if _is_3d(fsm):
        conv_attr, seq_attr = ("conv1", "downsamples") if encoding else ("conv2", "upsamples")
        if not (hasattr(fsm, conv_attr) and all(hasattr(sub, a) for a in ("conv1", "middle", seq_attr, "head"))):
            return err
        if len(sub.middle) != 3 or len(sub.head) != 3 or getattr(sub.conv1.weight, "ndim", 0) != 5:
            return err
        if is_w22:
            ps = getattr(fsm, "patch_size", 1)
            if not common.is_int(ps, 1):
                return "an unusual Wan22 VAE" if not encoding else err
            if len(getattr(sub, seq_attr)) != len(dim_mult):
                return err
            raw_ch = int(sub.conv1.in_channels if encoding else sub.head[-1].out_channels)
            if raw_ch % (ps * ps) != 0 or (raw_ch // (ps * ps)) not in (3, 4):
                return err
            t_attr = "temporal_downsample" if encoding else "temporal_upsample"
            t_flags = list(getattr(sub, t_attr, getattr(fsm, t_attr, ())) or ())
            if encoding:
                dims = [int(base_dim) * int(u) for u in [1] + dim_mult]
                for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:])):
                    ft = 2 if (i < len(t_flags) and bool(t_flags[i])) else 1
                    fs = 2 if i != len(dim_mult) - 1 else 1
                    if (in_d * ft * fs * fs) % out_d != 0:
                        return err
            else:
                dims = [int(base_dim) * int(u) for u in [dim_mult[-1]] + dim_mult[::-1]]
                for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:])):
                    if i != len(dim_mult) - 1:
                        ft = 2 if (i < len(t_flags) and bool(t_flags[i])) else 1
                        if (out_d * ft * 4) % in_d != 0:
                            return err
        elif encoding and int(sub.conv1.in_channels) not in (3, 4):
            return err
        return ""
    conv_2d, blocks_2d = ("quant_conv", "down_blocks") if encoding else ("post_quant_conv", "up_blocks")
    if not (hasattr(fsm, conv_2d) and all(hasattr(sub, a) for a in ("conv_in", "mid_block", blocks_2d, "norm_out", "conv_out"))):
        return err
    if len(getattr(sub.mid_block, "attentions", ())) != 1 or len(getattr(sub.mid_block, "resnets", ())) != 2:
        return err
    if encoding and int(sub.conv_in.in_channels) not in (3, 4):
        return err
    return ""


def unsupported(vae) -> str:
    fsm = getattr(vae, "first_stage_model", None)
    if fsm is None or type(fsm).__name__ not in _WAN_CLASSES:
        return "not a WanVAE, Qwen2DVAE, or Wan22VAE"
    is_w22 = _is_wan22(fsm)
    dim_mult = list(getattr(fsm, "dim_mult", ()) or ())
    if (len(dim_mult) < 4 if is_w22 else len(dim_mult) != 4) or not all(common.is_int(x, 1) for x in dim_mult):
        return "not a supported Wan/Qwen VAE"
    if list(getattr(fsm, "attn_scales", ()) or ()):
        return "attention outside the mid block"
    d = getattr(fsm, "decoder", None)
    if d is None or _has_norm_bias(d):
        return "an unusual decoder"
    base_dim = getattr(d, "dim", None) if is_w22 else (getattr(fsm, "dim", None) if _is_3d(fsm) else getattr(fsm, "base_dim", None))
    if not (common.is_int(base_dim, 1) and common.is_int(getattr(fsm, "z_dim", None), 1) and common.is_int(getattr(fsm, "num_res_blocks", None), 1)):
        return "an unusual Wan/Qwen VAE"
    if any(k for k, v in (getattr(getattr(vae, "patcher", None), "patches", None) or {}).items() if v):
        return "patched VAE weights"
    if _padding_map(fsm, encoding=False, ignore_circular=True):
        return "non-zero conv padding"
    return _check_side(fsm, d, dim_mult, base_dim, encoding=False)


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
    base_dim = getattr(e, "dim", getattr(fsm, "dim", None)) if _is_wan22(fsm) else None
    if _is_wan22(fsm) and not common.is_int(base_dim, 1):
        return "an unusual encoder"
    return _check_side(fsm, e, list(fsm.dim_mult), base_dim, encoding=True)


def _config(vae, encoding: bool = False) -> dict:
    fsm = vae.first_stage_model
    sub = fsm.encoder if encoding else fsm.decoder
    ch_mult = [int(x) for x in fsm.dim_mult]
    z_dim = int(fsm.z_dim)
    is_w22, is_3d = _is_wan22(fsm), _is_3d(fsm)
    if is_w22:
        ps = int(getattr(fsm, "patch_size", 1))
        base_dim = int(getattr(sub, "dim", getattr(fsm, "dim", None))) if encoding else int(sub.dim)
        t_attr = "temporal_downsample" if encoding else "temporal_upsample"
        cfg = {
            "kind": "wan22",
            "ch": base_dim,
            "ch_mult": ch_mult,
            "num_res_blocks": int(fsm.num_res_blocks),
            "latent_channels": z_dim,
            "patch_size": ps,
            "scale": (2 ** (len(ch_mult) - 1)) * ps,
            t_attr: [bool(x) for x in getattr(sub, t_attr, getattr(fsm, t_attr, ()))],
            "mid_channels": base_dim * ch_mult[-1],
        }
        if encoding:
            cfg.update(in_channels=int(sub.conv1.in_channels) // (ps * ps), moments=z_dim * 2)
        else:
            cfg["out_ch"] = int(sub.head[-1].out_channels) // (ps * ps)
        return cfg
    base_dim = int(fsm.dim if is_3d else fsm.base_dim)
    cfg = {
        "kind": "wan2d",
        "ch": base_dim,
        "ch_mult": ch_mult,
        "num_res_blocks": int(fsm.num_res_blocks),
        "latent_channels": z_dim,
        "mid_channels": base_dim * ch_mult[-1],
    }
    if encoding:
        cfg.update(in_channels=int(sub.conv1.in_channels if is_3d else sub.conv_in.in_channels), moments=z_dim * 2)
    else:
        cfg["out_ch"] = int(sub.head[-1].out_channels if is_3d else sub.conv_out.out_channels)
    return cfg


def config(vae) -> dict:
    return _config(vae, encoding=False)


def encoder_config(vae) -> dict:
    return _config(vae, encoding=True)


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


def strip_bounds(cfg: dict, main_span, limit_h: int, *, encoding: bool = False) -> tuple:
    """Returns (min_h, max_h, top_h, bot_h, valid) in latent rows for Wan halo strips."""
    n_res, n_lvl = cfg["num_res_blocks"], len(cfg["ch_mult"])
    if encoding:
        s = int(cfg.get("scale") or 8)
        top_h, bot_h = encode_halo(n_res, n_lvl)
        min_h, max_h = int(main_span[0][2]) // s, min(limit_h, int(main_span[2][2]) // s)
    else:
        top_h = bot_h = decode_halo(n_res, n_lvl)
        min_h, max_h = int(main_span[0][2]), min(limit_h, int(main_span[2][2]))
    return min_h, max_h, top_h, bot_h, max_h >= max(min_h, top_h + bot_h + 2)


# ---------------------------------------------------------------------------
# Pure-2D ONNX-traceable Wan2D & Wan22 modules (supports exact linear Scaled-FP16)
# ---------------------------------------------------------------------------

def _patchify_2d(x: torch.Tensor, ps: int) -> torch.Tensor:
    if ps <= 1:
        return x
    b, c, h, w = x.shape
    return x.reshape(b, c, h // ps, ps, w // ps, ps).permute(0, 1, 5, 3, 2, 4).reshape(b, c * ps * ps, h // ps, w // ps)


def _unpatchify_2d(x: torch.Tensor, ps: int) -> torch.Tensor:
    if ps <= 1:
        return x
    b, cp2, h, w = x.shape
    c = cp2 // (ps * ps)
    return x.reshape(b, c, ps, ps, h, w).permute(0, 1, 4, 3, 5, 2).reshape(b, c, h * ps, w * ps)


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
    def __init__(self, dim: int, mode: str, *, preserve_channels: bool = False):
        super().__init__()
        self.mode = mode
        if mode == "upsample2d":
            out_dim = dim if preserve_channels else (dim // 2)
            self.resample = nn.Sequential(nn.Identity(), nn.Conv2d(dim, out_dim, 3, padding=1))
        elif mode == "downsample2d":
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
        else:
            self.resample = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "upsample2d":
            # Integer scale_factor=2.0: mode="nearest" is bit-exact with "nearest-exact" and clean in ONNX opset 17.
            return self.resample[1](F.interpolate(x, scale_factor=2.0, mode="nearest"))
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


class Wan22AvgDown2D(nn.Module):
    """Exact T=1 2D equivalent of Wan22VAE's AvgDown3D (prepend factor_t-1 zero frames + channel-group mean)."""

    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.group_size = (in_channels * factor_t * factor_s * factor_s) // out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        ft, fs = self.factor_t, self.factor_s
        x5 = torch.stack([torch.zeros_like(x), x], dim=2) if ft == 2 else x.unsqueeze(2)
        x5 = x5.reshape(b, c, ft, h // fs, fs, w // fs, fs)
        x5 = x5.permute(0, 1, 2, 4, 6, 3, 5).reshape(b, self.out_channels, self.group_size, h // fs, w // fs)
        return x5.mean(dim=2)


class Wan22DupUp2D(nn.Module):
    """Exact T=1, first_chunk=True 2D equivalent of Wan22VAE's DupUp3D."""

    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.repeats = (out_channels * factor_t * factor_s * factor_s) // in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        ft, fs, rep = self.factor_t, self.factor_s, self.repeats
        x = x.unsqueeze(2).expand(b, c, rep, h, w).reshape(b, self.out_channels, ft, fs, fs, h, w)
        x = x[:, :, ft - 1, :, :, :, :]
        return x.permute(0, 1, 4, 2, 5, 3).reshape(b, self.out_channels, h * fs, w * fs)


class Wan2DUpBlock(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_res_blocks: int,
        up_flag: bool = False,
        act_scale: float = 1.0,
        *,
        wan22: bool = False,
        temporal_upsample: bool = False,
    ):
        super().__init__()
        self.avg_shortcut = Wan22DupUp2D(in_dim, out_dim, factor_t=2 if temporal_upsample else 1, factor_s=2) if (wan22 and up_flag) else None
        cur = in_dim
        resnets = []
        for _ in range(num_res_blocks + 1):
            resnets.append(Wan2DResidualBlock(cur, out_dim, act_scale))
            cur = out_dim
        self.resnets = nn.ModuleList(resnets)
        self.upsamplers = nn.ModuleList([Wan2DResample(out_dim, "upsample2d", preserve_channels=wan22)]) if up_flag else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for r in self.resnets:
            h = r(h)
        if self.upsamplers is not None:
            h = self.upsamplers[0](h)
        return h + self.avg_shortcut(x) if self.avg_shortcut is not None else h


class Wan22DownBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_res_blocks: int, temporal_downsample: bool, down_flag: bool, act_scale: float = 1.0):
        super().__init__()
        self.avg_shortcut = Wan22AvgDown2D(in_dim, out_dim, factor_t=2 if temporal_downsample else 1, factor_s=2 if down_flag else 1)
        cur = in_dim
        resnets = []
        for _ in range(num_res_blocks):
            resnets.append(Wan2DResidualBlock(cur, out_dim, act_scale))
            cur = out_dim
        self.resnets = nn.ModuleList(resnets)
        self.downsampler = Wan2DResample(out_dim, "downsample2d") if down_flag else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for r in self.resnets:
            h = r(h)
        if self.downsampler is not None:
            h = self.downsampler(h)
        return h + self.avg_shortcut(x)


class Wan2DDecoder(nn.Module):
    def __init__(self, cfg: dict, act_scale: float = 1.0):
        super().__init__()
        dim, z_dim, mult, n_res = cfg["ch"], cfg["latent_channels"], cfg["ch_mult"], cfg["num_res_blocks"]
        is_w22 = cfg.get("kind") == "wan22"
        ps = int(cfg.get("patch_size", 1))
        self.patch_size = ps
        t_up = list(cfg.get("temporal_upsample") or ())
        dims = [dim * u for u in [mult[-1]] + mult[::-1]]
        self.conv_in = nn.Conv2d(z_dim, dims[0], 3, padding=1)
        self.mid_block = Wan2DMidBlock(dims[0], act_scale)
        blocks = []
        for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:])):
            if not is_w22 and i > 0:
                in_d //= 2
            blocks.append(Wan2DUpBlock(
                in_d, out_d, n_res, up_flag=i != len(mult) - 1, act_scale=act_scale,
                wan22=is_w22, temporal_upsample=bool(t_up[i]) if (is_w22 and i < len(t_up)) else False,
            ))
        self.up_blocks = nn.ModuleList(blocks)
        self.norm_out = Wan2DRMSNorm(out_d, eps_scale=act_scale)
        self.conv_out = nn.Conv2d(out_d, cfg["out_ch"] * ps * ps, 3, padding=1)


class Wan2DEncoder(nn.Module):
    def __init__(self, cfg: dict, act_scale: float = 1.0):
        super().__init__()
        dim, z_dim, mult, n_res = cfg["ch"], cfg["moments"], cfg["ch_mult"], cfg["num_res_blocks"]
        is_w22 = cfg.get("kind") == "wan22"
        ps = int(cfg.get("patch_size", 1))
        self.patch_size = ps
        t_dn = list(cfg.get("temporal_downsample") or ())
        dims = [dim * u for u in [1] + mult]
        self.conv_in = nn.Conv2d(cfg["in_channels"] * ps * ps, dims[0], 3, padding=1)
        layers = []
        for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:])):
            if is_w22:
                layers.append(Wan22DownBlock(
                    in_d, out_d, n_res, bool(t_dn[i]) if i < len(t_dn) else False, i != len(mult) - 1, act_scale,
                ))
            else:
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
        # Unscaled SiLU before conv_out so output RGB/RGBA is unscaled [-1, 1] even under Scaled-FP16.
        return _unpatchify_2d(d.conv_out(h * torch.sigmoid(h)), d.patch_size)


class Wan2DEncodePre(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.encoder = module.encoder

    def forward(self, image: torch.Tensor):
        e = self.encoder
        h = e.conv_in(_patchify_2d(image, e.patch_size))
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
        return self.quant_conv(e.conv_out(h * torch.sigmoid(h)))


def fresh_module(cfg: dict, device, dtype, *, encoding: bool = False, scale_exponent: int = 0, shared: bool = False) -> nn.Module:
    from . import compat

    act_scale = 2.0 ** -scale_exponent if scale_exponent > 0 else 1.0
    ctx = torch.device("meta") if shared else contextlib.nullcontext()
    with ctx:
        m = nn.Module()
        if encoding:
            m.encoder = Wan2DEncoder(cfg, act_scale=act_scale)
            m.quant_conv = nn.Conv2d(cfg["moments"], cfg["moments"], 1)
        else:
            m.post_quant_conv = nn.Conv2d(cfg["latent_channels"], cfg["latent_channels"], 1)
            m.decoder = Wan2DDecoder(cfg, act_scale=act_scale)
    if shared:
        return compat.materialize_shared(m.to(dtype=dtype), device)
    return m.to(device=device, dtype=dtype).eval()


# ---------------------------------------------------------------------------
# Weight mapping, canonical shapes/digest, & Scaled-FP16 bias policy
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


def weight_map(fsm, encoding: bool = False, *, state: dict = None) -> dict:
    """Returns {canonical_2d_name: source_state_dict_name} for WanVAE, Qwen2DVAE, or Wan22VAE."""
    state = fsm.state_dict(keep_vars=True) if state is None else state
    if not _is_3d(fsm):
        prefixes = ("encoder.", "quant_conv.") if encoding else ("decoder.", "post_quant_conv.")
        return {k: k for k in state if k.startswith(prefixes)}
    out = {}
    mult = list(fsm.dim_mult)
    n_res = int(fsm.num_res_blocks)
    is_w22 = _is_wan22(fsm)
    if encoding:
        out["encoder.conv_in.weight"] = "encoder.conv1.weight"
        out["encoder.conv_in.bias"] = "encoder.conv1.bias"
        if is_w22:
            for i in range(len(mult)):
                for j in range(n_res):
                    _map_resblock(out, f"encoder.down_blocks.{i}.resnets.{j}", f"encoder.downsamples.{i}.downsamples.{j}", state)
                if i != len(mult) - 1:
                    out[f"encoder.down_blocks.{i}.downsampler.resample.1.weight"] = f"encoder.downsamples.{i}.downsamples.{n_res}.resample.1.weight"
                    out[f"encoder.down_blocks.{i}.downsampler.resample.1.bias"] = f"encoder.downsamples.{i}.downsamples.{n_res}.resample.1.bias"
        else:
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
                src = f"decoder.upsamples.{i}.upsamples.{j}" if is_w22 else f"decoder.upsamples.{u_idx}"
                _map_resblock(out, f"decoder.up_blocks.{i}.resnets.{j}", src, state)
                u_idx += 1
            if i != len(mult) - 1:
                src = f"decoder.upsamples.{i}.upsamples.{n_res + 1}" if is_w22 else f"decoder.upsamples.{u_idx}"
                out[f"decoder.up_blocks.{i}.upsamplers.0.resample.1.weight"] = f"{src}.resample.1.weight"
                out[f"decoder.up_blocks.{i}.upsamplers.0.resample.1.bias"] = f"{src}.resample.1.bias"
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
    return {k: canonical_shape(state[src], k) for k, src in weight_map(fsm, encoding, state=state).items()}


def digest(vae, encoding: bool = False, *, ignore_circular: bool = False) -> str:
    cfg = _config(vae, encoding=encoding)
    shapes = sorted(canonical_shapes(vae.first_stage_model, encoding).items())
    payload = [sorted(cfg.items()), shapes]
    pad = _padding_map(vae.first_stage_model, encoding=encoding, ignore_circular=ignore_circular)
    if pad:
        payload.append(sorted(pad.items()))
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:10]


_UNSCALED_BIASES = ("decoder.conv_out.bias", "encoder.conv_out.bias", "quant_conv.bias")


def scaled_bias(canonical_name: str) -> bool:
    return canonical_name.endswith(".bias") and canonical_name not in _UNSCALED_BIASES and not canonical_name.endswith(".to_qkv.bias")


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
