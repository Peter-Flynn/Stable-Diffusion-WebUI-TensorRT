# VAE decoder/encoder compatibility, shape sizing, precision selection, and on-disk records (vae_build.py / vae_run.py).
# Runs in 3 parts (pre -> PyTorch mid-block attention -> post) or horizontal strips (strips.py); scaled FP16 multiplies
# activations & non-post-GN conv biases by 2^-EXPONENT with FP32 GroupNorm reductions so SDXL fits FP16 range.
import contextlib
import glob
import hashlib
import json
import math
import os
from dataclasses import dataclass, field

import torch

from . import common, compat, store, strips, wan_vae

PRE, POST = "pre", "post"
ENCODE_PRE, ENCODE_POST = "encode-pre", "encode-post"
ENCODER = (ENCODE_PRE, ENCODE_POST)
ENCODE_STRIP = "encode-strip-"
MAX_BATCH = 16
EXPONENT, EXPONENT_STEP, EXPONENT_MAX = 6, 3, 12  # 2^-6 fits up to ~4M in FP16; strips raise by STEP on NaN/Inf

_DECODES = frozenset({
    "AutoencodingEngine.decode",
    "AutoencodingEngineLegacy.decode",
    "IntegratedAutoencoderKL.decode",
    "AutoencoderKLFlux2.decode",
})


def loaded_vae():
    from . import arch as arch_mod

    return getattr(getattr(arch_mod.loaded_model(), "forge_objects", None), "vae", None)


def is_flux2_vae(vae) -> bool:
    return compat._is_flux2_fsm(getattr(vae, "first_stage_model", None))


def is_decoder_weight(name: str) -> bool:
    return name.startswith(("decoder.", "post_quant_conv."))


def is_encoder_weight(name: str) -> bool:
    return name.startswith(("encoder.", "quant_conv."))


def _has_conv_shortcut(blocks) -> bool:
    return any(
        getattr(blk, "use_conv_shortcut", False) and getattr(blk, "in_channels", 0) != getattr(blk, "out_channels", 0)
        for blk in blocks
    )


def unsupported(vae) -> str:
    if wan_vae.is_wan_vae(vae):
        return wan_vae.unsupported(vae)
    fsm = getattr(vae, "first_stage_model", None)
    decoder = getattr(fsm, "decoder", None)
    if decoder is None or type(decoder).__name__ != "Decoder":
        return "not a supported image VAE"
    how = getattr(getattr(type(fsm), "decode", None), "__qualname__", "")
    if how not in _DECODES:
        return "a first stage model that decodes its own way"
    flux2 = is_flux2_vae(vae)
    if hasattr(fsm, "bn") and not flux2:
        return "packed latents"
    if getattr(vae, "is_wan", False) or getattr(vae, "latent_dim", 2) != 2 or getattr(vae, "extra_1d_channel", None) is not None:
        return "not an image VAE with 8x upscaling"
    up_r, dn_r = getattr(vae, "upscale_ratio", None), getattr(vae, "downscale_ratio", None)
    if flux2:
        if (up_r is not None and up_r not in (8, 16)) or (dn_r is not None and dn_r not in (8, 16)):
            return "not an image VAE with 8x/16x upscaling"
        if getattr(fsm, "mugen", False) and int(fsm.bn.running_mean.shape[0]) != 128:
            return "packed latents"
    elif (up_r is not None and up_r != 8) or (dn_r is not None and dn_r != 8):
        return "not an image VAE with 8x upscaling"
    if getattr(vae, "packed_latent_channels", None) is not None and not callable(getattr(vae, "_to_vae_latent", None)):
        return "packed latents"
    try:
        if 2 ** (decoder.num_resolutions - 1) != 8:
            return "not an image VAE with 8x upscaling"
        pqc = getattr(fsm, "post_quant_conv", None)
        if pqc is not None and not isinstance(pqc, torch.nn.Conv2d):
            return "an unusual decoder"
        if decoder.give_pre_end or decoder.tanh_out or not isinstance(decoder.conv_in, torch.nn.Conv2d):
            return "an unusual decoder"
        if any(len(up.attn) for up in decoder.up):
            return "attention outside the mid block"
        for up in list(decoder.up)[1:]:
            if not getattr(getattr(up, "upsample", None), "with_conv", False) or not isinstance(up.upsample.conv, torch.nn.Conv2d):
                return "an unusual decoder"
        dec_blocks = [decoder.mid.block_1, decoder.mid.block_2] + [blk for up in decoder.up for blk in up.block]
        if _has_conv_shortcut(dec_blocks):
            return "an unusual decoder"
    except AttributeError:
        return "an unusual decoder"
    if any(k for k, v in (getattr(getattr(vae, "patcher", None), "patches", None) or {}).items() if v):
        return "patched VAE weights"
    return ""


def _padding_map(fsm, pred, *, ignore_circular: bool = False) -> dict:
    return {
        n: m.padding_mode
        for n, m in fsm.named_modules()
        if pred(n + ".") and isinstance(m, torch.nn.Conv2d) and m.padding_mode != "zeros" and not (ignore_circular and m.padding_mode == "circular")
    }


def config(vae, *, ignore_circular: bool = False) -> dict:
    if wan_vae.is_wan_vae(vae):
        return wan_vae.config(vae)
    fsm = vae.first_stage_model
    d = fsm.decoder
    pqc = getattr(fsm, "post_quant_conv", None)
    return {
        "z_channels": int(d.conv_in.in_channels),
        "latent_channels": int(pqc.in_channels) if pqc is not None else int(d.conv_in.in_channels),
        "post_quant_conv": pqc is not None,
        "ch": int(d.ch),
        "ch_mult": [int(d.up[i].block[-1].out_channels) // int(d.ch) for i in range(d.num_resolutions)],
        "num_res_blocks": int(d.num_res_blocks),
        "out_ch": int(d.conv_out.out_channels),
        "mid_channels": int(d.mid.attn_1.in_channels),
        "padding": _padding_map(fsm, is_decoder_weight, ignore_circular=ignore_circular),
    }


# reForge/Neo encode -> applies quant_conv (None = applies quant_conv when present on IntegratedAutoencoderKL)
_ENCODES = {
    "AutoencodingEngine.encode": False,
    "AutoencodingEngineLegacy.encode": True,
    "IntegratedAutoencoderKL.encode": None,
    "AutoencoderKLFlux2.encode": None,
}


def encoder_unsupported(vae) -> str:
    if wan_vae.is_wan_vae(vae):
        return wan_vae.encoder_unsupported(vae)
    fsm = getattr(vae, "first_stage_model", None)
    encoder = getattr(fsm, "encoder", None)
    if encoder is None or type(encoder).__name__ != "Encoder":
        return "not a supported image VAE's encoder"
    how = getattr(getattr(type(fsm), "encode", None), "__qualname__", "")
    if how not in _ENCODES:
        return "a first stage model that encodes its own way"
    use_quant = _ENCODES[how]
    if use_quant is not None and not callable(getattr(fsm, "regularization", None)):
        return "a first stage model that encodes its own way"
    if getattr(vae, "packed_latent_channels", None) is not None and not callable(getattr(vae, "_from_vae_latent", None)):
        return "packed latents"
    qconv = getattr(fsm, "quant_conv", None)
    if (use_quant is True and not isinstance(qconv, torch.nn.Conv2d)) or (use_quant is None and qconv is not None and not isinstance(qconv, torch.nn.Conv2d)):
        return "an unusual encoder"
    flux2 = is_flux2_vae(vae)
    dn_r = getattr(vae, "downscale_ratio", None)
    try:
        if (dn_r is not None and dn_r not in ((8, 16) if flux2 else (8,))) or 2 ** (encoder.num_resolutions - 1) != 8:
            return "not an image VAE with 8x/16x downscaling" if flux2 else "not an image VAE with 8x downscaling"
        if not isinstance(encoder.conv_in, torch.nn.Conv2d) or any(len(down.attn) for down in encoder.down):
            return "an unusual encoder"
        for down in list(encoder.down)[:-1]:
            conv = down.downsample.conv if down.downsample.with_conv else None
            if conv is None or tuple(conv.stride) != (2, 2) or tuple(conv.kernel_size) != (3, 3) or tuple(conv.padding) != (0, 0):
                return "an unusual encoder"
        enc_blocks = [encoder.mid.block_1, encoder.mid.block_2] + [blk for down in encoder.down for blk in down.block]
        if _has_conv_shortcut(enc_blocks):
            return "an unusual encoder"
    except AttributeError:
        return "an unusual encoder"
    return ""


def encoder_config(vae, *, ignore_circular: bool = False) -> dict:
    if wan_vae.is_wan_vae(vae):
        return wan_vae.encoder_config(vae)
    fsm = vae.first_stage_model
    e = fsm.encoder
    use_quant = _ENCODES[type(fsm).encode.__qualname__]
    quant = getattr(fsm, "quant_conv", None) if use_quant is not False else None
    out = int(e.conv_out.out_channels)
    return {
        "in_channels": int(e.conv_in.in_channels),
        "ch": int(e.ch),
        "ch_mult": [int(e.down[i].block[-1].out_channels) // int(e.ch) for i in range(e.num_resolutions)],
        "num_res_blocks": int(e.num_res_blocks),
        "out_channels": out,
        "quant_conv": quant is not None,
        "moments": int(quant.out_channels) if quant is not None else out,
        "mid_channels": int(e.mid.attn_1.in_channels),
        "padding": _padding_map(fsm, is_encoder_weight, ignore_circular=ignore_circular),
    }


def digest(vae, encoding: bool = False, *, ignore_circular: bool = False) -> str:
    if wan_vae.is_wan_vae(vae):
        return wan_vae.digest(vae, encoding=encoding, ignore_circular=ignore_circular)
    pred = is_encoder_weight if encoding else is_decoder_weight
    cfg = encoder_config(vae, ignore_circular=ignore_circular) if encoding else config(vae, ignore_circular=ignore_circular)
    shapes = sorted((k, list(v.shape)) for k, v in vae.first_stage_model.state_dict(keep_vars=True).items() if pred(k))
    return hashlib.sha256(json.dumps([sorted(cfg.items()), shapes], sort_keys=True).encode()).hexdigest()[:10]


def dtype_name(dtype) -> str:
    return str(dtype).replace("torch.", "")


def engine_dtype(vae):
    if vae.vae_dtype == torch.bfloat16:
        return torch.bfloat16
    if vae.vae_dtype in (torch.float16, torch.float32):
        with contextlib.suppress(Exception):
            mm = common.mm()
            if not compat.vae_in_fp32(mm) and mm.should_use_fp16(common.device()):
                return torch.float16
    return torch.float32 if vae.vae_dtype == torch.float16 else vae.vae_dtype


def strip_dtype(vae):
    return engine_dtype(vae)


def scaled(dtype) -> bool:
    return dtype == torch.float16


def precisions(dtype, strips_dtype) -> str:
    whole, in_strips = label(dtype_name(dtype)), label(dtype_name(strips_dtype))
    return whole if whole == in_strips else f"{whole} ({in_strips} in strips)"


_SCALED_BIASES = (
    "post_quant_conv.bias", "decoder.conv_in.bias", "decoder.mid.attn_1.proj_out.bias",
    "encoder.conv_in.bias", "encoder.mid.attn_1.proj_out.bias",
)
_SCALED_ENDINGS = (
    ".conv1.bias", ".conv2.bias", ".nin_shortcut.bias", ".conv_shortcut.bias", ".upsample.conv.bias", ".downsample.conv.bias",
)


def scaled_bias(name: str) -> bool:
    # Biases added to scaled tensors (excludes convs fed directly by a GroupNorm: attention q/k/v, conv_out, quant_conv).
    return name in _SCALED_BIASES or name.endswith(_SCALED_ENDINGS)


def weight_bytes(vae, names, dtype, encoding: bool = False) -> int:
    if wan_vae.is_wan_vae(vae):
        return wan_vae.weight_bytes(vae, names, dtype, encoding=encoding)
    state = vae.first_stage_model.state_dict(keep_vars=True)
    return sum(state[n].numel() for n in names if n in state) * dtype.itemsize


def label(name: str) -> str:
    return {"bfloat16": "BF16", "float32": "FP32", "float16": "FP16"}.get(name, name)


TENSOR_LIMIT = 2**31 - 1  # max elements in one tensor for TensorRT's Myelin kernels
RESERVE = 2**30  # VRAM left out of budget: CUDA context, engine weights, kernel scratch
RETRY_SHARES = (0.75, 0.55, 0.40, 0.25)
PLANNED = 1.2  # TensorRT decode activation memory / peak()
PLANNED_FP16 = 1.4  # Scaled-FP16 whole engines hold an extra buffer


def _planned(dtype=None, encoding: bool = False) -> float:
    return PLANNED_FP16 if scaled(dtype) else (1.0 if encoding else PLANNED)


def gpu_vram():
    try:
        return int(torch.cuda.get_device_properties(common.device()).total_memory)
    except Exception:
        return None


def vram_budget(dtype=None, vram=None, share: float = 1.0):
    if dtype is None or not vram:
        return None
    return max(0, int((vram - RESERVE) * share / dtype.itemsize))


def vae_scale(cfg: dict) -> int:
    return int(cfg.get("scale") or 8) if isinstance(cfg, dict) else 8


def _levels(cfg: dict, h: int, w: int, encoding: bool = False):
    ch, mult = cfg["ch"], cfg["ch_mult"]
    ps = int(cfg.get("patch_size") or 1)
    for i in range(len(mult)):
        if encoding:
            eh, ew = h // ps, w // ps
            yield ch * (mult[i - 1] if i else 1), ch * mult[i], (eh // 2**i + 2) * (ew // 2**i + 2)
        else:
            scale = 2 ** (len(mult) - 1 - i)
            incoming = ch * mult[i + 1] if i + 1 < len(mult) else cfg["mid_channels"]
            yield incoming, ch * mult[i], (h * scale + 2) * (w * scale + 2)


def _largest(cfg: dict, b: int, h: int, w: int, encoding: bool = False) -> int:
    worst = b * cfg["in_channels" if encoding else "latent_channels"] * (h + 2) * (w + 2)
    if not encoding:
        s = vae_scale(cfg)
        worst = max(worst, b * cfg["out_ch"] * (h * s + 2) * (w * s + 2))
    return max([worst] + [b * max(inc, own) * px for inc, own, px in _levels(cfg, h, w, encoding)])


def _peak(cfg: dict, b: int, h: int, w: int, encoding: bool = False) -> int:
    if encoding:
        return max(b * 3 * max(inc, own) * px for inc, own, px in _levels(cfg, h, w, True))
    return max(
        b * max(2 * inc + own, inc + 2 * own, 3 * own, 2 * inc + inc // 4) * px
        for inc, own, px in _levels(cfg, h, w, False)
    )


def excess(cfg: dict, b: int, h: int, w: int, budget, dtype=None, encoding: bool = False) -> tuple:
    tensor = _largest(cfg, b, h, w, encoding) / TENSOR_LIMIT
    memory = _peak(cfg, b, h, w, encoding) * _planned(dtype, encoding) / budget if budget else 0.0
    if budget is not None and budget <= 0:
        memory = math.inf
    return max(tensor, memory), "tensor" if tensor >= memory else "memory"


def why_smaller(cause: str, dtype, vram, what: str = "decode") -> str:
    if cause == "tensor":
        return f"a larger {what}'s largest tensor would pass TensorRT's limit of 2^31 values"
    return f"a larger {what} in {label(dtype_name(dtype))} wouldn't fit in this GPU's {common.gib(vram)}, even alone"


def _shrunk(h: int, w: int, over, step: int = 1) -> tuple:
    ratio = over(h, w)
    if ratio > 1:
        scale = math.sqrt(1 / ratio) if ratio < math.inf else 0
        h, w = max(step, int(h * scale) // step * step), max(step, int(w * scale) // step * step)
        while over(h, w) > 1 and max(h, w) > step:
            h, w = (h - step, w) if h >= w else (h, w - step)
    return h, w


def shapes_for(profiles: list, cfg: dict, dtype=None, vram=None, share: float = 1.0, encoding: bool = False) -> dict:
    if cfg.get("kind") in ("wan2d", "wan22"):
        return wan_vae.shapes_for(profiles, cfg, dtype, vram, share, encoding=encoding)
    budget = vram_budget(dtype, vram, share)
    step = 8 if encoding else 1
    conv = (lambda v: v // 8 * 8) if encoding else (lambda v: v // 8)
    lo_h, lo_w = conv(min(p.height[0] for p in profiles)), conv(min(p.width[0] for p in profiles))
    hi_h, hi_w = conv(max(p.height[2] for p in profiles)), conv(max(p.width[2] for p in profiles))
    full_h, full_w = hi_h, hi_w
    hi_h, hi_w = _shrunk(hi_h, hi_w, lambda h, w: excess(cfg, 1, h, w, budget, dtype, encoding)[0], step)
    fits = TENSOR_LIMIT // _largest(cfg, 1, hi_h, hi_w, encoding)
    if budget is not None:
        fits = min(fits, int(budget / (_peak(cfg, 1, hi_h, hi_w, encoding) * _planned(dtype, encoding))))
    batch = max(1, min(MAX_BATCH, max(p.batch[2] for p in profiles), fits))
    c = cfg["mid_channels"]
    def side(ch, top_h, top_w, opt_top_h=None, opt_top_w=None, div=1):
        cap_h, cap_w = top_h if opt_top_h is None else opt_top_h, top_w if opt_top_w is None else opt_top_w
        low_h, low_w = min(lo_h, cap_h), min(lo_w, cap_w)
        opt_h, opt_w = min(max(conv(profiles[0].height[1]), low_h), cap_h), min(max(conv(profiles[0].width[1]), low_w), cap_w)
        return [[1, ch, low_h // div, low_w // div], [1, ch, opt_h // div, opt_w // div], [batch, ch, top_h // div, top_w // div]]

    if encoding:
        # Not capped like the image: encodes in strips feed encode-post at full size.
        mid = side(c, full_h, full_w, hi_h, hi_w, div=8)
        return {ENCODE_PRE: {"image": side(cfg["in_channels"], hi_h, hi_w)}, ENCODE_POST: {"x": mid, "attention": [list(s) for s in mid]}}
    return {PRE: {"latent": side(cfg["latent_channels"], full_h, full_w)}, POST: {"x": side(c, hi_h, hi_w), "attention": side(c, hi_h, hi_w)}}


def _covers(outer: dict, inner: dict) -> bool:
    for part, shapes in inner.items():
        for name, (lo, _, hi) in shapes.items():
            o_lo, _, o_hi = outer.get(part, {}).get(name, ([1] * 4, None, [0] * 4))
            if any(a < b for a, b in zip(lo, o_lo)) or any(a > b for a, b in zip(hi, o_hi)):
                return False
    return True


def _in_range(span, h: int, w: int) -> bool:
    lo, _, hi = span
    return lo[2] <= h <= hi[2] and lo[3] <= w <= hi[3]


def _reach(main_span, scale: int, strip_span, has_strips: bool, strip_cap_w: int = None, batch: int = None, lat_scale: int = 8) -> str:
    b, _, h, w = main_span[2]
    b = b if batch is None else batch
    _, _, ph, pw = strip_span[2]
    wh, ww = min(h * scale, ph * lat_scale), min(w * scale, pw * lat_scale)
    lo_h, lo_w = max(main_span[0][2] * scale, strip_span[0][2] * lat_scale), max(main_span[0][3] * scale, strip_span[0][3] * lat_scale)
    sw = pw * lat_scale if strip_cap_w is None else min(pw * lat_scale, strip_cap_w)
    if lo_h > wh or lo_w > ww:
        return f"{sw}x{ph * lat_scale} in strips" if has_strips else "no sizes"
    text = f"{ww}x{wh}, {b} at a time"
    if has_strips:
        text += f", and in strips up to {sw}x{ph * lat_scale}"
    return text


def wan_has_strips(cfg: dict, main_span, strip_span, *, encoding: bool = False) -> bool:
    scale = vae_scale(cfg)
    if encoding:
        top_h, bot_h = wan_vae.encode_halo(cfg["num_res_blocks"], len(cfg["dim_mult"]))
        min_h = int(main_span[0][2]) // scale
        max_h = min(int(strip_span[2][2]), int(main_span[2][2]) // scale)
        return max_h >= max(min_h, top_h + bot_h + 2) and max(int(main_span[0][3]), int(strip_span[0][3]) * scale) <= min(int(strip_span[2][3]) * scale, int(main_span[2][3]))
    halo = wan_vae.decode_halo(cfg["num_res_blocks"], len(cfg["dim_mult"]))
    min_h = int(main_span[0][2])
    max_h = min(int(strip_span[2][2]), int(main_span[2][2]))
    return max_h >= max(min_h, 2 * halo + 2) and max(int(main_span[0][3]), int(strip_span[0][3])) <= min(int(strip_span[2][3]), int(main_span[2][3]))


def folder(arch_id: str) -> str:
    return os.path.join(store.root(), arch_id, "vae")


def path_prefix(arch_id: str) -> str:
    return os.path.join(folder(arch_id), f"{common.gpu_tag()}-{common.trt_tag()}")


@dataclass
class Record:
    base: str
    meta: dict = field(repr=False)

    def plan(self, part: str) -> str:
        return f"{self.base}.{part}.plan"

    @property
    def is_wan(self) -> bool:
        return self.meta.get("config", {}).get("kind") in ("wan2d", "wan22")

    @property
    def scale(self) -> int:
        return vae_scale(self.meta.get("config"))

    @property
    def encode_scale(self) -> int:
        return vae_scale((self.encoder or {}).get("config"))

    @property
    def dtype(self):
        return getattr(torch, self.meta["dtype"])

    @property
    def strips_dtype(self):
        return getattr(torch, self.meta["strips_dtype"])

    @property
    def scaled(self) -> bool:
        return scaled(self.strips_dtype)

    @property
    def whole_exponent(self) -> int:
        return int(self.meta.get("whole_exponent") or 0)

    @property
    def whole_scale(self) -> float:
        return 2.0 ** -self.whole_exponent

    def matches_dtype(self, dtype) -> bool:
        return (self.dtype, self.strips_dtype, self.whole_exponent) == (dtype, dtype, EXPONENT if scaled(dtype) else 0)

    @property
    def loadable(self) -> bool:
        try:
            return self.meta["gpu"] == common.gpu_tag() and common.trt_tag(self.meta["trt"]) == common.trt_tag()
        except Exception:
            return False

    def strip_plan(self, kind: str) -> str:
        return f"{self.base}.strip-{kind}.plan"

    @property
    def encoder(self):
        return self.meta.get("encoder") or None

    @property
    def encoder_strips(self) -> dict:
        return (self.encoder or {}).get("strips") or {}

    def encoder_strip_plan(self, kind: str) -> str:
        return f"{self.base}.encode-strip-{kind}.plan"

    def encoder_strips_cover(self, found: list, h: int, w: int) -> bool:
        s = self.encode_scale
        return (
            bool(self.encoder_strips)
            and h % s == 0
            and w % s == 0
            and _in_range(self.encoder["shapes"][ENCODE_POST]["x"], h // s, w // s)
            and _kinds_cover(self.encoder_strips, found, w // s)
        )

    def wan_strips_cover(self, c: int, h: int, w: int, encoding: bool = False) -> bool:
        if not self.is_wan:
            return False
        if encoding:
            enc = self.encoder
            s = self.encode_scale
            if enc is None or h % s != 0 or w % s != 0:
                return False
            cfg = enc["config"]
            pre = enc["shapes"][ENCODE_PRE]["image"]
            top_h, bot_h = wan_vae.encode_halo(cfg["num_res_blocks"], len(cfg["dim_mult"]))
            min_h, max_h = int(pre[0][2]) // s, min(h // s, int(pre[2][2]) // s)
            return (
                c == pre[0][1]
                and _in_range(enc["shapes"][ENCODE_POST]["x"], h // s, w // s)
                and pre[0][3] <= w <= pre[2][3]
                and max_h >= max(min_h, top_h + bot_h + 2)
            )
        cfg = self.meta["config"]
        post = self.meta["shapes"][POST]["x"]
        halo = wan_vae.decode_halo(cfg["num_res_blocks"], len(cfg["dim_mult"]))
        min_h, max_h = int(post[0][2]), min(h, int(post[2][2]))
        return self._pre_covers(c, h, w) and post[0][3] <= w <= post[2][3] and max_h >= max(min_h, 2 * halo + 2)

    def has_encoder(self, enc_digest: str, c: int) -> bool:
        enc = self.encoder
        return enc is not None and enc.get("digest") == enc_digest and c == enc["shapes"][ENCODE_PRE]["image"][0][1]

    def encodes(self, h: int, w: int) -> bool:
        s = self.encode_scale
        shapes = self.encoder["shapes"]
        return h % s == 0 and w % s == 0 and _in_range(shapes[ENCODE_PRE]["image"], h, w) and _in_range(shapes[ENCODE_POST]["x"], h // s, w // s)

    @property
    def encode_batch(self) -> int:
        shapes = self.encoder["shapes"]
        return min(int(shapes[ENCODE_PRE]["image"][2][0]), int(shapes[ENCODE_POST]["x"][2][0]))

    def encode_reach(self) -> str:
        s = self.encode_scale
        pre, post = self.encoder["shapes"][ENCODE_PRE]["image"], self.encoder["shapes"][ENCODE_POST]["x"]
        if self.is_wan:
            ok = wan_has_strips(self.encoder["config"], pre, post, encoding=True)
            return _reach(pre, 1, post, ok, strip_cap_w=int(pre[2][3]), batch=self.encode_batch, lat_scale=s)
        return _reach(pre, 1, post, bool(self.encoder_strips), batch=self.encode_batch, lat_scale=s)

    @property
    def strips(self) -> dict:
        return self.meta.get("strips") or {}

    def _pre_covers(self, c: int, h: int, w: int) -> bool:
        span = self.meta["shapes"][PRE]["latent"]
        return c == span[0][1] and _in_range(span, h, w)

    def covers(self, c: int, h: int, w: int) -> bool:
        return self._pre_covers(c, h, w) and _in_range(self.meta["shapes"][POST]["x"], h, w)

    def strips_cover(self, found: list, c: int, h: int, w: int) -> bool:
        return bool(self.strips) and self._pre_covers(c, h, w) and _kinds_cover(self.strips, found, w)

    @property
    def max_batch(self) -> int:
        shapes = self.meta["shapes"]
        return min(int(shapes[PRE]["latent"][2][0]), int(shapes[POST]["x"][2][0]))

    def reach(self) -> str:
        s = self.scale
        post, pre = self.meta["shapes"][POST]["x"], self.meta["shapes"][PRE]["latent"]
        if self.is_wan:
            ok = wan_has_strips(self.meta["config"], post, pre, encoding=False)
            return _reach(post, s, pre, ok, strip_cap_w=int(post[2][3]) * s, batch=self.max_batch, lat_scale=s)
        return _reach(post, s, pre, bool(self.strips), batch=self.max_batch, lat_scale=s)


def _kinds_cover(kinds: dict, found: list, w: int) -> bool:
    for s in found:
        entry = kinds.get(s.kind.name)
        if entry is None or not strips.engine_rows(entry["shapes"], s.kind, w * s.scale):
            return False
    return True


def records(arch_id: str) -> list:
    found = []
    for path in glob.glob(glob.escape(path_prefix(arch_id)) + "-*.json"):
        try:
            base = path[: -len(".json")]
            meta = common.read_json(path)  # shared cache: copy before changing
            r = Record(base, meta)
            if r.loadable and all(os.path.isfile(r.plan(p)) for p in (PRE, POST)):
                if not all(os.path.isfile(r.strip_plan(k)) for k in r.strips):
                    meta = {**meta, "strips": {}}
                if r.encoder is not None and not all(os.path.isfile(r.plan(p)) for p in ENCODER):
                    meta = {**meta, "encoder": None}
                elif r.encoder is not None and not all(os.path.isfile(r.encoder_strip_plan(k)) for k in r.encoder_strips):
                    meta = {**meta, "encoder": {**r.encoder, "strips": {}}}
                found.append(Record(base, meta))
        except Exception as e:
            common.notify(f"Ignoring {path}, which couldn't be read: {e}")
    return found


def record_for(arch_id: str, vae, *, ignore_circular: bool = False):
    try:
        wanted_d = digest(vae, ignore_circular=ignore_circular)
        matching = [r for r in records(arch_id) if r.meta.get("digest") == wanted_d]
    except Exception as e:
        common.notify(f"Couldn't look up the VAE engines: {e}")
        return None
    dtype = engine_dtype(vae)
    return next((r for r in matching if r.matches_dtype(dtype)), matching[0] if matching else None)


def remove_record(base: str):
    for path in [base + ".json"] + glob.glob(glob.escape(base) + ".*.plan"):
        with contextlib.suppress(FileNotFoundError):
            os.remove(path)


def delete_for(arch_id: str, gpu: str, trt: str):
    prefix = glob.escape(f"{gpu}-{common.trt_tag(trt)}")
    for path in glob.glob(os.path.join(glob.escape(folder(arch_id)), f"{prefix}-*.json")):
        remove_record(path[: -len(".json")])
    with contextlib.suppress(OSError):
        os.rmdir(folder(arch_id))


def available() -> bool:
    try:
        common.trt_version()
        return True
    except Exception:
        return False


def wanted(vae, profiles: list) -> tuple:
    cfg, dtype, vram = config(vae, ignore_circular=True), engine_dtype(vae), gpu_vram()
    return cfg, dtype, vram, shapes_for(profiles, cfg, dtype, vram), strips_wanted(vae, profiles, cfg, dtype), encoder_wanted(vae, profiles, dtype, vram)


def needs_build(arch, profiles: list, vae=None, *, force: bool = False) -> str:
    vae = vae if vae is not None else loaded_vae()
    if arch is None or getattr(arch, "kind", None) == "pid" or not profiles or vae is None or unsupported(vae) or not available():
        return ""
    try:
        _, dtype, _, shapes, strip_wanted, enc_wanted = wanted(vae, profiles)
        lacking = [] if force else [parts_missing(r, shapes, strip_wanted, enc_wanted) for r in records_matching(arch.id, vae, dtype, ignore_circular=True)]
        if not force and any(not parts for parts in lacking):
            return ""
    except Exception as e:
        common.notify(f"Couldn't check which VAE engines are built: {e}")
        return ""
    only_encoder = (not force) and any(all(part in ENCODER or part.startswith(ENCODE_STRIP) for part in parts) for parts in lacking)
    what = "VAE encoder" if only_encoder else "VAE decoder and encoder" if enc_wanted else "VAE decoder"
    return f"the {what}, in {label(dtype_name(dtype))}"


def encoder_wanted(vae, profiles: list, dtype, vram) -> dict:
    try:
        if encoder_unsupported(vae):
            return None
        cfg = encoder_config(vae, ignore_circular=True)
        return {
            "digest": digest(vae, encoding=True, ignore_circular=True),
            "config": cfg,
            "shapes": shapes_for(profiles, cfg, dtype, vram, encoding=True),
            "strips": strips_wanted(vae, profiles, cfg, dtype, encoding=True),
        }
    except (AttributeError, KeyError, IndexError, TypeError):
        return None


def records_matching(arch_id: str, vae, dtype, *, ignore_circular: bool = False) -> list:
    wanted_d = digest(vae, ignore_circular=ignore_circular)
    return [r for r in records(arch_id) if r.meta.get("digest") == wanted_d and r.matches_dtype(dtype)]


def strips_wanted(vae, profiles: list, cfg: dict, dtype, encoding: bool = False) -> dict:
    if wan_vae.is_wan_vae(vae) or cfg.get("kind") in ("wan2d", "wan22"):
        return {}
    try:
        lists = strips.every_way(vae.first_stage_model, cfg["padding"], encoding=encoding)
    except (ValueError, KeyError, AttributeError, StopIteration):
        return {}
    if any(strips.supported(found) for found in lists):
        return {}
    lo_w = min(p.width[0] for p in profiles) // 8
    hi = (max(p.height[2] for p in profiles) // 8, max(p.width[2] for p in profiles) // 8)
    opt = (profiles[0].height[1] // 8, profiles[0].width[1] // 8)
    return {name: strips.kind_shapes(kind, scales, lo_w, opt, hi, dtype.itemsize) for name, (kind, scales) in strips.kinds(lists).items()}


def _missing_strips(wanted: dict, have: dict, failed, prefix: str = "") -> list:
    return [
        prefix + name for name, ks in wanted.items()
        if not (name in have and _covers({name: have[name]["shapes"]}, {name: ks}))
        and not (failed and name in failed and _covers({name: failed[name]}, {name: ks}))
    ]


def parts_missing(record: Record, shapes: dict, strip_wanted: dict, enc_wanted: dict = None) -> list:
    # Compared against "asked" (what was requested), not "shapes" (what TRT fit); failed "*_error"/"*_asked" count as built.
    meta = record.meta
    out = []
    if not _covers(meta["asked"], {PRE: shapes[PRE]}):
        out.append(PRE)
    if not _covers(meta["asked"], {POST: shapes[POST]}):
        out.append(POST)
    if (PRE in out) != (POST in out):
        pre_s = shapes[PRE]["latent"] if PRE in out else meta["shapes"][PRE]["latent"]
        post_s = shapes[POST]["x"] if POST in out else meta["shapes"][POST]["x"]
        if max(pre_s[0][3], post_s[0][3]) > min(pre_s[2][3], post_s[2][3]) or max(pre_s[0][2], post_s[0][2]) > min(pre_s[2][2], post_s[2][2]):
            out.append(POST if PRE in out else PRE)
    if enc_wanted is not None:
        have = record.encoder
        same = have is not None and have.get("digest") == enc_wanted["digest"]
        built = same and _covers(have["asked"], enc_wanted["shapes"])
        tried = meta.get("encoder_asked") if meta.get("encoder_error") else None
        if not built and not (tried and tried.get("digest") == enc_wanted["digest"] and _covers(tried["shapes"], enc_wanted["shapes"])):
            out += list(ENCODER)
        if same:
            failed = have.get("strips_asked") if have.get("strips_error") else None
            out += _missing_strips(enc_wanted["strips"], have.get("strips") or {}, failed, ENCODE_STRIP)
        elif ENCODE_PRE in out:
            out += [ENCODE_STRIP + name for name in enc_wanted["strips"]]
    failed = meta.get("strips_asked") if meta.get("strips_error") else None
    out += _missing_strips(strip_wanted, record.strips, failed)
    return out
