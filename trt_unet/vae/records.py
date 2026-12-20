# VAE decoder/encoder compatibility, shape sizing, precision selection, and on-disk records (vae/build.py, vae/run.py).
# Runs in 3 parts (pre -> mid-block attention -> post) or horizontal strips (strips.py); scaled FP16 multiplies
# activations & non-post-GN conv biases by 2^-EXPONENT with FP32 GroupNorm reductions so SDXL fits FP16 range.
import contextlib
import glob
import hashlib
import json
import math
import os
from dataclasses import dataclass, field

import torch

from . import strips, wan as wan_vae
from .. import common, compat, store

PRE, POST = "pre", "post"
ENCODE_PRE, ENCODE_POST = "encode-pre", "encode-post"
ENCODER = (ENCODE_PRE, ENCODE_POST)
DECODE_STRIP, ENCODE_STRIP = "strip-", "encode-strip-"
ENGINE_VERSION = 2
MAX_BATCH = 16
EXPONENT, EXPONENT_STEP, EXPONENT_MAX = 6, 3, 12  # 2^-6 fits up to ~4M in FP16; strips raise by STEP on NaN/Inf

_DECODES = frozenset({
    "AutoencodingEngine.decode",
    "AutoencodingEngineLegacy.decode",
    "IntegratedAutoencoderKL.decode",
    "AutoencoderKLFlux2.decode",
})


def is_wan_cfg(cfg) -> bool:
    return isinstance(cfg, dict) and cfg.get("kind") in ("wan2d", "wan22")


def loaded_vae():
    from .. import arch as arch_mod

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


def precision_label(dtype) -> str:
    name = dtype_name(dtype)
    return {"bfloat16": "BF16", "float32": "FP32", "float16": "FP16"}.get(name, name)


def engine_dtype(vae):
    if vae.vae_dtype == torch.bfloat16:
        return torch.bfloat16
    if vae.vae_dtype in (torch.float16, torch.float32):
        with contextlib.suppress(Exception):
            mm = common.mm()
            if not compat.vae_in_fp32(mm) and mm.should_use_fp16(common.device()):
                return torch.float16
    return torch.float32 if vae.vae_dtype == torch.float16 else vae.vae_dtype


def scaled(dtype) -> bool:
    return dtype == torch.float16


_SCALED_BIASES = (
    "post_quant_conv.bias", "decoder.conv_in.bias", "decoder.mid.attn_1.proj_out.bias",
    "encoder.conv_in.bias", "encoder.mid.attn_1.proj_out.bias",
)
_SCALED_ENDINGS = (
    ".conv1.bias", ".conv2.bias", ".nin_shortcut.bias", ".upsample.conv.bias", ".downsample.conv.bias",
)


def scaled_bias(name: str) -> bool:
    # Biases added to scaled tensors (excludes convs fed directly by a GroupNorm: attention q/k/v, conv_out, quant_conv).
    return name in _SCALED_BIASES or name.endswith(_SCALED_ENDINGS)


def weight_bytes(vae, names, dtype, encoding: bool = False) -> int:
    if wan_vae.is_wan_vae(vae):
        return wan_vae.weight_bytes(vae, names, dtype, encoding=encoding)
    state = vae.first_stage_model.state_dict(keep_vars=True)
    return sum(state[n].numel() for n in names if n in state) * dtype.itemsize


TENSOR_LIMIT = 2**31 - 1  # max elements in one tensor for TensorRT's Myelin kernels
RESERVE = 2**30  # VRAM left out of budget: CUDA context, engine weights, kernel scratch
RETRY_SHARES = (0.75, 0.55, 0.40, 0.25)
PLANNED = 1.2  # TensorRT decode activation memory / peak()
PLANNED_FP16 = 1.4  # Scaled-FP16 whole engines hold an extra buffer


def _planned(dtype=None, encoding: bool = False) -> float:
    return PLANNED_FP16 if scaled(dtype) else (1.0 if encoding else PLANNED)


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
    return f"a larger {what} in {precision_label(dtype)} wouldn't fit in this GPU's {common.gib(vram)}, even alone"


def _shrunk(h: int, w: int, over, step: int = 1) -> tuple:
    ratio = over(h, w)
    if ratio > 1:
        scale = math.sqrt(1 / ratio) if ratio < math.inf else 0
        h, w = max(step, int(h * scale) // step * step), max(step, int(w * scale) // step * step)
        while over(h, w) > 1 and max(h, w) > step:
            h, w = (h - step, w) if h >= w else (h, w - step)
    return h, w


def shapes_for(profiles: list, cfg: dict, dtype=None, vram=None, share: float = 1.0, encoding: bool = False) -> dict:
    is_wan = is_wan_cfg(cfg)
    scale = vae_scale(cfg)
    budget = vram_budget(dtype, vram, share)
    step = scale if encoding else 1
    conv = (lambda v: v // scale * scale) if encoding else (lambda v: v // scale)
    lo_h, lo_w = conv(min(p.height[0] for p in profiles)), conv(min(p.width[0] for p in profiles))
    full_h, full_w = conv(max(p.height[2] for p in profiles)), conv(max(p.width[2] for p in profiles))
    over = lambda h, w: excess(cfg, 1, h, w, budget, dtype, encoding)[0]

    floor_h = None
    if is_wan:
        n_res, n_lvl = cfg["num_res_blocks"], len(cfg["ch_mult"])
        if encoding:
            top_h, bot_h = wan_vae.encode_halo(n_res, n_lvl)
            min_strip_h, floor_h = max(28, top_h + bot_h + 4) * scale, min(lo_h, 16 * scale)
        else:
            halo = wan_vae.decode_halo(n_res, n_lvl)
            min_strip_h, floor_h = max(36, 2 * halo + 4), min(lo_h, 16)
        # Keep full_w whenever possible so horizontal halo strips cover full width on the same engine.
        hi_h, hi_w = full_h, full_w
        if (r := over(hi_h, hi_w)) > 1:
            cap_min = min(full_h, min_strip_h)
            hi_h = max(cap_min, int(hi_h / r) // step * step) if r < math.inf else cap_min
            while over(hi_h, hi_w) > 1 and hi_h > cap_min:
                hi_h = max(cap_min, hi_h - step)
            if over(hi_h, hi_w) > 1:
                hi_h, hi_w = _shrunk(full_h, full_w, over, step)
    else:
        hi_h, hi_w = _shrunk(full_h, full_w, over, step)

    fits = TENSOR_LIMIT // _largest(cfg, 1, hi_h, hi_w, encoding)
    if budget is not None:
        fits = min(fits, int(budget / (_peak(cfg, 1, hi_h, hi_w, encoding) * _planned(dtype, encoding))))
    batch = max(1, min(MAX_BATCH, max(p.batch[2] for p in profiles), fits))
    c = cfg["mid_channels"]

    def side(ch, top_h, top_w, opt_top_h=None, opt_top_w=None, div=1):
        cap_h, cap_w = top_h if opt_top_h is None else opt_top_h, top_w if opt_top_w is None else opt_top_w
        low_h = min(lo_h if floor_h is None else floor_h, cap_h)
        low_w = min(lo_w, cap_w)
        opt_h, opt_w = min(max(conv(profiles[0].height[1]), low_h), cap_h), min(max(conv(profiles[0].width[1]), low_w), cap_w)
        return [[1, ch, low_h // div, low_w // div], [1, ch, opt_h // div, opt_w // div], [batch, ch, top_h // div, top_w // div]]

    if encoding:
        # Not capped like the image: encodes in strips feed encode-post at full size.
        mid = side(c, full_h, full_w, hi_h, hi_w, div=scale)
        return {ENCODE_PRE: {"image": side(cfg["in_channels"], hi_h, hi_w)}, ENCODE_POST: {"x": mid, "attention": [list(s) for s in mid]}}
    return {PRE: {"latent": side(cfg["latent_channels"], full_h, full_w, hi_h, hi_w)}, POST: {"x": side(c, hi_h, hi_w), "attention": side(c, hi_h, hi_w)}}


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


def spans_disjoint(a, b) -> bool:
    return max(a[0][2], b[0][2]) > min(a[2][2], b[2][2]) or max(a[0][3], b[0][3]) > min(a[2][3], b[2][3])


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


def wan_has_strips(cfg: dict, main_span, strip_span, *, encoding: bool = False, full_width: bool = False) -> bool:
    _, _, _, _, ok = wan_vae.strip_bounds(cfg, main_span, int(strip_span[2][2]), encoding=encoding)
    s = vae_scale(cfg) if encoding else 1
    if not ok:
        return False
    if full_width and int(main_span[2][3]) < int(strip_span[2][3]) * s:
        return False
    return max(int(main_span[0][3]), int(strip_span[0][3]) * s) <= min(int(strip_span[2][3]) * s, int(main_span[2][3]))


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

    def strip_plan(self, kind: str, encoding: bool = False) -> str:
        return f"{self.base}.{ENCODE_STRIP if encoding else DECODE_STRIP}{kind}.plan"

    @property
    def is_wan(self) -> bool:
        return is_wan_cfg(self.meta.get("config"))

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
    def scaled(self) -> bool:
        return scaled(self.dtype)

    @property
    def whole_exponent(self) -> int:
        return EXPONENT if self.scaled else 0

    @property
    def whole_scale(self) -> float:
        return 2.0 ** -self.whole_exponent

    def matches_dtype(self, dtype) -> bool:
        return self.dtype == dtype

    @property
    def same_env(self) -> bool:
        return common.same_env(self.meta)

    @property
    def loadable(self) -> bool:
        return self.same_env and self.meta.get("version") == ENGINE_VERSION

    @property
    def encoder(self):
        return self.meta.get("encoder") or None

    @property
    def strips(self) -> dict:
        return self.meta.get("strips") or {}

    @property
    def encoder_strips(self) -> dict:
        return (self.encoder or {}).get("strips") or {}

    def _side_spans(self, encoding: bool) -> tuple:
        if encoding:
            shapes = self.encoder["shapes"]
            return self.encoder["config"], shapes[ENCODE_PRE]["image"], shapes[ENCODE_POST]["x"], self.encode_scale
        shapes = self.meta["shapes"]
        return self.meta["config"], shapes[POST]["x"], shapes[PRE]["latent"], self.scale

    def _side_batch(self, encoding: bool) -> int:
        _, main_s, strip_s, _ = self._side_spans(encoding)
        return min(int(main_s[2][0]), int(strip_s[2][0]))

    @property
    def has_decode_strips(self) -> bool:
        if self.is_wan:
            cfg, main_s, strip_s, _ = self._side_spans(False)
            return wan_has_strips(cfg, main_s, strip_s, encoding=False)
        return bool(self.strips)

    def _side_reach(self, encoding: bool) -> str:
        cfg, main_s, strip_s, s = self._side_spans(encoding)
        scale = 1 if encoding else s
        if self.is_wan:
            ok = wan_has_strips(cfg, main_s, strip_s, encoding=encoding)
            return _reach(main_s, scale, strip_s, ok, strip_cap_w=int(main_s[2][3]) * scale, batch=self._side_batch(encoding), lat_scale=s)
        has = bool(self.encoder_strips if encoding else self.strips)
        return _reach(main_s, scale, strip_s, has, batch=self._side_batch(encoding), lat_scale=s)

    def wan_strips_cover(self, c: int, h: int, w: int, encoding: bool = False) -> bool:
        if not self.is_wan:
            return False
        if encoding:
            enc, s = self.encoder, self.encode_scale
            if enc is None or h % s != 0 or w % s != 0:
                return False
            pre = enc["shapes"][ENCODE_PRE]["image"]
            _, _, _, _, ok = wan_vae.strip_bounds(enc["config"], pre, h // s, encoding=True)
            return c == pre[0][1] and _in_range(enc["shapes"][ENCODE_POST]["x"], h // s, w // s) and pre[0][3] <= w <= pre[2][3] and ok
        post = self.meta["shapes"][POST]["x"]
        _, _, _, _, ok = wan_vae.strip_bounds(self.meta["config"], post, h, encoding=False)
        return self._pre_covers(c, h, w) and post[0][3] <= w <= post[2][3] and ok

    def has_encoder(self, enc_digest: str, c: int) -> bool:
        enc = self.encoder
        return enc is not None and enc.get("digest") == enc_digest and c == enc["shapes"][ENCODE_PRE]["image"][0][1]

    def encodes(self, h: int, w: int) -> bool:
        s = self.encode_scale
        shapes = self.encoder["shapes"]
        return h % s == 0 and w % s == 0 and _in_range(shapes[ENCODE_PRE]["image"], h, w) and _in_range(shapes[ENCODE_POST]["x"], h // s, w // s)

    def encoder_strips_cover(self, found: list, h: int, w: int) -> bool:
        s = self.encode_scale
        return (
            bool(self.encoder_strips)
            and h % s == 0
            and w % s == 0
            and _in_range(self.encoder["shapes"][ENCODE_POST]["x"], h // s, w // s)
            and _kinds_cover(self.encoder_strips, found, w // s)
        )

    @property
    def encode_batch(self) -> int:
        return self._side_batch(True)

    def encode_reach(self) -> str:
        return self._side_reach(True)

    def _pre_covers(self, c: int, h: int, w: int) -> bool:
        span = self.meta["shapes"][PRE]["latent"]
        return c == span[0][1] and _in_range(span, h, w)

    def covers(self, c: int, h: int, w: int) -> bool:
        return self._pre_covers(c, h, w) and _in_range(self.meta["shapes"][POST]["x"], h, w)

    def strips_cover(self, found: list, c: int, h: int, w: int) -> bool:
        return bool(self.strips) and self._pre_covers(c, h, w) and _kinds_cover(self.strips, found, w)

    @property
    def max_batch(self) -> int:
        return self._side_batch(False)

    def reach(self) -> str:
        return self._side_reach(False)


def _kinds_cover(kinds: dict, found: list, w: int) -> bool:
    return all((e := kinds.get(s.kind.name)) is not None and strips.engine_rows(e["shapes"], s.kind, w * s.scale) for s in found)


def _valid_parts(d, parts: tuple) -> bool:
    return (
        isinstance(d, dict)
        and all(isinstance(d.get(k), dict) for k in ("config", "shapes", "asked", "weights"))
        and all(all(p in d[k] for p in parts) for k in ("shapes", "asked", "weights"))
    )


def _valid_strips(r: Record, strip_map, *, encoding: bool = False) -> bool:
    return isinstance(strip_map, dict) and all(
        common.plain_name(k)
        and isinstance(v, dict)
        and isinstance(v.get("shapes"), dict)
        and os.path.isfile(r.strip_plan(k, encoding=encoding))
        for k, v in strip_map.items()
    )


def records(arch_id: str) -> list:
    found = []
    for path in glob.glob(glob.escape(path_prefix(arch_id)) + "-*.json"):
        try:
            base = path[: -len(".json")]
            meta = common.read_json(path)  # shared cache: copy before changing
            if not _valid_parts(meta, (PRE, POST)):
                continue
            dt = meta.get("dtype")
            if not isinstance(dt, str) or not isinstance(getattr(torch, dt, None), torch.dtype):
                continue
            r = Record(base, meta)
            if r.loadable and all(os.path.isfile(r.plan(p)) for p in (PRE, POST)):
                if not _valid_strips(r, r.strips):
                    meta = {**meta, "strips": {}}
                enc = r.encoder
                if enc is not None and (not _valid_parts(enc, ENCODER) or not all(os.path.isfile(r.plan(p)) for p in ENCODER)):
                    meta = {**meta, "encoder": None}
                elif enc is not None and not _valid_strips(r, r.encoder_strips, encoding=True):
                    meta = {**meta, "encoder": {**enc, "strips": {}}}
                found.append(Record(base, meta))
        except Exception as e:
            common.notify(f"Ignoring {path}, which couldn't be read: {e}")
    return found


def record_for(arch_id: str, vae, *, ignore_circular: bool = False, vae_records: list = None):
    try:
        wanted_d = digest(vae, ignore_circular=ignore_circular)
        recs = records(arch_id) if vae_records is None else vae_records
        matching = [r for r in recs if r.meta.get("digest") == wanted_d]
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


def unavailable_reason(arch, vae=None) -> str:
    if not available():
        return "VAE builds are not available"
    if getattr(arch, "kind", None) == "pid":
        return "PixelDiT decodes in pixel space (no VAE engines needed)"
    vae = vae if vae is not None else loaded_vae()
    return "no VAE is loaded" if vae is None else unsupported(vae)


def wanted(vae, profiles: list) -> tuple:
    cfg, dtype, vram = config(vae, ignore_circular=True), engine_dtype(vae), common.gpu_vram() or None
    return cfg, dtype, vram, shapes_for(profiles, cfg, dtype, vram), strips_wanted(vae, profiles, cfg, dtype), encoder_wanted(vae, profiles, dtype, vram)


def needs_build(arch, profiles: list, vae=None, *, force: bool = False, vae_records: list = None) -> str:
    vae = vae if vae is not None else loaded_vae()
    if arch is None or not profiles or unavailable_reason(arch, vae):
        return ""
    try:
        _, dtype, _, shapes, strip_wanted, enc_wanted = wanted(vae, profiles)
        lacking = [] if force else [
            parts_missing(r, shapes, strip_wanted, enc_wanted)
            for r in records_matching(arch.id, vae, dtype, ignore_circular=True, vae_records=vae_records)
        ]
        if not force and any(not parts for parts in lacking):
            return ""
    except Exception as e:
        common.notify(f"Couldn't check which VAE engines are built: {e}")
        return ""
    only_encoder = (not force) and any(all(part in ENCODER or part.startswith(ENCODE_STRIP) for part in parts) for parts in lacking)
    what = "VAE encoder" if only_encoder else "VAE decoder and encoder" if enc_wanted else "VAE decoder"
    return f"the {what}, in {precision_label(dtype)}"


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


def records_matching(arch_id: str, vae, dtype, *, ignore_circular: bool = False, vae_records: list = None) -> list:
    wanted_d = digest(vae, ignore_circular=ignore_circular)
    recs = records(arch_id) if vae_records is None else vae_records
    return [r for r in recs if r.meta.get("digest") == wanted_d and r.matches_dtype(dtype)]


def strips_wanted(vae, profiles: list, cfg: dict, dtype, encoding: bool = False) -> dict:
    if wan_vae.is_wan_vae(vae) or is_wan_cfg(cfg):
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


def parts_missing(record: Record, shapes: dict, strip_wanted: dict, enc_wanted: dict = None, *, retry_failed: bool = False) -> list:
    # Compared against "asked" (what was requested), not "shapes" (what TRT fit); failed "*_error"/"*_asked" count as built unless retry_failed=True.
    meta = record.meta
    out = [p for p in (PRE, POST) if not _covers(meta["asked"], {p: shapes[p]})]
    if (PRE in out) != (POST in out):
        pre_s = shapes[PRE]["latent"] if PRE in out else meta["shapes"][PRE]["latent"]
        post_s = shapes[POST]["x"] if POST in out else meta["shapes"][POST]["x"]
        if spans_disjoint(pre_s, post_s):
            out.append(POST if PRE in out else PRE)
    if enc_wanted is not None:
        have = record.encoder
        same = have is not None and have.get("digest") == enc_wanted["digest"]
        built = same and _covers(have["asked"], enc_wanted["shapes"])
        tried = None if retry_failed else (meta.get("encoder_asked") if meta.get("encoder_error") else None)
        if not built and not (tried and tried.get("digest") == enc_wanted["digest"] and _covers(tried["shapes"], enc_wanted["shapes"])):
            out += list(ENCODER)
        if same:
            failed = None if retry_failed else (have.get("strips_asked") if have.get("strips_error") else None)
            out += _missing_strips(enc_wanted["strips"], have.get("strips") or {}, failed, ENCODE_STRIP)
        elif ENCODE_PRE in out:
            out += [ENCODE_STRIP + name for name in enc_wanted["strips"]]
    failed = None if retry_failed else (meta.get("strips_asked") if meta.get("strips_error") else None)
    out += _missing_strips(strip_wanted, record.strips, failed)
    return out
