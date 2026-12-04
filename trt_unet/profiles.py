import math
from dataclasses import dataclass

from . import common

TOKENS_PER_CHUNK = 75
CONTEXT_PER_CHUNK = 77  # 75 prompt tokens + CLIP's start and end tokens
FIELDS = ("width", "height", "batch", "tokens")


def context_length(tokens: int) -> int:
    return max(1, math.ceil(tokens / TOKENS_PER_CHUNK)) * CONTEXT_PER_CHUNK


@dataclass(frozen=True)
class Profile:
    width: tuple
    height: tuple
    batch: tuple
    tokens: tuple

    @classmethod
    def from_dict(cls, d: dict) -> "Profile":
        if not isinstance(d, dict):
            raise TypeError("profile must be a dict")
        values = []
        for f in FIELDS:
            raw = d[f]
            if not isinstance(raw, (list, tuple)) or len(raw) != 3 or any(not common.is_int(v) for v in raw):
                raise ValueError(f"invalid profile field {f}")
            lo, opt, hi = raw
            lowest = 8 if f in ("width", "height") else 1
            if not (lowest <= lo <= opt <= hi):
                raise ValueError(f"invalid bounds for {f}: {(lo, opt, hi)}")
            values.append((lo, opt, hi))
        return cls(*values)

    def to_dict(self) -> dict:
        return {f: list(getattr(self, f)) for f in FIELDS}

    def validated(self, multiple: int, *, token_step: int = TOKENS_PER_CHUNK, token_lowest: int = TOKENS_PER_CHUNK) -> "Profile":
        def fix(values, step, lowest):
            lo, opt, hi = values
            lo, opt, hi = (max(lowest, v * step) for v in (math.floor(lo / step), round(opt / step), math.ceil(hi / step)))
            return min(lo, opt), opt, max(hi, opt)

        lowest = max(multiple, 64)  # fresh.TILE is 8 latent pixels (64 image pixels)
        return Profile(
            fix(self.width, multiple, lowest),
            fix(self.height, multiple, lowest),
            fix(self.batch, 1, 1),
            fix(self.tokens, token_step, token_lowest),
        )

    def validated_for(self, arch) -> "Profile":
        if arch is None:
            return self.validated(64)
        if getattr(arch, "is_dit", False):
            from .dit import specs as dit_specs

            p = self.validated(arch.multiple, token_step=1, token_lowest=1)
            spec = dit_specs.spec_for(getattr(arch, "kind", ""))
            if spec is not None and spec.max_tokens > 0:
                cap = spec.max_tokens
                lo, opt, hi = (min(v, cap) for v in p.tokens)
                p = Profile(p.width, p.height, p.batch, (min(lo, opt), opt, max(hi, opt)))
            return p
        return self.validated(arch.multiple)

    @property
    def fixed_size(self) -> bool:
        return all(getattr(self, f)[0] == getattr(self, f)[2] for f in ("width", "height", "batch"))

    def describe(self) -> str:
        def span(values):
            lo, opt, hi = values
            return f"{opt}" if lo == hi else f"{lo}-{hi} (opt {opt})"

        size = f"{self.width[1]}x{self.height[1]}" if self.width[0] == self.width[2] and self.height[0] == self.height[2] else (
            f"{span(self.width)} x {span(self.height)}"
        )
        return f"{size}, batch {span(self.batch)}, {span(self.tokens)} tokens{' (fixed size)' if self.fixed_size else ''}"

    def engine_shapes(self, arch, module=None, ctrl_slots=None) -> dict:
        from .dit import specs as dit_specs
        from .speed import unet as speed

        # Cond+uncond make 2 rows per image (min stays 1 for CFG-1 samplers); LLM/joint-attn DiTs default opt=opt
        # because cond/uncond often have distinct lengths or CFG=1, while max=2*hi covers batched CFG.
        lo, opt, hi = self.batch
        is_dit = getattr(arch, "is_dit", False)
        kind = getattr(arch, "kind", "unet")
        spec = dit_specs.spec_for(kind) if is_dit else None
        opt_mult = spec.opt_batch_mult if spec is not None else 2
        batch = (lo, opt_mult * opt, 2 * hi)
        down = getattr(arch, "downscale", 8)
        ctx_extra = list(getattr(arch, "context_extra", ()))
        tok_cap = (int(getattr(module, "txt_max_length", 0) or 0) or spec.max_tokens) if (spec is not None and spec.max_tokens > 0) else 0
        toks = tuple(min(t, tok_cap) for t in self.tokens) if (is_dit and tok_cap > 0) else self.tokens
        shapes = {
            "sample": [list(arch.latent_shape(b, h // down, w // down)) for b, h, w in zip(batch, self.height, self.width)],
            "timesteps": [[b] for b in batch],
            "encoder_hidden_states": [[b, t if is_dit else context_length(t), *ctx_extra, arch.context_dim] for b, t in zip(batch, toks)],
        }
        if not is_dit:
            if arch.adm_channels:
                shapes["y"] = [[b, arch.adm_channels] for b in batch]
            slots = ctrl_slots if ctrl_slots is not None else speed.control_slots_from_unet(module)
            if slots:
                lh = tuple(v // down for v in self.height)
                lw = tuple(v // down for v in self.width)
                for slot in slots:
                    ch, sc = int(slot["channels"]), max(1, int(slot["scale"]))
                    shapes[slot["name"]] = [
                        [b, ch, max(1, math.ceil(h_i / sc)), max(1, math.ceil(w_i / sc))]
                        for b, h_i, w_i in zip(batch, lh, lw)
                    ]
            return shapes
        if spec is None:
            raise ValueError(f"Unsupported architecture kind {kind!r}")
        shapes.update(spec.engine_extra_shapes(arch, self, module, batch))
        return shapes


def fit(
    shapes: dict,
    batch: int,
    height: int,
    width: int,
    context,
    *,
    allow_context_repeat: bool = True,
    img_tokens: int = None,
    ref_tokens: int = 0,
):
    # A batch below the profile's minimum is padded by repeating it (the caller slices the output back). A context
    # shorter than the minimum is tiled k times when allow_context_repeat is True (safe for unpositioned cross-attn,
    # disabled for RoPE-positioned text tokens like MOSS-Image). When context is None (pre-call sizing / memory query),
    # skip context bounds and assume repeats=1.
    s_lo, s_opt, s_hi = shapes["sample"]
    b_lo, b_opt, b_hi = s_lo[0], s_opt[0], s_hi[0]
    if batch <= 0 or batch > b_hi:
        return None
    if len(s_lo) == 3:
        n_lo, n_opt, n_hi = s_lo[1], s_opt[1], s_hi[1]
        n = img_tokens if img_tokens is not None else height * width
        if not (n_lo <= n <= n_hi):
            return None
        spatial_err = abs(math.log(n / n_opt))
        spatial_spread = math.log(n_hi / n_lo)
    else:
        h_lo, w_lo = s_lo[-2], s_lo[-1]
        h_opt, w_opt = s_opt[-2], s_opt[-1]
        h_hi, w_hi = s_hi[-2], s_hi[-1]
        if not (h_lo <= height <= h_hi and w_lo <= width <= w_hi):
            return None
        spatial_err = abs(math.log(height / h_opt)) + abs(math.log(width / w_opt))
        spatial_spread = math.log(h_hi * w_hi / (h_lo * w_lo))
    if "ref_tokens" in shapes:
        nr = max(1, int(ref_tokens))
        if not (shapes["ref_tokens"][0][1] <= nr <= shapes["ref_tokens"][2][1]):
            return None
    elif "ref_kv" in shapes:
        if not (shapes["ref_kv"][0][3] <= int(ref_tokens) <= shapes["ref_kv"][2][3]):
            return None
    elif int(ref_tokens) > 0 and len(s_lo) >= 4:
        return None
    c_lo, c_hi = shapes["encoder_hidden_states"][0][1], shapes["encoder_hidden_states"][2][1]
    if context is None:
        repeats = 1
    elif context <= 0:
        return None
    elif allow_context_repeat:
        repeats = max(1, math.ceil(c_lo / context))
        if repeats * context > c_hi:
            return None
    else:
        if not (c_lo <= context <= c_hi):
            return None
        repeats = 1
    if "prefix_gather" in shapes and context is not None:
        l_pref = context * repeats + int(ref_tokens)
        if not (shapes["prefix_gather"][0][0] <= l_pref <= shapes["prefix_gather"][2][0]):
            return None
    padded = max(batch, b_lo)
    spread = spatial_spread + math.log(b_hi / b_lo) + math.log(c_hi / c_lo)
    score = (padded / batch, repeats, spatial_err, abs(math.log(padded / b_opt)), spread)
    return score, padded, repeats


def select(
    profile_shapes: list,
    batch: int,
    height: int,
    width: int,
    context,
    prefer=(),
    *,
    allow_context_repeat: bool = True,
    img_tokens: int = None,
    ref_tokens: int = 0,
):
    fits = [
        (f, i)
        for i, s in enumerate(profile_shapes)
        if (
            f := fit(
                s, batch, height, width, context,
                allow_context_repeat=allow_context_repeat, img_tokens=img_tokens, ref_tokens=ref_tokens,
            )
        )
    ]
    if not fits:
        return None
    best = min(fits)
    # A profile of the engine already loaded wins unless the best needs less padding or fewer repeats: loading
    # another engine costs far more than running on a profile tuned for other sizes.
    preferred = [f for f in fits if f[1] in prefer]
    if preferred and min(preferred)[0][0][:2] <= best[0][0][:2]:
        best = min(preferred)
    (_, padded, repeats), index = best
    return index, padded, repeats


def covers_size(
    profile_shapes: list,
    height: int,
    width: int,
    batch: int = 1,
    *,
    img_tokens: int = None,
    ref_tokens: int = 0,
) -> bool:
    return any(
        fit(s, batch, height, width, None, img_tokens=img_tokens, ref_tokens=ref_tokens) is not None
        for s in profile_shapes
    )


def _p(w, h, batch=(1, 1, 1), tokens=(75, 300, 750)):  # a wide prompt-length range costs almost nothing
    return Profile(w if isinstance(w, tuple) else (w,) * 3, h if isinstance(h, tuple) else (h,) * 3, batch, tokens)


def _dit_presets(name: str, pw: int, ph: int, tokens: tuple) -> dict:
    return {
        f"512-1536 (every {name} resolution)": _p((512, 1024, 1536), (512, 1024, 1536), tokens=tokens),
        f"1024x1024 ({name})": _p(1024, 1024, tokens=tokens),
        f"{pw}x{ph} ({name})": _p(pw, ph, tokens=tokens),
        f"{ph}x{pw} ({name})": _p(ph, pw, tokens=tokens),
        f"512-2048 ({name} Hires. fix up to 2K)": _p((512, 1536, 2048), (512, 1536, 2048), tokens=tokens),
        f"512-1536, batch 1-4 ({name})": _p((512, 1024, 1536), (512, 1024, 1536), (1, 1, 4), tokens=tokens),
    }


def _all_dit_presets():
    from .dit import specs as dit_specs

    presets, defaults = {}, {}
    for s in dit_specs.all_specs():
        pw, ph = s.preset_portrait
        presets[s.kind] = _dit_presets(s.preset_name, pw, ph, s.preset_tokens)
        defaults[s.kind] = (f"512-1536 (every {s.preset_name} resolution)",)
    return presets, defaults


_DIT_PRESETS, _DIT_DEFAULTS = _all_dit_presets()

PRESETS = {
    "xl": {
        "320-1536 (every SDXL resolution, and half sizes)": _p((320, 1024, 1536), (320, 1024, 1536)),
        "1024x1024": _p(1024, 1024),
        "832x1216": _p(832, 1216),
        "1216x832": _p(1216, 832),
        "320-3072 (Hires. fix up to 2x of every SDXL resolution)": _p((320, 1536, 3072), (320, 1536, 3072)),
        "320-1536, batch 1-4": _p((320, 1024, 1536), (320, 1024, 1536), (1, 1, 4)),
    },
    "sd": {
        "256-768 (every SD 1.5 resolution, and half sizes)": _p((256, 512, 768), (256, 512, 768)),
        "512x512": _p(512, 512),
        "512x768": _p(512, 768),
        "768x512": _p(768, 512),
        "256-1536 (Hires. fix up to 2x of every SD 1.5 resolution)": _p((256, 1024, 1536), (256, 1024, 1536)),
        "256-768, batch 1-4": _p((256, 512, 768), (256, 512, 768), (1, 1, 4)),
    },
    **_DIT_PRESETS,
}
# The size ranges start at half the smallest base size: Euler Dy, Euler SMEA Dy, Euler Negative Dy and their CFG++
# versions call the UNet at half size in steps 0-3, and DPM++ 2S Ancestral CFG++ Intern in every step, and a call no
# profile takes sends the rest of the pass to PyTorch. That also covers the Hires. fix profile's own reason to start
# low: an upscaled portrait or landscape (640x1536 at 1.5x is 960x2304) only exceeds the base profile on one side.
DEFAULTS = {
    "xl": ("320-1536 (every SDXL resolution, and half sizes)", "320-3072 (Hires. fix up to 2x of every SDXL resolution)"),
    "sd": ("256-768 (every SD 1.5 resolution, and half sizes)", "256-1536 (Hires. fix up to 2x of every SD 1.5 resolution)"),
    **_DIT_DEFAULTS,
}


def _family(arch_or_adm) -> str:
    if hasattr(arch_or_adm, "kind"):
        if arch_or_adm.kind in PRESETS:
            return arch_or_adm.kind
        return "xl" if arch_or_adm.adm_channels else "sd"
    return "xl" if arch_or_adm else "sd"


def presets_for(arch_or_adm) -> dict:
    return PRESETS[_family(arch_or_adm)]


def default_profiles(arch_or_adm) -> list:
    family = _family(arch_or_adm)
    return [PRESETS[family][name] for name in DEFAULTS[family]]
