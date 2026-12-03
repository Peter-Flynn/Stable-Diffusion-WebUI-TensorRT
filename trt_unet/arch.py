import hashlib
import json
import weakref
from dataclasses import asdict, dataclass

import torch

from . import common, compat, dit_specs

_IGNORED_CONFIG = {"dtype", "device", "operations", "disable_unet_model_creation"}
# Left out of the architecture hash: quantized checkpoints share engines with FP16/BF16.
_IGNORED_WEIGHTS = (
    ".scale_weight", ".scale_input", ".weight_scale", ".weight_scale_2",
    ".comfy_quant", ".input_scale", ".pre_quant_scale", ".weight_s_rel", ".weight_s_channel", ".weight_codebook",
    ".weight_correction",
    ".weight_scale_inv", ".scale_weight_inv", ".weight_zero_point", ".zero_point", ".input_zero_point",
    ".weight_amax", ".input_amax",
    ".absmax", ".quant_map", ".nested_absmax", ".nested_quant_map", ".SCB", ".CB", ".weight_format",
    ".quant_state.bitsandbytes__nf4", ".quant_state.bitsandbytes__fp4",
)
NAMES = {
    "SD15": "SD 1.5",
    "SD20": "SD 2.x",
    "SDXL": "SDXL",
    "SDXLRefiner": "SDXL Refiner",
    "SSD1B": "SSD-1B",
    "Mugen": "Mugen",
    **{fam: lbl for s in dit_specs.all_specs() for fam, lbl in s.families.items()},
}
KINDS = ("unet",) + tuple(s.kind for s in dit_specs.all_specs())
_UNET_QUANT_PREFIXES = ("input_blocks.", "middle_block.", "output_blocks.")
_QUANT_PREFIXES = {s.kind: s.quant_prefixes for s in dit_specs.all_specs() if s.quant_prefixes}
# Uniform INT8 activations clip severely after unbounded / extreme-dynamic-range FFN activations.
_INT8_SKIP = {s.kind: s.int8_skip_substrings for s in dit_specs.all_specs() if s.int8_skip_substrings}
# Separate V projections stay FP8 inside NVFP4 engines (avoids TensorRT#4879 batched V-GEMM corruption on SM100/120).
_FP4_FP8_FALLBACK = {s.kind: s.fp4_fp8_fallback_suffixes for s in dit_specs.all_specs() if s.fp4_fp8_fallback_suffixes}
_cache = {}


@dataclass(frozen=True)
class Arch:
    id: str
    family: str
    in_channels: int
    context_dim: int
    adm_channels: int
    multiple: int
    kind: str = "unet"
    downscale: int = 8
    latent_ndim: int = 4
    has_guidance: bool = False
    context_extra: tuple = ()
    out_channels: int = 0

    @property
    def name(self) -> str:
        base = NAMES.get(self.family, self.family)
        if not self.is_dit:
            is_inpaint = (self.in_channels > self.out_channels) if self.out_channels > 0 else (self.in_channels > 4 and self.family != "Mugen")
            if is_inpaint:
                return f"{base} Inpaint"
        return base

    @property
    def label(self) -> str:
        return f"{self.name} ({self.id.rsplit('-', 1)[-1]})"

    @property
    def is_dit(self) -> bool:
        return self.kind != "unet"

    @property
    def supports_precision(self) -> bool:
        return self.is_dit or self.kind == "unet"

    @property
    def allow_context_repeat(self) -> bool:
        spec = dit_specs.spec_for(self.kind)
        return True if spec is None else spec.allow_context_repeat

    @property
    def quant_prefixes(self) -> tuple:
        spec = dit_specs.spec_for(self.kind)
        if spec is not None:
            return spec.quant_prefixes
        return _UNET_QUANT_PREFIXES if self.kind == "unet" else ()

    @property
    def int8_skip_substrings(self) -> tuple:
        spec = dit_specs.spec_for(self.kind)
        return spec.int8_skip_substrings if spec is not None else ()

    @property
    def fp4_fp8_fallback_suffixes(self) -> tuple:
        spec = dit_specs.spec_for(self.kind)
        return spec.fp4_fp8_fallback_suffixes if spec is not None else ()

    def spatial(self, shape) -> tuple:
        if len(shape) == 5:
            return int(shape[0]), int(shape[1]), int(shape[3]), int(shape[4])
        return int(shape[0]), int(shape[1]), int(shape[2]), int(shape[3])

    def latent_shape(self, batch: int, height: int, width: int, channels: int = None) -> tuple:
        c = self.in_channels if channels is None else int(channels)
        if self.latent_ndim == 5:
            return (int(batch), c, 1, int(height), int(width))
        return (int(batch), c, int(height), int(width))

    def to_dict(self) -> dict:
        d = asdict(self)
        if not self.has_guidance:
            del d["has_guidance"]
        if not self.context_extra:
            del d["context_extra"]
        else:
            d["context_extra"] = list(self.context_extra)
        if not self.out_channels:
            del d["out_channels"]
        # Keep legacy UNet metadata byte-identical to existing on-disk JSON files.
        if self.kind == "unet" and self.downscale == 8 and self.latent_ndim == 4:
            for k in ("kind", "downscale", "latent_ndim"):
                del d[k]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Arch":
        if not isinstance(d, dict):
            raise TypeError("arch must be a dict")
        id_, family = d["id"], d["family"]
        if not common.plain_name(id_) or not isinstance(family, str) or not family:
            raise ValueError("invalid arch id or family")
        ints = {}
        for k, lo in (("in_channels", 1), ("context_dim", 1), ("adm_channels", 0), ("multiple", 1)):
            v = d[k]
            if not common.is_int(v, lo):
                raise ValueError(f"invalid arch field {k}: {v!r}")
            ints[k] = v
        kind = d.get("kind", "unet")
        if kind not in KINDS:
            raise ValueError(f"invalid arch kind: {kind!r}")
        downscale = d.get("downscale", 8)
        if not common.is_int(downscale, 1):
            raise ValueError(f"invalid arch downscale: {downscale!r}")
        latent_ndim = d.get("latent_ndim", 4)
        if isinstance(latent_ndim, bool) or latent_ndim not in (4, 5):
            raise ValueError(f"invalid arch latent_ndim: {latent_ndim!r}")
        has_guidance = d.get("has_guidance", False)
        if not isinstance(has_guidance, bool):
            raise ValueError(f"invalid arch has_guidance: {has_guidance!r}")
        raw_ce = d.get("context_extra", ())
        if not isinstance(raw_ce, (list, tuple)) or any(not common.is_int(v, 1) for v in raw_ce):
            raise ValueError(f"invalid arch context_extra: {raw_ce!r}")
        out_ch = d.get("out_channels", 0)
        if not common.is_int(out_ch, 0):
            raise ValueError(f"invalid arch out_channels: {out_ch!r}")
        return cls(
            id=id_,
            family=family,
            kind=kind,
            downscale=downscale,
            latent_ndim=latent_ndim,
            has_guidance=has_guidance,
            context_extra=tuple(int(v) for v in raw_ce),
            out_channels=int(out_ch),
            **ints,
        )


def dit_head_dim(kind: str, module) -> int:
    spec = dit_specs.spec_for(kind)
    return spec.head_dim(module) if spec is not None and spec.head_dim is not None else 128


def loaded_model():
    from modules import sd_models

    sd_model = getattr(getattr(sd_models, "model_data", None), "sd_model", None)
    return sd_model if compat.is_loaded_sd_model(sd_model) else None


def unet_patcher(sd_model=None):
    sd_model = sd_model if sd_model is not None else loaded_model()
    return getattr(getattr(sd_model, "forge_objects", None), "unet", None)


def unet_config(patcher) -> dict:
    mc = compat.model_config(patcher)
    return {k: v for k, v in mc.unet_config.items() if k not in _IGNORED_CONFIG}


def _supported(module, patcher):
    mc = compat.model_config(patcher)
    if mc is None or not hasattr(mc, "unet_config"):
        return None
    mod_type = type(module)
    if getattr(mc, "nunchaku", False) or any(c.__name__ == "NunchakuModelMixin" for c in mod_type.__mro__):
        return None
    if callable(getattr(module, "modules", None)) and any(
        hasattr(m, "qweight") and not isinstance(getattr(m, "weight", None), torch.Tensor) for m in module.modules()
    ):
        return None
    ratio = getattr(getattr(mc, "latent_format", None), "spacial_downscale_ratio", None)
    if mod_type is compat.unet_class() and not getattr(module, "predict_codebook_ids", False):
        # Mugen uses an 8x 32-ch SDXL UNet paired with AutoencoderKLFlux2(mugen=True), even though
        # huggingface_guess.latent.SDXL_Flux2 inherits spacial_downscale_ratio=16 from Flux2.
        is_mugen = type(mc).__name__ == "Mugen" or type(getattr(mc, "latent_format", None)).__name__ == "SDXL_Flux2"
        if ratio not in (None, 8) and not is_mugen:
            return None
        config = unet_config(patcher)
        in_ch, ctx = config.get("in_channels"), config.get("context_dim")
        if (
            config.get("dims", 2) != 2
            or config.get("num_classes") not in (None, "sequential")
            or config.get("use_temporal_attention")
            or config.get("use_temporal_resblock")
            or not common.is_int(in_ch, 1)
            or not common.is_int(ctx, 1)
        ):
            return None
        adm = (config.get("adm_in_channels") or 0) if config.get("num_classes") == "sequential" else 0
        mult = 8 * 2 ** (len(config.get("channel_mult", (1, 2, 4, 4))) - 1)  # VAE 8x, then 2x per UNet downsampling
        spec = dict(in_channels=int(in_ch), context_dim=int(ctx), adm_channels=int(adm), multiple=mult)
        out_ch = config.get("out_channels")
        if common.is_int(out_ch, 1) and int(out_ch) != 4:
            spec["out_channels"] = int(out_ch)
        return config, spec

    config = None
    for spec in dit_specs.all_specs():
        cls = compat.dit_class(spec.kind)
        if cls is not None and mod_type is cls:
            if config is None:
                config = unet_config(patcher)
            found = spec.detect(module, config, ratio)
            if found is not None:
                return config, found

    return None


def detect(patcher=None):
    patcher = patcher if patcher is not None else unet_patcher()
    module = getattr(getattr(patcher, "model", None), "diffusion_model", None)
    if module is None:
        return None
    cached = _cache.get(id(module))
    if cached is not None and cached[0]() is module:
        return cached[1]
    arch = None
    found = _supported(module, patcher)
    if found is not None:
        config, spec = found
        backup = getattr(patcher, "backup", None) or {}
        shapes = []
        for k, v in compat.module_params(module).items():
            if k.endswith(_IGNORED_WEIGHTS):
                continue
            orig = backup.get("diffusion_model." + k)
            orig_w = getattr(orig, "weight", orig) if orig is not None else None
            shapes.append((k, list(compat.logical_shape(orig_w if orig_w is not None else v))))
        shapes.sort()
        family = type(compat.model_config(patcher)).__name__
        digest = hashlib.sha256(json.dumps([sorted((k, repr(v)) for k, v in config.items()), shapes]).encode()).hexdigest()
        arch = Arch(id=f"{family.lower()}-{digest[:10]}", family=family, **spec)
    _cache.clear()
    _cache[id(module)] = (weakref.ref(module), arch)
    return arch
