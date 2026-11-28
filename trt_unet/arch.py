import hashlib
import json
import weakref
from dataclasses import asdict, dataclass

from . import common, compat

_IGNORED_CONFIG = {"dtype", "device", "operations", "disable_unet_model_creation"}
# Left out of the architecture hash: quantized checkpoints share engines with FP16/BF16.
_IGNORED_WEIGHTS = (
    ".scale_weight", ".scale_input", ".weight_scale", ".weight_scale_2",
    ".comfy_quant", ".input_scale", ".pre_quant_scale", ".weight_s_rel", ".weight_s_channel", ".weight_codebook",
    ".weight_correction",
)
NAMES = {
    "SD15": "SD 1.5",
    "SD20": "SD 2.x",
    "SDXL": "SDXL",
    "SDXLRefiner": "SDXL Refiner",
    "SSD1B": "SSD-1B",
    "Anima": "Anima",
    "MOSSImage": "MOSS-Image",
}
KINDS = ("unet", "anima", "moss_image")
_QUANT_PREFIXES = {"anima": ("blocks.",), "moss_image": ("layers.", "text_embedder.blocks.")}
# Uniform INT8 activations clip severely after unbounded / extreme-dynamic-range FFN activations.
_INT8_SKIP = {"anima": ("mlp.layer2",), "moss_image": ("ffn_down",)}
# Separate V projections stay FP8 inside NVFP4 engines (avoids TensorRT#4879 batched V-GEMM corruption on SM100/120).
_FP4_FP8_FALLBACK = {"anima": (".v_proj.weight",), "moss_image": (".proj.v.weight",)}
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

    @property
    def name(self) -> str:
        return NAMES.get(self.family, self.family)

    @property
    def label(self) -> str:
        return f"{self.name} ({self.id.rsplit('-', 1)[-1]})"

    @property
    def is_dit(self) -> bool:
        return self.kind != "unet"

    @property
    def allow_context_repeat(self) -> bool:
        # MOSS-Image applies RoPE directly to text tokens, so tiling context changes positional attention.
        return self.kind != "moss_image"

    @property
    def quant_prefixes(self) -> tuple:
        return _QUANT_PREFIXES.get(self.kind, ())

    @property
    def int8_skip_substrings(self) -> tuple:
        return _INT8_SKIP.get(self.kind, ())

    @property
    def fp4_fp8_fallback_suffixes(self) -> tuple:
        return _FP4_FP8_FALLBACK.get(self.kind, ())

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
        return cls(id=id_, family=family, kind=kind, downscale=downscale, latent_ndim=latent_ndim, **ints)


def dit_head_dim(kind: str, module) -> int:
    if module is not None:
        if kind == "anima" and getattr(module, "blocks", None):
            return int(getattr(getattr(module.blocks[0], "self_attn", None), "head_dim", 128))
        if kind == "moss_image" and getattr(module, "layers", None):
            w = getattr(getattr(module.layers[0], "q_norm", None), "weight", None)
            if w is not None:
                return int(w.shape[0])
    return 128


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


def _moss_context_dim(module, config: dict):
    text_proj = getattr(getattr(module, "text_embedder", None), "proj", None)
    if text_proj is not None:
        in_f = getattr(text_proj, "in_features", None)
        if common.is_int(in_f, 1):
            return in_f
        w = getattr(text_proj, "weight", None)
        if w is not None and len(w.shape) >= 2:
            return int(w.shape[1])
    return config.get("text_dim", 4096)


def _supported(module, patcher):
    mc = compat.model_config(patcher)
    if mc is None or not hasattr(mc, "unet_config"):
        return None
    mod_type = type(module)
    ratio = getattr(getattr(mc, "latent_format", None), "spacial_downscale_ratio", None)
    if mod_type is compat.unet_class() and not getattr(module, "predict_codebook_ids", False):
        if ratio not in (None, 8):  # reject 16x UNets like Mugen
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
        return config, dict(in_channels=int(in_ch), context_dim=int(ctx), adm_channels=int(adm), multiple=mult)

    anima_cls = compat.anima_class()
    if anima_cls is not None and mod_type is anima_cls:
        if ratio not in (None, 8):
            return None
        config = unet_config(patcher)
        in_ch = getattr(module, "in_channels", config.get("in_channels"))
        out_ch = getattr(module, "out_channels", config.get("out_channels"))
        ctx = config.get("crossattn_emb_channels", 1024)
        patch_s = getattr(module, "patch_spatial", config.get("patch_spatial", 2))
        patch_t = getattr(module, "patch_temporal", config.get("patch_temporal", 1))
        if not (common.is_int(in_ch, 1) and common.is_int(out_ch, 1) and common.is_int(ctx, 1) and patch_s == 2 and patch_t == 1 and getattr(module, "blocks", None)):
            return None
        return config, dict(in_channels=int(in_ch), context_dim=int(ctx), adm_channels=0, multiple=8 * int(patch_s), kind="anima", downscale=8, latent_ndim=5)

    moss_cls = compat.moss_class()
    if moss_cls is not None and mod_type is moss_cls:
        if ratio not in (None, 16):
            return None
        config = unet_config(patcher)
        in_ch = getattr(module, "latent_channels", config.get("latent_channels", 128))
        ctx = _moss_context_dim(module, config)
        if not (common.is_int(in_ch, 1) and common.is_int(ctx, 1) and getattr(module, "layers", None)):
            return None
        return config, dict(in_channels=int(in_ch), context_dim=int(ctx), adm_channels=0, multiple=16, kind="moss_image", downscale=16, latent_ndim=4)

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
        shapes = sorted((k, list(v.shape)) for k, v in compat.module_params(module).items() if not k.endswith(_IGNORED_WEIGHTS))
        family = type(compat.model_config(patcher)).__name__
        digest = hashlib.sha256(json.dumps([sorted((k, repr(v)) for k, v in config.items()), shapes]).encode()).hexdigest()
        arch = Arch(id=f"{family.lower()}-{digest[:10]}", family=family, **spec)
    _cache.clear()
    _cache[id(module)] = (weakref.ref(module), arch)
    return arch
