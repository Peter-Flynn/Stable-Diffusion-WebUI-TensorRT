# Working VRAM of a UNet call, measured from the architecture alone: reForge's UNet is built on the meta device
# (shapes, no memory), run once, and the bytes of all tensors alive at once are tracked. The peak per pixel per image
# is the same at every size, batch and prompt length, so one figure per architecture (per_pixel) serves for all. It
# peaks in the first up-path transformer's feed-forward at the highest-resolution attention level: FP16 SDXL 157.5
# bytes/pixel, SD 1.5 260. Attention counts as one op with no score matrix, as TensorRT fuses it.
import math
import os
import threading
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from ..common import gpu_sm, logger

# Measured on SDXL (1024x1472 at batch 1 and 2, 1536x2208): TensorRT's activation memory is 1.28x the figure, 1.31x with
# inputs and outputs, and up to 1.48x with what the sampler holds between calls. 1.40 x common.BUFFER (1.10) = 1.54.
CALL_FACTOR = 1.40
FALLBACK = 260  # bytes/pixel if measuring fails: the highest measured (SD 1.5), so errors lean towards PyTorch
PROBE = 64

# Bump when measure() or measure_dit() count differently so older cached figures are re-measured.
VERSION = 2

_figures = {}
_saved = None
_saved_path_cached = None
_lock = threading.Lock()


class _Alive(TorchDispatchMode):
    # Tracks bytes alive at once. An op output declared as aliasing its input (a view, an in-place op) shares that
    # input's memory block, which is freed when the last tensor using it is.
    def __init__(self):
        super().__init__()
        self.now = self.most = 0
        self.blocks = {}

    def _holds(self, t, block):
        block[1] += 1
        self.blocks[id(t)] = block
        weakref.finalize(t, self._gone, id(t), block)

    def _gone(self, key, block):
        if self.blocks.get(key) is block:
            del self.blocks[key]
        block[1] -= 1
        if not block[1]:
            self.now -= block[0]

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        returns = func._schema.returns
        given = next((a for a in args if isinstance(a, torch.Tensor)), None)
        for i, t in enumerate(out if isinstance(out, (tuple, list)) else (out,)):
            if not isinstance(t, torch.Tensor) or t is given:
                continue
            declared = returns[min(i, len(returns) - 1)] if returns else None
            if declared is not None and declared.alias_info is not None:
                block = self.blocks.get(id(given)) if given is not None else None
                if block is not None:
                    self._holds(t, block)
                continue
            block = [t.numel() * t.element_size(), 0]
            self.now += block[0]
            self.most = max(self.most, self.now)
            self._holds(t, block)
        return out


def _attention(q, k, v, heads, *args, **kwargs):  # stand-in: just the output's memory, like TensorRT's fused attention
    if kwargs.get("skip_reshape") and not kwargs.get("skip_output_reshape"):
        b, h, l, d = q.shape
        return torch.empty((b, l, h * d), dtype=q.dtype, device=q.device)
    return torch.empty(q.shape, dtype=q.dtype, device=q.device)


def _fused_act(x: torch.Tensor, *args, **kwargs):
    out_dtype = kwargs.get("out_dtype")
    if out_dtype is None:
        out_dtype = next((a for a in args if isinstance(a, torch.dtype)), x.dtype)
    return torch.empty(x.shape, dtype=out_dtype, device=x.device)


def measure(config: dict, in_channels: int, context_dim: int, adm_channels: int, dtype=torch.float16) -> float:
    from .. import compat

    side = PROBE
    unet = compat.fresh_unet(config, "meta", dtype)
    feed = [
        torch.empty(1, in_channels, side, side, dtype=dtype, device="meta"),
        torch.empty(1, dtype=dtype, device="meta"),
        torch.empty(1, 77, context_dim, dtype=dtype, device="meta"),
    ]
    y = torch.empty(1, adm_channels, dtype=dtype, device="meta") if adm_channels else None
    alive = _Alive()
    with compat.patch_attention(_attention), torch.no_grad(), alive:
        unet(*feed, y=y)
    return alive.most / (side * 8 * side * 8)


def measure_dit(arch, config: dict, dtype=torch.bfloat16) -> float:
    from .. import compat
    from ..dit import models as dit_models, specs as dit_specs

    spec = dit_specs.spec_for(arch.kind)
    if spec is None:
        raise ValueError(f"Unsupported DiT kind {arch.kind!r}")
    model = compat.fresh_dit(arch.kind, config, "meta", dtype)
    side = 512 // arch.downscale
    _, inputs, _ = spec.trace_inputs(arch, model, dtype, "meta", side=side)
    alive = _Alive()
    # Myelin fuses FP32-upcast FFN activations (_situ_fp32, _swiglu) into single kernels without intermediate buffers;
    # standing them in as output-only ops prevents >4x false VRAM overestimates on wide-FFN DiTs (MOSS: 4.1 -> ~1.4 GiB).
    swaps = (("_situ_fp32", dit_models._situ_fp32), ("_swiglu", dit_models._swiglu))
    for name, orig in swaps:
        setattr(dit_models, name, lambda x, *a, _o=orig, **kw: _fused_act(x, *a, **kw) if x.device.type == "meta" else _o(x, *a, **kw))
    try:
        with torch.no_grad(), alive:
            spec.trace_forward(model, *inputs, attn_fn=_attention)
    finally:
        for name, orig in swaps:
            setattr(dit_models, name, orig)
    return alive.most / (512 * 512)


def _valid_figure(val) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val > 0.0


def _saved_path():
    try:
        from .. import store

        return os.path.join(store.root(), "working.json")
    except Exception:
        return None


def _default_prec(arch) -> str:
    from ..build import quant

    return (quant.BF16 if gpu_sm() >= (8, 0) else quant.FP16) if getattr(arch, "is_dit", False) else quant.FP16


def _disk_key(arch, dt=None):
    try:
        from .. import compat, store
        from ..build import quant
        from ..dit import specs as dit_specs

        is_dit = bool(getattr(arch, "is_dit", False))
        if dt is None:
            dt = quant.compute_dtype(_default_prec(arch), arch=arch)
        host = "neo" if compat.is_neo() else "reforge"
        if is_dit:
            spec = dit_specs.spec_for(arch.kind)
            sk = int(bool(spec is not None and spec.skip_blocks))
            return f"{arch.id}|{dt}|g{store.ENGINE_VERSION}|s{sk}|{host}|torch {torch.__version__}"
        return f"{arch.id}|{dt}|g{store.ENGINE_VERSION}|{host}|torch {torch.__version__}"
    except Exception:
        return None


def _parse_saved(path: str) -> dict:
    from .. import common

    out = {}
    try:
        data = common.read_json(path)
        if not isinstance(data, dict) or not common.is_int(data.get("version")) or data["version"] != VERSION:
            return out
        figs = data.get("figures")
        if isinstance(figs, dict):
            for k, v in figs.items():
                if isinstance(k, str) and _valid_figure(v):
                    out[k] = float(v)
    except Exception:
        pass
    return out


def _read_saved() -> dict:
    global _saved, _saved_path_cached
    path = _saved_path()
    if path is None:
        return {}
    if _saved is None or _saved_path_cached != path:
        _saved = _parse_saved(path)
        _saved_path_cached = path
    return _saved


def _save(disk_key: str, figure: float):
    global _saved, _saved_path_cached
    if not disk_key or not _valid_figure(figure):
        return
    path = _saved_path()
    if path is None:
        return
    try:
        from .. import common

        merged = _parse_saved(path)
        merged[disk_key] = float(figure)
        common.write_json(path, {"version": VERSION, "figures": merged})
        _saved = merged
        _saved_path_cached = path
    except Exception as e:
        logger.debug(f"Couldn't save the working VRAM figures: {e}")


def per_pixel(arch, patcher, precision: str = None) -> float:
    from ..build import quant

    is_dit = bool(getattr(arch, "is_dit", False))
    prec = precision or _default_prec(arch)
    dt = quant.compute_dtype(prec, arch=arch)
    key = (arch.id, str(dt))
    with _lock:
        if key not in _figures:
            from ..arch import unet_config

            disk_key = _disk_key(arch, dt)
            cached = _read_saved().get(disk_key) if disk_key else None
            if cached is not None:
                _figures[key] = cached
                logger.debug(f"A {arch.name} call takes {cached:.1f} bytes of VRAM per pixel of each image (cached).")
                return cached
            try:
                if is_dit:
                    fig = measure_dit(arch, unet_config(patcher), dtype=dt)
                else:
                    fig = measure(unet_config(patcher), arch.in_channels, arch.context_dim, arch.adm_channels, dtype=dt)
                if not _valid_figure(fig):
                    raise ValueError(f"Invalid working VRAM measurement: {fig!r}")
                _figures[key] = float(fig)
                logger.debug(f"A {arch.name} call takes {fig:.1f} bytes of VRAM per pixel of each image.")
            except Exception as e:
                _figures[key] = FALLBACK
                logger.warning(
                    f"Couldn't work out how much VRAM a {arch.name} call takes ({type(e).__name__}: {e}), so it's assumed to be "
                    f"{FALLBACK} bytes per pixel, the most of any known architecture. Some passes that would fit may run on PyTorch."
                )
            else:
                _save(disk_key, _figures[key])
        return _figures[key]


def call_bytes(arch, patcher, batch: int, width: int, height: int, precision: str = None) -> int:
    return int(batch * width * height * per_pixel(arch, patcher, precision=precision) * CALL_FACTOR)
