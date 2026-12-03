# Compatibility layer between reForge (ldm_patched + modules_forge.forge_sampler) and Forge Neo
# (Haoming02/sd-webui-forge-classic `neo` branch: backend.*). Every module in trt_unet talks to the host WebUI
# through these helpers so both forks share one code path with zero reForge regressions.
import contextlib
import copy
import dataclasses
import importlib
import importlib.util
import math
import sys

import torch

_is_neo = None
_mm = None
_MISSING = object()


def _import_attr(*specs, default=_MISSING):
    for mod_name, attr in specs:
        try:
            mod = importlib.import_module(mod_name)
            if attr is None:
                return mod
            if hasattr(mod, attr):
                return getattr(mod, attr)
        except ImportError:
            continue
    if default is not _MISSING:
        return default
    raise ImportError(f"Could not import any of {[m for m, _ in specs]}")


def is_neo() -> bool:
    global _is_neo
    if _is_neo is None:
        if "ldm_patched.modules.model_management" in sys.modules:
            _is_neo = False
        elif "backend.memory_management" in sys.modules:
            _is_neo = True
        else:
            has_ldm = importlib.util.find_spec("ldm_patched") is not None
            has_backend = importlib.util.find_spec("backend") is not None
            _is_neo = has_backend and not has_ldm
    return _is_neo


def mm():
    global _mm
    if _mm is None:
        _mm = _import_attr(("ldm_patched.modules.model_management", None), ("backend.memory_management", None))
    return _mm


def setup_logger(logger):
    # Forge Neo sets the root logger to ERROR; backend.logging.setup_logger keeps INFO/WARNING visible.
    if is_neo():
        with contextlib.suppress(Exception):
            from backend.logging import setup_logger as neo_setup

            neo_setup(logger)


def device(mm_mod=None) -> torch.device:
    # Worker threads default torch.cuda.current_device() to 0; read the main-thread selected GPU first.
    try:
        m = mm_mod if mm_mod is not None else mm()
        dev = getattr(m, "current_device", None)
        if dev is None and is_neo():
            with contextlib.suppress(Exception):
                from modules import devices

                dev = getattr(devices, "device", None)
        dev = torch.device(dev if dev is not None else m.get_torch_device())
        return torch.device("cuda", torch.cuda.current_device()) if dev.type == "cuda" and dev.index is None else dev
    except Exception:
        return torch.device("cuda", torch.cuda.current_device())


def is_loaded_sd_model(sd_model) -> bool:
    # Forge Neo initializes sd_model to FakeInitialModel() before any checkpoint is loaded.
    return sd_model is not None and hasattr(sd_model, "forge_objects") and hasattr(sd_model, "sd_checkpoint_info")


def model_config(patcher):
    model = getattr(patcher, "model", None)
    if model is None:
        return None
    cfg = getattr(model, "model_config", None)
    return cfg if cfg is not None else getattr(model, "config", None)


def model_sampling(model):
    sampling = getattr(model, "model_sampling", None)
    return sampling if sampling is not None else getattr(model, "predictor", None)


def unet_class():
    return _import_attr(
        ("ldm_patched.ldm.modules.diffusionmodules.openaimodel", "UNetModel"),
        ("backend.nn.unet", "IntegratedUNet2DConditionModel"),
    )


def dit_class(kind: str):
    from . import dit_specs

    spec = dit_specs.spec_for(kind)
    return _import_attr(spec.cls_path, default=None) if spec is not None else None


def anima_class():
    return dit_class("anima")


def moss_class():
    return dit_class("moss_image")


def materialize_shared(model: torch.nn.Module, device) -> torch.nn.Module:
    # Aliases all floating-point parameters of each dtype onto one compact GPU/CPU slab with distinct
    # 16-element-aligned offsets so TorchScript ONNX export keeps every weight input distinct in <150 MiB VRAM.
    dev = torch.device(device)
    if dev.type == "meta":
        return model.eval()
    is_cuda = dev.type == "cuda"
    stride = 16
    fp_by_dt = {}
    seen_fp = set()
    for mod in model.modules():
        for t in mod._parameters.values():
            if t is None or id(t) in seen_fp or not t.is_floating_point() or t.numel() == 0:
                continue
            seen_fp.add(id(t))
            dt = t.dtype
            info = fp_by_dt.get(dt)
            if info is None:
                fp_by_dt[dt] = [t.numel(), 1]
            else:
                if t.numel() > info[0]:
                    info[0] = t.numel()
                info[1] += 1
    slabs = {}
    for dt, (max_n, count) in fp_by_dt.items():
        total = max_n + count * stride
        slab = torch.empty(total, dtype=dt, device=dev)
        if is_cuda:
            slab.normal_(0.0, 0.02)
        else:
            # Fast distinct finite values without slow CPU RNG across millions of elements (4099 is coprime to stride=16).
            pattern = torch.linspace(-0.02, 0.02, min(total, 4099), dtype=torch.float32)
            pattern = torch.where(pattern.abs() < 1e-4, torch.full_like(pattern, 0.01), pattern).to(dt)
            reps = (total + pattern.numel() - 1) // pattern.numel()
            slab.copy_(pattern.repeat(reps)[:total])
        slabs[dt] = [slab, 0]
    mapped = {}
    for mod in model.modules():
        for kind, store in (("param", mod._parameters), ("buf", mod._buffers)):
            for name, t in list(store.items()):
                if t is None:
                    continue
                tid = id(t)
                if tid in mapped:
                    store[name] = mapped[tid]
                    continue
                if kind == "param" and t.is_floating_point() and t.numel() > 0:
                    slab, idx = slabs[t.dtype]
                    slabs[t.dtype][1] = idx + 1
                    off = idx * stride
                    view = slab[off : off + t.numel()].view(t.shape)
                    val = torch.nn.Parameter(view, requires_grad=False)
                elif t.device.type == "meta":
                    raw = (torch.ones if (kind == "buf" and "var" in name) else torch.zeros)(t.shape, dtype=t.dtype, device=dev)
                    val = torch.nn.Parameter(raw, requires_grad=False) if kind == "param" else raw
                else:
                    raw = t.to(device=dev)
                    val = torch.nn.Parameter(raw, requires_grad=False) if kind == "param" else raw
                mapped[tid] = val
                store[name] = val
    model._trt_shared_slabs = tuple(v[0] for v in slabs.values())
    return model.eval()


def _build_meta(cls, cfg: dict, device, dtype, *, shared: bool = False):
    with torch.device("meta"):
        model = cls(**cfg)
    model = model.to(dtype=dtype)
    if torch.device(device).type != "meta":
        if shared:
            return materialize_shared(model, device)
        model = model.to_empty(device=device)
    return model.eval()


def fresh_unet(config: dict, device, dtype=torch.float16, *, shared: bool = False):
    try:
        import ldm_patched.modules.ops as ops
        from ldm_patched.ldm.modules.diffusionmodules.openaimodel import UNetModel

        if shared and torch.device(device).type != "meta":
            try:
                m = UNetModel(**config, dtype=dtype, device="meta", operations=ops.disable_weight_init)
                return materialize_shared(m, device)
            except Exception:
                pass
        return UNetModel(**config, dtype=dtype, device=device, operations=ops.disable_weight_init).eval()
    except ImportError:
        from backend.nn.unet import IntegratedUNet2DConditionModel

        return _build_meta(IntegratedUNet2DConditionModel, config, device, dtype, shared=shared)


_FRESH_DIT_SKIP = frozenset({"image_model", "allow_fp16", "nunchaku"})


def fresh_dit(kind: str, config: dict, device, dtype=torch.bfloat16, *, shared: bool = False):
    import inspect

    model_cls = dit_class(kind)
    if model_cls is None:
        from . import dit_specs

        if dit_specs.spec_for(kind) is None:
            raise ValueError(f"Unsupported DiT kind {kind!r}")
        raise RuntimeError(f"Could not import Forge Neo's {kind} model class")
    cfg = {k: v for k, v in config.items() if k not in _FRESH_DIT_SKIP}
    try:
        params = inspect.signature(model_cls.__init__).parameters
        if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            cfg = {k: v for k, v in cfg.items() if k in params}
    except (TypeError, ValueError):
        pass
    return _build_meta(model_cls, cfg, device, dtype, shared=shared)


def timestep_embedding(timesteps, dim, repeat_only: bool = False):
    fn = _import_attr(
        ("ldm_patched.ldm.modules.diffusionmodules.util", "timestep_embedding"),
        ("backend.nn.unet", "timestep_embedding"),
    )
    return fn(timesteps, dim, repeat_only=repeat_only)


def forward_block(module, h, emb, context, options, output_shape=None):
    if not isinstance(module, torch.nn.Module):
        return module(h, emb, context, options, output_shape)
    fn = _import_attr(("ldm_patched.ldm.modules.diffusionmodules.openaimodel", "forward_timestep_embed"), default=None)
    return fn(module, h, emb, context, options, output_shape) if fn is not None else module(h, emb, context, options, output_shape)


@contextlib.contextmanager
def patch_attention(fn):
    try:
        import ldm_patched.ldm.modules.attention as attention

        swaps = [(attention, name, fn) for name in ("optimized_attention", "optimized_attention_masked")]
    except ImportError:
        import backend.attention as attention
        import backend.nn.unet as neo_unet
        from . import dit_specs

        # Forge Neo modules bind `from backend.attention import attention_function` at import time, so patch each.
        swaps = [(attention, "attention_function", fn), (neo_unet, "attention_function", fn)]
        for mod_name in dict.fromkeys(s.cls_path[0] for s in dit_specs.all_specs()):
            mod = sys.modules.get(mod_name)
            if mod is None:
                with contextlib.suppress(ImportError):
                    mod = importlib.import_module(mod_name)
            if mod is not None and hasattr(mod, "attention_function"):
                swaps.append((mod, "attention_function", fn))
    originals = [(owner, name, getattr(owner, name)) for owner, name, _ in swaps]
    for owner, name, replacement in swaps:
        setattr(owner, name, replacement)
    try:
        yield
    finally:
        for owner, name, orig in originals:
            setattr(owner, name, orig)


def vae_class():
    return _import_attr(("ldm_patched.modules.sd", "VAE"), ("backend.patcher.vae", "VAE"))


def sampling_module():
    return _import_attr(("modules_forge.forge_sampler", None), ("backend.sampling.sampling_function", None))


def fresh_vae(cfg: dict, device, dtype, encoding: bool = False, *, shared: bool = False):
    cls_name = "Encoder" if encoding else "Decoder"
    try:
        import ldm_patched.modules.ops as ops
        from ldm_patched.ldm.modules.diffusionmodules import model as vae_mod

        cls, conv_cls = getattr(vae_mod, cls_name), ops.disable_weight_init.Conv2d
    except ImportError:
        from backend.nn import vae as vae_mod

        cls, conv_cls = getattr(vae_mod, cls_name), torch.nn.Conv2d

    def _construct():
        module = torch.nn.Module()
        common_kw = dict(ch=cfg["ch"], ch_mult=cfg["ch_mult"], num_res_blocks=cfg["num_res_blocks"], attn_resolutions=[], resolution=256, dropout=0.0)
        if encoding:
            module.encoder = cls(out_ch=cfg["in_channels"], in_channels=cfg["in_channels"], z_channels=cfg["out_channels"], double_z=False, **common_kw)
            if cfg["quant_conv"]:
                module.quant_conv = conv_cls(cfg["out_channels"], cfg["moments"], 1)
        else:
            module.decoder = cls(out_ch=cfg["out_ch"], in_channels=3, z_channels=cfg["z_channels"], **common_kw)
            if cfg["post_quant_conv"]:
                module.post_quant_conv = conv_cls(cfg["latent_channels"], cfg["z_channels"], 1)
        for name, m in module.named_modules():
            if name in cfg["padding"]:
                m.padding_mode = cfg["padding"][name]
        return module

    if shared and torch.device(device).type != "meta":
        try:
            with torch.device("meta"):
                module = _construct()
            return materialize_shared(module.to(dtype=dtype), device)
        except Exception:
            pass
    return _construct().to(device=device, dtype=dtype).eval()


def module_params(module) -> dict:
    # Overlay named_parameters() so QuantizedTensor / ParameterGGUF wrappers keep their metadata and logical shapes.
    return {**module.state_dict(keep_vars=True), **dict(module.named_parameters())}


def vae_nonlinearity_module():
    for name in ("ldm_patched.ldm.modules.diffusionmodules.model", "backend.nn.vae"):
        with contextlib.suppress(ImportError):
            mod = importlib.import_module(name)
            if callable(getattr(mod, "nonlinearity", None)):
                return mod
    return None


def vae_attention(fsm, encoding: bool = False):
    sub = getattr(fsm, "encoder" if encoding else "decoder", None)
    attn = getattr(getattr(sub, "mid", None), "attn_1", None)
    fn = getattr(attn, "optimized_attention", None)
    if callable(fn):
        return fn
    neo_fn = _import_attr(("backend.attention", "attention_function_vae"), default=None)
    if neo_fn is not None:
        return neo_fn

    def _sdpa_vae(q, k, v):
        b, c, h, w = q.shape
        qf, kf, vf = (t.reshape(b, 1, c, h * w).transpose(2, 3).contiguous() for t in (q, k, v))
        return torch.nn.functional.scaled_dot_product_attention(qf, kf, vf).transpose(2, 3).reshape(b, c, h, w)

    return _sdpa_vae


def vae_regularize(fsm, moments: torch.Tensor) -> torch.Tensor:
    reg = getattr(fsm, "regularization", None)
    if callable(reg):
        return reg(moments.float())[0]
    from backend.nn.vae import DiagonalGaussianDistribution

    return DiagonalGaussianDistribution(moments.float()).sample()


def _call_opt(obj, attr: str, x: torch.Tensor) -> torch.Tensor:
    fn = getattr(obj, attr, None)
    return fn(x) if callable(fn) else x


def _is_flux2_fsm(fsm) -> bool:
    bn = getattr(fsm, "bn", None)
    return (
        fsm is not None
        and type(fsm).__name__ == "AutoencoderKLFlux2"
        and isinstance(bn, torch.nn.BatchNorm2d)
        and list(getattr(fsm, "ps", ()) or ()) == [2, 2]
        and bn.running_mean is not None
        and bn.running_var is not None
    )


def vae_to_latent(vae, samples: torch.Tensor) -> torch.Tensor:
    z = _call_opt(vae, "_to_vae_latent", samples)
    fsm = getattr(vae, "first_stage_model", None)
    if _is_flux2_fsm(fsm) and z.ndim == 4:
        z = fsm.preprocess_decode(z)
        mean = fsm.bn.running_mean
        if z.shape[1] == mean.shape[0] and z.shape[1] % 4 == 0:
            eps = float(getattr(fsm, "bn_eps", 1e-4))
            m = mean.to(device=z.device, dtype=z.dtype).view(1, -1, 1, 1)
            s = torch.sqrt(fsm.bn.running_var.to(device=z.device, dtype=z.dtype).view(1, -1, 1, 1) + eps)
            z = torch.addcmul(m, z, s)
            b, c4, h, w = z.shape
            z = z.reshape(b, c4 // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c4 // 4, h * 2, w * 2)
    return z


def vae_from_latent(vae, latents: torch.Tensor) -> torch.Tensor:
    z = _call_opt(vae, "_from_vae_latent", latents)
    fsm = getattr(vae, "first_stage_model", None)
    if _is_flux2_fsm(fsm) and z.ndim == 4 and z.shape[2] % 2 == 0 and z.shape[3] % 2 == 0:
        b, c, h, w = z.shape
        z = z.reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h // 2, w // 2)
        mean = fsm.bn.running_mean.to(device=z.device, dtype=z.dtype)
        var = fsm.bn.running_var.to(device=z.device, dtype=z.dtype)
        z = torch.nn.functional.batch_norm(
            z,
            mean,
            var,
            training=False,
            momentum=float(getattr(fsm, "bn_momentum", 0.1)),
            eps=float(getattr(fsm, "bn_eps", 1e-4)),
        )
        z = fsm.postprocess_encode(z)
    return z


def vae_crop_pixels(vae, pixels: torch.Tensor) -> torch.Tensor:
    return _call_opt(vae, "vae_encode_crop_pixels", pixels)


def vae_in_fp32(mm_mod) -> bool:
    args = getattr(mm_mod, "args", None)
    return bool(getattr(args, "vae_in_fp32", False) or getattr(args, "fp32_vae", False))


def pin_shared_memory(mm_mod) -> bool:
    return bool(getattr(mm_mod, "PIN_SHARED_MEMORY", False)) or getattr(mm_mod, "MAX_PINNED_MEMORY", 0) > 0


def merge_weight(patches, weight: torch.Tensor, key: str, original_weights=None) -> torch.Tensor:
    try:
        from ldm_patched.modules.lora import calculate_weight

        if original_weights is not None:
            return calculate_weight(patches, weight, key, original_weights=original_weights)
        return calculate_weight(patches, weight, key)
    except ImportError:
        from backend.patcher.lora import merge_lora_to_weight

        return merge_lora_to_weight(patches, weight, key, computation_dtype=torch.float32)


def is_online_lora_patch(obj) -> bool:
    return type(obj).__name__ == "OnlineLoRAPatch" and isinstance(getattr(obj, "patch", None), list)


_lora_control_cls = None
_lora_control_scan = None


def _lora_control_mapping() -> dict:
    if _lora_control_cls is not None:
        mapping = getattr(_lora_control_cls, "mapping", None)
        return mapping if isinstance(mapping, dict) else {}
    merged = {}
    try:
        from modules import script_callbacks

        cbs = (getattr(script_callbacks, "callback_map", None) or {}).get("callbacks_cfg_denoiser") or ()
        for cb in cbs:
            owner = getattr(getattr(cb, "callback", None), "__self__", None)
            if isinstance(owner, type) and owner.__name__ == "LoRAControl":
                m = getattr(owner, "mapping", None)
                if isinstance(m, dict) and m:
                    merged.update(m)
    except Exception:
        pass
    if not merged:
        try:
            from modules import scripts

            for item in getattr(scripts, "scripts_data", None) or ():
                cand = getattr(item, "script_class", None)
                if cand is not None and cand.__name__ == "LoRAControl":
                    m = getattr(cand, "mapping", None)
                    if isinstance(m, dict) and m:
                        merged.update(m)
        except Exception:
            pass
    return merged


def _eval_lora_schedule(schedule, t: float):
    if not schedule:
        return None
    if schedule[-1][1] <= t:
        return float(schedule[-1][0])
    for i in range(len(schedule) - 1):
        w1, t1 = schedule[i]
        w2, t2 = schedule[i + 1]
        if t1 <= t < t2:
            if t2 == t1:
                return float(w2)
            return float(w1 + (w2 - w1) * ((t - t1) / (t2 - t1)))
    return None


def scheduled_lora_matches(patcher=None) -> dict:
    mapping = _lora_control_mapping()
    if not mapping:
        return {}
    if patcher is None:
        return dict(mapping)
    names = {
        getattr(w, "name", None)
        for k, v in (getattr(patcher, "weight_wrapper_patches", None) or {}).items()
        if k.startswith("diffusion_model.") and v
        for w in v
        if is_online_lora_patch(w)
    }
    return {n: sched for n, sched in mapping.items() if n in names}


def scheduled_lora_transitions(patcher, steps: int = None) -> tuple:
    matches = scheduled_lora_matches(patcher)
    if not matches:
        return False, 0
    names = sorted(matches)
    if steps is None or steps <= 0:
        for sched in matches.values():
            for i in range(len(sched) - 1):
                w1, t1 = sched[i]
                w2, t2 = sched[i + 1]
                if abs(float(w2) - float(w1)) > 1e-6 and (float(t2) - float(t1)) >= 0.05:
                    return True, 999
        eval_steps = 20
    else:
        eval_steps = int(steps)
    prev = None
    transitions = 0
    for s in range(eval_steps):
        t = s / float(eval_steps)
        cur = tuple(_eval_lora_schedule(matches[n], t) for n in names)
        if prev is not None and any(a is not None and b is not None and abs(a - b) > 1e-6 for a, b in zip(prev, cur)):
            transitions += 1
        prev = tuple(c if c is not None else (p if prev is not None else None) for c, p in zip(cur, prev or (None,) * len(cur)))
    return True, transitions


def scheduled_lora_handles(patcher) -> list:
    matches = scheduled_lora_matches(patcher)
    if not matches:
        return []
    handles, seen = [], set()
    for k, ws in (getattr(patcher, "weight_wrapper_patches", None) or {}).items():
        if not k.startswith("diffusion_model.") or not ws:
            continue
        for w in ws:
            if is_online_lora_patch(w) and getattr(w, "name", None) in matches and w.patch:
                entry = w.patch[0]
                if isinstance(entry, (list, tuple)) and len(entry) >= 1 and id(entry) not in seen:
                    seen.add(id(entry))
                    handles.append(entry)
    return handles


def apply_scheduled_lora_step0(patcher, t: float = 0.0) -> bool:
    matches = scheduled_lora_matches(patcher)
    if not matches:
        return False
    w0_by_name = {n: _eval_lora_schedule(sched, t) for n, sched in matches.items()}
    changed = False
    for k, ws in (getattr(patcher, "weight_wrapper_patches", None) or {}).items():
        if not k.startswith("diffusion_model.") or not ws:
            continue
        for w in ws:
            name = getattr(w, "name", None)
            if is_online_lora_patch(w) and name in w0_by_name and w0_by_name[name] is not None and w.patch:
                entry = w.patch[0]
                if isinstance(entry, list) and len(entry) >= 1 and entry[0] != w0_by_name[name]:
                    entry[0] = w0_by_name[name]
                    changed = True
    return changed


def has_scheduled_lora(patcher=None) -> bool:
    return bool(scheduled_lora_matches(patcher))


def scheduled_lora_cost(patcher) -> tuple:
    """Returns (n_patched_tensors, total_patched_bytes) touched by scheduled LoRAs on diffusion_model."""
    matches = scheduled_lora_matches(patcher)
    if not matches:
        return 0, 0
    dm = getattr(getattr(patcher, "model", None), "diffusion_model", None)
    params = module_params(dm) if dm is not None else {}
    backup = getattr(patcher, "backup", None) or {}
    plen = len("diffusion_model.")
    n_tensors = total_bytes = 0
    for k, ws in (getattr(patcher, "weight_wrapper_patches", None) or {}).items():
        if not k.startswith("diffusion_model.") or not ws:
            continue
        if not any(is_online_lora_patch(w) and getattr(w, "name", None) in matches for w in ws):
            continue
        bn = k[plen:]
        b_entry = backup.get(k)
        src = getattr(b_entry, "weight", b_entry) if b_entry is not None else params.get(bn)
        n_tensors += 1
        if src is not None:
            shape = logical_shape(src)
            n_el = 1
            for d in shape:
                n_el *= int(d)
            esize = int(src.element_size()) if type(src) in (torch.Tensor, torch.nn.Parameter) else 2
            total_bytes += n_el * max(1, esize)
    return n_tensors, total_bytes


_FP8_E4M3 = getattr(torch, "float8_e4m3fn", None)
_FP8_E5M2 = getattr(torch, "float8_e5m2", None)
_E8M0 = getattr(torch, "float8_e8m0fnu", None)
_PLAIN_FP8_DTYPES = tuple(dt for dt in (_FP8_E4M3, _FP8_E5M2) if dt is not None)


def is_plain_fp8_tensor(t) -> bool:
    return bool(_PLAIN_FP8_DTYPES) and type(t) is torch.Tensor and t.dtype in _PLAIN_FP8_DTYPES


def _is_bnb_4bit(t) -> bool:
    return type(t).__name__ == "Params4bit" and getattr(t, "quant_state", None) is not None


def _is_bnb_int8(t) -> bool:
    return type(t).__name__ == "Int8Params" and getattr(t, "dtype", None) == torch.int8


def _is_ggml_tensor(t) -> bool:
    return type(t).__name__ == "GGMLTensor" and hasattr(t, "tensor_type") and hasattr(t, "tensor_shape")


def _is_unknown_gguf(t) -> bool:
    if not hasattr(t, "gguf_cls") or t.gguf_cls is not None:
        return False
    qname = getattr(getattr(t, "tensor_type", None), "name", None)
    return qname is not None and qname not in ("F32", "F16", "BF16")


def is_quantized_weight(t) -> bool:
    if type(t) in (torch.Tensor, torch.nn.Parameter):
        return False
    if hasattr(t, "gguf_cls"):
        return t.gguf_cls is not None or _is_unknown_gguf(t)
    if _is_bnb_4bit(t) or _is_bnb_int8(t) or _is_ggml_tensor(t):
        return True
    if hasattr(t, "_qdata") and callable(getattr(t, "dequantize", None)):
        return True
    return bool(getattr(t, "is_quantized", False)) or (
        type(t).__name__ == "QuantizedTensor" and callable(getattr(t, "dequantize", None))
    )


def logical_shape(t) -> tuple:
    if _is_bnb_4bit(t):
        qs_shape = getattr(t.quant_state, "shape", None)
        if qs_shape is not None:
            return tuple(int(d) for d in qs_shape)
    if _is_ggml_tensor(t):
        ts = getattr(t, "tensor_shape", None)
        if ts is not None:
            return tuple(int(d) for d in ts)
    return tuple(getattr(t, "shape", ()))


class FusedBase:
    """Lightweight container for constituent base weights of a horizontally fused Linear weight or bias."""

    __slots__ = ("parts",)

    def __init__(self, parts):
        self.parts = tuple(parts)


def move_weight(t, dev):
    if isinstance(t, FusedBase):
        return FusedBase(move_weight(p, dev) for p in t.parts)
    # Preserve Parameter subclasses (Params4bit / Int8Params) whose .to() can drop quant metadata; dequantize_weight moves them.
    if _is_bnb_4bit(t) or _is_bnb_int8(t):
        return t
    return t.to(dev)


def param_tensor_attrs(params, *, plain_only: bool = False):
    if params is None:
        return []
    is_dc = dataclasses.is_dataclass(params)
    pdict = getattr(params, "__dict__", None)
    if not is_dc and not isinstance(pdict, dict):
        return None
    names = {f.name for f in dataclasses.fields(params)} if is_dc else set()
    if isinstance(pdict, dict):
        names.update(pdict.keys())
    out = []
    for k in sorted(names):
        v = getattr(params, k, None)
        if isinstance(v, torch.Tensor):
            if plain_only and type(v) is not torch.Tensor:
                return None
            out.append((k, v))
    return out


def _first_part(parts):
    return parts[0]


def _with_params(cls, layout, params, updates, qdata):
    if updates:
        params = copy.copy(params)
        for attr, tv in updates:
            object.__setattr__(params, attr, tv)
    return cls(qdata, layout, params)


def staging_plan(t):
    """Unpacks a weight (`Tensor`, `ParameterGGUF`, `QuantizedTensor`, or `FusedBase`) into `(raw_tensors, rebuild_fn)` for async DMA."""
    if isinstance(t, FusedBase):
        all_raw, slices, rebuilders = [], [], []
        for p in t.parts:
            sp = staging_plan(p)
            if sp is None:
                return None
            raws, reb = sp
            start = len(all_raw)
            all_raw.extend(raws)
            slices.append((start, len(all_raw)))
            rebuilders.append(reb)
        if not all_raw:
            return None

        def _rebuild_fused(views, _slices=slices, _rebs=rebuilders):
            return FusedBase(reb(views[a:b]) for (a, b), reb in zip(_slices, _rebs))

        return all_raw, _rebuild_fused
    if type(t) is torch.Tensor:
        return None if t.device.type == "meta" else ([t], _first_part)
    if getattr(t, "gguf_cls", None) is not None and callable(getattr(t, "copy_with_data", None)):
        raw = t.data
        return ([raw], lambda parts, src=t: src.copy_with_data(parts[0])) if type(raw) is torch.Tensor and raw.device.type != "meta" else None
    qdata = getattr(t, "_qdata", None)
    layout = getattr(t, "_layout_cls", None)
    params = getattr(t, "_params", None)
    if type(qdata) is torch.Tensor and layout is not None and params is not None and callable(getattr(t, "dequantize", None)):
        p_tensors = param_tensor_attrs(params, plain_only=True)
        if p_tensors is None:
            return None
        raw_list = [qdata] + [v for _, v in p_tensors]
        if any(p.device.type == "meta" for p in raw_list):
            return None
        attr_names = [k for k, _ in p_tensors]
        cls = type(t)

        def _rebuild(parts, _cls=cls, _layout=layout, _params=params, _attrs=attr_names):
            return _with_params(_cls, _layout, _params, list(zip(_attrs, parts[1:])), parts[0])

        return raw_list, _rebuild
    return None


def align16(n: int) -> int:
    return (n + 15) & ~15


def plan_pack(tensors: list, dev, *, dry: bool = False):
    offsets, total, pin_total = (None if dry else []), 0, 0
    for ti, t in enumerate(tensors):
        if t.is_cuda:
            if t.device != dev:
                return None
            if not dry:
                offsets.append(None)
            continue
        contig = t.is_contiguous()
        if ti == 0 and not contig:
            return None
        nb = t.numel() * t.element_size()
        if nb == 0:
            return None
        if not dry and not contig:
            t = tensors[ti] = t.contiguous()
        pinned = contig and t.is_pinned()
        if not dry:
            offsets.append((total, nb, t.dtype, t.shape, None if pinned else pin_total))
        if not pinned:
            pin_total = align16(pin_total + nb)
        total = align16(total + nb)
    return (offsets, total, pin_total) if total > 0 else None


def fill_pinned(tensors, offsets, pbuf):
    for t, spec in zip(tensors, offsets):
        if spec is not None and spec[4] is not None:
            _, nb, dt, sh, poff = spec
            pbuf[poff : poff + nb].view(dt).view(sh).copy_(t)


def dma_packed(tensors, offsets, total: int, pin_total: int, gbuf, pbuf):
    if pin_total == total:
        gbuf[:total].copy_(pbuf[:total], non_blocking=True)
        return
    for t, spec in zip(tensors, offsets):
        if spec is not None and spec[4] is None:
            goff, nb, dt, sh, _ = spec
            gbuf[goff : goff + nb].view(dt).view(sh).copy_(t, non_blocking=True)
    if pin_total > 0:
        deltas = {spec[0] - spec[4] for spec in offsets if spec is not None and spec[4] is not None}
        if len(deltas) == 1:
            base_off = next(iter(deltas))
            gbuf[base_off : base_off + pin_total].copy_(pbuf[:pin_total], non_blocking=True)
        else:
            for spec in offsets:
                if spec is not None and spec[4] is not None:
                    goff, nb, _, _, poff = spec
                    gbuf[goff : goff + nb].copy_(pbuf[poff : poff + nb], non_blocking=True)


def staged_views(tensors, offsets, gbuf) -> list:
    return [t if s is None else gbuf[s[0] : s[0] + s[1]].view(s[2]).view(s[3]) for t, s in zip(tensors, offsets)]


_PIN_POOL_LOCK = None
_PIN_POOL = []
_PIN_POOL_IDLE = 0
_PIN_POOL_CAP = 160 << 20


def _pin_lock():
    global _PIN_POOL_LOCK
    if _PIN_POOL_LOCK is None:
        import threading

        _PIN_POOL_LOCK = threading.Lock()
    return _PIN_POOL_LOCK


def _acquire_pins(pin_nb: int) -> list:
    global _PIN_POOL_IDLE
    with _pin_lock():
        _PIN_POOL_IDLE = 0
        if len(_PIN_POOL) == 2 and _PIN_POOL[0].numel() >= pin_nb and _PIN_POOL[1].numel() >= pin_nb:
            slabs = list(_PIN_POOL)
            _PIN_POOL.clear()
            return slabs
        if _PIN_POOL:
            _PIN_POOL.clear()
    return [torch.empty(pin_nb, dtype=torch.uint8, pin_memory=True) for _ in range(2)]


def _release_pins(slabs):
    global _PIN_POOL_IDLE
    if not slabs or len(slabs) != 2 or any(s.numel() > _PIN_POOL_CAP for s in slabs):
        return
    with _pin_lock():
        if not _PIN_POOL or slabs[0].numel() > _PIN_POOL[0].numel():
            _PIN_POOL[:] = slabs
            _PIN_POOL_IDLE = 0


def trim_pin_pool(force: bool = False):
    global _PIN_POOL_IDLE
    with _pin_lock():
        if not _PIN_POOL:
            _PIN_POOL_IDLE = 0
            return
        _PIN_POOL_IDLE += 1
        if force or _PIN_POOL_IDLE >= 2:
            _PIN_POOL.clear()
            _PIN_POOL_IDLE = 0


def pin_pool_bytes() -> int:
    with _pin_lock():
        return int(sum(s.numel() * s.element_size() for s in _PIN_POOL))


class WeightStager:
    """Reusable pinned-host + GPU staging buffers (single-stream or async double-buffered DMA)."""

    def __init__(self, dev, gpu_size: int = 0, pin_size: int = 0, *, dual_gpu: bool = False):
        self.dev = torch.device(dev)
        self.dual = bool(dual_gpu)
        self.buf_nb = self.pin_nb = 0
        self.pins = self._pin_backing = self.gpu_bufs = self.copy_stream = self.compute_stream = self.ev_copy = self.ev_use = None
        self.slot_used = [False, False]
        self.slot = 0
        self._keep_pinned = []
        if self.dev.type != "cuda" or (gpu_size < (256 << 10) and pin_size < (1 << 20)):
            return
        use_gpu = gpu_size >= (256 << 10)
        pin_nb = min(_PIN_POOL_CAP, max(0, pin_size))
        acquired_pins = None
        try:
            with torch.cuda.device(self.dev):
                if use_gpu:
                    self.gpu_bufs = [torch.empty(gpu_size, dtype=torch.uint8, device=self.dev) for _ in range(2 if self.dual else 1)]
                if pin_nb > 0:
                    acquired_pins = _acquire_pins(pin_nb)
                    self._pin_backing = acquired_pins
                    self.pins = [s[:pin_nb] for s in acquired_pins]
                if self.dual or pin_nb > 0:
                    self.ev_copy = [torch.cuda.Event() for _ in range(2)]
                if self.dual:
                    self.copy_stream = torch.cuda.Stream(device=self.dev)
                    self.compute_stream = torch.cuda.current_stream(self.dev)
                    self.ev_use = [torch.cuda.Event() for _ in range(2)]
                    # Order stream-ordered gpu_bufs allocations on compute_stream ahead of copy_stream writes.
                    self.ev_use[0].record(self.compute_stream)
                    self.copy_stream.wait_event(self.ev_use[0])
            self.buf_nb, self.pin_nb = (gpu_size if use_gpu else 0), pin_nb
        except RuntimeError:
            if acquired_pins is not None:
                _release_pins(acquired_pins)
            self.pins = self._pin_backing = self.gpu_bufs = self.copy_stream = self.compute_stream = self.ev_copy = self.ev_use = None
            self.buf_nb = self.pin_nb = 0

    def copy_to_gpu(self, raw: torch.Tensor):
        """Double-buffered pinned H2D DMA into a fresh GPU tensor; returns None if ineligible or on OOM."""
        if self.pins is None or self.copy_stream is None or not self.dual or raw.is_cuda:
            return None
        nb = raw.numel() * raw.element_size()
        if nb < (1 << 20) or nb > self.pin_nb:
            return None
        raw_c = raw.contiguous()
        slot = self.slot
        try:
            g = torch.empty(raw_c.shape, dtype=raw_c.dtype, device=self.dev)
        except (torch.cuda.OutOfMemoryError, RuntimeError):
            return None
        self.slot = slot ^ 1
        self.ev_use[slot].record(self.compute_stream)
        if self.slot_used[slot]:
            self.ev_copy[slot].synchronize()
        pv = self.pins[slot][:nb]
        pv.copy_(raw_c.reshape(-1).view(torch.uint8))
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(self.ev_use[slot])
            g.reshape(-1).view(torch.uint8).copy_(pv, non_blocking=True)
            self.ev_copy[slot].record(self.copy_stream)
            g.record_stream(self.copy_stream)
        self.slot_used[slot] = True
        return g

    def stage(self, base, lora_items=None):
        """Returns `(slot, gpu_base, gpu_lora)` when `dual_gpu=True`, or `gpu_base` when `dual_gpu=False`."""
        plan = staging_plan(base)
        if plan is None:
            return (None, None, None) if self.dual else move_weight(base, self.dev)
        base_parts, rebuild_base = plan
        n_base = len(base_parts)
        tensors = list(base_parts)
        scales = []
        if lora_items is not None:
            for up, down, sc in lora_items:
                tensors.extend((up, down))
                scales.append(sc)
        if all(t.is_cuda and t.device == self.dev for t in tensors):
            return (None, base, lora_items) if self.dual else base
        packed = plan_pack(tensors, self.dev) if self.gpu_bufs is not None else None
        if packed is None or packed[1] > self.buf_nb or (packed[2] > 0 and (self.pins is None or packed[2] > self.pin_nb)):
            to_dev = lambda t: t if (t.is_cuda and t.device == self.dev) else t.to(self.dev)
            g_base = rebuild_base([to_dev(p) for p in base_parts])
            if not self.dual:
                return g_base
            g_items = None if lora_items is None else [(to_dev(u), to_dev(d), sc) for u, d, sc in lora_items]
            return None, g_base, g_items
        offsets, total, pin_total = packed
        if self.dual:
            slot = self.slot
            self.slot = slot ^ 1
            gbuf = self.gpu_bufs[slot]
            if pin_total > 0:
                if self.slot_used[slot]:
                    self.ev_copy[slot].synchronize()
                fill_pinned(tensors, offsets, self.pins[slot])
            if pin_total < total:
                self._keep_pinned.extend(t for t, s in zip(tensors, offsets) if s is not None and s[4] is None)
            with torch.cuda.stream(self.copy_stream):
                if self.slot_used[slot]:
                    self.copy_stream.wait_event(self.ev_use[slot])
                dma_packed(tensors, offsets, total, pin_total, gbuf, self.pins[slot] if pin_total > 0 else None)
                self.ev_copy[slot].record(self.copy_stream)
            self.slot_used[slot] = True
            gviews = staged_views(tensors, offsets, gbuf)
            g_base = rebuild_base(gviews[:n_base])
            if lora_items is None:
                return slot, g_base, None
            return slot, g_base, [(gviews[n_base + 2 * i], gviews[n_base + 2 * i + 1], sc) for i, sc in enumerate(scales)]
        s = pbuf = None
        if pin_total > 0:
            s = self.slot
            self.slot = s ^ 1
            if self.slot_used[s]:
                self.ev_copy[s].synchronize()
            pbuf = self.pins[s]
            fill_pinned(tensors, offsets, pbuf)
        dma_packed(tensors, offsets, total, pin_total, self.gpu_bufs[0], pbuf)
        if s is not None:
            self.ev_copy[s].record(torch.cuda.current_stream(self.dev))
            self.slot_used[s] = True
        return rebuild_base(staged_views(tensors, offsets, self.gpu_bufs[0]))

    def wait_ready(self, slot):
        if slot is not None:
            self.compute_stream.wait_event(self.ev_copy[slot])

    def mark_used(self, slot):
        if slot is not None:
            self.ev_use[slot].record(self.compute_stream)

    def sync_copy(self):
        if self.copy_stream is not None:
            self.copy_stream.synchronize()
            self._keep_pinned.clear()

    def clear_pinned(self):
        self._keep_pinned.clear()

    def release(self):
        synced = True
        if self.dual:
            for s in (self.copy_stream, self.compute_stream):
                if s is not None:
                    try:
                        s.synchronize()
                    except Exception:
                        synced = False
        elif self.dev.type == "cuda" and (self.gpu_bufs is not None or self.pins is not None):
            try:
                torch.cuda.current_stream(self.dev).synchronize()
            except Exception:
                synced = False
        self._keep_pinned.clear()
        backing = self._pin_backing
        self.pins = self._pin_backing = self.gpu_bufs = self.copy_stream = self.compute_stream = self.ev_copy = self.ev_use = None
        self.buf_nb = self.pin_nb = 0
        if synced and backing is not None:
            _release_pins(backing)


def _fp8_scale_compatible(scale, shape) -> bool:
    if scale is None:
        return True
    if not isinstance(scale, torch.Tensor):
        return False
    if scale.numel() == 1:
        return True
    return len(shape) == 2 and tuple(scale.shape) in ((int(shape[0]),), (int(shape[0]), 1))


def _fp8_incompat_format(scale) -> tuple:
    if isinstance(scale, torch.Tensor) and scale.ndim == 2 and scale.shape[1] > 1:
        return "fp8_blockwise", "FP8 (blockwise)"
    return "other:fp8_scale", "FP8"


def _dequant_fp8_tensor(qdata: torch.Tensor, scale) -> torch.Tensor:
    out = qdata.to(torch.float32, copy=True)
    if scale is None:
        return out
    if not isinstance(scale, torch.Tensor):
        raise ValueError(f"Unsupported FP8 scale type {type(scale).__name__}")
    s = scale.to(device=qdata.device, dtype=torch.float32)
    if s.ndim == 0 or s.numel() == 1:
        return out.mul_(s.reshape(()))
    if s.ndim == 1 and qdata.ndim >= 2 and s.shape[0] == qdata.shape[0]:
        return out.mul_(s.reshape((-1,) + (1,) * (qdata.ndim - 1)))
    if s.ndim == qdata.ndim and all(a == b or b == 1 for a, b in zip(qdata.shape, s.shape)):
        return out.mul_(s)
    if (
        s.ndim == 2
        and qdata.ndim == 2
        and s.shape[0] > 0
        and s.shape[1] > 0
        and qdata.shape[0] % s.shape[0] == 0
        and qdata.shape[1] % s.shape[1] == 0
    ):
        bh, bw = qdata.shape[0] // s.shape[0], qdata.shape[1] // s.shape[1]
        return (out.reshape(s.shape[0], bh, s.shape[1], bw) * s[:, None, :, None]).reshape(qdata.shape).contiguous()
    raise ValueError(f"Unsupported FP8 scale shape {tuple(s.shape)} for weight {tuple(qdata.shape)}")


def dequantize_weight(t, converter=None, module=None, device=None) -> torch.Tensor:
    gguf_cls = getattr(t, "gguf_cls", None)
    if gguf_cls is not None:
        from backend.operations_gguf import dequantize_tensor

        if not getattr(t, "baked", True):
            if callable(getattr(t, "copy_with_data", None)):
                t = t.copy_with_data(t.data.clone())
            gguf_cls.bake(t)
        return dequantize_tensor(t).to(torch.float32, copy=True)
    if _is_unknown_gguf(t):
        qname = getattr(getattr(t, "tensor_type", None), "name", "unknown")
        raise RuntimeError(f"Unsupported GGUF quantization format {qname}")
    if _is_ggml_tensor(t):
        qname = getattr(getattr(t, "tensor_type", None), "name", "GGML")
        raise RuntimeError(f"Unsupported external GGMLTensor format {qname}")
    if _is_bnb_4bit(t):
        try:
            import bitsandbytes.functional as bnb_f
        except ImportError as e:
            raise RuntimeError("bitsandbytes is required to dequantize 4-bit weights") from e
        dev = torch.device(device) if device is not None else t.data.device
        raw = t.data if t.data.device == dev else t.data.to(dev)
        qs = copy.deepcopy(t.quant_state)
        if callable(getattr(qs, "to", None)):
            moved = qs.to(dev)
            if moved is not None:
                qs = moved
        else:
            for attr in ("absmax", "code", "offset"):
                v = getattr(qs, attr, None)
                if isinstance(v, torch.Tensor) and v.device != dev:
                    setattr(qs, attr, v.to(dev))
            s2 = getattr(qs, "state2", None)
            if s2 is not None:
                for attr in ("absmax", "code"):
                    v = getattr(s2, attr, None)
                    if isinstance(v, torch.Tensor) and v.device != dev:
                        setattr(s2, attr, v.to(dev))
        return bnb_f.dequantize_4bit(raw, qs).to(torch.float32, copy=True)
    if _is_bnb_int8(t):
        scb = getattr(t, "SCB", None)
        if not isinstance(scb, torch.Tensor) and module is not None:
            scb = getattr(getattr(module, "state", None), "SCB", None)
        if not isinstance(scb, torch.Tensor):
            raise RuntimeError("bitsandbytes Int8Params is missing SCB scale tensor")
        dev = torch.device(device) if device is not None else t.data.device
        raw = t.data if t.data.device == dev else t.data.to(dev)
        s = scb.to(device=dev, dtype=torch.float32)
        if s.ndim == 1 and raw.ndim >= 2 and s.shape[0] == raw.shape[0]:
            s = s.reshape((-1,) + (1,) * (raw.ndim - 1))
        return (raw.to(torch.float32) * (s / 127.0)).contiguous()
    if is_quantized_weight(t):
        qdata = getattr(t, "_qdata", None)
        layout = getattr(t, "_layout_cls", None)
        params = getattr(t, "_params", None)
        if isinstance(qdata, torch.Tensor) and layout is not None and params is not None:
            layout_s = _layout_name(layout)
            if layout_s in ("TensorCoreFP8E4M3Layout", "TensorCoreFP8Layout", "TensorCoreFP8E5M2Layout") and not getattr(params, "transposed", False):
                dev = torch.device(device) if device is not None else qdata.device
                q = qdata if qdata.device == dev else qdata.to(dev)
                orig = tuple(getattr(params, "orig_shape", ()) or ())
                scale = getattr(params, "scale", None)
                if len(orig) == q.ndim and all(0 < o <= s for o, s in zip(orig, q.shape)) and tuple(q.shape) != orig:
                    slices = tuple(slice(0, int(o)) for o in orig)
                    scale_matches_orig = (
                        scale is None
                        or not isinstance(scale, torch.Tensor)
                        or scale.numel() == 1
                        or (scale.ndim == 1 and scale.shape[0] == orig[0])
                        or (scale.ndim == len(orig) and all(a == b or b == 1 for a, b in zip(orig, scale.shape)))
                    )
                    if scale_matches_orig:
                        try:
                            return _dequant_fp8_tensor(q[slices], scale)
                        except ValueError:
                            return _dequant_fp8_tensor(q, scale)[slices].contiguous()
                    try:
                        return _dequant_fp8_tensor(q, scale)[slices].contiguous()
                    except ValueError:
                        return _dequant_fp8_tensor(q[slices], scale)
                return _dequant_fp8_tensor(q, scale)
        # Ensure all extra layout parameter tensors live on the same device as _qdata before dequantizing.
        if isinstance(qdata, torch.Tensor) and params is not None:
            qdev = qdata.device
            p_tensors = param_tensor_attrs(params)
            if p_tensors and any(v.device != qdev for _, v in p_tensors):
                if callable(getattr(params, "to_device", None)):
                    params = params.to_device(qdev)
                    p_tensors = param_tensor_attrs(params)
                updates = [(k, v.to(qdev)) for k, v in (p_tensors or ()) if v.device != qdev]
                t = _with_params(type(t), t._layout_cls, params, updates, qdata)
        out = converter(t, inplace=True) if converter is not None else t.dequantize()
        return out.to(torch.float32, copy=True)
    raw = t.data if isinstance(t, torch.nn.Parameter) else t
    if device is not None and isinstance(raw, torch.Tensor) and raw.device != torch.device(device):
        raw = raw.to(device)
    if is_plain_fp8_tensor(raw) and module is not None:
        sw = getattr(module, "scale_weight", None)
        if isinstance(sw, torch.Tensor):
            return _dequant_fp8_tensor(raw, sw)
    weight = raw.to(torch.float32, copy=True)
    return converter(weight, inplace=True) if converter is not None else weight


def _layout_name(layout) -> str:
    # Forge Neo subclasses comfy_kitchen layouts with trailing underscores (e.g. TensorCoreNVFP4Layout_).
    return (layout.__name__ if isinstance(layout, type) else str(layout)).rstrip("_")


def _gguf_name(t, gguf_cls, default: str = "") -> str:
    return getattr(getattr(t, "tensor_type", None), "name", None) or getattr(gguf_cls, "__name__", default)


def _is_custom_fp8(module) -> bool:
    return (
        module is not None
        and callable(getattr(module, "convert_weight", None))
        and not hasattr(module, "scale_weight")
        and not hasattr(module, "quant_format")
    )


def min_scale_for(dtype: torch.dtype) -> float:
    return 1e-4 if dtype == torch.float16 else 1e-12


def sanitize_float_scale(s_f: torch.Tensor, dtype: torch.dtype) -> tuple:
    min_s = min_scale_for(dtype)
    bad = ~torch.isfinite(s_f) | (s_f == 0)
    neg = (~bad) & (s_f < 0)
    safe = torch.where(bad, s_f.new_full((), min_s), s_f.abs().clamp_min(min_s)).to(dtype).contiguous()
    return safe, bad, neg


_LAYOUT_FORMATS = {
    "TensorCoreNVFP4Layout": ("fp4", "NVFP4"),
    "TensorCoreFP8E4M3Layout": ("fp8", "FP8"),
    "TensorCoreFP8Layout": ("fp8", "FP8"),
    "TensorCoreFP8E5M2Layout": ("fp8_e5m2", "FP8 E5M2"),
    "TensorCoreMXFP8Layout": ("mxfp8", "MXFP8"),
    "TensorCoreConvRotW4A4Layout": ("convrot_w4a4", "ConvRot W4A4"),
}


def layer_quant_format(weight, module=None) -> tuple:
    """Returns `(code, display_label)` for quantized Linear weights, or `(None, None)` for standard floats."""
    gguf_cls = getattr(weight, "gguf_cls", None)
    if gguf_cls is not None:
        qname = _gguf_name(weight, gguf_cls, "GGUF")
        if qname == "NVFP4":
            return "fp4", "GGUF NVFP4"
        return (None, None) if qname == "BF16" else (f"gguf:{qname}", f"GGUF {qname}")
    if _is_unknown_gguf(weight):
        qname = getattr(getattr(weight, "tensor_type", None), "name", "GGUF")
        return f"gguf:{qname}", f"GGUF {qname}"
    if _is_ggml_tensor(weight):
        qname = getattr(getattr(weight, "tensor_type", None), "name", None)
        return (f"gguf:{qname}", f"GGUF {qname}") if qname else ("gguf:GGML", "GGUF")
    if _is_bnb_4bit(weight):
        return "bnb_nf4", "bitsandbytes 4-bit"
    if _is_bnb_int8(weight):
        return "bnb_int8", "bitsandbytes INT8"
    qdata, layout = getattr(weight, "_qdata", None), getattr(weight, "_layout_cls", None)
    if isinstance(qdata, torch.Tensor) and layout is not None:
        layout_s = _layout_name(layout)
        if layout_s in ("TensorCoreFP8E4M3Layout", "TensorCoreFP8Layout"):
            params = getattr(weight, "_params", None)
            scale = getattr(params, "scale", None)
            shape = tuple(getattr(params, "orig_shape", ()) or qdata.shape)
            return ("fp8", "FP8") if _fp8_scale_compatible(scale, shape) else _fp8_incompat_format(scale)
        if layout_s in _LAYOUT_FORMATS:
            return _LAYOUT_FORMATS[layout_s]
        if layout_s == "TensorWiseINT8Layout":
            return ("convrot_int8", "INT8 ConvRot") if getattr(getattr(weight, "_params", None), "convrot", False) else ("int8", "INT8")
        if layout_s == "AsymW4A8Int8Layout":
            fmt = getattr(module, "quant_format", None)
            return fmt or "asym_w4a8_int8", "W6A8" if fmt == "w6a8_int8" else "W4A8"
        return f"other:{layout_s}", layout_s
    raw = weight.data if isinstance(weight, torch.nn.Parameter) else weight
    if isinstance(raw, torch.Tensor):
        if _FP8_E4M3 is not None and raw.dtype == _FP8_E4M3:
            if _is_custom_fp8(module):
                return "other:fp8_custom", "FP8"
            sw = getattr(module, "scale_weight", None) if module is not None else None
            return ("fp8", "FP8") if _fp8_scale_compatible(sw, raw.shape) else _fp8_incompat_format(sw)
        if _FP8_E5M2 is not None and raw.dtype == _FP8_E5M2:
            return "fp8_e5m2", "FP8 E5M2"
    return None, None


def _passthrough_per_channel(qdata: torch.Tensor, scale, kind: str, scale_dtype: torch.dtype):
    rows, dev = int(qdata.shape[0]), qdata.device
    if scale is None:
        # Clone into owned storage: Engine.refit() passes views into reusable ping-pong staging buffers.
        return qdata.clone(memory_format=torch.contiguous_format), torch.ones((rows,), device=dev, dtype=scale_dtype)
    if not isinstance(scale, torch.Tensor):
        return None
    if scale.numel() == 1:
        s_f = scale.to(device=dev, dtype=torch.float32).reshape(1).expand(rows)
    elif tuple(scale.shape) in ((rows,), (rows, 1)):
        s_f = scale.to(device=dev, dtype=torch.float32).reshape(rows)
    else:
        return None
    if scale_dtype == torch.float16:
        nonzero_fin = torch.isfinite(s_f) & (s_f != 0)
        if bool((nonzero_fin & ((s_f.abs() < 1e-4) | (s_f.abs() > 65504.0))).any()):
            return None
    safe_s, bad, neg = sanitize_float_scale(s_f, scale_dtype)
    if kind == "fp8":
        q_u8 = qdata.contiguous().view(torch.uint8)
        q_u8 = torch.where(bad.unsqueeze(1), q_u8.new_zeros(()), q_u8)
        q_u8 = torch.where(neg.unsqueeze(1), torch.bitwise_xor(q_u8, 0x80), q_u8)
        return q_u8.view(_FP8_E4M3).contiguous(), safe_s
    if kind == "int8":
        q_i8 = qdata.contiguous()
        q_neg = torch.where(q_i8 == -128, q_i8.new_full((), 127), -q_i8)
        q_out = torch.where(bad.unsqueeze(1), q_i8.new_zeros(()), torch.where(neg.unsqueeze(1), q_neg, q_i8)).contiguous()
        return q_out, safe_s
    return None


def passthrough_quant(gpu_base, kind: str, scale_dtype: torch.dtype, *, gscale_dtype: torch.dtype = None, module=None):
    """Adapts a natively pre-quantized checkpoint weight to TRT refit tensors with zero re-quantization, or returns None."""
    from . import quant

    gguf_cls = getattr(gpu_base, "gguf_cls", None)
    if gguf_cls is not None:
        shape = tuple(getattr(gpu_base, "shape", ()))
        if kind == quant.FP4 and _gguf_name(gpu_base, gguf_cls) == "NVFP4" and len(shape) == 2:
            return quant.gguf_nvfp4_to_trt(gpu_base.data, int(shape[0]), int(shape[1]), gscale_dtype=gscale_dtype)
        return None

    qdata, layout, params = getattr(gpu_base, "_qdata", None), getattr(gpu_base, "_layout_cls", None), getattr(gpu_base, "_params", None)
    if isinstance(qdata, torch.Tensor) and layout is not None and params is not None:
        if getattr(params, "transposed", False) or qdata.ndim != 2:
            return None
        orig_shape = tuple(getattr(params, "orig_shape", ()) or getattr(gpu_base, "shape", ()))
        if len(orig_shape) != 2:
            return None
        rows, cols = int(orig_shape[0]), int(orig_shape[1])
        if rows <= 0 or cols <= 0 or qdata.shape[0] < rows:
            return None
        layout_s = _layout_name(layout)
        if kind == quant.FP4 and layout_s == "TensorCoreNVFP4Layout":
            if _FP8_E4M3 is None or cols % quant.FP4_BLOCK_SIZE != 0 or qdata.dtype != torch.uint8 or qdata.shape[1] < cols // 2:
                return None
            block_scale, gscale = getattr(params, "block_scale", None), getattr(params, "scale", None)
            if not isinstance(block_scale, torch.Tensor) or not isinstance(gscale, torch.Tensor) or gscale.numel() != 1:
                return None
            if block_scale.dtype not in (_FP8_E4M3, torch.uint8):
                return None
            bs = block_scale.to(device=qdata.device)
            bs = bs.view(_FP8_E4M3) if bs.dtype == torch.uint8 else bs
            w_sf = quant.unswizzle_nvfp4_scales(bs, rows, cols // quant.FP4_BLOCK_SIZE)
            if w_sf is None:
                return None
            return quant.sanitize_fp4_block_scales(
                quant.swap_fp4_nibbles(qdata[:rows, : cols // 2]), w_sf, rows, cols, gscale, gscale_dtype=gscale_dtype
            )
        if kind == quant.MXFP8 and layout_s == "TensorCoreMXFP8Layout":
            if _FP8_E4M3 is None or cols % quant.MXFP8_BLOCK_SIZE != 0 or qdata.dtype != _FP8_E4M3 or qdata.shape[1] < cols:
                return None
            block_scale = getattr(params, "scale", None)
            allowed_sdt = (_E8M0, torch.uint8) if _E8M0 is not None else (torch.uint8,)
            if not isinstance(block_scale, torch.Tensor) or block_scale.dtype not in allowed_sdt:
                return None
            w_sf = quant.unswizzle_nvfp4_scales(block_scale.to(device=qdata.device).contiguous().view(torch.uint8), rows, cols // quant.MXFP8_BLOCK_SIZE)
            return None if w_sf is None else quant.sanitize_mxfp8_block_scales(qdata[:rows, :cols], w_sf, rows, cols)
        if kind == quant.FP8 and layout_s in ("TensorCoreFP8E4M3Layout", "TensorCoreFP8Layout"):
            if _FP8_E4M3 is None or qdata.dtype != _FP8_E4M3 or qdata.shape[1] < cols:
                return None
            return _passthrough_per_channel(qdata[:rows, :cols], getattr(params, "scale", None), quant.FP8, scale_dtype)
        if kind == quant.INT8 and layout_s == "TensorWiseINT8Layout" and not getattr(params, "convrot", False):
            if qdata.dtype != torch.int8 or qdata.shape[1] < cols:
                return None
            return _passthrough_per_channel(qdata[:rows, :cols], getattr(params, "scale", None), quant.INT8, scale_dtype)
        return None

    raw = gpu_base.data if isinstance(gpu_base, torch.nn.Parameter) else gpu_base
    if kind == quant.FP8 and _FP8_E4M3 is not None and isinstance(raw, torch.Tensor) and raw.dtype == _FP8_E4M3 and raw.ndim == 2:
        if _is_custom_fp8(module):
            return None
        return _passthrough_per_channel(raw, getattr(module, "scale_weight", None) if module is not None else None, quant.FP8, scale_dtype)
    return None


# NVFP4 engines keep separate V projections in FP8: scale_fp8 = amax/448 = (amax/2688) * 6, and vice versa.
_INPUT_SCALE_RATIO = {("fp8", "fp8"): 1.0, ("fp4", "fp4"): 1.0, ("fp4", "fp8"): 6.0, ("fp8", "fp4"): 1.0 / 6.0}


def native_input_scale(module, weight, target_kind: str):
    """Returns checkpoint-calibrated `(layer_fmt, raw_val, trt_val)` activation scale if compatible with `target_kind`."""
    if module is None:
        return None
    sc = getattr(module, "input_scale", None)
    if sc is None:
        sc = getattr(module, "scale_input", None)
    if isinstance(sc, torch.Tensor):
        if sc.device.type == "meta" or sc.numel() != 1:
            return None
        raw_val = float(sc.detach().float().item())
    elif isinstance(sc, (int, float)):
        raw_val = float(sc)
    else:
        return None
    if not math.isfinite(raw_val) or raw_val <= 0.0:
        return None
    layer_fmt = layer_quant_format(weight, module)[0]
    ratio = _INPUT_SCALE_RATIO.get((layer_fmt, target_kind))
    return (layer_fmt, raw_val, raw_val * ratio) if ratio is not None else None


def load_list_entries(patcher):
    # reForge yields 4-tuples (module_mem, n, m, params); Forge Neo yields 5-tuples
    # (module_offload_mem, module_mem, n, m, params) where params is a dict. Preserves partially_unload() sort order.
    load_list_fn = getattr(patcher, "_load_list", None)
    if not callable(load_list_fn):
        return None
    out = []
    for entry in sorted(load_list_fn()):
        if len(entry) >= 5:
            _, _, prefix, mod, param_names = entry[:5]
        else:
            _, prefix, mod, param_names = entry[:4]
        out.append((prefix, mod, list(param_names)))
    return out


SNAPSHOT_ATTRS = (
    "ldm_patched_cast_weights",
    "prev_ldm_patched_cast_weights",
    "ldm_patched_patched_weights",
    "parameters_manual_cast",
    "prev_parameters_manual_cast",
    "forge_patched_weights",
    "forge_force_cast_weights",
)


def has_cast_weights(mod) -> bool:
    return hasattr(mod, "ldm_patched_cast_weights") or hasattr(mod, "parameters_manual_cast")


def is_patched_weights(mod) -> bool:
    return bool(getattr(mod, "ldm_patched_patched_weights", False) or getattr(mod, "forge_patched_weights", False))


def mark_patched_weights(mod):
    if hasattr(mod, "parameters_manual_cast") or is_neo():
        mod.forge_patched_weights = True
    else:
        mod.ldm_patched_patched_weights = True
