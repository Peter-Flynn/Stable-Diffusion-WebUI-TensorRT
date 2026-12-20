# Compatibility layer between reForge (ldm_patched + modules_forge.forge_sampler) and Forge Neo
# (Haoming02/sd-webui-forge-classic `neo` branch: backend.*). Every module in trt_unet talks to the host WebUI
# through these helpers so both forks share one code path.
import contextlib
import importlib
import importlib.util
import math
import sys
import threading

import torch

from .engine.staging import logical_shape

_is_neo = None
_mm = None
_attr_cache = {}
_MISSING = object()


def _import_attr(*specs, default=_MISSING):
    if specs in _attr_cache:
        cached = _attr_cache[specs]
    else:
        cached = _MISSING
        order = specs if not is_neo() else tuple(sorted(specs, key=lambda s: not s[0].startswith("backend")))
        for mod_name, attr in order:
            try:
                mod = importlib.import_module(mod_name)
                if attr is None:
                    cached = mod
                    break
                if hasattr(mod, attr):
                    cached = getattr(mod, attr)
                    break
            except ImportError:
                continue
        _attr_cache[specs] = cached
    if cached is not _MISSING:
        return cached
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
        if dev is None:
            dev_mod = _import_attr(("modules.devices", None), default=None)
            if dev_mod is not None:
                dev = getattr(dev_mod, "device", None)
        if dev is None:
            dev = m.get_torch_device()
        dev = dev if isinstance(dev, torch.device) else torch.device(dev)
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
    from .dit import specs as dit_specs

    spec = dit_specs.spec_for(kind)
    if spec is None or (not is_neo() and spec.cls_path[0] not in sys.modules):
        return None
    return _import_attr(spec.cls_path, default=None)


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
            p_len = pattern.numel()
            full = (total // p_len) * p_len
            if full:
                slab[:full].view(-1, p_len).copy_(pattern)
            if full < total:
                slab[full:].copy_(pattern[: total - full])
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


def _construct_model(make_meta, device, dtype, *, shared: bool = False, make_direct=None):
    is_meta = torch.device(device).type == "meta"
    if is_meta or shared or make_direct is None:
        try:
            with torch.device("meta"):
                model = make_meta()
            model = model.to(dtype=dtype)
            if is_meta:
                return model.eval()
            return materialize_shared(model, device) if shared else model.to_empty(device=device).eval()
        except Exception:
            if is_meta or make_direct is None:
                raise
    return make_direct()


def _build_meta(cls, cfg: dict, device, dtype, *, shared: bool = False):
    return _construct_model(lambda: cls(**cfg), device, dtype, shared=shared)


_aimdo_lock = threading.RLock()


@contextlib.contextmanager
def _without_aimdo():
    # Modern reForge's comfy.ops skips Parameter creation (weight=None) when aimdo_enabled is True.
    with _aimdo_lock:
        cmm = sys.modules.get("comfy.memory_management")
        if cmm is None or not getattr(cmm, "aimdo_enabled", False):
            yield
            return
        cmm.aimdo_enabled = False
        try:
            yield
        finally:
            cmm.aimdo_enabled = True


def fresh_unet(config: dict, device, dtype=torch.float16, *, shared: bool = False):
    if is_neo():
        from backend.nn.unet import IntegratedUNet2DConditionModel

        return _build_meta(IntegratedUNet2DConditionModel, config, device, dtype, shared=shared)
    import ldm_patched.modules.ops as ops
    from ldm_patched.ldm.modules.diffusionmodules.openaimodel import UNetModel

    with _without_aimdo():
        return _construct_model(
            lambda: UNetModel(**config, dtype=dtype, device="meta", operations=ops.disable_weight_init),
            device, dtype, shared=shared,
            make_direct=lambda: UNetModel(**config, dtype=dtype, device=device, operations=ops.disable_weight_init).eval(),
        )


_FRESH_DIT_SKIP = frozenset({"image_model", "allow_fp16", "nunchaku"})


def fresh_dit(kind: str, config: dict, device, dtype=torch.bfloat16, *, shared: bool = False):
    import inspect

    model_cls = dit_class(kind)
    if model_cls is None:
        from .dit import specs as dit_specs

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
    if is_neo() or not isinstance(module, torch.nn.Module):
        return module(h, emb, context, options, output_shape)
    fn = _import_attr(("ldm_patched.ldm.modules.diffusionmodules.openaimodel", "forward_timestep_embed"), default=None)
    return fn(module, h, emb, context, options, output_shape) if fn is not None else module(h, emb, context, options, output_shape)


def _unwrap_attention(fn):
    def wrapped(q, k, v, *args, **kwargs):
        if hasattr(q, "take"):
            q = q.take()
        if hasattr(k, "take"):
            k = k.take()
        if hasattr(v, "take"):
            v = v.take()
        return fn(q, k, v, *args, **kwargs)

    return wrapped


@contextlib.contextmanager
def patch_attention(fn):
    if is_neo():
        import backend.attention as attention
        import backend.nn.unet as neo_unet
        from .dit import specs as dit_specs

        # Forge Neo modules bind `from backend.attention import attention_function` at import time, so patch each.
        swaps = [(attention, "attention_function", fn), (neo_unet, "attention_function", fn)]
        for mod_name in dict.fromkeys(s.cls_path[0] for s in dit_specs.all_specs()):
            mod = sys.modules.get(mod_name)
            if mod is not None and hasattr(mod, "attention_function"):
                swaps.append((mod, "attention_function", fn))
    else:
        import ldm_patched.ldm.modules.attention as attention

        wrapped = _unwrap_attention(fn)
        swaps = [(attention, name, wrapped) for name in ("optimized_attention", "optimized_attention_masked")]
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
    if is_neo():
        from backend.nn import vae as vae_mod

        cls, conv_cls = getattr(vae_mod, cls_name), torch.nn.Conv2d
    else:
        import ldm_patched.modules.ops as ops
        from ldm_patched.ldm.modules.diffusionmodules import model as vae_mod

        cls, conv_cls = getattr(vae_mod, cls_name), ops.disable_weight_init.Conv2d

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

    with _without_aimdo():
        return _construct_model(
            _construct, device, dtype, shared=shared,
            make_direct=lambda: _construct().to(device=device, dtype=dtype).eval(),
        )


def module_params(module) -> dict:
    # Overlay parameters over buffers in one pass so QuantizedTensor / ParameterGGUF wrappers keep metadata.
    if isinstance(module, torch.nn.Module):
        out, seen, stack = {}, set(), [("", module)]
        while stack:
            prefix, m = stack.pop()
            mid = id(m)
            if mid in seen:
                continue
            seen.add(mid)
            md = m.__dict__
            bufs = md.get("_buffers")
            if bufs:
                for k, v in bufs.items():
                    if v is not None:
                        out[prefix + k] = v
            ps = md.get("_parameters")
            if ps:
                for k, v in ps.items():
                    if v is not None:
                        out[prefix + k] = v
            mods = md.get("_modules")
            if mods:
                for k, child in reversed(mods.items()):
                    if child is not None:
                        stack.append((prefix + k + ".", child))
        return out
    return {**module.state_dict(keep_vars=True), **dict(module.named_parameters())}


def backup_weight(backup: dict, full_key: str, fallback=None):
    if backup:
        entry = backup.get(full_key)
        if entry is not None:
            w = getattr(entry, "weight", entry)
            if w is not None:
                return w
    return fallback


def vae_nonlinearity_module():
    mod = _import_attr(("ldm_patched.ldm.modules.diffusionmodules.model", None), ("backend.nn.vae", None), default=None)
    return mod if callable(getattr(mod, "nonlinearity", None)) else None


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


def merge_weight(patches, weight: torch.Tensor, key: str, original_weights=None) -> torch.Tensor:
    if not is_neo():
        fn = _import_attr(("ldm_patched.modules.lora", "calculate_weight"), default=None)
        if fn is not None:
            return fn(patches, weight, key, original_weights=original_weights) if original_weights is not None else fn(patches, weight, key)
    fn = _import_attr(("backend.patcher.lora", "merge_lora_to_weight"))
    return fn(patches, weight, key, computation_dtype=torch.float32)


def is_online_lora_patch(obj) -> bool:
    return type(obj).__name__ == "OnlineLoRAPatch" and isinstance(getattr(obj, "patch", None), list)


_lora_control_cls = None


def _lora_control_mapping() -> dict:
    if _lora_control_cls is not None:
        mapping = getattr(_lora_control_cls, "mapping", None)
        return mapping if isinstance(mapping, dict) else {}
    merged = {}

    def _collect(owners):
        for owner in owners:
            if isinstance(owner, type) and owner.__name__ == "LoRAControl":
                m = getattr(owner, "mapping", None)
                if isinstance(m, dict) and m:
                    merged.update(m)

    with contextlib.suppress(Exception):
        from modules import script_callbacks

        _collect(getattr(getattr(cb, "callback", None), "__self__", None) for cb in (getattr(script_callbacks, "callback_map", None) or {}).get("callbacks_cfg_denoiser") or ())
    if not merged:
        with contextlib.suppress(Exception):
            from modules import scripts

            _collect(getattr(item, "script_class", None) for item in getattr(scripts, "scripts_data", None) or ())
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
            return float(w1 + (w2 - w1) * ((t - t1) / (t2 - t1)))
    return None


def _iter_online_loras(patcher, names=None):
    for k, ws in (getattr(patcher, "weight_wrapper_patches", None) or {}).items():
        if not k.startswith("diffusion_model.") or not ws:
            continue
        for w in ws:
            if is_online_lora_patch(w) and (names is None or getattr(w, "name", None) in names):
                yield k, w


def scheduled_lora_matches(patcher=None) -> dict:
    if patcher is not None and not getattr(patcher, "weight_wrapper_patches", None):
        return {}
    mapping = _lora_control_mapping()
    if not mapping:
        return {}
    if patcher is None:
        return dict(mapping)
    names = {getattr(w, "name", None) for _, w in _iter_online_loras(patcher)}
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
    for _, w in _iter_online_loras(patcher, matches):
        if w.patch:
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
    for _, w in _iter_online_loras(patcher, w0_by_name):
        w0 = w0_by_name[getattr(w, "name", None)]
        if w0 is not None and w.patch:
            entry = w.patch[0]
            if isinstance(entry, list) and len(entry) >= 1 and entry[0] != w0:
                entry[0] = w0
                changed = True
    return changed


def scheduled_lora_cost(patcher) -> tuple:
    matches = scheduled_lora_matches(patcher)
    if not matches:
        return 0, 0
    dm = getattr(getattr(patcher, "model", None), "diffusion_model", None)
    params = module_params(dm) if dm is not None else {}
    backup = getattr(patcher, "backup", None) or {}
    plen = len("diffusion_model.")
    seen_k = set()
    total_bytes = 0
    for k, _ in _iter_online_loras(patcher, matches):
        if k in seen_k:
            continue
        seen_k.add(k)
        src = backup_weight(backup, k, params.get(k[plen:]))
        if src is not None:
            esize = int(src.element_size()) if type(src) in (torch.Tensor, torch.nn.Parameter) else 2
            total_bytes += math.prod(int(d) for d in logical_shape(src)) * max(1, esize)
    return len(seen_k), total_bytes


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
    "comfy_cast_weights",
    "prev_comfy_cast_weights",
    "comfy_patched_weights",
    "comfy_force_cast_weights",
    "parameters_manual_cast",
    "prev_parameters_manual_cast",
    "forge_patched_weights",
    "forge_force_cast_weights",
)


def has_cast_weights(mod) -> bool:
    return (
        hasattr(mod, "ldm_patched_cast_weights")
        or hasattr(mod, "comfy_cast_weights")
        or hasattr(mod, "parameters_manual_cast")
    )


def is_patched_weights(mod) -> bool:
    return bool(
        getattr(mod, "ldm_patched_patched_weights", False)
        or getattr(mod, "comfy_patched_weights", False)
        or getattr(mod, "forge_patched_weights", False)
    )


def mark_patched_weights(mod):
    if hasattr(mod, "parameters_manual_cast") or is_neo():
        mod.forge_patched_weights = True
    elif hasattr(mod, "comfy_cast_weights"):
        mod.comfy_patched_weights = True
    else:
        mod.ldm_patched_patched_weights = True
