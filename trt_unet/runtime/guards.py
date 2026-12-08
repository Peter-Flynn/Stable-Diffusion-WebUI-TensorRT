# Runtime eligibility guards: patch/wrapper inspection, Skip Layer Guidance static bytecode check,
# Edit Mode reference validation, ControlNet inspection, and spatial padding helpers.
import dis
import functools
import inspect
import math
import types

import torch

from . import diagnostics
from .. import common, compat
from ..dit import specs as dit_specs

EXTRA_TRANSFORMER_OPTIONS = (
    "block_modifiers",
    "block_inner_modifiers",
    "group_norm_wrapper",
    "optimized_attention_override",
)

_RETURN_ARG0_OPS = frozenset({"LOAD_FAST", "LOAD_FAST_BORROW"})
_DISALLOWED_CODE_FLAGS = inspect.CO_GENERATOR | inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR


def padded_hw(arch, h: int, w: int) -> tuple:
    ps = (arch.multiple // arch.downscale) if (arch.is_dit and arch.downscale > 0) else 1
    if ps > 1:
        return h + ((-h) % ps), w + ((-w) % ps)
    return h, w


def is_nonempty_dm_wrappers(wrappers) -> bool:
    dm = (wrappers or {}).get("diffusion_model")
    if not dm:
        return False
    return any(bool(v) for v in dm.values()) if isinstance(dm, dict) else True


def is_spectrum_wrapper(patcher) -> bool:
    w = (getattr(patcher, "model_options", None) or {}).get("model_function_wrapper")
    if w is None:
        return False
    name = (getattr(w, "__name__", "") or getattr(type(w), "__name__", "")).lower()
    mod = (getattr(w, "__module__", "") or "").lower()
    return "spectrum" in name or "spectrum" in mod


def uses_context_windows(x=None) -> bool:
    if not compat.is_neo():
        return False
    try:
        from backend.args import dynamic_args

        ch = getattr(dynamic_args, "context_handler", None)
        if ch is None:
            return False
        fn = getattr(ch, "should_use_context", None)
        if callable(fn) and x is not None:
            return bool(fn(x))
        return True
    except Exception:
        return False


def wraps_unet(patcher, x=None) -> bool:
    options = getattr(patcher, "model_options", None) or {}
    return bool(options.get("model_function_wrapper") or options.get("tiled_diffusion") or uses_context_windows(x))


def hacks_blocked_reason(arch, patcher, x) -> str:
    if is_spectrum_wrapper(patcher):
        return "Spectrum wrapper"
    if not arch.is_dit and getattr(patcher, "controlnet_linked_list", None) is not None:
        return "ControlNet"
    if arch.is_dit and uses_context_windows(x):
        return "context windows"
    return ""


def current_steps(sigmas=None):
    if sigmas is not None and len(sigmas) >= 2:
        return len(sigmas) - 1
    proc = diagnostics.current_proc()
    if proc is not None and getattr(proc, "is_hr_pass", False):
        hr = getattr(proc, "hr_second_pass_steps", None)
        if isinstance(hr, int) and hr > 0:
            return int(hr)
    steps = getattr(proc, "steps", None) if proc is not None else None
    return int(steps) if isinstance(steps, int) and steps > 0 else None


def is_slg_cond_batch(fn) -> bool:
    return (
        callable(fn)
        and getattr(fn, "__module__", None) in ("slg.py", "modules.processing_scripts.slg")
        and getattr(fn, "__name__", None) == "calc_batch_function"
    )


@functools.lru_cache(maxsize=32)
def _skips_code(code) -> bool:
    if (
        code.co_argcount != 2
        or code.co_kwonlyargcount != 0
        or (code.co_flags & _DISALLOWED_CODE_FLAGS)
        or code.co_freevars
        or code.co_cellvars
        or code.co_names
    ):
        return False
    try:
        ops = [
            (ins.opname, ins.arg)
            for ins in dis.get_instructions(code)
            if ins.opname not in ("RESUME", "CACHE", "NOP", "COPY_FREE_VARS")
        ]
    except Exception:
        return False
    return len(ops) == 2 and ops[0][0] in _RETURN_ARG0_OPS and ops[0][1] == 0 and ops[1][0] == "RETURN_VALUE"


def skips_block(fn) -> bool:
    # Static bytecode check matching Forge Neo's slg.py `def skip(args, extra_args): return args`
    # without executing arbitrary third-party callbacks.
    return isinstance(fn, types.FunctionType) and not fn.__closure__ and _skips_code(fn.__code__)


def skipped_blocks(p, transformer_options: dict):
    # Returns a sorted tuple of block indices to skip when every patch in transformer_options is a
    # supported Skip Layer Guidance bypass for this engine, or None if any unsupported patch is present.
    spec = p._dit_spec
    if spec is None or not spec.skip_blocks or p.skip_count <= 0:
        return None
    if any(transformer_options.get(k) for k in EXTRA_TRANSFORMER_OPTIONS) or is_nonempty_dm_wrappers(transformer_options.get("wrappers")):
        return None
    patches = transformer_options.get("patches")
    if patches:
        if not isinstance(patches, dict) or any(patches.values()):
            return None
    pr = transformer_options.get("patches_replace")
    if not pr:
        return ()
    if not isinstance(pr, dict):
        return None
    group, block_kind = spec.skip_blocks
    skipped = []
    for k, v in pr.items():
        if not v:
            continue
        if k != group or not isinstance(v, dict):
            return None
        for bkey, fn in v.items():
            if not (isinstance(bkey, tuple) and len(bkey) == 2 and bkey[0] == block_kind and common.is_int(bkey[1], 0)):
                return None
            idx = int(bkey[1])
            if idx >= p.skip_count or not skips_block(fn):
                return None
            skipped.append(idx)
    return tuple(sorted(set(skipped)))


def get_edit_context() -> tuple:
    if not compat.is_neo():
        return (), None, None
    try:
        from backend.args import dynamic_args

        refs = list(getattr(dynamic_args, "ref_latents", None) or ())
        slots = list(getattr(dynamic_args, "image_slots", None) or ()) or None
        moss_method = getattr(dynamic_args, "moss_reference_method", None)
        return refs, slots, moss_method
    except Exception:
        return (), None, None


def edit_dims_for(arch, h: int, w: int, refs=()) -> dict:
    if arch is None or not arch.is_dit:
        return {}
    return dit_specs.edit_dims(dit_specs.spec_for(arch.kind), h, w, refs)


def edit_supported(arch, refs, moss_method=None, *, x=None) -> tuple:
    if not refs:
        return True, ""
    spec = dit_specs.spec_for(arch.kind) if (arch is not None and arch.is_dit) else None
    if spec is None or not spec.edit_mode:
        return False, "reference images (Edit mode)"
    if spec.edit_mode == "ref_kv" and moss_method in ("index", "index_timestep_zero", None):
        return False, f"MOSS non-isolated reference mode ({moss_method!r})"
    for r in refs:
        if not isinstance(r, torch.Tensor) or r.ndim not in (4, 5) or r.shape[1] != arch.in_channels or r.numel() < 1:
            return False, "incompatible reference latents"
        if arch.kind == "anima":
            if r.ndim != 5 or r.shape[2] < 1:
                return False, "incompatible Anima reference latents"
            if x is not None and hasattr(x, "shape") and r.shape[-2:] != x.shape[-2:]:
                return False, "mismatched Anima reference spatial dimensions"
        elif r.ndim == 5 and r.shape[2] != 1:
            return False, "incompatible reference latents"
        if x is not None and hasattr(x, "shape") and r.shape[0] != 1 and x.shape[0] % r.shape[0] != 0:
            return False, "incompatible reference batch size"
    return True, ""


def moss_ref_kv_bytes(arch, module, refs, dtype=torch.bfloat16) -> int:
    if arch is None or arch.kind != "moss_image" or not refs:
        return 0
    n_ref = sum(int(r.shape[-2]) * int(r.shape[-1]) for r in refs)
    if n_ref <= 0:
        return 0
    b_ref = math.lcm(*(int(r.shape[0]) for r in refs))
    n_layers = dit_specs._moss_layers(module)
    hidden_dim = dit_specs._moss_hidden_dim(module)
    return b_ref * n_layers * 2 * n_ref * hidden_dim * dtype.itemsize


def controlnet_models(patcher) -> list:
    cnet = getattr(patcher, "controlnet_linked_list", None)
    if cnet is None or not callable(getattr(cnet, "get_models", None)):
        return []
    try:
        return [m for m in (cnet.get_models() or ()) if m is not None]
    except Exception:
        return []


def controlnet_infer_bytes(patcher) -> int:
    cnet = getattr(patcher, "controlnet_linked_list", None)
    if cnet is None or not callable(getattr(cnet, "inference_memory_requirements", None)):
        return 0
    try:
        return max(0, int(cnet.inference_memory_requirements(patcher.model_dtype())))
    except Exception:
        return 0


def has_control_lora(patcher) -> bool:
    c = getattr(patcher, "controlnet_linked_list", None)
    seen = set()
    while c is not None and id(c) not in seen:
        seen.add(id(c))
        if type(c).__name__ == "ControlLora":
            return True
        c = getattr(c, "previous_controlnet", None)
    return False


def unsupported(patcher, arch=None, records=(), *, x=None, sigmas=None) -> str:
    if getattr(patcher, "controlnet_linked_list", None) is not None:
        if arch is not None and arch.is_dit:
            return "ControlNet"
        if has_control_lora(patcher):
            return "Control-LoRA"
        if not (records and all(r.ctrl_slots for r in records)):
            return "ControlNet"
    extra_cc = getattr(patcher, "extra_concat_condition", None)
    if extra_cc is not None:
        kmodel_mc = compat.model_config(patcher)
        dm = getattr(getattr(patcher, "model", None), "diffusion_model", None)
        if arch is not None and not arch.is_dit:
            out_ch, arch_inpaint = arch.out_channels or 4, arch.is_inpaint
        elif arch is not None:
            out_ch = dit_specs.out_channels(dm, arch) if dm is not None else (arch.out_channels or arch.in_channels)
            arch_inpaint = arch.in_channels > out_ch > 0
        else:
            out_ch, arch_inpaint = 4, False
        is_inpaint = bool(getattr(kmodel_mc, "inpaint", False)) or arch_inpaint
        if not (compat.is_neo() and not is_inpaint):
            want_ndim = arch.latent_ndim if arch is not None else 4
            if arch is None or not isinstance(extra_cc, torch.Tensor) or extra_cc.ndim != want_ndim:
                return "extra input channels (inpainting add-ons)"
            base_ch = int(x.shape[1]) if (x is not None and hasattr(x, "shape") and len(x.shape) >= 2) else out_ch
            if (base_ch + int(extra_cc.shape[1])) != arch.in_channels and not (is_inpaint and base_ch == arch.in_channels):
                return f"extra input channels ({base_ch}+{int(extra_cc.shape[1])} != {arch.in_channels})"
    kmodel = getattr(patcher, "model", None)
    if getattr(kmodel, "_torch_compile_config", None) or getattr(getattr(kmodel, "apply_model", None), "_torch_compile_wrapper", False):
        return "torch.compile"
    spec = dit_specs.spec_for(arch.kind) if (arch is not None and arch.is_dit) else None
    model_options = getattr(patcher, "model_options", None) or {}
    calc_fn = model_options.get("sampler_calc_cond_batch_function")
    if calc_fn is not None:
        if not (spec is not None and spec.skip_blocks and is_slg_cond_batch(calc_fn) and records and all(r.skip_count > 0 for r in records)):
            return "custom sampler conditioning (e.g. Skip Layer Guidance)"
    if arch is not None and arch.is_dit:
        refs, _, moss_method = get_edit_context()
        if refs:
            ok, why = edit_supported(arch, refs, moss_method, x=x)
            if not ok:
                return why
    module = getattr(kmodel, "diffusion_model", None)
    if module is not None:
        allowed_pad = {"zeros", "replicate"} if (spec is not None and spec.allow_replicate_conv) else {"zeros"}
        paddings = {m.padding_mode for m in module.modules() if isinstance(m, torch.nn.Conv2d) and m.padding_mode not in allowed_pad}
        if paddings:
            return "tiling (circular padding)" if paddings == {"circular"} else f"non-zero conv padding ({', '.join(sorted(paddings))})"
    options = model_options.get("transformer_options") or {}
    kinds = sorted({k for group in ("patches", "patches_replace") for k, v in (options.get(group) or {}).items() if v})
    for extra in EXTRA_TRANSFORMER_OPTIONS:
        if options.get(extra):
            kinds.append(extra)
    if is_nonempty_dm_wrappers(options.get("wrappers")) or is_nonempty_dm_wrappers(getattr(patcher, "wrappers", None)):
        kinds.append("UNet wrappers")
    if any(k.startswith("diffusion_model.") for k in getattr(patcher, "object_patches", {})):
        kinds.append("replaced UNet modules")
    wrappers = [
        w for k, v in (getattr(patcher, "weight_wrapper_patches", None) or {}).items()
        if k.startswith("diffusion_model.") and v for w in v
    ]
    if wrappers:
        if not all(compat.is_online_lora_patch(w) for w in wrappers):
            kinds.append("weight wrappers")
        else:
            has_sched, n_trans = compat.scheduled_lora_transitions(patcher, current_steps(sigmas))
            if has_sched and n_trans > 4:
                n_patched, patched_bytes = compat.scheduled_lora_cost(patcher)
                if n_patched > 32 or patched_bytes > (32 << 20):
                    kinds.append("scheduled LoRAs (continuous ramp)")
    if getattr(patcher, "hook_patches", None):
        kinds.append("scheduled weights")
    return f"UNet patches ({', '.join(kinds)})" if kinds else ""


def check_transformer_options(p, transformer_options: dict, kind: str = "model") -> tuple:
    if p.skip_count > 0:
        skipped = skipped_blocks(p, transformer_options)
        if skipped is not None:
            return skipped
    patches = transformer_options.get("patches")
    pr = transformer_options.get("patches_replace")
    has_patches = (isinstance(patches, dict) and any(patches.values())) or (bool(patches) and not isinstance(patches, dict))
    has_pr = (isinstance(pr, dict) and any(pr.values())) or (bool(pr) and not isinstance(pr, dict))
    if has_patches or has_pr or any(transformer_options.get(k) for k in EXTRA_TRANSFORMER_OPTIONS):
        p.fall_back(f"TensorRT engines can't apply {kind} patches")
    if is_nonempty_dm_wrappers(transformer_options.get("wrappers")):
        p.fall_back(f"TensorRT engines can't apply {kind} wrappers")
    return ()
