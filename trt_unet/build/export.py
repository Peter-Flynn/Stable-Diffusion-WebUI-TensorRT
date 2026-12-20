import contextlib
import gc
import inspect
import io
import json
import logging
import math
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
import types
import warnings

import torch
import torch.nn.functional as F

from . import quant
from .. import common, compat, store
from ..engine import staging
from ..speed import dit_math, fresh, unet as speed
from ..arch import Arch, unet_config
from ..common import duration, gib, logger

INPUTS = ("sample", "timesteps", "encoder_hidden_states", "y")
PLACEHOLDER_STRIDE = 256
CANCEL = threading.Event()
MEMORY_RESERVE = 2 * 2**30
DYNAMIC_AXES = {
    "sample": {0: "batch", 2: "height", 3: "width"},
    "timesteps": {0: "batch"},
    "encoder_hidden_states": {0: "batch", 1: "context"},
    "y": {0: "batch"},
    "latent": {0: "batch", 2: "height", 3: "width"},
}
# Constant folding would rename the weights. dynamo=False keeps the TorchScript exporter, no longer the default in
# newer PyTorch.
ONNX_KWARGS = dict(export_params=False, opset_version=17, do_constant_folding=False)
if "dynamo" in inspect.signature(torch.onnx.export).parameters:
    ONNX_KWARGS["dynamo"] = False


@contextlib.contextmanager
def quiet_warnings(seen: set = None):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            yield
        finally:
            for message in dict.fromkeys(f"{w.category.__name__}: {w.message}" for w in caught):
                if seen is not None:
                    if message in seen:
                        continue
                    seen.add(message)
                logger.debug(f"While exporting: {message}")


@contextlib.contextmanager
def fast_weightless_export():
    # With export_params=False and randomized weights, TorchScript ONNX export spends tens of seconds hashing all
    # weight tensors to deduplicate identical ones and copying them into shape-type inference even though weight inputs
    # already carry their shapes and dtypes. Strip floating-point weights from those passes; keep integer buffers.
    c = getattr(torch, "_C", None)
    orig_dedup = getattr(c, "_jit_pass_onnx_deduplicate_initializers", None)
    orig_sti = getattr(c, "_jit_pass_onnx_graph_shape_type_inference", None)
    patched = []
    try:
        if orig_dedup is not None:
            c._jit_pass_onnx_deduplicate_initializers = lambda *args, **kwargs: None
            patched.append(("_jit_pass_onnx_deduplicate_initializers", orig_dedup))
        if orig_sti is not None:
            def _shape_type_inference(graph, params_dict, *args, **kwargs):
                if isinstance(params_dict, dict):
                    params_dict = {k: v for k, v in params_dict.items() if not (isinstance(v, torch.Tensor) and v.is_floating_point())}
                return orig_sti(graph, params_dict, *args, **kwargs)
            c._jit_pass_onnx_graph_shape_type_inference = _shape_type_inference
            patched.append(("_jit_pass_onnx_graph_shape_type_inference", orig_sti))
    except Exception:
        for name, orig in patched:
            with contextlib.suppress(Exception):
                setattr(c, name, orig)
        patched.clear()
    try:
        yield
    finally:
        for name, orig in patched:
            with contextlib.suppress(Exception):
                setattr(c, name, orig)


def _attention(q, k, v, mask=None, upcast=False, scale=None):
    # Exported as plain matmul + softmax, which TensorRT fuses into FMHA (_gemm_mha_v2 accumulates Q@K^T*sc in FP32).
    # Post-scaling lets TRT fuse scale into FMHA on FP16 too (eliminating Q/K TranReshTranMul); keep pre-scaling only
    # for masked FP16 attention where TRT may fall back to unfused FP16 matmul.
    sc = scale if scale is not None else 1 / math.sqrt(q.shape[-1])
    if upcast:
        q, k = q.float(), k.float()
    if mask is not None and q.dtype == torch.float16:
        root = math.sqrt(sc)
        scores = torch.matmul(q * root, (k * root).transpose(-2, -1))
    else:
        scores = torch.matmul(q, k.transpose(-2, -1)) * sc
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf")) if mask.dtype == torch.bool else scores + mask
    probs = scores.softmax(-1)
    if probs.dtype != v.dtype:
        probs = probs.to(v.dtype)
    return torch.matmul(probs, v)


def _optimized_attention(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
    if skip_reshape:
        b, _, _, dim_head = q.shape
    else:
        b, _, dim_head = q.shape
        dim_head //= heads
        q, k, v = (t.reshape(b, -1, heads, dim_head).transpose(1, 2) for t in (q, k, v))
    if mask is not None:
        mask = mask.unsqueeze(0) if mask.ndim == 2 else mask
        mask = mask.unsqueeze(1) if mask.ndim == 3 else mask
    out = _attention(q, k, v, mask, upcast=attn_precision == torch.float32)
    return out if skip_output_reshape else out.transpose(1, 2).reshape(b, -1, heads * dim_head)


def _sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kwargs):
    if is_causal:
        attn_mask = torch.ones(query.shape[-2], key.shape[-2], dtype=torch.bool, device=query.device).tril()
    return _attention(query, key, value, attn_mask, scale=scale)


_ORIG_GROUP_NORM = F.group_norm


def _fp32_group_norm(input, num_groups, weight=None, bias=None, eps=1e-5):
    # TensorRT 11's Myelin __myl_Gnor / __myl_GnorSilu kernels corrupt dynamic GroupNorm (in FP16, BF16, and FP32) when
    # C <= 640 and max spatial size is small (e.g. SDXL input_blocks.7.0 in *-1024 profiles, SD 1.5 in 256-768),
    # reading uninitialized activation memory (NaN or large artifacts). Decomposing into explicit FP32 reductions avoids
    # __myl_Gnor completely and fuses Cast + GroupNorm + SiLU into a faster Myelin kernel.
    if input.ndim < 3:
        return _ORIG_GROUP_NORM(input, num_groups, weight, bias, eps)
    y = input.float().reshape(input.shape[0], num_groups, -1)
    mean = y.mean(dim=-1, keepdim=True)
    diff = y - mean
    var = (diff * diff).mean(dim=-1, keepdim=True)
    y = (diff * torch.rsqrt(var + eps)).reshape_as(input)
    axes = (0,) + (-1,) * (input.ndim - 2)

    def _bc(t):
        for axis in axes:
            t = t.unsqueeze(axis)
        return t.float()

    if weight is not None:
        y = y * _bc(weight)
    if bias is not None:
        y = y + _bc(bias)
    return y.to(input.dtype)


def _fp32_group_norm_nhwc(input, num_groups, weight=None, bias=None, eps=1e-5):
    # FP8 Conv2d executes inside NHWC Myelin subgraphs where NCHW reshape(B, G, -1) forces double NHWC<->NCHW Moves;
    # permuting to [B, H, W, C] -> [B, HW, G, D] stays zero-copy NHWC and avoids __myl_Gnor.
    if input.ndim != 4:
        return _fp32_group_norm(input, num_groups, weight, bias, eps)
    xh = input.permute(0, 2, 3, 1)
    y = xh.float().reshape(input.shape[0], -1, num_groups, int(input.shape[1]) // num_groups)
    mean = y.mean(dim=(1, 3), keepdim=True)
    diff = y - mean
    var = (diff * diff).mean(dim=(1, 3), keepdim=True)
    y = (diff * torch.rsqrt(var + eps)).reshape_as(xh)
    if weight is not None:
        y = y * weight.float()
    if bias is not None:
        y = y + bias.float()
    return y.to(input.dtype).permute(0, 3, 1, 2)


@contextlib.contextmanager
def _traceable_attention(*, nhwc_group_norm: bool = False):
    gn = _fp32_group_norm_nhwc if nhwc_group_norm else _fp32_group_norm
    swaps = [(F, "scaled_dot_product_attention", _sdpa), (F, "group_norm", gn)]
    originals = [(owner, name, getattr(owner, name)) for owner, name, _ in swaps]
    for owner, name, fn in swaps:
        setattr(owner, name, fn)
    try:
        with compat.patch_attention(_optimized_attention):
            yield
    finally:
        for owner, name, fn in originals:
            setattr(owner, name, fn)


def _randomize(model, device):
    # Distinct finite non-zero weights keep TorchScript from deduplicating/renaming weight inputs.
    if getattr(model, "_trt_shared_slabs", None):
        return model
    is_cuda = torch.device(device).type == "cuda"
    for idx, t in enumerate(model.state_dict(keep_vars=True).values()):
        if t.is_floating_point():
            if is_cuda:
                t.normal_(0, 0.02)
            else:
                t.fill_(0.01 + (idx % 8191) * 1e-4)
    return model


def _export_onnx_mem(model, args, **kwargs):
    import onnx

    buf = io.BytesIO()
    torch.onnx.export(model, args, buf, **kwargs)
    return onnx.load_from_string(buf.getvalue())


def _scale_fill_and_prefix(elem_type: int, s_idx: int) -> tuple:
    import onnx

    if elem_type == onnx.TensorProto.UINT8:
        return b"\x7f", bytes((96 + (s_idx % 64), 96 + ((s_idx // 64) % 64)))
    if elem_type == onnx.TensorProto.FLOAT8E4M3FN:
        return b"\x38", bytes((0x20 + (s_idx % 64), 0x20 + ((s_idx // 64) % 64)))
    if elem_type == onnx.TensorProto.BFLOAT16:
        return b"\x80\x3f", struct.pack("<HH", 0x3501 + (s_idx % 4096), 0x3F80 + ((s_idx // 4096) % 512))
    if elem_type == onnx.TensorProto.FLOAT16:
        return struct.pack("<e", 1.0), struct.pack("<HH", 0x3001 + (s_idx % 4096), 0x3C00 + ((s_idx // 4096) % 1024))
    if elem_type == onnx.TensorProto.FLOAT:
        return struct.pack("<f", 1.0), struct.pack("<f", 1.0 + (s_idx + 1) * 1e-4)
    raise ValueError(f"Unsupported dummy scale elem_type {elem_type}")


def _weightless_graph(
    onnx_path: str,
    input_names,
    agree_with,
    quiet: bool = False,
    *,
    quantize_precision: str = None,
    act_dtype: torch.dtype = None,
    weight_bytes_out: list = None,
    arch: Arch = None,
    model=None,
    fuse_linears: bool = False,
) -> dict:
    # Turns weight inputs into initializers backed by one small sparse file of zeros: TensorRT identifies weights by
    # file offset, so each starts PLACEHOLDER_STRIDE bytes after the previous (scales overlap per-dtype in positive-normal regions).
    import onnx

    from . import graph as graph_mod

    if model is None:
        model = onnx.load(onnx_path)
    graph = model.graph
    input_set = set(input_names)

    def _prune_inputs(g, keep_fn):
        kept = [v for v in g.input if keep_fn(v)]
        if len(kept) != len(g.input):
            del g.input[:]
            g.input.extend(kept)

    used = {name for node in graph.node for name in node.input}
    shapes = {}

    def _keep_initial(v):
        if v.name in input_set:
            return True
        if v.name in used:
            shapes[v.name] = [d.dim_value for d in v.type.tensor_type.shape.dim]
            return True
        return False

    _prune_inputs(graph, _keep_initial)
    wrong = [k for k, s in shapes.items() if any(other.get(k) != s for other in agree_with)]
    if wrong:
        raise RuntimeError(f"{len(wrong)} exported weights don't match the loaded model's (e.g. {wrong[0]})")
    # Rewrite trt_ext opset-23 ops to standard domain before graph.tidy() so ONNX shape inference propagates past them.
    if any(n.domain == "trt_ext" for n in graph.node):
        for n in graph.node:
            if n.domain == "trt_ext":
                n.domain = ""
        kept_ops = [imp for imp in model.opset_import if imp.domain != "trt_ext"]
        del model.opset_import[:]
        model.opset_import.extend(kept_ops)
        quant.ensure_opset(model, 23, 11)
    start = time.time()
    backup = model.SerializeToString()
    shapes_backup = dict(shapes)
    try:
        before, after = graph_mod.tidy(
            model, shapes, fuse_linears=fuse_linears, quantize_precision=quantize_precision, arch=arch
        )
        if not quiet:
            logger.debug(f"Tidied {os.path.basename(onnx_path)} from {before:,} to {after:,} nodes in {duration(time.time() - start)}.")
    except Exception as e:
        model = onnx.load_from_string(backup)
        graph = model.graph
        shapes = shapes_backup
        logger.warning(f"Couldn't tidy {os.path.basename(onnx_path)}, so it's built as exported: {e}", exc_info=logger.isEnabledFor(logging.DEBUG))
    del backup, shapes_backup
    used = {name for node in graph.node for name in node.input}
    _prune_inputs(graph, lambda v: (shapes.pop(v.name, None), False)[1] if (v.name in shapes and v.name not in used) else True)

    if quantize_precision and quant.is_quantized_precision(quantize_precision):
        quant.quantize_onnx_graph(model, quantize_precision, act_dtype or torch.bfloat16, shapes=shapes, arch=arch)

    data_name = os.path.basename(onnx_path) + ".zeros"
    end = total_bytes = 0
    real_inputs, regular_inputs, scale_inputs = [], [], []
    for value in graph.input:
        if value.name not in shapes:
            real_inputs.append(value)
        elif quant.is_any_scale_weight(value.name):
            scale_inputs.append(value)
        else:
            regular_inputs.append(value)
    del graph.input[:]
    graph.input.extend(real_inputs)

    def _add_external_init(value, offset: int):
        nonlocal end, total_bytes
        t = value.type.tensor_type
        dims = [d.dim_value for d in t.shape.dim]  # graph shape can differ from checkpoint (see graph._unsqueezed_weights)
        nbytes = quant.onnx_tensor_nbytes(t.elem_type, dims)
        total_bytes += nbytes
        end = max(end, offset + nbytes)
        init = graph.initializer.add()
        init.name, init.data_type, init.data_location = value.name, t.elem_type, onnx.TensorProto.EXTERNAL
        init.dims.extend(dims)
        for key, val in (("location", data_name), ("offset", str(offset)), ("length", str(nbytes))):
            entry = init.external_data.add()
            entry.key, entry.value = key, val
        return t.elem_type, nbytes

    for index, value in enumerate(regular_inputs):
        _add_external_init(value, index * PLACEHOLDER_STRIDE)

    # Overlap dummy scales per elem_type at PLACEHOLDER_STRIDE: every element in every tensor stays a valid positive
    # normal value of its own elem_type while each scale has a unique offset & leading prefix (cuts MOSS .zeros ~40x).
    scale_groups = {}
    for value in scale_inputs:
        scale_groups.setdefault(value.type.tensor_type.elem_type, []).append(value)

    scale_regions = []
    for elem_type, items in scale_groups.items():
        region_base = staging.align16(end)
        region_end = region_base
        sizes = []
        for s_idx, value in enumerate(items):
            off = region_base + s_idx * PLACEHOLDER_STRIDE
            _, nbytes = _add_external_init(value, off)
            sizes.append(nbytes)
            region_end = max(region_end, off + nbytes)
        region_len = region_end - region_base
        if region_len > 0:
            one, _ = _scale_fill_and_prefix(elem_type, 0)
            units = (region_len + len(one) - 1) // len(one)
            buf = bytearray((one * units)[:region_len])
            for s_idx, nbytes in enumerate(sizes):
                if nbytes <= 0:
                    continue
                _, prefix = _scale_fill_and_prefix(elem_type, s_idx)
                local = s_idx * PLACEHOLDER_STRIDE
                take = min(nbytes, len(prefix), region_len - local)
                if take > 0:
                    buf[local : local + take] = prefix[:take]
            scale_regions.append((region_base, buf))

    with open(os.path.join(os.path.dirname(onnx_path), data_name), "wb") as f:
        f.truncate(end)
        for offset, raw in scale_regions:
            f.seek(offset)
            f.write(raw)
    onnx.save(model, onnx_path)
    if weight_bytes_out is not None:
        weight_bytes_out.append(total_bytes)
    return shapes


def _loaded_shapes(patcher) -> dict:
    backup = getattr(patcher, "backup", None) or {}
    return {
        k: list(staging.logical_shape(compat.backup_weight(backup, "diffusion_model." + k, v)))
        for k, v in compat.module_params(patcher.model.diffusion_model).items()
    }


def _finish_export(model) -> dict:
    return {k: list(v.shape) for k, v in model.state_dict(keep_vars=True).items()}


def _release_export_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _as_shallow(unet, x, timesteps, context, *rest):
    rest, tracked = rest[: -len(fresh.INPUTS)], dict(zip(fresh.INPUTS, rest[-len(fresh.INPUTS):]))
    y, deep = rest if len(rest) == 2 else (None, rest[0])
    return fresh.shallow(lambda sample, t: speed.shallow_forward(unet, sample, t, context, y, deep), x, timesteps, tracked)


def _trace_device(requested_device, label: str = "ONNX"):
    dev = torch.device(requested_device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return dev
    try:
        free_vram = int(torch.cuda.mem_get_info(dev)[0])
    except Exception:
        free_vram = 0
    # Shared-slab weightless tracing uses <150 MiB VRAM even for 5B-20B DiTs; only fall back to CPU if GPU is nearly full.
    if free_vram < (512 << 20):
        logger.debug(f"Tracing {label} ONNX on CPU ({gib(free_vram)} free VRAM).")
        return torch.device("cpu")
    return dev


def _finalize_onnx_pair(
    arch: Arch,
    patcher,
    exported: dict,
    full_path: str,
    full_names: list,
    full_model,
    full_quant_prec,
    shallow_path: str,
    shallow_names: list,
    shallow_ref: list,
    shallow_quant_prec,
    act_dtype,
    shallow_label: str,
) -> tuple:
    _release_export_memory()
    loaded = _loaded_shapes(patcher)
    shallow_shapes = None
    wb_shallow = []
    shallow_model = shallow_ref[0] if shallow_ref else None
    if shallow_ref:
        shallow_ref[0] = None
    if shallow_model is not None:
        try:
            # Prepare shallow BEFORE unet so a shallow failure still strips the extra output from unet.onnx.
            shallow_shapes = _weightless_graph(
                shallow_path, shallow_names, (exported, loaded),
                quantize_precision=shallow_quant_prec, act_dtype=act_dtype, weight_bytes_out=wb_shallow,
                arch=arch, model=shallow_model, fuse_linears=True,
            )
        except Exception as e:
            logger.warning(f"Couldn't prepare {shallow_label}, building without shallow engine: {e}", exc_info=logger.isEnabledFor(logging.DEBUG))
            shallow_shapes = None
            del full_model.graph.output[1:]
        finally:
            del shallow_model
    wb_full = []
    full_shapes = _weightless_graph(
        full_path, full_names, (exported, loaded),
        quantize_precision=full_quant_prec, act_dtype=act_dtype, weight_bytes_out=wb_full,
        arch=arch, model=full_model, fuse_linears=True,
    )
    return full_shapes, shallow_shapes, (wb_full[0] if wb_full else None), (wb_shallow[0] if wb_shallow else 0)


def _export_dit_onnx(arch: Arch, patcher, folder: str, device, precision: str) -> dict:
    from ..dit import models as dit_models, specs as dit_specs

    spec = dit_specs.spec_for(arch.kind)
    if spec is None:
        raise ValueError(f"Unsupported DiT kind {arch.kind!r}")
    act_dtype = quant.compute_dtype(precision, arch=arch)
    trace_dev = _trace_device(device, "DiT")
    model = inputs = cd_sample = onnx_model = shallow_model = None
    try:
        model = _randomize(compat.fresh_dit(arch.kind, unet_config(patcher), trace_dev, act_dtype, shared=True), trace_dev)
        onnx_path = os.path.join(folder, "unet.onnx")
        shallow_path = os.path.join(folder, "shallow.onnx")
        names, inputs, axes = spec.trace_inputs(arch, model, act_dtype, trace_dev)
        want_shallow = dit_specs.supports_core_split(arch.kind, model)
        dit_core_info = None
        axes_full = dict(axes)

        use_op23 = precision == quant.BF16 and arch.kind in ("anima", "moss_image")
        logger.info(f"Exporting the {arch.name} DiT to ONNX ({quant.LABELS.get(precision, precision)}).")
        with _traceable_attention(), dit_models.opset23_context(use_op23), fast_weightless_export(), quiet_warnings():
            if want_shallow:
                try:
                    _, cd_sample = spec.trace_forward(model, *inputs, attn_fn=_optimized_attention, core_mode="full")
                    if cd_sample is None:
                        want_shallow = False
                    else:
                        dit_core_info = {"hidden_dim": int(cd_sample.shape[-1])}
                        axes_full["core_delta"] = {0: "batch", 1: "core_tokens"}
                except Exception as e:
                    logger.warning(f"Couldn't probe {arch.name} for Split-Depth Speed Hacks, building without shallow engine: {e}", exc_info=logger.isEnabledFor(logging.DEBUG))
                    want_shallow, cd_sample, dit_core_info = False, None, None
            while True:
                try:
                    kw = {"core_mode": "full"} if want_shallow else {}
                    full_fn = lambda m, *args, _kw=kw: spec.trace_forward(m, *args, attn_fn=_optimized_attention, **_kw)
                    model.forward = types.MethodType(full_fn, model)
                    onnx_model = _export_onnx_mem(
                        model, inputs, input_names=names,
                        output_names=["latent", "core_delta"] if want_shallow else ["latent"],
                        dynamic_axes=axes_full if want_shallow else axes, **ONNX_KWARGS,
                    )
                    break
                except Exception as e:
                    if want_shallow:
                        logger.warning(f"Couldn't export {arch.name} for Split-Depth Speed Hacks, building without shallow engine: {e}", exc_info=logger.isEnabledFor(logging.DEBUG))
                        want_shallow, cd_sample, dit_core_info = False, None, None
                        axes_full.pop("core_delta", None)
                    else:
                        raise
                finally:
                    with contextlib.suppress(AttributeError):
                        del model.forward
            if want_shallow and cd_sample is not None:
                try:
                    shallow_fn = lambda m, *args: spec.trace_forward(m, *args[:-1], attn_fn=_optimized_attention, core_mode="shallow", core_delta=args[-1])
                    model.forward = types.MethodType(shallow_fn, model)
                    shallow_model = _export_onnx_mem(
                        model, (*inputs, cd_sample), input_names=names + ["core_delta"],
                        output_names=["latent"], dynamic_axes=axes_full, **ONNX_KWARGS,
                    )
                except Exception as e:
                    logger.warning(f"Couldn't export {arch.name}'s Split-Depth shallow graph, building without shallow engine: {e}", exc_info=logger.isEnabledFor(logging.DEBUG))
                    want_shallow, dit_core_info, shallow_model = False, None, None
                    del onnx_model.graph.output[1:]
                finally:
                    with contextlib.suppress(AttributeError):
                        del model.forward

        exported = _finish_export(model)
        model = inputs = cd_sample = None
        shallow_ref = [shallow_model if want_shallow else None]
        shallow_model = None
        full_shapes, shallow_shapes, wb_full, wb_shallow = _finalize_onnx_pair(
            arch, patcher, exported,
            onnx_path, names, onnx_model, precision,
            shallow_path, names + ["core_delta"], shallow_ref, precision,
            act_dtype, f"{arch.name}'s Split-Depth shallow graph",
        )
        onnx_model = None
    except BaseException:
        model = inputs = cd_sample = onnx_model = shallow_model = None
        _release_export_memory()
        raise
    if shallow_shapes is None:
        dit_core_info = None
    return {
        "unet": full_shapes,
        "shallow": shallow_shapes,
        "deep": None,
        "dit_core": dit_core_info,
        "weight_bytes": wb_full,
        "shallow_weight_bytes": wb_shallow,
        "precision": precision,
    }


@common.inference_mode
def export_onnx(arch: Arch, patcher, folder: str, device=None, precision: str = None) -> dict:
    device = device or common.device()
    prec = precision or store.active_precision(arch, patcher)
    if arch.is_dit:
        return _export_dit_onnx(arch, patcher, folder, device, prec)
    act_dtype = quant.compute_dtype(prec, arch=arch)
    q_prec = prec if quant.is_quantized_precision(prec) else None
    trace_dev = _trace_device(device, "UNet")
    unet = inputs = deep = ctrl_inputs = unet_model = shallow_model = None
    try:
        unet = _randomize(compat.fresh_unet(unet_config(patcher), trace_dev, act_dtype, shared=True), trace_dev)
        names = [n for n in INPUTS if n != "y" or arch.adm_channels]
        inputs = [
            torch.randn(2, arch.in_channels, 32, 40, dtype=act_dtype, device=trace_dev),
            torch.rand(2, device=trace_dev) * 999,  # FP32: FP16 can't represent fractional timesteps near 1000
            torch.randn(2, 77, arch.context_dim, dtype=act_dtype, device=trace_dev),
        ]
        if arch.adm_channels:
            inputs.append(torch.randn(2, arch.adm_channels, dtype=act_dtype, device=trace_dev))
        paths = {"unet": os.path.join(folder, "unet.onnx"), "shallow": os.path.join(folder, "shallow.onnx")}
        axes = {k: v for k, v in DYNAMIC_AXES.items() if k in names or k == "latent"}
        logger.info(f"Exporting the {arch.name} UNet to ONNX ({quant.LABELS.get(prec, prec)}).")
        shallow = True
        ctrl_slots = []
        full_names = list(names)
        with _traceable_attention(nhwc_group_norm=q_prec == quant.FP8), fast_weightless_export(), quiet_warnings():
            try:
                deep, ctrl_slots = speed.probe_control_slots(unet, *inputs)
                scale = inputs[0].shape[2] // deep.shape[2]
                axes["deep"] = {0: "batch", 2: "height", 3: "width"} if scale == 1 else {0: "batch", 2: "deep_height", 3: "deep_width"}
                info = {"channels": int(deep.shape[1]), "scale": int(scale), "branch": speed.BRANCH, "latent_channels": int(unet.out_channels)}
            except Exception as e:
                logger.warning(f"Couldn't export the UNet for Speed Hacks, so these engines are built without them: {e}", exc_info=logger.isEnabledFor(logging.DEBUG))
                shallow, deep, info, ctrl_slots = False, None, None, []
                axes.pop("deep", None)

            ctrl_inputs = []
            full_axes = dict(axes)
            if ctrl_slots:
                base_h, base_w = int(inputs[0].shape[2]), int(inputs[0].shape[3])
                for slot in ctrl_slots:
                    cname, sc, ch = slot["name"], max(1, int(slot["scale"])), int(slot["channels"])
                    ctrl_inputs.append(torch.randn(2, ch, max(1, math.ceil(base_h / sc)), max(1, math.ceil(base_w / sc)), dtype=act_dtype, device=trace_dev))
                    full_axes[cname] = {0: "batch", 2: "height", 3: "width"} if sc == 1 else {0: "batch", 2: f"ctrl_h_{sc}", 3: f"ctrl_w_{sc}"}
                full_names = names + [s["name"] for s in ctrl_slots]

            def _make_full_forward(with_deep: bool):
                has_y = bool(arch.adm_channels)
                slots_tuple = tuple((s["kind"], int(s["index"])) for s in ctrl_slots)

                def _fwd(self, x, timesteps, context, *rest):
                    y, ctrl_args = (rest[0], rest[1:]) if has_y else (None, rest)
                    c_in = c_out = c_mid = None
                    if ctrl_args:
                        c_in, c_out = {}, {}
                        for (kind, idx), tensor in zip(slots_tuple, ctrl_args):
                            if kind == "input":
                                c_in[idx] = tensor
                            elif kind == "middle":
                                c_mid = tensor
                            elif kind == "output":
                                c_out[idx] = tensor
                    out, d = speed.full_forward(self, x, timesteps, context, y, ctrl_in=c_in, ctrl_mid=c_mid, ctrl_out=c_out)
                    return (out, d) if with_deep else out

                return _fwd

            while True:
                try:
                    if shallow or ctrl_slots:
                        unet.forward = types.MethodType(_make_full_forward(shallow), unet)  # on the UNet itself so the weights keep their names
                        unet_model = _export_onnx_mem(
                            unet, (*inputs, *ctrl_inputs), input_names=full_names,
                            output_names=["latent", "deep"] if shallow else ["latent"], dynamic_axes=full_axes, **ONNX_KWARGS,
                        )
                    else:
                        with contextlib.suppress(AttributeError):
                            del unet.forward
                        unet_model = _export_onnx_mem(unet, tuple(inputs), input_names=names, output_names=["latent"], dynamic_axes=axes, **ONNX_KWARGS)
                    break
                except Exception as e:
                    with contextlib.suppress(AttributeError):
                        del unet.forward
                    if shallow:
                        logger.warning(f"Couldn't export the UNet for Speed Hacks, so these engines are built without them: {e}", exc_info=logger.isEnabledFor(logging.DEBUG))
                        shallow, deep, info = False, None, None
                        axes.pop("deep", None)
                        full_axes.pop("deep", None)
                    elif ctrl_slots:
                        logger.warning(f"Couldn't export ControlNet residual inputs for this UNet, falling back to plain export: {e}", exc_info=logger.isEnabledFor(logging.DEBUG))
                        ctrl_slots, ctrl_inputs, full_names = [], [], list(names)
                    else:
                        raise
            try:
                if shallow:
                    F.group_norm = _fp32_group_norm  # shallow UNet stays FP16 (NCHW GroupNorm avoids NHWC overhead)
                    unet.forward = types.MethodType(_as_shallow, unet)
                    shallow_model = _export_onnx_mem(
                        unet, (*inputs, deep, *fresh.example_inputs(inputs[0], info["latent_channels"])), input_names=names + ["deep", *fresh.INPUTS],
                        output_names=fresh.OUTPUTS, dynamic_axes={**axes, **fresh.dynamic_axes()}, **ONNX_KWARGS,
                    )
            except Exception as e:
                logger.warning(f"Couldn't export the UNet's Speed Hacks part, so these engines are built without it: {e}", exc_info=logger.isEnabledFor(logging.DEBUG))
                shallow, info = False, None
                del unet_model.graph.output[1:]
            finally:
                with contextlib.suppress(AttributeError):
                    del unet.forward
        exported = _finish_export(unet)
        unet = inputs = deep = ctrl_inputs = None
        shallow_ref = [shallow_model if shallow else None]
        shallow_model = None
        unet_shapes, shallow_shapes, wb_unet, wb_shallow = _finalize_onnx_pair(
            arch, patcher, exported,
            paths["unet"], full_names, unet_model, q_prec,
            paths["shallow"], names + ["deep", *fresh.INPUTS], shallow_ref, None,
            act_dtype, "the UNet's Speed Hacks part",
        )
        unet_model = None
    except BaseException:
        unet = inputs = deep = ctrl_inputs = unet_model = shallow_model = None
        _release_export_memory()
        raise
    if shallow_shapes is None:
        info = None
    return {
        "unet": unet_shapes,
        "shallow": shallow_shapes,
        "deep": info,
        "ctrl_slots": ctrl_slots,
        "weight_bytes": wb_unet,
        "shallow_weight_bytes": wb_shallow,
        "precision": prec,
    }


def _builder_env() -> dict:
    # Drops tcmalloc from LD_PRELOAD (webui.sh preloads it): it's slow to return the memory a build frees to the system.
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", TRT_BUILDER_PARENT_PID=str(os.getpid()))
    preload = [p for p in re.split(r"[\s:]+", env.get("LD_PRELOAD", "")) if p]
    if any("tcmalloc" in os.path.basename(p) for p in preload):
        preload = [p for p in preload if "tcmalloc" not in os.path.basename(p)]
        if preload:
            env["LD_PRELOAD"] = ":".join(preload)
        else:
            del env["LD_PRELOAD"]
    try:
        index = common.device().index
        if index is None:
            return env
    except Exception:
        return env
    visible = [d.strip() for d in env.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
    if not visible:
        env["CUDA_VISIBLE_DEVICES"] = str(index)
    elif index < len(visible):
        env["CUDA_VISIBLE_DEVICES"] = visible[index]
    return env


def _memory_short():
    try:
        from ..engine import refits

        available, swap, total = refits.memory()
    except Exception:
        return None
    free = available + swap
    if free >= max(MEMORY_RESERVE, total // 20):
        return None
    return f"Stopped before the system ran out of memory ({gib(free)} of RAM and swap left). Build fewer or narrower profiles, or close other programs."


def _exited(proc) -> bool:
    # WNOWAIT: doesn't reap the builder, so its PID/PGID stays reserved until _reap_tree finishes killing grandchildren.
    if os.name == "nt":
        return proc.poll() is not None
    try:
        return os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG) is not None
    except ChildProcessError:
        return True


def _kill_tree(proc):
    if os.name == "nt":
        with contextlib.suppress(OSError):
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with contextlib.suppress(OSError):
            proc.kill()
    else:
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGKILL)


def _reap_tree(proc, *, kill: bool = True, timeout: float = 5.0):
    if proc.returncode is None:
        if kill:
            _kill_tree(proc)
        elif os.name != "nt":
            deadline = time.monotonic() + timeout
            while not _exited(proc) and time.monotonic() < deadline:
                time.sleep(0.05)
            _kill_tree(proc)
        with contextlib.suppress(Exception):
            proc.wait(timeout=timeout)
        if proc.returncode is None:
            _kill_tree(proc)
            with contextlib.suppress(Exception):
                proc.wait(timeout=2)
    _close_pipes(proc)


def _spawn_builder(extra_args: list):
    from . import builder

    return subprocess.Popen(
        [sys.executable, "-u", os.path.abspath(builder.__file__), *extra_args],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=_builder_env(),
        text=True, encoding="utf-8", errors="replace", bufsize=1,
        start_new_session=os.name != "nt",
    )


def _close_pipes(proc):
    for stream in (proc.stdin, proc.stdout):
        with contextlib.suppress(Exception):
            stream.close()


def _consume_builder_stdout(stdout, progress, *, stop_on_result: bool = False) -> tuple:
    from . import builder

    result, got_result = {}, False
    for line in stdout:
        if line.startswith(builder.PROGRESS):
            if progress is not None:
                with contextlib.suppress(Exception):
                    message = json.loads(line[len(builder.PROGRESS):])
                    progress(message["fraction"], message["text"])
        elif line.startswith(builder.LOG):
            with contextlib.suppress(Exception):
                message = json.loads(line[len(builder.LOG):])
                logger.log(logging.getLevelName(message["level"]), message["message"])
        elif line.startswith(builder.RESULT):
            with contextlib.suppress(ValueError):
                result = json.loads(line[len(builder.RESULT):])
            got_result = True
            if stop_on_result:
                break
        elif line.strip():
            logger.debug(f"Builder: {line.rstrip()}")
    return result, got_result


def _watch_builder(proc, fn) -> tuple:
    state, lock, done_ev = {}, threading.Lock(), threading.Event()

    def stop(reason=None):
        with lock:
            if "done" not in state:
                if reason:
                    state.setdefault("reason", reason)
                if proc.returncode is None:
                    _kill_tree(proc)

    def watch():
        while not done_ev.is_set():
            if CANCEL.is_set():
                return stop("cancelled")
            if done_ev.wait(0.1):
                return
            if CANCEL.is_set():
                return stop("cancelled")
            if _exited(proc):
                if os.name != "nt":
                    stop()
                return
            if (short := _memory_short()):
                return stop(short)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        out = fn()
    finally:
        with lock:
            state["done"] = True
            reason = state.get("reason")
        done_ev.set()
        watcher.join(timeout=1.0)
    return out, reason


def run_builder(job_path: str, progress=None) -> dict:
    proc = _spawn_builder([job_path])
    ended = False
    try:
        (result, _), reason = _watch_builder(proc, lambda: _consume_builder_stdout(proc.stdout, progress))
        ended = True
    finally:
        _reap_tree(proc, kill=not ended)
    code = proc.returncode
    if CANCEL.is_set() or reason == "cancelled":
        result = {"ok": False, "error": "cancelled"}
    elif reason:
        result = {"ok": False, "error": reason}
    elif not result:
        result = {"ok": False, "error": f"the builder exited unexpectedly (code {code})"}
    result["ok"] = bool(result.get("ok")) and code == 0
    return result


_ORIG_RUN_BUILDER = run_builder
_active_worker = None


class _BuilderWorker:
    # Persistent builder.py --worker subprocess reusing one TRT Builder, CUDA/cuBLAS/Myelin context, and timing cache
    # across all profiles, shallow engines, and VAE engines in one build(). Restarts on any error or memory warning.
    def __init__(self, cache_path: str = None):
        self.cache_path = cache_path
        self.proc = None

    def _start(self):
        self.proc = _spawn_builder(["--worker", self.cache_path] if self.cache_path else ["--worker"])

    def _kill(self):
        proc, self.proc = self.proc, None
        if proc is not None:
            _reap_tree(proc, kill=True)

    def close(self):
        proc, self.proc = self.proc, None
        if proc is None:
            return
        graceful = False
        try:
            if not _exited(proc) and proc.stdin is not None:
                proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                proc.stdin.flush()
                proc.stdin.close()
                graceful = True
        except Exception:
            pass
        _reap_tree(proc, kill=not graceful, timeout=15.0 if graceful else 5.0)

    def run(self, job: dict, progress=None, *, allow_restart: bool = True) -> dict:
        if CANCEL.is_set():
            return {"ok": False, "error": "cancelled"}
        if self.proc is None or _exited(self.proc):
            self._kill()
            if not allow_restart:
                return {"ok": False, "error": "the builder exited unexpectedly"}
            self._start()
        proc = self.proc

        def _exchange():
            try:
                proc.stdin.write(json.dumps(job) + "\n")
                proc.stdin.flush()
                return _consume_builder_stdout(proc.stdout, progress, stop_on_result=True)
            except Exception as e:
                return {"ok": False, "error": str(e) or type(e).__name__}, False

        (result, got_result), reason = _watch_builder(proc, _exchange)
        if CANCEL.is_set() or reason == "cancelled":
            self._kill()
            return {"ok": False, "error": "cancelled"}
        if reason:
            self._kill()
            return {"ok": False, "error": reason}
        if not got_result or not result:
            if result and not _exited(proc):
                self._kill()
                return result
            self.proc = None
            _reap_tree(proc, kill=False, timeout=2.0)
            code = proc.returncode
            if result and code is None:
                return result
            return {"ok": False, "error": f"the builder exited unexpectedly (code {code})"}
        ok = bool(result.get("ok"))
        result["ok"] = ok
        # Reclaim GPU state immediately on failure or memory pressure so retries start clean.
        if not ok or (result.get("memory_warnings") or 0) > 0:
            self.close()
        return result


@contextlib.contextmanager
def builder_session(cache_path: str = None):
    global _active_worker
    if _active_worker is not None:
        yield _active_worker
        return
    worker = _BuilderWorker(cache_path)
    _active_worker = worker
    try:
        yield worker
    finally:
        if _active_worker is worker:
            _active_worker = None
        worker.close()


def _run_job(job: dict, path: str, step) -> dict:
    if _active_worker is not None and run_builder is _ORIG_RUN_BUILDER:
        return _active_worker.run(job, step)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(job, f)
    return run_builder(path, step)


def _build_plan(job: dict, folder: str, step, strip: bool = True) -> dict:
    job_path = os.path.join(folder, "job.json")
    for s in ((True, False) if strip else (False,)):
        result = _run_job({**job, "strip": s}, job_path, step)
        result["stripped"] = s
        if not result.get("retry_without_strip"):
            return result
        logger.info("TensorRT couldn't leave the weights out of the engine, so it's building one with placeholder weights: a larger file, as fast.")
    return result


def _build_batch(batch_job: dict, folder: str, step) -> dict:
    items = batch_job.get("jobs") or []
    use_par = (
        batch_job.get("parallel")
        and len(items) >= 4
        and run_builder is _ORIG_RUN_BUILDER
        and os.environ.get("TRT_EXTENSION_PARALLEL_STRIPS", "1").lower() not in ("0", "false", "no")
    )
    if not use_par:
        return _run_job(batch_job, os.path.join(folder, "batch.json"), step)

    free_vram = 0
    with contextlib.suppress(Exception):
        free_vram = common.free(common.device(), trim=False)
    vram_workers = max(1, int(free_vram // (2 << 30))) if free_vram > 0 else 1
    ram_workers = 4
    with contextlib.suppress(Exception):
        from ..engine import refits

        avail, swap, total = refits.memory()
        if total:
            headroom = max(0, avail + swap - max(MEMORY_RESERVE, total // 20))
            ram_workers = max(1, int(headroom // (2 << 30)))
    cpu_workers = max(1, (os.cpu_count() or 2) // 2)
    n_workers = min(4, cpu_workers, vram_workers, ram_workers, len(items) // 2)
    if n_workers < 2:
        return _run_job(batch_job, os.path.join(folder, "batch.json"), step)

    import concurrent.futures

    shards = [items[w::n_workers] for w in range(n_workers)]
    cache_path = batch_job.get("timing_cache")
    primary = _active_worker
    owned = []
    workers = []
    if primary is not None:
        workers.append(primary)
    else:
        w0 = _BuilderWorker(cache_path)
        owned.append(w0)
        workers.append(w0)
    for _ in range(1, n_workers):
        extra = _BuilderWorker(cache_path)
        owned.append(extra)
        workers.append(extra)

    n_total = len(items)
    prog_lock = threading.Lock()
    shard_done = [0.0] * n_workers

    def _run_shard(idx: int) -> dict:
        shard = shards[idx]
        sub_base = {k: v for k, v in batch_job.items() if k not in ("jobs", "parallel")}
        sub_base["quiet_progress"] = True
        if idx > 0:
            # Extra workers load the timing cache read-only to avoid concurrent write contention.
            sub_base["save_timing_cache"] = False
        sub_job = {**sub_base, "jobs": shard}

        def _shard_step(frac: float, text: str):
            if step is None:
                return
            with prog_lock:
                shard_done[idx] = max(0.0, min(1.0, frac)) * len(shard)
                step(sum(shard_done) / n_total, text)

        return workers[idx].run(sub_job, _shard_step if step is not None else None, allow_restart=False)

    shard_results = []
    try:
        # Spawn worker subprocesses on the calling thread (not inside ThreadPoolExecutor) because Linux
        # PR_SET_PDEATHSIG binds to the spawning thread and would SIGKILL workers when pool threads exit.
        if not CANCEL.is_set():
            for w in workers:
                if w.proc is None or _exited(w.proc):
                    w._kill()
                    w._start()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="trt-strip-build") as ex:
            shard_results = [f.result() for f in [ex.submit(_run_shard, i) for i in range(n_workers)]]
    finally:
        for w in owned:
            with contextlib.suppress(Exception):
                w.close()

    all_res, mem_warn, first_err, retry_no_strip, failed_key = [], 0, None, False, None
    for res in shard_results:
        all_res.extend(res.get("results") or ())
        mem_warn += res.get("memory_warnings") or 0
        if not res.get("ok") and first_err is None:
            first_err = res.get("error") or "strip build failed"
            retry_no_strip = bool(res.get("retry_without_strip"))
            failed_key = res.get("failed_key")
    if first_err is not None:
        return {
            "ok": False,
            "error": first_err,
            "results": all_res,
            "memory_warnings": mem_warn,
            "retry_without_strip": retry_no_strip,
            "failed_key": failed_key,
        }
    return {"ok": True, "error": None, "results": all_res, "memory_warnings": mem_warn}


SHALLOW_SHARE = 0.15


def build(
    arch: Arch,
    patcher,
    todo: list,
    optimization_level=None,
    progress=None,
    mode=store.PER_PROFILE,
    profiles=None,
    precision: str = None,
    *,
    force: bool = False,
    vae_only: bool = False,
) -> dict:
    from ..runtime import hooks as runtime
    from ..vae import records as vae_mod
    from ..vae import build as vae_build

    if CANCEL.is_set():
        return {"ok": False, "error": "cancelled", "records": [], "memory_warnings": 0, "hack_errors": [], "vae": None, "vae_error": None}
    common.trt_version()
    runtime.release_all()
    common.inference_mode(common.mm().unload_all_models)()
    common.mm().soft_empty_cache(force=True)
    folder = store.work_dir(arch)
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder, exist_ok=True)
    prec = precision or store.active_precision(arch, patcher)
    records, result, memory_warnings, hack_errors = [], {"ok": True}, 0, []
    before = {r.engine_key: r for r in store.engines(arch.id, precision=prec)}
    vae_part = vae_mod.needs_build(arch, profiles, force=bool(force)) if profiles else ""
    merged = mode == store.MERGED
    groups = [] if vae_only else (([todo] if todo else []) if merged else [[item] for item in todo])
    total = len(groups) + (1 if vae_part else 0)
    vae_record = vae_error = None
    from ..dit import specs as dit_specs

    module = getattr(getattr(patcher, "model", None), "diffusion_model", None)
    expect_shallow = (not arch.is_dit) or (module is not None and dit_specs.supports_core_split(arch.kind, module))
    try:
        graphs = shapes = None
        if groups:
            if progress:
                progress(0.0, f"Exporting the {arch.name} graph" if arch.is_dit else "Exporting the UNet graphs")
            graphs = export_onnx(arch, patcher, folder, precision=prec)
            shapes = graphs["unet"]
        unet_opt = optimization_level
        if env_opt := os.environ.get("TRT_EXTENSION_OPT_LEVEL", "").strip():
            with contextlib.suppress(ValueError):
                unet_opt = max(0, min(5, int(env_opt)))
        if unet_opt is None and not arch.is_dit:
            unet_opt = 2
        shallow_opt = min(int(unet_opt), 1) if unet_opt is not None else 1
        with builder_session(store.timing_cache_path()):
            for n, group in enumerate(groups):
                if CANCEL.is_set():
                    result = {"ok": False, "error": "cancelled"}
                    break
                start = time.time()
                prec_note = f" [{quant.LABELS.get(prec, prec)}]"
                what = f"merged {arch.name} engine{prec_note}" if merged else f"{arch.name} engine for profile {group[0][0] + 1}{prec_note}"
                step = shallow_step = None
                if progress:
                    title = (f"Merged engine, {len(group)} profiles" if merged else f"Profile {group[0][0] + 1} ({n + 1} of {len(groups)} to build)")
                    share = 1 - SHALLOW_SHARE if graphs["shallow"] is not None else 1
                    step = lambda f, t, n=n, title=title, share=share: progress((n + share * f) / total, f"{title}: {t}")
                    shallow_step = lambda f, t, n=n, title=title: progress((n + 1 - SHALLOW_SHARE + SHALLOW_SHARE * f) / total, f"{title}, Speed Hacks part: {t}")
                unet_shapes = [p.engine_shapes(arch, module, ctrl_slots=graphs.get("ctrl_slots")) for _, p in group]
                unet_dist = True if not arch.is_dit and len(unet_shapes) <= 1 and not os.environ.get("TRT_EXTENSION_DISTRIBUTIVE", "").strip() else None
                job = {
                    "onnx": os.path.join(folder, "unet.onnx"),
                    "plan": os.path.join(folder, "engine.plan"),
                    "weights": sorted(shapes),
                    "profiles": unet_shapes,
                    "timing_cache": store.timing_cache_path(),
                    "optimization_level": unet_opt,
                    "distributive": unet_dist,
                }
                if merged:
                    logger.info(f"Building the {what} for {len(group)} profiles: " + "; ".join(p.describe() for _, p in group))
                else:
                    logger.info(f"Building the {what} ({n + 1} of {len(groups)}): {group[0][1].describe()}")
                result = _build_plan(job, folder, step)
                memory_warnings += result.get("memory_warnings") or 0
                if not result["ok"]:
                    if result.get("error") != "cancelled":
                        logger.error(f"Couldn't build the {what}: {result.get('error')}")
                    break
                hacks = shallow_plan = hack_error = None
                if expect_shallow:
                    if graphs["shallow"] is not None:
                        if arch.is_dit:
                            shallow_profiles = [
                                dit_specs.dit_shallow_shapes(arch.kind, s, graphs["dit_core"]["hidden_dim"])
                                for s in unet_shapes
                            ]
                        else:
                            shallow_profiles = [{**speed.shallow_shapes(s, graphs["deep"]), **fresh.input_shapes(s, graphs["deep"]["latent_channels"])} for s in unet_shapes]
                        shallow_job = {
                            **job,
                            "onnx": os.path.join(folder, "shallow.onnx"),
                            "plan": os.path.join(folder, "shallow.plan"),
                            "weights": sorted(graphs["shallow"]),
                            "profiles": shallow_profiles,
                            "optimization_level": shallow_opt,
                            "distributive": False,
                            **({} if arch.is_dit else {"exact_fp32": True}),
                        }
                        logger.info(f"Building the {what}'s Speed Hacks part.")
                        shallow = _build_plan(shallow_job, folder, shallow_step)
                        memory_warnings += shallow.get("memory_warnings") or 0
                        if shallow.get("error") == "cancelled" or CANCEL.is_set():
                            result = {"ok": False, "error": "cancelled"}
                            break
                        if shallow["ok"]:
                            shallow_plan = shallow_job["plan"]
                            fallback_wb = sum(math.prod(graphs["shallow"][w]) * 2 for w in shallow_job["weights"])
                            hacks = {
                                "shapes": shallow_job["profiles"],
                                "weights": shallow_job["weights"],
                                "weight_bytes": int(graphs.get("shallow_weight_bytes") or fallback_wb),
                                "stripped": shallow["stripped"],
                                **({"dit_core": dit_math.DIT_CORE_SIGNATURE, "core": graphs["dit_core"]} if arch.is_dit else {"deep": graphs["deep"], "fresh": fresh.SIGNATURE}),
                            }
                        else:
                            hack_error = str(shallow.get("error"))
                            what_hacks = "Split-Depth Speed Hacks part, so it runs without Split-Depth shallow acceleration" if arch.is_dit else "Speed Hacks part, so it runs without Speed Hacks"
                            logger.warning(f"Couldn't build the {what}'s {what_hacks}: {hack_error}")
                    else:
                        hack_error = "the shallow graph couldn't be exported"
                    if hack_error:
                        hack_errors.append(hack_error)
                if merged:
                    meta = {"mode": store.MERGED, "profiles": [p.to_dict() for _, p in group], "indexes": [i for i, _ in group], "shapes": unet_shapes}
                else:
                    meta = {"mode": store.PER_PROFILE, "profile": group[0][1].to_dict(), "index": group[0][0], "shapes": unet_shapes[0]}
                weight_bytes = int(graphs["weight_bytes"]) if graphs.get("weight_bytes") is not None else sum(math.prod(s) * 2 for s in shapes.values())
                meta.update({
                    "weights": job["weights"],
                    "weight_bytes": weight_bytes,
                    "stripped": result["stripped"],
                    "graph": store.ENGINE_VERSION,
                    "precision": prec,
                    "trt": common.trt_version(),
                    "gpu": common.gpu_tag(),
                    "gpu_name": torch.cuda.get_device_name(common.device()),
                    "created": time.strftime("%Y-%m-%d %H:%M"),
                })
                if not arch.is_dit and graphs.get("ctrl_slots"):
                    meta["ctrl_slots"] = graphs["ctrl_slots"]
                if hacks:
                    meta["speed_hacks"] = hacks
                elif expect_shallow:
                    meta["speed_hacks_error"] = hack_error
                    base_k = store.merged_key([p for _, p in group]) if merged else store.profile_key(group[0][1])
                    replaced = before.get(f"{prec}-{base_k}")
                    meta["speed_hacks_retried"] = replaced is not None and "speed_hacks_error" in replaced.meta
                records.append(store.save(arch, job["plan"], meta, shallow_plan))
                logger.info(f"Built the {what} in {duration(time.time() - start)} ({gib(records[-1].disk_bytes)}).")
            if vae_part and result["ok"]:
                if CANCEL.is_set():
                    result = {"ok": False, "error": "cancelled"}
                else:
                    start = time.time()
                    logger.info(f"Building the engines for {vae_part}.")
                    step = (lambda f, t: progress((len(groups) + f) / total, f"VAE: {t}")) if progress else None
                    vae_record, vae_error, skipped = vae_build.build(arch, profiles, folder, optimization_level, step, force=bool(force))
                    memory_warnings += skipped
                    if vae_record is not None:
                        logger.info(f"Built the VAE engines in {duration(time.time() - start)}.")
                    elif vae_error == "cancelled" or CANCEL.is_set():
                        result = {"ok": False, "error": "cancelled"}
        if memory_warnings:
            logger.info(f"TensorRT skipped {memory_warnings} kernels that needed more VRAM than was free, so the largest sizes may run a little slower.")
        return {**result, "records": records, "memory_warnings": memory_warnings, "hack_errors": hack_errors, "vae": vae_record, "vae_error": vae_error}
    finally:
        shutil.rmtree(folder, ignore_errors=True)
