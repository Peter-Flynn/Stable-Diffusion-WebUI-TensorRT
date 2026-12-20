# Cleans up the traced ONNX graph before TensorRT parses it. Export runs without constant folding (folding would
# rename the weights), so the graph holds every constant computation the tracer saw, including the shape arithmetic
# around each reshape, which TensorRT would turn into layers (about half of SDXL's ~14,000 nodes).
import collections
import functools
import math
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

MAX_FOLDED = 1 << 16  # elements: larger constant results stay as nodes, keeping the .onnx file small
_FOLDABLE = frozenset({
    "Abs", "Add", "Cast", "Ceil", "Concat", "ConstantOfShape", "Cos", "Div", "Equal", "Exp", "Expand", "Flatten", "Floor",
    "Gather", "Greater", "Identity", "Less", "Log", "Max", "Min", "Mul", "Neg", "Not", "Pow", "Range", "Reciprocal",
    "Reshape", "Sin", "Slice", "Sqrt", "Squeeze", "Sub", "Tile", "Transpose", "Unsqueeze", "Where",
})
_ONNX_TO_NP = {
    TensorProto.FLOAT: np.float32,
    TensorProto.FLOAT16: np.float16,
    TensorProto.DOUBLE: np.float64,
    TensorProto.INT8: np.int8,
    TensorProto.UINT8: np.uint8,
    TensorProto.INT16: np.int16,
    TensorProto.UINT16: np.uint16,
    TensorProto.INT32: np.int32,
    TensorProto.UINT32: np.uint32,
    TensorProto.INT64: np.int64,
    TensorProto.UINT64: np.uint64,
    TensorProto.BOOL: np.bool_,
}
_BF16_NP = None
try:
    _cand = helper.tensor_dtype_to_np_dtype(TensorProto.BFLOAT16)
    if _cand.fields is None and float(np.array([1.5], dtype=np.float32).astype(_cand).astype(np.float32)[0]) == 1.5:
        _BF16_NP = _cand
        _ONNX_TO_NP[TensorProto.BFLOAT16] = _BF16_NP
except Exception:
    _BF16_NP = None
_UNARY_NP = {
    "Abs": np.abs,
    "Neg": np.negative,
    "Not": np.logical_not,
    "Ceil": np.ceil,
    "Floor": np.floor,
    "Sqrt": np.sqrt,
    "Exp": np.exp,
    "Log": np.log,
    "Sin": np.sin,
    "Cos": np.cos,
    "Reciprocal": np.reciprocal,
}
_BINARY_NP = {
    "Add": np.add,
    "Sub": np.subtract,
    "Mul": np.multiply,
    "Equal": np.equal,
    "Greater": np.greater,
    "Less": np.less,
}


def tidy(model, weights, *, fuse_linears: bool = False, quantize_precision: str = None, arch=None) -> tuple:
    graph = model.graph
    start = len(graph.node)
    # Clear TorchScript's per-node value_info before folding so infer_shapes unifies dynamic dim_param names (e.g. "batch").
    del graph.value_info[:]
    _unsqueezed_weights(graph, set(weights))
    const_cache = {}
    for _ in range(4):  # each pass makes more shapes constant, which lets the next fold more
        if not _fold(model, graph, const_cache):
            break
    if fuse_linears and isinstance(weights, dict):
        fuse_horizontal_linears(model, weights, quantize_precision=quantize_precision, arch=arch)
    return start, len(graph.node)


def _attr(node, name, default=None):
    for a in node.attribute:
        if a.name == name:
            return helper.get_attribute_value(a)
    return default


def _rename_uses(graph, renames):
    for node in graph.node:
        for i, name in enumerate(node.input):
            if name in renames:
                node.input[i] = renames[name]


def _constants(graph, max_elems: int = None, cache: dict = None) -> dict:
    out = {}
    for n in graph.node:
        if n.op_type != "Constant" or not n.attribute or n.attribute[0].name != "value":
            continue
        t = n.attribute[0].t
        if max_elems is not None and math.prod(t.dims) > max_elems:
            continue
        name = n.output[0]
        if cache is not None and name in cache:
            out[name] = cache[name]
        else:
            arr = numpy_helper.to_array(t)
            out[name] = arr
            if cache is not None:
                cache[name] = arr
    return out


def _unsqueezed_weights(graph, weights):
    # A weight whose only use is an Unsqueeze (GroupNorm's scale and shift) becomes a graph input of the unsqueezed
    # shape instead. Same values in the same order, and TensorRT only checks a refitted weight's element count, so
    # the checkpoint's tensor still refits it as is.
    inputs = {i.name: i for i in graph.input}
    graph_outputs = {o.name for o in graph.output}
    consts = _constants(graph, max_elems=16)
    while True:
        users = collections.Counter(name for n in graph.node for name in n.input)
        gone, renames = set(), {}
        for idx, node in enumerate(graph.node):
            name = node.input[0] if node.input else None
            if name not in weights or name not in inputs or users[name] != 1:
                continue
            if node.op_type != "Unsqueeze" or len(node.input) != 2 or node.input[1] not in consts or node.output[0] in graph_outputs:
                continue
            dims = inputs[name].type.tensor_type.shape.dim
            shape = [d.dim_value for d in dims]
            rank = len(shape) + consts[node.input[1]].size
            axes = sorted(int(a) % rank for a in consts[node.input[1]].reshape(-1))
            new = list(shape)
            for a in axes:
                new.insert(a, 1)
            del dims[:]
            for n in new:
                dims.add().dim_value = n
            renames[node.output[0]] = name
            gone.add(idx)
        if not gone:
            return
        _rename_uses(graph, renames)
        kept = [n for idx, n in enumerate(graph.node) if idx not in gone]
        del graph.node[:]
        graph.node.extend(kept)


def _dims_and_dtypes(model) -> tuple:
    try:
        inferred = onnx.shape_inference.infer_shapes(model, data_prop=True).graph
    except Exception:
        return {}, {}
    dims, dtypes = {}, {}
    for vi in (*inferred.input, *inferred.value_info, *inferred.output):
        t = vi.type.tensor_type
        if t.elem_type:
            dtypes[vi.name] = t.elem_type
        if t.HasField("shape"):
            dims[vi.name] = [d.dim_value if d.HasField("dim_value") else (d.dim_param or None) for d in t.shape.dim]
    return dims, dtypes


def _eval_fast(node, values):
    op = node.op_type
    ins = [values[name] if name else None for name in node.input]
    if any(x is not None and x.dtype.fields is not None for x in ins):
        return None
    if op == "Identity":
        return [ins[0]]
    unary = _UNARY_NP.get(op)
    if unary is not None:
        return [np.asarray(unary(ins[0]))]
    binary = _BINARY_NP.get(op)
    if binary is not None:
        return [np.asarray(binary(ins[0], ins[1]))]
    if op == "Div":
        a, b = ins[0], ins[1]
        if np.issubdtype(a.dtype, np.integer):
            if np.any(b == 0):
                raise ZeroDivisionError("integer division by zero")
            if np.issubdtype(a.dtype, np.unsignedinteger):
                return [np.asarray(np.floor_divide(a, b), dtype=a.dtype)]
            if np.any(a == np.iinfo(a.dtype).min) or np.any(b == np.iinfo(b.dtype).min):
                return None
            q = np.floor_divide(np.abs(a), np.abs(b))
            return [np.asarray(np.where((a < 0) ^ (b < 0), -q, q).astype(a.dtype))]
        return [np.asarray(np.divide(a, b))]
    if op == "Pow":
        a, b = ins[0], ins[1]
        if np.issubdtype(a.dtype, np.integer):
            if np.issubdtype(b.dtype, np.integer):
                if (
                    np.any(b < 0)
                    or (a.dtype == np.uint64 and np.issubdtype(b.dtype, np.signedinteger))
                    or (b.dtype == np.uint64 and np.issubdtype(a.dtype, np.signedinteger))
                ):
                    raise ValueError("unsupported integer Pow")
                return [np.asarray(np.power(a, b), dtype=a.dtype)]
            res = np.power(a.astype(np.float64), b.astype(np.float64))
            info = np.iinfo(a.dtype)
            if not np.all(np.isfinite(res)) or np.any((res < info.min) | (res > info.max)):
                raise ValueError("non-finite or out-of-range integer Pow")
            return [np.asarray(res, dtype=a.dtype)]
        if a.dtype != b.dtype:
            return [np.asarray(np.power(a.astype(np.float64), b.astype(np.float64)), dtype=a.dtype)]
        return [np.asarray(np.power(a, b), dtype=a.dtype)]
    if op == "Max":
        return [np.asarray(functools.reduce(np.maximum, ins))]
    if op == "Min":
        return [np.asarray(functools.reduce(np.minimum, ins))]
    if op == "Where":
        return [np.asarray(np.where(ins[0], ins[1], ins[2]))]
    if op == "Cast":
        dst = _ONNX_TO_NP.get(_attr(node, "to"))
        if dst is None:
            return None
        x = ins[0]
        is_float = np.issubdtype(x.dtype, np.floating) or (_BF16_NP is not None and x.dtype == _BF16_NP)
        if np.issubdtype(dst, np.integer) and is_float and not np.all(np.isfinite(x.astype(np.float32, copy=False))):
            return None
        return [np.asarray(x.astype(dst))]
    if op == "Concat":
        return [np.concatenate(ins, axis=_attr(node, "axis", 0))]
    if op == "Unsqueeze":
        x = ins[0]
        raw_axes = ins[1].reshape(-1) if len(ins) > 1 and ins[1] is not None else _attr(node, "axes", ())
        rank = x.ndim + len(raw_axes)
        axes = sorted(int(a) % rank for a in raw_axes)
        shape = list(x.shape)
        for a in axes:
            shape.insert(a, 1)
        return [x.reshape(shape)]
    if op == "Squeeze":
        x = ins[0]
        if len(ins) > 1 and ins[1] is not None:
            axes = tuple(int(a) % x.ndim for a in ins[1].reshape(-1))
            return [np.asarray(np.squeeze(x, axis=axes))]
        raw_axes = _attr(node, "axes")
        if raw_axes is not None:
            axes = tuple(int(a) % x.ndim for a in raw_axes)
            return [np.asarray(np.squeeze(x, axis=axes))]
        return [np.asarray(np.squeeze(x))]
    if op == "Reshape":
        x = ins[0]
        shape = [int(v) for v in ins[1].reshape(-1)]
        if not _attr(node, "allowzero", 0):
            for i, s in enumerate(shape):
                if s == 0:
                    shape[i] = x.shape[i]
        return [x.reshape(shape)]
    if op == "Gather":
        return [np.asarray(np.take(ins[0], ins[1], axis=_attr(node, "axis", 0)))]
    if op == "Slice":
        data, starts, ends = ins[0], ins[1].reshape(-1), ins[2].reshape(-1)
        rank = data.ndim
        axes = [int(a) % rank for a in ins[3].reshape(-1)] if len(ins) > 3 and ins[3] is not None else list(range(len(starts)))
        steps = [int(s) for s in ins[4].reshape(-1)] if len(ins) > 4 and ins[4] is not None else [1] * len(starts)
        slc = [slice(None)] * rank
        for st, en, ax, step in zip(starts, ends, axes, steps):
            if step == 0:
                raise ValueError("zero slice step")
            dim = data.shape[ax]
            st_i, en_i = int(st), int(en)
            if st_i < 0:
                st_i += dim
            if en_i < 0:
                en_i += dim
            if step > 0:
                st_i = max(0, min(dim, st_i))
                en_i = max(0, min(dim, en_i))
                slc[ax] = slice(st_i, en_i, step)
            else:
                st_i = max(-1, min(dim - 1, st_i))
                en_i = max(-1, min(dim - 1, en_i))
                slc[ax] = slice(0, 0, 1) if (st_i < 0 or st_i <= en_i) else slice(st_i, None if en_i < 0 else en_i, step)
        return [np.ascontiguousarray(data[tuple(slc)])]
    if op == "ConstantOfShape":
        shape = [int(v) for v in ins[0].reshape(-1)]
        if any(d < 0 for d in shape) or math.prod(shape) > MAX_FOLDED:
            raise ValueError("constant shape too large")
        val_t = _attr(node, "value")
        val = numpy_helper.to_array(val_t).reshape(-1)[0] if val_t is not None else np.float32(0.0)
        return [np.full(shape, val, dtype=val.dtype)]
    if op == "Range":
        s, lim, d = ins[0].item(), ins[1].item(), ins[2].item()
        if d == 0:
            raise ValueError("zero range delta")
        n = max(0, math.ceil((lim - s) / d))
        if n > MAX_FOLDED:
            raise ValueError("range too large")
        dt = ins[0].dtype
        wide = dt if dt in (np.int64, np.uint64) else (np.int64 if np.issubdtype(dt, np.integer) else np.float64)
        return [np.asarray(np.asarray(s, dtype=wide) + np.arange(n, dtype=wide) * np.asarray(d, dtype=wide), dtype=dt)]
    if op == "Expand":
        target = np.broadcast_shapes(ins[0].shape, tuple(int(v) for v in ins[1].reshape(-1)))
        if math.prod(target) > MAX_FOLDED:
            raise ValueError("expanded shape too large")
        return [np.broadcast_to(ins[0], target).copy()]
    if op == "Tile":
        reps = tuple(int(v) for v in ins[1].reshape(-1))
        if ins[0].size * math.prod(reps) > MAX_FOLDED:
            raise ValueError("tiled shape too large")
        return [np.tile(ins[0], reps)]
    if op == "Transpose":
        perm = _attr(node, "perm")
        return [np.transpose(ins[0], perm) if perm is not None else np.transpose(ins[0])]
    if op == "Flatten":
        x = ins[0]
        axis = _attr(node, "axis", 1)
        if axis < 0:
            axis += x.ndim
        return [x.reshape(math.prod(x.shape[:axis]), math.prod(x.shape[axis:]))]
    return None


def _evaluate(node, values, opset: int = 17):
    fast = _eval_fast(node, values)
    if fast is not None:
        return fast
    from onnx.reference import ReferenceEvaluator

    return list(ReferenceEvaluator(node, opsets={"": opset}).run(None, {name: values[name] for name in node.input if name}))


def _default_opset(model) -> int:
    for imp in model.opset_import:
        if imp.domain in ("", "ai.onnx"):
            return int(imp.version)
    return 17


def _fold(model, graph, const_cache: dict = None) -> bool:
    dims, dtypes = _dims_and_dtypes(model)
    values = _constants(graph, cache=const_cache)
    opset = _default_opset(model)
    graph_outputs = {o.name for o in graph.output}
    # shape_of: Shape output -> its input. scalar_size_of / size_of: a dynamic dim as a scalar / 1-element list ->
    # (tensor, axis). parts_of: Concat output -> its parts, ints or (tensor, axis).
    shape_of, scalar_size_of, size_of, parts_of = {}, {}, {}, {}
    folded, new_nodes, renames, skipped_idx = set(), [], {}, set()
    changed = False

    def _resolve(name: str) -> str:
        while name in renames:
            name = renames[name]
        return name

    for idx, node in enumerate(graph.node):
        if renames:
            for i, inp in enumerate(node.input):
                if inp in renames:
                    node.input[i] = _resolve(inp)
        out = node.output[0] if node.output else None
        if node.op_type == "Constant" or out is None:
            continue
        if node.op_type == "Identity" and len(node.input) == 1 and node.input[0] and out not in graph_outputs and node.input[0] not in values:
            renames[out] = node.input[0]
            skipped_idx.add(idx)
            changed = True
            continue
        if node.op_type == "Cast" and len(node.input) == 1 and node.input[0] and out not in graph_outputs and node.input[0] not in values:
            in_dt = dtypes.get(node.input[0])
            if in_dt is not None and in_dt == _attr(node, "to"):
                renames[out] = node.input[0]
                skipped_idx.add(idx)
                changed = True
                continue
        if node.op_type == "Shape" and not node.attribute:
            d = dims.get(node.input[0])
            if d is not None and all(isinstance(x, int) for x in d):
                values[out] = np.array(d, dtype=np.int64)
                folded.add(out)
                changed = True
            else:
                shape_of[out] = node.input[0]
            continue
        if node.op_type == "Gather" and node.input[0] in shape_of and node.input[1] in values and not _attr(node, "axis", 0):
            source, index = shape_of[node.input[0]], values[node.input[1]]
            d = dims.get(source)
            if d and index.ndim <= 1 and all(-len(d) <= int(i) < len(d) for i in index.reshape(-1)):
                picked = [d[int(i)] for i in index.reshape(-1)]
                if all(isinstance(x, int) for x in picked):
                    values[out] = np.array(picked, dtype=np.int64).reshape(index.shape)
                    folded.add(out)
                    changed = True
                elif index.ndim == 1 and index.size == 1:
                    size_of[out] = (source, int(index[0]) % len(d))
                elif index.ndim == 0:
                    scalar_size_of[out] = (source, int(index) % len(d))
            continue
        if node.op_type == "Unsqueeze" and node.input[0] in scalar_size_of and node.input[1] in values and values[node.input[1]].reshape(-1).tolist() == [0]:
            size_of[out] = scalar_size_of[node.input[0]]
            continue
        if node.op_type == "Concat" and _attr(node, "axis") == 0 and not all(i in values for i in node.input):
            parts = []
            for i in node.input:
                if i in values and values[i].ndim == 1:
                    parts.extend(int(v) for v in values[i])
                elif i in size_of:
                    parts.append(size_of[i])
                else:
                    break
            else:
                parts_of[out] = parts
            continue
        if node.op_type == "Reshape" and node.input[1] in parts_of and not _attr(node, "allowzero", 0):
            target = _keep_dynamic(parts_of[node.input[1]], dims.get(node.input[0]), dims)
            if target is not None:
                name = node.input[1] + "_folded"
                if name not in values:
                    values[name] = target
                    if const_cache is not None:
                        const_cache[name] = target
                    new_nodes.append(helper.make_node("Constant", [], [name], value=numpy_helper.from_array(target, name)))
                node.input[1] = name
                changed = True
            continue
        if node.op_type in _FOLDABLE and all(not i or i in values for i in node.input):
            try:
                results = _evaluate(node, values, opset=opset)
            except Exception:
                continue
            if all(np.asarray(r).size <= MAX_FOLDED for r in results):
                for name, r in zip(node.output, results):
                    arr = np.asarray(r)
                    values[name] = arr
                    if const_cache is not None:
                        const_cache[name] = arr
                    folded.add(name)
                changed = True

    # Fused backward liveness + lazy Constant emission: never materialize Constant protobufs for dead folded intermediates.
    needed = set(graph_outputs)
    kept_rev = []
    nodes = list(graph.node)
    for idx in range(len(nodes) - 1, -1, -1):
        if idx in skipped_idx:
            continue
        node = nodes[idx]
        if not any(o in needed for o in node.output):
            continue
        if node.op_type != "Constant" and node.output and all(o in folded for o in node.output):
            for o in reversed(node.output):
                if o in needed:
                    kept_rev.append(helper.make_node("Constant", [], [o], value=numpy_helper.from_array(values[o], o)))
        else:
            kept_rev.append(node)
            needed.update(i for i in node.input if i)
    kept_new = [n for n in new_nodes if n.output[0] in needed]
    if changed or kept_new or len(kept_rev) != len(nodes):
        del graph.node[:]
        graph.node.extend(kept_new)
        graph.node.extend(reversed(kept_rev))
    return changed


def _keep_dynamic(parts, data_dims, dims):
    # A constant Reshape target, possible when each dynamic dim equals the input's dim at the same position: ONNX
    # Reshape reads 0 as "keep the input's dim".
    if data_dims is None:
        return None
    shape = []
    for position, part in enumerate(parts):
        if isinstance(part, int):
            shape.append(part)
            continue
        tensor, axis = part
        size = (dims.get(tensor) or [None] * (axis + 1))[axis]
        if size is None or position >= len(data_dims) or data_dims[position] != size:
            return None
        shape.append(0)
    return np.array(shape, dtype=np.int64)


_LinearCand = collections.namedtuple(
    "_LinearCand",
    ("op_kind", "anchor_idx", "x_name", "w_name", "w_elem", "out_f", "in_f", "tr_idx", "mm_out", "add_idx", "b_name", "out_name"),
)


# Fuses sibling MatMul/Gemm linears sharing an input within one module into a single GEMM + Split; virtual fused
# weights use quant.fused_weight_name(parts) and are concatenated on GPU during EffectiveWeights refit.
def fuse_horizontal_linears(model, weights: dict, *, quantize_precision: str = None, arch=None) -> int:
    if os.environ.get("TRT_EXTENSION_FUSE_LINEARS", "1").lower() in ("0", "false", "no"):
        return 0

    from . import quant

    graph = model.graph
    inputs_map = {vi.name: vi for vi in graph.input}
    graph_outputs = {o.name for o in graph.output}
    producers = {}
    user_nodes = collections.defaultdict(list)
    for idx, n in enumerate(graph.node):
        for out in n.output:
            if out:
                producers[out] = (idx, n)
        for inp in n.input:
            if inp:
                user_nodes[inp].append((idx, n))

    use_quant = bool(quantize_precision and quant.is_quantized_precision(quantize_precision))

    def _q_key(w_name: str, dims: list):
        if not use_quant:
            return None
        if not quant._eligible_weight(w_name, dims, quantize_precision, arch=arch):
            # Do not fuse ineligible <MIN_QUANT_DIM weights whose summed out_f would cross MIN_QUANT_DIM.
            if len(dims) == 2 and dims[0] < quant.MIN_QUANT_DIM and dims[1] >= quant.MIN_QUANT_DIM:
                return ("skip", w_name)
            return "skip"
        if quantize_precision == quant.FP4 and quant._fp4_uses_fp8_fallback(w_name, arch=arch):
            return quant.FP8
        return quantize_precision

    def _valid_weight(name: str, expect_rank: int):
        if not name or name.startswith(quant.FUSED_PREFIX) or name not in weights or name not in inputs_map:
            return None
        if len(user_nodes[name]) != 1 or name in graph_outputs:
            return None
        t = inputs_map[name].type.tensor_type
        dims = [d.dim_value for d in t.shape.dim]
        if len(dims) != expect_rank or any(d <= 0 for d in dims):
            return None
        return dims, t.elem_type

    def _parent_scope(w_name: str) -> str:
        # Restrict horizontal fusion to siblings within the same module/block so cross-block projections
        # sharing a global input (e.g. encoder_hidden_states across 70 SDXL blocks) stay local and cache-friendly.
        parts = w_name.split(".")
        if len(parts) <= 2:
            return ""
        # Sequential sub-branches like `blocks.0.adaln_modulation_self_attn.1.weight` group under `blocks.0`.
        if len(parts) >= 4 and parts[-2].isdigit():
            return ".".join(parts[:-3])
        return ".".join(parts[:-2])

    groups = collections.OrderedDict()
    for idx, node in enumerate(graph.node):
        op = node.op_type
        if op == "MatMul" and len(node.input) == 2:
            x_name, wt_name = node.input[0], node.input[1]
            if not x_name or not wt_name or len(user_nodes[wt_name]) != 1 or wt_name in graph_outputs:
                continue
            prod = producers.get(wt_name)
            if prod is None:
                continue
            tr_idx, tr_node = prod
            if tr_node.op_type != "Transpose" or len(tr_node.input) != 1:
                continue
            perm = _attr(tr_node, "perm")
            if perm is not None and list(perm) != [1, 0]:
                continue
            w_name = tr_node.input[0]
            vw = _valid_weight(w_name, 2)
            if vw is None:
                continue
            (out_f, in_f), w_elem = vw
            mm_out = node.output[0]
            add_idx = b_name = None
            out_name = mm_out
            if len(user_nodes[mm_out]) == 1 and mm_out not in graph_outputs:
                a_idx, a_node = user_nodes[mm_out][0]
                if a_node.op_type == "Add" and len(a_node.input) == 2:
                    other = a_node.input[0] if a_node.input[1] == mm_out else a_node.input[1]
                    vb = _valid_weight(other, 1)
                    if vb is not None and vb[0] == [out_f] and vb[1] == w_elem:
                        add_idx, b_name, out_name = a_idx, other, a_node.output[0]
            key = ("MatMul", _parent_scope(w_name), x_name, w_elem, in_f, _q_key(w_name, [out_f, in_f]))
            groups.setdefault(key, []).append(
                _LinearCand("MatMul", idx, x_name, w_name, w_elem, out_f, in_f, tr_idx, mm_out, add_idx, b_name, out_name)
            )
        elif op == "Gemm" and len(node.input) in (2, 3):
            if (
                _attr(node, "transA", 0) != 0
                or _attr(node, "transB", 0) != 1
                or float(_attr(node, "alpha", 1.0)) != 1.0
                or float(_attr(node, "beta", 1.0)) != 1.0
            ):
                continue
            x_name, w_name = node.input[0], node.input[1]
            vw = _valid_weight(w_name, 2)
            if vw is None:
                continue
            (out_f, in_f), w_elem = vw
            b_name = None
            if len(node.input) == 3 and node.input[2]:
                vb = _valid_weight(node.input[2], 1)
                if vb is None or vb[0] != [out_f] or vb[1] != w_elem:
                    continue
                b_name = node.input[2]
            key = ("Gemm", _parent_scope(w_name), x_name, w_elem, in_f, _q_key(w_name, [out_f, in_f]), b_name is not None)
            groups.setdefault(key, []).append(
                _LinearCand("Gemm", idx, x_name, w_name, w_elem, out_f, in_f, None, node.output[0], None, b_name, node.output[0])
            )

    remove_indices = set()
    insert_at = {}  # first_idx -> list[NodeProto]
    remove_inputs = set()
    add_inputs = []
    add_inits = []
    fused_groups = 0

    for cands in groups.values():
        if len(cands) < 2:
            continue
        w_names = [c.w_name for c in cands]
        if len(set(w_names)) != len(w_names):
            continue
        head = cands[0]
        fuse_bias = all(c.b_name is not None for c in cands)
        w_fused = quant.fused_weight_name(w_names)
        if w_fused in inputs_map or w_fused in weights:
            continue
        b_fused = None
        if fuse_bias:
            b_names = [c.b_name for c in cands]
            if len(set(b_names)) != len(b_names):
                continue
            b_fused = quant.fused_weight_name(b_names)
            if b_fused in inputs_map or b_fused in weights:
                continue
        out_sizes = [c.out_f for c in cands]
        sum_out = sum(out_sizes)
        gid = fused_groups
        fused_groups += 1

        split_name = f"__trt_fused_split_{gid}"
        add_inits.append(helper.make_tensor(split_name, TensorProto.INT64, [len(out_sizes)], out_sizes))
        add_inputs.append(helper.make_tensor_value_info(w_fused, head.w_elem, [sum_out, head.in_f]))
        weights[w_fused] = [sum_out, head.in_f]
        for wn in w_names:
            remove_inputs.add(wn)
            weights.pop(wn, None)

        if fuse_bias:
            add_inputs.append(helper.make_tensor_value_info(b_fused, head.w_elem, [sum_out]))
            weights[b_fused] = [sum_out]
            for bn in b_names:
                remove_inputs.add(bn)
                weights.pop(bn, None)

        first_idx = min(c.anchor_idx for c in cands)
        new_nodes = []
        if head.op_kind == "MatMul":
            wt_fused = f"__trt_fused_wt_{gid}"
            mm_fused = f"__trt_fused_mm_{gid}"
            new_nodes.append(helper.make_node("Transpose", [w_fused], [wt_fused], perm=[1, 0]))
            new_nodes.append(helper.make_node("MatMul", [head.x_name, wt_fused], [mm_fused]))
            if fuse_bias:
                add_fused = f"__trt_fused_add_{gid}"
                new_nodes.append(helper.make_node("Add", [mm_fused, b_fused], [add_fused]))
                split_in = add_fused
                split_outs = [c.out_name for c in cands]
                for c in cands:
                    remove_indices.update((c.tr_idx, c.anchor_idx, c.add_idx))
            else:
                split_in = mm_fused
                split_outs = [c.mm_out for c in cands]  # preserves any mixed individual bias Add
                for c in cands:
                    remove_indices.update((c.tr_idx, c.anchor_idx))
            new_nodes.append(helper.make_node("Split", [split_in, split_name], split_outs, axis=-1))
        else:
            gemm_fused = f"__trt_fused_gemm_{gid}"
            g_in = [head.x_name, w_fused, b_fused] if fuse_bias else [head.x_name, w_fused]
            new_nodes.append(helper.make_node("Gemm", g_in, [gemm_fused], alpha=1.0, beta=1.0, transB=1))
            split_outs = [c.out_name for c in cands]
            new_nodes.append(helper.make_node("Split", [gemm_fused, split_name], split_outs, axis=-1))
            for c in cands:
                remove_indices.add(c.anchor_idx)
        insert_at.setdefault(first_idx, []).extend(new_nodes)

    if not fused_groups:
        return 0

    rebuilt = []
    for idx, node in enumerate(graph.node):
        if idx in insert_at:
            rebuilt.extend(insert_at[idx])
        if idx not in remove_indices:
            rebuilt.append(node)
    del graph.node[:]
    graph.node.extend(rebuilt)

    kept_inputs = [vi for vi in graph.input if vi.name not in remove_inputs]
    kept_inputs.extend(add_inputs)
    del graph.input[:]
    graph.input.extend(kept_inputs)
    graph.initializer.extend(add_inits)
    return fused_groups
