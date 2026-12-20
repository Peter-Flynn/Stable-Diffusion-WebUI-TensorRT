"""Quantization, ONNX graph surgery, EffectiveWeights, and Engine refit staging regression tests."""
import types
import unittest
from unittest import mock

import tests.cpu._stubs  # noqa: F401
from onnx import TensorProto, helper
import torch

from trt_unet.build import graph, quant
from trt_unet.engine import runner as engine, staging, weights


def _tiny_onnx_model():
    """Minimal 2-parallel-MatMul + Identity ONNX graph using refit inputs (zero weight allocation)."""
    x = helper.make_tensor_value_info("sample", TensorProto.BFLOAT16, [1, 2, 512])
    y = helper.make_tensor_value_info("latent", TensorProto.BFLOAT16, [1, 2, 512])
    w1 = helper.make_tensor_value_info("blocks.0.attn.to_q.weight", TensorProto.BFLOAT16, [512, 512])
    w2 = helper.make_tensor_value_info("blocks.0.attn.to_k.weight", TensorProto.BFLOAT16, [512, 512])
    b1 = helper.make_tensor_value_info("blocks.0.attn.to_q.bias", TensorProto.BFLOAT16, [512])
    b2 = helper.make_tensor_value_info("blocks.0.attn.to_k.bias", TensorProto.BFLOAT16, [512])
    nodes = [
        helper.make_node("Identity", ["sample"], ["x_id"]),
        helper.make_node("Transpose", ["blocks.0.attn.to_q.weight"], ["w1_t"], perm=[1, 0]),
        helper.make_node("Transpose", ["blocks.0.attn.to_k.weight"], ["w2_t"], perm=[1, 0]),
        helper.make_node("MatMul", ["x_id", "w1_t"], ["q_mm"]),
        helper.make_node("MatMul", ["x_id", "w2_t"], ["k_mm"]),
        helper.make_node("Add", ["q_mm", "blocks.0.attn.to_q.bias"], ["q_out"]),
        helper.make_node("Add", ["k_mm", "blocks.0.attn.to_k.bias"], ["k_out"]),
        helper.make_node("Add", ["q_out", "k_out"], ["latent"]),
    ]
    g = helper.make_graph(nodes, "tiny_attn", [x, w1, w2, b1, b2], [y])
    w_shapes = {
        "blocks.0.attn.to_q.weight": [512, 512],
        "blocks.0.attn.to_k.weight": [512, 512],
        "blocks.0.attn.to_q.bias": [512],
        "blocks.0.attn.to_k.bias": [512],
    }
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]), w_shapes


class TestQuantAndWeights(unittest.TestCase):
    def test_supported_precisions_by_sm(self):
        self.assertEqual(quant.supported_precisions((7, 5)), (quant.FP16, quant.INT8, quant.INT4))
        self.assertEqual(quant.supported_precisions((8, 0)), (quant.BF16, quant.INT8, quant.INT4, quant.FP16))
        self.assertEqual(quant.supported_precisions((8, 9)), (quant.BF16, quant.FP8, quant.INT8, quant.INT4, quant.FP16))
        with mock.patch.object(quant, "_fp4_available", return_value=True), mock.patch.object(quant, "_mxfp8_available", return_value=True):
            p100 = quant.supported_precisions((10, 0))
            self.assertIn(quant.FP4, p100)
            self.assertIn(quant.MXFP8, p100)
        with mock.patch.object(quant, "_fp4_available", return_value=False), mock.patch.object(quant, "_mxfp8_available", return_value=False):
            p100_no = quant.supported_precisions((10, 0))
            self.assertNotIn(quant.FP4, p100_no)
            self.assertNotIn(quant.MXFP8, p100_no)
        self.assertFalse(quant.CheckpointQuantInfo(total=10, counts={quant.FP8: 10}, native_counts={quant.FP8: (0, 10)}).is_native_passthrough(quant.FP8))
        self.assertTrue(quant.CheckpointQuantInfo(total=10, counts={quant.FP8: 10}, native_counts={quant.FP8: (9, 10)}).is_native_passthrough(quant.FP8))

    def test_pack_fp4_and_quantize_for_refit(self):
        vals = torch.tensor([[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]])
        packed = quant.pack_fp4(vals)
        self.assertEqual(packed.dtype, torch.uint8)
        self.assertEqual(packed.shape, (8,))
        self.assertEqual(int(packed[0].item()), (1 << 4) | 0)
        self.assertEqual(int(packed[3].item()), (7 << 4) | 6)

        w = torch.randn(16, 16, dtype=torch.float32) * 0.2
        q8, s8 = quant.quantize_for_refit(torch.randn(16, quant.CONVROT_GROUP) * 0.2, quant.INT8, torch.float16)
        self.assertEqual(q8.dtype, torch.int8)
        self.assertEqual(q8.shape, (16, quant.CONVROT_GROUP))
        self.assertTrue(torch.isfinite(s8).all())

        qf8, sf8 = quant.quantize_for_refit(w, quant.FP8, torch.bfloat16)
        self.assertEqual(qf8.dtype, torch.float8_e4m3fn)
        self.assertTrue(torch.isfinite(sf8).all())

        q4, s4, g4 = quant.quantize_for_refit(w, quant.FP4, torch.bfloat16)
        self.assertEqual(q4.dtype, torch.uint8)
        self.assertEqual(q4.shape, (128,))
        self.assertTrue(torch.isfinite(g4).all())

    def test_graph_fuse_and_quantize_onnx_graph(self):
        m, w_shapes = _tiny_onnx_model()
        start_n, end_n = graph.tidy(m, w_shapes, fuse_linears=True, quantize_precision=quant.FP8)
        self.assertLess(end_n, start_n)
        self.assertFalse(any(n.op_type == "Identity" for n in m.graph.node))
        input_names = {i.name for i in m.graph.input}
        self.assertTrue(any(n.startswith(quant.FUSED_PREFIX) for n in input_names))

        qmap = quant.quantize_onnx_graph(m, quant.FP8, torch.bfloat16, shapes=w_shapes)
        self.assertTrue(qmap)
        g_inputs = {i.name for i in m.graph.input}
        self.assertTrue(any(quant.is_act_scale_weight(n) for n in g_inputs))
        self.assertTrue(any(quant.is_weight_scale_weight(n) for n in g_inputs))

    def test_calib_proxy_stats_none_and_recording(self):
        mod = torch.nn.Sequential(torch.nn.Linear(4, 4))
        params = dict(mod.named_parameters())
        src = types.SimpleNamespace(
            has=lambda n: n in params,
            base=lambda n: params[n].data,
            needs_gpu=lambda n, dt: False,
            tensor=lambda n, dt, dev: params[n].data.to(device=dev, dtype=dt),
        )
        x = torch.randn(2, 4)
        p_stream = quant._CalibProxy(mod, "", src, device=torch.device("cpu"), dtype=torch.float32, stats=None)
        with torch.no_grad():
            y_ref = mod(x)
            y_stream = p_stream[0](x)
        self.assertTrue(torch.allclose(y_ref, y_stream, atol=1e-5))

        stats = {}
        p_cal = quant._CalibProxy(mod, "", src, device=torch.device("cpu"), dtype=torch.float32, stats=stats)
        with torch.no_grad():
            p_cal[0](x)
        self.assertIn("0.weight", stats)
        self.assertAlmostEqual(stats["0.weight"], float(x.abs().max().item()), places=5)

    def test_effective_weights_lora_and_keep_act_scales(self):
        lin = torch.nn.Linear(8, 8, bias=True)
        dm = torch.nn.Module()
        dm.proj = lin
        u = torch.randn(8, 2) * 0.1
        dn = torch.randn(2, 8) * 0.1
        patcher = types.SimpleNamespace(
            model=types.SimpleNamespace(diffusion_model=dm),
            patches={"diffusion_model.proj.weight": [(0.5, ("lora", (u, dn, 2.0, None, None, None)), 1.0, None, None)]},
            patches_uuid="u1",
            weight_wrapper_patches={},
        )
        ew = weights.EffectiveWeights(patcher)
        self.assertIn("proj.weight", ew.weight_modules)
        self.assertNotIn("proj.bias", ew.weight_modules)
        self.assertTrue(ew.has("proj.weight"))
        self.assertTrue(ew.is_patched("proj.weight"))
        ref = lin.weight.data + 0.5 * (u @ dn)
        got = ew.tensor("proj.weight", torch.float32, torch.device("cpu"))
        self.assertTrue(torch.allclose(ref, got, atol=1e-5))

        buf = lin.weight.data.clone()
        items = ew.fast_lora("proj.weight")
        self.assertIsNotNone(items)
        weights.EffectiveWeights.apply_fast_lora(buf, items, torch.float32, out=buf)
        self.assertTrue(torch.allclose(ref, buf, atol=1e-5))

        sig0 = ew.signature("proj.weight.__trt_act_scale__")
        ew.refresh(keep_act_scales=True)
        self.assertEqual(ew.signature("proj.weight.__trt_act_scale__"), sig0)

    def test_refit_session_plan_staging_bf16_stage_dt(self):
        seen_dts = []
        w_bf16 = torch.randn(4, 4, dtype=torch.bfloat16)
        sess = object.__new__(engine._RefitSession)
        sess.dev = torch.device("cpu")
        sess.engine = types.SimpleNamespace(_outputs=[("latent", torch.bfloat16)])
        sess.names = ["w_bf16"]
        sess.can_pipe = True
        sess.has_quant_api = False
        sess.quant_bases = set()
        sess.has_fast_lora = False
        sess.source = types.SimpleNamespace(
            base=lambda n: w_bf16,
            needs_gpu=lambda n, dt: (seen_dts.append(dt), False)[1],
            fast_lora=lambda n: None,
        )
        with mock.patch.object(engine.common, "free", return_value=4 << 30):
            stager = sess._plan_staging()
        self.assertEqual(seen_dts, [torch.bfloat16])
        self.assertIsInstance(stager, staging.WeightStager)

    def test_staging_detection_shape_and_fp8_cat(self):
        plain = torch.zeros(2, 4)
        fp8_a = torch.tensor([[0.5, -1.0], [2.0, 0.25]], dtype=torch.float8_e4m3fn)
        fp8_b = torch.tensor([[-0.5, 1.5], [0.0, -2.0]], dtype=torch.float8_e4m3fn)
        self.assertFalse(staging.is_quantized_weight(plain))
        self.assertFalse(staging.is_quantized_weight(torch.nn.Parameter(plain)))
        self.assertFalse(staging.is_quantized_weight(fp8_a))
        self.assertTrue(staging.is_plain_fp8_tensor(fp8_a))

        Params4bit = type("Params4bit", (), {"quant_state": types.SimpleNamespace(shape=(8, 16)), "shape": (64, 1)})
        GGMLTensor = type("GGMLTensor", (), {"tensor_type": object(), "tensor_shape": (16, 32), "shape": (256,)})
        p4, gg = Params4bit(), GGMLTensor()
        self.assertTrue(staging.is_quantized_weight(p4))
        self.assertTrue(staging.is_quantized_weight(gg))
        self.assertEqual(staging.logical_shape(p4), (8, 16))
        self.assertEqual(staging.logical_shape(gg), (16, 32))

        cat = staging.cat_raw([fp8_a, fp8_b], dim=0)
        self.assertEqual(cat.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(cat.shape), (4, 2))
        self.assertTrue(torch.equal(cat.float(), torch.cat([fp8_a.float(), fp8_b.float()], dim=0)))


if __name__ == "__main__":
    unittest.main()
