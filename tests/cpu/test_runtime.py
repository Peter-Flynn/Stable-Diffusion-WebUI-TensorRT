"""Runtime, strict DAG, guards, trt_model LRU/arena, sampling, torch_fallback, diagnostics, and UI tests."""
import os
import re
import types
import unittest
from unittest import mock

import tests.cpu._stubs  # noqa: F401
import numpy as np
import torch

from trt_unet import arch as arch_mod, common, profiles
from trt_unet.dit import specs as dit_specs
from trt_unet.runtime import (
    diagnostics,
    guards,
    hooks as runtime,
    sampling,
    torch_fallback,
    trt_model,
)
from trt_unet.ui import api

TRT_DIR = os.path.dirname(common.__file__)
_REL_IMPORT_RE = re.compile(r"[ \t]*from[ \t]+(\.+)([A-Za-z0-9_.]*)[ \t]+import[ \t]+(\([^)]*\)|[^\n#]+)")
_COMMENT_RE = re.compile(r"#[^\n]*")


class _Proc:
    def __init__(self):
        self.extra_generation_params = {}


def _rel_imports(pkg: str, mod_name: str) -> set:
    path = os.path.join(TRT_DIR, pkg, f"{mod_name}.py") if pkg else os.path.join(TRT_DIR, f"{mod_name}.py")
    with open(path, encoding="utf-8") as f:
        src = f.read()
    out = set()
    pos = 0
    while (idx := src.find("from .", pos)) != -1:
        ls = src.rfind("\n", 0, idx) + 1
        m = _REL_IMPORT_RE.match(src, ls)
        if m:
            dots, target, raw_names = m.group(1), m.group(2), m.group(3)
            base_pkg = pkg if len(dots) == 1 else ""
            prefix = f"{base_pkg}.{target}".strip(".")
            if target:
                out.add(prefix)
            body = _COMMENT_RE.sub("", raw_names).strip("() \t\r\n")
            for part in body.split(","):
                tok = part.strip().split(" as ")[0].strip()
                if tok:
                    out.add(f"{prefix}.{tok}".strip("."))
            pos = m.end()
        else:
            pos = idx + 6
    return out


class TestRuntimeAndStack(unittest.TestCase):
    def test_runtime_strict_dag_and_reexports(self):
        self.assertNotIn("runtime.hooks", _rel_imports("vae", "run"))
        self.assertTrue(_rel_imports("runtime", "diagnostics").isdisjoint({
            "runtime.guards", "runtime.trt_model", "runtime.torch_fallback", "runtime.feeds", "runtime.sampling", "runtime.hooks",
        }))
        self.assertTrue(_rel_imports("runtime", "guards").isdisjoint({
            "runtime.trt_model", "runtime.torch_fallback", "runtime.feeds", "runtime.sampling", "runtime.hooks",
        }))
        self.assertTrue(_rel_imports("runtime", "trt_model").isdisjoint({
            "runtime.torch_fallback", "runtime.feeds", "runtime.sampling", "runtime.hooks",
        }))
        self.assertTrue(_rel_imports("runtime", "torch_fallback").isdisjoint({
            "runtime.feeds", "runtime.sampling", "runtime.hooks",
        }))
        self.assertTrue(_rel_imports("runtime", "feeds").isdisjoint({
            "runtime.trt_model", "runtime.torch_fallback", "runtime.sampling", "runtime.hooks",
        }))
        self.assertNotIn("runtime.hooks", _rel_imports("runtime", "sampling"))

        self.assertIs(runtime.Pass, sampling.Pass)
        self.assertIs(runtime.TrtModel, trt_model.TrtModel)
        self.assertIs(runtime.Fallback, sampling.Fallback)
        self.assertIs(runtime.DoesNotFit, trt_model.DoesNotFit)
        self.assertIs(runtime.record_vae_event, diagnostics.record_vae_event)

    def test_guards_slg_spectrum_control_lora_and_transformer_options(self):
        def good_skip(args, extra_args):
            return args

        captured = []
        def side_effect(args, extra_args):
            captured.append(1)
            return args

        self.assertTrue(guards.skips_block(good_skip))
        self.assertFalse(guards.skips_block(side_effect))
        self.assertEqual(captured, [])
        self.assertFalse(guards.skips_block(lambda a, b: b))

        def spectrum_wrapper(fn, p):
            return fn(p)

        self.assertTrue(guards.is_spectrum_wrapper(types.SimpleNamespace(model_options={"model_function_wrapper": spectrum_wrapper})))
        self.assertFalse(guards.is_spectrum_wrapper(types.SimpleNamespace(model_options={})))

        p_dit = types.SimpleNamespace(
            arch=types.SimpleNamespace(is_dit=True, kind="moss_image"),
            _dit_spec=dit_specs.spec_for("moss_image"),
            skip_count=4,
            model=None,
            records=[],
            fall_back=lambda why: (_ for _ in ()).throw(sampling.Fallback(why)),
        )
        skipped = guards.check_transformer_options(p_dit, {"patches_replace": {"dit": {("single_block", 1): good_skip}}})
        self.assertEqual(skipped, (1,))
        with self.assertRaises(sampling.Fallback):
            guards.check_transformer_options(p_dit, {"patches": {"attn1": [object()]}})

        p_comp = types.SimpleNamespace(model=types.SimpleNamespace(_torch_compile_config={"mode": "default"}), model_options={})
        self.assertEqual(guards.unsupported(p_comp), "torch.compile")
        dm_circ = torch.nn.Conv2d(2, 2, 3, padding=1, padding_mode="circular")
        p_circ = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=dm_circ), model_options={})
        self.assertIn("circular", guards.unsupported(p_circ))
        p_cn = types.SimpleNamespace(
            controlnet_linked_list=types.SimpleNamespace(previous_controlnet=None, control_model=types.SimpleNamespace()),
            model=types.SimpleNamespace(diffusion_model=torch.nn.Module()),
            model_options={},
        )
        self.assertEqual(guards.unsupported(p_cn, records=()), "ControlNet")
        self.assertEqual(guards.unsupported(p_cn, records=(types.SimpleNamespace(ctrl_slots=(("ctrl_mid", 0, 0, 8, 2),)),)), "")

    def test_trt_model_eviction_keeping_suppress_free_and_arena(self):
        dev = torch.device("cpu")
        mm = common.mm()
        m1 = types.SimpleNamespace(evicted_last=True, load_device=dev, record=types.SimpleNamespace(key="k1"), loaded_size=lambda: 1000, detach=lambda: None, is_clone=lambda o: False)
        m2 = types.SimpleNamespace(evicted_last=True, load_device=dev, record=types.SimpleNamespace(key="k2"), loaded_size=lambda: 1000, detach=lambda: None, is_clone=lambda o: False)
        lm1, lm2 = mm.LoadedModel(m1), mm.LoadedModel(m2)
        orig_loaded = list(mm.current_loaded_models)
        orig_order = dict(trt_model._use_order)
        try:
            mm.current_loaded_models[:] = [lm1, lm2]
            trt_model.mark_used("arch1", "k1")
            trt_model.mark_used("arch1", "k2")

            kept_calls = []
            def fake_orig(req, d, keep_loaded=[]):
                kept_calls.append(list(keep_loaded))
                return []

            wrapped = trt_model.wrap_free_memory(fake_orig)
            with trt_model.suppress_free():
                wrapped(2000, dev)
            self.assertEqual(kept_calls, [])

            with mock.patch.object(mm, "get_free_memory", return_value=500):
                wrapped(1200, dev)
            self.assertGreaterEqual(len(kept_calls), 2)
            self.assertIn(lm2, kept_calls[1])
            self.assertNotIn(lm1, kept_calls[1])

            kept_calls.clear()
            with mock.patch.object(mm, "get_free_memory", return_value=500), trt_model.keeping(m1):
                wrapped(1200, dev)
            self.assertTrue(all(lm1 in k for k in kept_calls))
        finally:
            mm.current_loaded_models[:] = orig_loaded
            trt_model._use_order.clear()
            trt_model._use_order.update(orig_order)

        a1 = trt_model.unet_arena(dev)
        a2 = trt_model.unet_arena(dev)
        self.assertIs(a1, a2)
        trt_model.release_unet_arena(dev)
        self.assertNotIn(dev, trt_model._unet_arenas)
        self.assertIn("unet_engines", trt_model.memory_snapshot())

    def test_sampling_call_shapes_and_took_key(self):
        sdxl = arch_mod.Arch(
            id="sdxl-test", family="SDXL", in_channels=4, context_dim=2048, adm_channels=2816,
            multiple=32, kind="unet", downscale=8, latent_ndim=4,
        )
        p = profiles.Profile((512, 1024, 1024), (512, 1024, 1024), (1, 1, 2), (75, 150, 300))
        shapes = p.engine_shapes(sdxl)
        mdl = types.SimpleNamespace(record=types.SimpleNamespace(arch=sdxl, profile_shapes=[shapes], ctrl_slots=()))
        found = sampling.call_shapes(mdl, (2, 4, 128, 128), unet_batch=2)
        self.assertIsNotNone(found)
        k_plain = sampling.took_key(mdl, (2, 4, 128, 128), unet_batch=2, has_control=False)
        k_ctrl = sampling.took_key(mdl, (2, 4, 128, 128), unet_batch=2, has_control=True)
        self.assertNotEqual(k_plain, k_ctrl)
        self.assertEqual(k_ctrl[-1], "ctrl")

    def test_torch_fallback_async_offload_detection_and_wrapper(self):
        def bad_cbw(s, x):
            _ = mm.get_offload_stream()
            return s.weight, s.bias

        def good_cbw(s, x):
            _ = mm.get_offload_stream()
            s.weight.record_stream(None)
            return s.weight, s.bias

        mm = types.SimpleNamespace(NUM_STREAMS=2, get_offload_stream=lambda: None)
        self.assertTrue(torch_fallback.needs_async_offload_fix(types.SimpleNamespace(cast_bias_weight=bad_cbw), mm))
        self.assertFalse(torch_fallback.needs_async_offload_fix(types.SimpleNamespace(cast_bias_weight=good_cbw), mm))
        self.assertFalse(torch_fallback.needs_async_offload_fix(types.SimpleNamespace(cast_bias_weight=bad_cbw), types.SimpleNamespace(NUM_STREAMS=1)))

        w_t, b_t = torch.ones(2), torch.zeros(2)
        wrapped = torch_fallback.wrap_cast_bias_weight(lambda s: (w_t, b_t))
        self.assertEqual(wrapped(types.SimpleNamespace(weight=None, bias=None)), (w_t, b_t))

    def test_diagnostics_infotext_and_thread_isolation(self):
        p = _Proc()
        diagnostics.set_generation(p)
        diagnostics.new_pass_diag(None, torch.empty(1, 4, 64, 64), backend="tensorrt", precision="FP8")
        diagnostics.write_infotext_pass(mode="TRT", precision="FP8")
        self.assertEqual(p.extra_generation_params.get("TensorRT"), "TRT")
        self.assertEqual(diagnostics.last_run_snapshot()["passes"][0]["backend"], "tensorrt")

        with mock.patch.object(diagnostics.threading, "get_ident", return_value=diagnostics._generation_thread + 1):
            diagnostics.record_vae_event("decode", "pytorch", reason="bg")
        self.assertEqual(diagnostics.last_run_snapshot()["vae"], {})

        diagnostics.record_vae_event("decode", "trt", precision="BF16")
        self.assertIn("decode", diagnostics.last_run_snapshot()["vae"])

        diagnostics.reset_batch()
        self.assertNotIn("TensorRT", p.extra_generation_params)

    def test_runtime_same_cond_and_ui_snapshots(self):
        t = torch.tensor([1.0, 2.0])
        a1 = np.array([t, {"k": 1}], dtype=object)
        a2 = np.array([t.clone(), {"k": 1}], dtype=object)
        a3 = np.array([t + 1.0, {"k": 1}], dtype=object)
        self.assertTrue(runtime._same_cond(a1, a2))
        self.assertFalse(runtime._same_cond(a1, a3))

        e1 = types.SimpleNamespace(cond={"c": t}, end_at_step=5)
        e2 = types.SimpleNamespace(cond={"c": t.clone()}, end_at_step=20)
        runtime._prompt_seen.clear()
        runtime._prompt_reps.clear()
        self.assertEqual(runtime._cond_key([e1, e2], 1), runtime._cond_key([e1, e2], 10))

        snap = api.build_state_snapshot()
        self.assertIn("building", snap)
        qw = api.quant_warning_state(sm=(8, 9), total_vram=24 << 30)
        self.assertEqual(qw["visible"], False)


if __name__ == "__main__":
    unittest.main()
