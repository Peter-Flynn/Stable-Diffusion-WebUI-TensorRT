"""Runtime, strict DAG, hard constraints, guards, feeds, trt_model LRU/arena, sampling, torch_fallback, diagnostics, and UI tests."""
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
    feeds,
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
        self.assertFalse(any(imp.startswith("runtime") for imp in _rel_imports("speed", "bcv")))

        # Hard constraints: builder.py never imports torch, and all trt_unet/**/__init__.py stay empty.
        with open(os.path.join(TRT_DIR, "build", "builder.py"), encoding="utf-8") as f:
            for line in f:
                code = _COMMENT_RE.sub("", line).strip()
                if code.startswith(("import ", "from ")) and re.search(r"\btorch\b", code):
                    self.fail(f"builder.py must not import torch: {code}")
        for root_d, _, files in os.walk(TRT_DIR):
            if "__init__.py" in files:
                with open(os.path.join(root_d, "__init__.py"), encoding="utf-8") as f:
                    self.assertEqual(f.read().strip(), "")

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

        # Non-permanent tight-VRAM shallow eviction must clear shallow without permanently setting shallow_failed.
        unloaded = []
        tm = object.__new__(trt_model.TrtModel)
        tm.owner = "test-owner"
        tm.shallow = types.SimpleNamespace(unload=lambda: unloaded.append(1), release_activations=lambda: None, extra=0)
        tm.applied = {"shallow": {"w": 1}}
        tm.want_shallow = True
        tm.shallow_failed = False
        tm._drop_shallow(mark_failed=False)
        self.assertEqual(len(unloaded), 1)
        self.assertFalse(tm.want_shallow)
        self.assertFalse(tm.shallow_failed)
        self.assertNotIn("shallow", tm.applied)
        tm._drop_shallow(mark_failed=True)
        self.assertTrue(tm.shallow_failed)

        a1 = trt_model.unet_arena(dev)
        a2 = trt_model.unet_arena(dev)
        self.assertIs(a1, a2)
        trt_model.release_unet_arena(dev)
        self.assertNotIn(dev, trt_model._unet_arenas)
        self.assertIn("unet_engines", trt_model.memory_snapshot())

    def test_feeds_slice_extra_conds_and_dit_pad(self):
        extra = {
            "ref_latents": [torch.arange(8).reshape(2, 4)],
            "ref_kv": torch.arange(16).reshape(2, 2, 4),
            "degrade_sigma": torch.tensor([0.5]),
            "tag": "keep",
        }
        sliced = feeds.slice_extra_conds(extra, 2, lambda t: t[:1])
        self.assertEqual(tuple(sliced["ref_latents"][0].shape), (1, 4))
        self.assertEqual(tuple(sliced["ref_kv"].shape), (1, 2, 4))
        self.assertEqual(tuple(sliced["degrade_sigma"].shape), (1,))
        self.assertEqual(sliced["tag"], "keep")

        arch = arch_mod.Arch(id="a", family="Anima", in_channels=2, context_dim=4, adm_channels=0, multiple=16, kind="anima", downscale=8, latent_ndim=5)
        rec = types.SimpleNamespace(skip_count=0, ctrl_slots=())
        fb = feeds.FeedBuilder(arch, None, dit_specs.spec_for("anima"), rec)
        x_odd = torch.randn(1, 2, 1, 3, 5)
        ctx_4d = torch.randn(1, 2, 2, 4)
        x_pad, ctx_3d, orig_sp = fb.pad_dit_input(x_odd, ctx_4d)
        self.assertEqual(tuple(x_pad.shape), (1, 2, 1, 4, 6))
        self.assertEqual(tuple(ctx_3d.shape), (1, 4, 4))
        self.assertEqual(orig_sp, (1, 3, 5))

    def test_hooks_slg_double_wrap_and_reforge_calc_cond(self):
        # Simulate Forge Neo load order where tensorrt_extension wraps before slg.py, then hooks re-wrap with allow_slg=True.
        calls = []
        mdl = types.SimpleNamespace()
        x = torch.ones(1, 2, 4, 4)

        def _base(m, c, u, x_in, t, opts):
            calls.append((c is not None, u is not None))
            return (x_in * 2.0, None if u is None else x_in * 1.5)

        inner = runtime._wrap_calc_cond_uncond_batch(_base, allow_slg=False)
        outer = runtime._wrap_calc_cond_uncond_batch(inner, allow_slg=True)
        runtime._bcv.reset()
        try:
            runtime._bcv.expected_model = mdl
            runtime._bcv.mode = "cond_only"
            runtime._bcv.dd = torch.full_like(x, 0.25)
            oc, ou = outer(mdl, [{}], [{}], x, torch.tensor([0.5]), {})
            self.assertEqual(calls, [(True, False)])
            self.assertEqual(runtime._bcv.b1_calls, 1)
            self.assertTrue(torch.allclose(ou, oc - 0.25))

            calls.clear()
            runtime._bcv.mode = "passive_sssi"
            runtime._bcv.last_dc = None
            outer(mdl, [{}], [{}], x, torch.tensor([0.5]), {})
            self.assertEqual(calls, [(True, True)])
            self.assertIsNotNone(runtime._bcv.last_dc)
            self.assertFalse(runtime._bcv._in_call)

            # reForge calc_cond_batch list-return wrapper.
            rf_calls = []

            def _rf_base(m, conds, x_in, t, opts):
                rf_calls.append([c is not None for c in conds])
                return [x_in * 2.0 if c is not None else None for c in conds]

            rf_wrapped = runtime._wrap_reforge_calc_cond_batch(_rf_base)
            runtime._bcv.mode = "cond_only"
            res = rf_wrapped(mdl, [[{}], [{}]], x, torch.tensor([0.5]), {})
            self.assertEqual(rf_calls, [[True, False]])
            self.assertIsInstance(res, list)
            self.assertTrue(torch.allclose(res[1], res[0] - 0.25))
        finally:
            runtime._bcv.reset()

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

        # _dit_sigma_for must retain a strong ref (preventing ABA reuse across steps) and invalidate on in-place mutation.
        ps = sampling.Pass.__new__(sampling.Pass)
        ps._dit_sigma_cache = None
        ps.dit_speed = types.SimpleNamespace(predictor="eps")
        t_dev = torch.tensor([1.0], dtype=torch.bfloat16)
        seen = []
        for i in range(20):
            s_step = torch.tensor([float(20 - i)], dtype=torch.bfloat16)
            ps._apply_sigma = s_step
            seen.append(float(ps._dit_sigma_for(t_dev, 1).item()))
            del s_step
        self.assertEqual(seen, [float(20 - i) for i in range(20)])
        s_mut = torch.tensor([5.0], dtype=torch.bfloat16)
        ps._apply_sigma = s_mut
        self.assertEqual(float(ps._dit_sigma_for(t_dev, 1).item()), 5.0)
        s_mut.fill_(2.5)
        self.assertEqual(float(ps._dit_sigma_for(t_dev, 1).item()), 2.5)

        # UNet ShSLG HF adds identical zero-DC cond delta to both cond and uncond rows (batched B=2 and split B=1).
        torch.manual_seed(5)
        out2 = torch.randn(2, 2, 8, 8)
        deep2 = torch.randn(2, 2, 8, 8)
        rec_b2 = types.SimpleNamespace(profile_shapes=[{"sample": [[2, 2, 8, 8]] * 3, "encoder_hidden_states": [[2, 1, 4]] * 3}])
        ps.arch = sdxl
        ps.module = types.SimpleNamespace(out_channels=2)
        ps.model = types.SimpleNamespace(
            load_device=torch.device("cpu"),
            shallow_loaded=True,
            shallow=types.SimpleNamespace(infer=lambda sh_in, prof, stream: {"latent": sh_in["deep"] * 0.5}),
        )
        ps.shallow_checked = set()
        ps._eval_id = 1
        ps._bcv_shslg_w = 0.45
        ps._bcv_shslg_calls = 0
        ps._bcv_shslg_disabled = False
        ps.bcv_shslg_needed = True
        ps._shslg_tables = torch.zeros(4)
        ps._shslg_consts = {}
        ps._shslg_stash = None
        ps._shslg_skip_eval = -1
        t2, ctx2 = torch.tensor([1.0, 1.0]), torch.zeros(2, 1, 4)
        res_b2 = ps._apply_bcv_shslg(out2, deep2, {"sample": out2}, out2, t2, ctx2, None, 2, 8, 8, 1, rec_b2, 0, 2, [0, 1], 0, "k")
        self.assertFalse(torch.allclose(res_b2[0], out2[0]))
        self.assertTrue(torch.allclose(res_b2[0] - res_b2[1], out2[0] - out2[1], atol=1e-5))
        self.assertTrue(torch.allclose(res_b2.mean(dim=(-2, -1)), out2.mean(dim=(-2, -1)), atol=1e-5))

        res_c = ps._apply_bcv_shslg(out2[:1], deep2[:1], {"sample": out2[:1]}, out2[:1], t2[:1], ctx2[:1], None, 1, 8, 8, 1, rec_b2, 0, 1, [0], 0, "k")
        res_u = ps._apply_bcv_shslg(out2[1:], deep2[1:], {"sample": out2[1:]}, out2[1:], t2[1:], ctx2[1:], None, 1, 8, 8, 1, rec_b2, 0, 1, [1], 0, "k")
        self.assertTrue(torch.allclose(res_c, res_b2[:1], atol=1e-5))
        self.assertTrue(torch.allclose(res_u, res_b2[1:], atol=1e-5))

        ps._disable_bcv_shslg()
        self.assertTrue(ps._bcv_shslg_disabled and not ps.bcv_shslg_needed and ps._bcv_shslg_w == 0.0)
        self.assertIsNone(ps._shslg_tables)
        self.assertIsNone(ps._shslg_stash)
        self.assertEqual(ps._shslg_consts, {})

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

        # Queued UI builds waiting behind queue_lock past _PENDING_TTL must still accept cancel_build().
        import sys
        import threading
        import time
        import trt_unet.build as build_pkg

        lock = threading.Lock()
        cq = types.ModuleType("modules.call_queue")
        cq.queue_lock = lock
        fake_export = types.ModuleType("trt_unet.build.export")
        fake_export.CANCEL = threading.Event()
        prev_pending = api._pending_until
        prev_cancelling = api._build_state.get("cancelling", False)
        had_attr = hasattr(build_pkg, "export")
        prev_attr = getattr(build_pkg, "export", None)
        try:
            with mock.patch.dict(sys.modules, {"modules.call_queue": cq, "trt_unet.build.export": fake_export}):
                build_pkg.export = fake_export
                api._pending_until = time.monotonic() - 10.0
                api._build_state["cancelling"] = False
                with lock:
                    api.cancel_build()
                self.assertTrue(fake_export.CANCEL.is_set() and api._build_state["cancelling"])
        finally:
            api._pending_until = prev_pending
            api._build_state["cancelling"] = prev_cancelling
            if had_attr:
                build_pkg.export = prev_attr
            elif hasattr(build_pkg, "export"):
                delattr(build_pkg, "export")


if __name__ == "__main__":
    unittest.main()
