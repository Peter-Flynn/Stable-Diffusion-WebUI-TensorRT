"""Core regression tests: versioning, profiles, store, working, common, compat, gpu, refits."""
import os
import tempfile
import types
import unittest
from unittest import mock

import tests.cpu._stubs  # noqa: F401
import torch

from trt_unet import arch as arch_mod
from trt_unet import common, compat, profiles, store
from trt_unet.build import quant
from trt_unet.engine import gpu, refits, working
from trt_unet.vae import records as vae


def _sdxl_arch():
    return arch_mod.Arch(
        id="sdxl-test", family="SDXL", in_channels=4, context_dim=2048, adm_channels=2816,
        multiple=32, kind="unet", downscale=8, latent_ndim=4,
    )


def _dit_arch(kind="anima", in_ch=16, ctx=1024, ds=8, ndim=5):
    return arch_mod.Arch(
        id=f"{kind}-test", family=kind.title(), in_channels=in_ch, context_dim=ctx, adm_channels=0,
        multiple=16, kind=kind, downscale=ds, latent_ndim=ndim,
    )


class _Obj:
    pass


class TestCore(unittest.TestCase):
    def test_zero_bc_engine_versions(self):
        self.assertEqual(store.ENGINE_VERSION, 6)
        self.assertEqual(vae.ENGINE_VERSION, 2)
        sdxl = _sdxl_arch()
        p = profiles.Profile((512, 1024, 1536), (512, 1024, 1536), (1, 1, 1), (75, 150, 300))
        shapes = p.engine_shapes(sdxl)
        base_meta = {
            "arch": sdxl.to_dict(), "mode": store.MERGED, "profiles": [p.to_dict()], "indexes": [0],
            "shapes": [shapes], "weights": ["w"], "weight_bytes": 1024, "precision": quant.FP16,
            "trt": "11.5", "gpu": "sm89", "graph": store.ENGINE_VERSION,
        }
        with mock.patch.object(common, "gpu_tag", return_value="sm89"), mock.patch.object(common, "trt_tag", side_effect=lambda v=None: v or "11.5"):
            rec_ok = store.Record("/tmp/a.plan", base_meta)
            self.assertTrue(rec_ok.loadable)
            self.assertFalse(rec_ok.outdated)
            for bad_ver in (None, 5, 7, "6"):
                rec_bad = store.Record("/tmp/a.plan", {**base_meta, "graph": bad_ver})
                self.assertFalse(rec_bad.loadable)
                self.assertTrue(rec_bad.outdated)

            v_ok = vae.Record("/tmp/v", {"version": 2, "gpu": "sm89", "trt": "11.5", "dtype": "bfloat16", "config": {}})
            v_old = vae.Record("/tmp/v", {"version": 1, "gpu": "sm89", "trt": "11.5", "dtype": "bfloat16", "config": {}})
            self.assertTrue(v_ok.loadable)
            self.assertFalse(v_old.loadable)

    def test_profiles_fit_select_and_guards(self):
        sdxl = _sdxl_arch()
        p1 = profiles.Profile((512, 1024, 1024), (512, 1024, 1024), (1, 1, 1), (75, 150, 300))
        p2 = profiles.Profile((512, 1024, 2048), (512, 1024, 2048), (1, 1, 2), (75, 150, 300))
        s1, s2 = p1.engine_shapes(sdxl), p2.engine_shapes(sdxl)

        # Reject <= 0 dimensions (Round 3 guard)
        self.assertIsNone(profiles.fit(s1, 0, 128, 128, 77))
        self.assertIsNone(profiles.fit(s1, 1, 0, 128, 77))
        self.assertIsNone(profiles.fit(s1, 1, 128, -1, 77))
        self.assertIsNone(profiles.fit(s1, 1, 128, 128, 0))

        # Fit & preference selection
        self.assertIsNotNone(profiles.fit(s1, 2, 128, 128, 77))
        self.assertEqual(profiles.select([s1, s2], 2, 128, 128, 77)[0], 0)
        self.assertEqual(profiles.select([s1, s2], 2, 128, 128, 77, prefer={1})[0], 1)
        self.assertEqual(profiles.select([s1, s2], 2, 256, 256, 77)[0], 1)
        self.assertTrue(profiles.covers_size([s1, s2], 256, 256, 1))

        # Edit Mode extra dims (img_tokens & ref_tokens)
        s_flat = {
            "sample": [[1, 64, 32], [1, 256, 32], [1, 1024, 32]],
            "encoder_hidden_states": [[1, 1, 64], [1, 32, 64], [1, 128, 64]],
        }
        self.assertIsNotNone(profiles.fit(s_flat, 1, 32, 32, 32, allow_context_repeat=False, img_tokens=512))
        self.assertIsNone(profiles.fit(s_flat, 1, 32, 32, 32, allow_context_repeat=False, img_tokens=2048))

        s_ref = {
            "sample": [[1, 16, 16, 16], [1, 16, 64, 64], [1, 16, 64, 64]],
            "encoder_hidden_states": [[1, 1, 64], [1, 32, 64], [1, 128, 64]],
            "ref_kv": [[1, 2, 2, 0, 64], [1, 2, 2, 0, 64], [1, 2, 2, 1024, 64]],
        }
        self.assertIsNotNone(profiles.fit(s_ref, 1, 64, 64, 32, allow_context_repeat=False, ref_tokens=512))
        self.assertIsNone(profiles.fit(s_ref, 1, 64, 64, 32, allow_context_repeat=False, ref_tokens=2048))

    def test_store_settings_and_keep_only(self):
        tmp_base = "/dev/shm" if os.access("/dev/shm", os.W_OK) else None
        with (
            tempfile.TemporaryDirectory(dir=tmp_base) as td,
            mock.patch.object(store, "root", return_value=td),
            mock.patch.object(common, "gpu_tag", return_value="sm89"),
        ):
            store.set_mode(store.MERGED)
            self.assertEqual(store.mode(), store.MERGED)
            store.set_precision("sdxl-test", quant.FP8)
            self.assertEqual(store.saved_precision("sdxl-test"), quant.FP8)
            self.assertEqual(store.keep_only("sdxl-test", [], store.MERGED), 0)

    def test_working_disk_key_and_call_bytes(self):
        sdxl = _sdxl_arch()
        dit_a = _dit_arch("anima")
        self.assertEqual(working._default_prec(sdxl), quant.FP16)
        self.assertEqual(working._default_prec(dit_a), quant.BF16)
        self.assertNotEqual(working._disk_key(sdxl, torch.float16), working._disk_key(sdxl, torch.bfloat16))
        with mock.patch.object(working, "per_pixel", return_value=128):
            self.assertEqual(
                working.call_bytes(sdxl, None, 2, 512, 512, precision=quant.FP16),
                int(2 * 512 * 512 * 128 * working.CALL_FACTOR),
            )

    def test_common_same_tensor(self):
        base = torch.arange(16, dtype=torch.float32)
        v1 = base[0:8]
        v2 = base[4:12]
        v3 = base[0:8:2]
        ver = common.tensor_version(v1)
        self.assertTrue(common.same_tensor(v1, base[0:8], ver))
        self.assertFalse(common.same_tensor(v1, v2, ver))  # different storage offset
        self.assertFalse(common.same_tensor(v1, v3, ver))  # different stride/shape
        v1.add_(1.0)
        self.assertFalse(common.same_tensor(v1, base[0:8], ver))  # mutated version

    def test_compat_scheduled_loras(self):
        class OnlineLoRAPatch:
            def __init__(self, name, strength=0.0):
                self.name = name
                self.patch = [[strength, None, 1.0, None, None]]

        class _FakeLoRAControl:
            mapping = {"u.safetensors": [(1.0, 0.0), (1.0, 0.5), (0.0, 0.51)]}

        orig_cls = compat._lora_control_cls
        compat._lora_control_cls = _FakeLoRAControl
        try:
            p = OnlineLoRAPatch("u.safetensors", 0.0)
            patcher = types.SimpleNamespace(weight_wrapper_patches={"diffusion_model.w": [p]})
            has_sched, n_trans = compat.scheduled_lora_transitions(patcher, 20)
            self.assertTrue(has_sched)
            self.assertEqual(n_trans, 1)
            self.assertTrue(compat.apply_scheduled_lora_step0(patcher, 0.0))
            self.assertEqual(p.patch[0][0], 1.0)
        finally:
            compat._lora_control_cls = orig_cls

    def test_gpu_synced_free_nesting_and_refit_pool(self):
        syncs = []
        with mock.patch.object(gpu, "_sync_device", side_effect=lambda dev: syncs.append(dev)):
            with gpu.synced_free(torch.device("cpu")):
                with gpu.synced_free(torch.device("cpu")):
                    pass
                self.assertEqual(len(syncs), 0)
            self.assertEqual(len(syncs), 0)  # no pending deletes -> 0 syncs

        with mock.patch.object(gpu, "_sync_device"):
            with gpu.refit_pool(1 << 20):
                self.assertEqual(gpu.held("__nonexistent_owner__"), 0)

    def test_refits_lru_lifecycle(self):
        import weakref

        refits.clear()
        try:
            src_obj = _Obj()
            b1 = refits.store_async(bytearray(64))
            b1.wait_fill()
            k1 = refits.Kept({"unet": {"w": 1}}, {"unet": b1}, "eng1", weakref.ref(src_obj))
            self.assertTrue(refits.put("k1", k1))
            self.assertIs(refits.get("k1"), k1)
            cnt, total = refits.held()
            self.assertEqual(cnt, 1)
            self.assertGreaterEqual(total, 64)
            self.assertEqual(refits.snapshot()["count"], 1)
            refits.drop("k1")
            self.assertIsNone(refits.get("k1"))
        finally:
            refits.clear()


if __name__ == "__main__":
    unittest.main()
