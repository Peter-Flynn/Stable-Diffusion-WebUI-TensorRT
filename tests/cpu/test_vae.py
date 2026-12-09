"""VAE regression tests: engine_dtype, Wan2D/2.2 shared weights & config, strips Welford/halo, vae_run guards."""
import types
import unittest
from unittest import mock

import tests.cpu._stubs  # noqa: F401
import torch
import torch.nn as nn

from trt_unet import common
from trt_unet.vae import records as vae, run as vae_run, strips, wan as wan_vae


class TestVAE(unittest.TestCase):
    def test_vae_engine_dtype_and_record_coverage(self):
        v_bf16 = types.SimpleNamespace(vae_dtype=torch.bfloat16)
        self.assertEqual(vae.engine_dtype(v_bf16), torch.bfloat16)

        v_fp16 = types.SimpleNamespace(vae_dtype=torch.float16)
        mm_fp16 = types.SimpleNamespace(should_use_fp16=lambda dev: True, vae_in_fp32=False)
        mm_fp32 = types.SimpleNamespace(should_use_fp16=lambda dev: False, vae_in_fp32=True)
        with mock.patch.object(common, "mm", return_value=mm_fp16), mock.patch.object(common, "device", return_value=torch.device("cpu")):
            self.assertEqual(vae.engine_dtype(v_fp16), torch.float16)
        with mock.patch.object(common, "mm", return_value=mm_fp32), mock.patch.object(common, "device", return_value=torch.device("cpu")):
            self.assertEqual(vae.engine_dtype(v_fp16), torch.float32)

        rec = vae.Record("/tmp/v", {
            "version": vae.ENGINE_VERSION, "gpu": "sm89", "trt": "11.5", "dtype": "bfloat16", "config": {"scale": 8},
            "shapes": {
                vae.PRE: {"latent": [[1, 16, 16, 16], [1, 16, 64, 64], [2, 16, 128, 128]]},
                vae.POST: {"x": [[1, 32, 16, 16], [1, 32, 64, 64], [2, 32, 128, 128]]},
            },
        })
        self.assertTrue(rec.covers(16, 64, 64))
        self.assertFalse(rec.covers(4, 64, 64))
        self.assertFalse(rec.covers(16, 256, 64))
        self.assertEqual(rec.max_batch, 2)

    def test_wan_vae_shared_module_extract_weight_and_wan22_config(self):
        cfg = {"kind": "wan2d", "ch": 4, "ch_mult": [1], "num_res_blocks": 0, "latent_channels": 2, "mid_channels": 4, "out_ch": 3}
        m_shared = wan_vae.fresh_module(cfg, torch.device("cpu"), torch.float32, shared=True)
        self.assertEqual(len(m_shared._trt_shared_slabs), 1)
        fp_params = [p for p in m_shared.parameters() if p.is_floating_point() and p.numel() > 0]
        self.assertGreater(len(fp_params), 10)
        self.assertEqual(len({p.untyped_storage().data_ptr() for p in fp_params}), 1)
        self.assertEqual(len({p.storage_offset() for p in fp_params}), len(fp_params))
        with torch.no_grad():
            z = torch.randn(1, 2, 2, 2)
            x_s, _, _, v_s = wan_vae.Wan2DPre(m_shared)(z)
            y_shared = wan_vae.Wan2DPost(m_shared)(x_s, v_s)
        self.assertEqual(y_shared.shape, (1, 3, 2, 2))
        self.assertTrue(torch.isfinite(y_shared).all())

        # 5D CausalConv3d kernel extracts last temporal slice t=-1; RMSNorm gamma squeezes to (C, 1, 1)
        k5 = torch.arange(2 * 3 * 3 * 2 * 2, dtype=torch.float32).reshape(2, 3, 3, 2, 2)
        k2d = wan_vae.extract_weight(k5, "decoder.conv_in.weight")
        self.assertEqual(k2d.shape, (2, 3, 2, 2))
        self.assertTrue(torch.equal(k2d, k5[:, :, -1]))
        g1d = wan_vae.extract_weight(torch.full((4, 1, 1, 1), 0.5), "decoder.norm_out.gamma")
        self.assertEqual(g1d.shape, (4, 1, 1))

        # Wan22VAE without fsm.dim falls back cleanly to sub.dim
        class Wan22VAE(nn.Module):
            pass

        fsm = Wan22VAE()
        fsm.dim_mult = [1, 2]
        fsm.z_dim = 16
        fsm.num_res_blocks = 1
        fsm.patch_size = 2
        fsm.decoder = types.SimpleNamespace(dim=8, head=[types.SimpleNamespace(out_channels=12)], temporal_upsample=[False, False])
        fsm.encoder = types.SimpleNamespace(dim=8, conv1=types.SimpleNamespace(in_channels=12), temporal_downsample=[False, False])
        v = types.SimpleNamespace(first_stage_model=fsm)
        self.assertTrue(wan_vae.is_wan_vae(v))
        dc = wan_vae.config(v)
        ec = wan_vae.encoder_config(v)
        self.assertEqual(dc["ch"], 8)
        self.assertEqual(dc["scale"], 4)
        self.assertEqual(ec["ch"], 8)

    def test_strips_welford_stats_halos_and_pinned_trim(self):
        # Exact parallel Chan merge across uneven strips (matches full-tensor group mean & variance)
        torch.manual_seed(0)
        x = torch.randn(1, 4, 6, 4)  # 2 groups of 2 channels
        g_flat = x.reshape(2, -1)
        ref_mean = g_flat.mean(dim=1).double()
        ref_var = g_flat.var(dim=1, unbiased=False).double()

        splits = (x[:, :, :1, :], x[:, :, 1:4, :], x[:, :, 4:, :])
        counts, means, m2s = [], [], []
        for s in splits:
            gf = s.reshape(2, -1)
            counts.append(gf.shape[1])
            m = gf.mean(dim=1)
            means.append(m)
            m2s.append(((gf - m[:, None]) ** 2).sum(dim=1))
        st = strips.Stats.from_strips(counts, torch.stack(means), torch.stack(m2s))
        self.assertTrue(torch.allclose(st.mean.squeeze(0), ref_mean, atol=1e-5))
        self.assertTrue(torch.allclose((st.m2 / st.n).squeeze(0), ref_var, atol=1e-5))

        # Wan strip halo slices cover [0, total) contiguously with zero gaps or overlaps
        slices = list(vae_run._wan_strip_slices(total=100, max_strip=40, top_halo=6, bot_halo=6, min_strip=16))
        self.assertEqual(slices[0][0], 0)
        self.assertEqual(slices[-1][1], 100)
        for (_, b0, _, _), (a1, _, lo1, hi1) in zip(slices, slices[1:]):
            self.assertEqual(b0, a1)
            self.assertGreaterEqual(hi1 - lo1, 16)
            self.assertLessEqual(hi1 - lo1, 40)

        # Pinned buffer accounting & trim
        strips.release_pinned()
        self.assertEqual(strips.pinned_bytes(), 0)
        strips.trim_pinned()
        self.assertEqual(strips.pinned_bytes(), 0)

    def test_vae_run_nan_input_guard_and_lifecycle(self):
        rec_fp16 = vae.Record("/tmp/v", {"version": vae.ENGINE_VERSION, "gpu": "sm89", "trt": "11.5", "dtype": "float16", "config": {}})
        # NaN in caller input must return False (PyTorch fallback), NOT raise _WholeOverflow
        nan_src = torch.tensor([1.0, float("nan")])
        with mock.patch.object(vae_run, "notify"):
            self.assertFalse(vae_run._check_finite(False, rec_fp16, encoding=False, src=nan_src))
            # Finite input + non-finite FP16 output must trigger _WholeOverflow retry
            with self.assertRaises(vae_run._WholeOverflow):
                vae_run._check_finite(False, rec_fp16, encoding=False, src=torch.ones(2))

        vae_run.release_all()
        self.assertEqual(vae_run.loaded_summary(), [])


if __name__ == "__main__":
    unittest.main()
