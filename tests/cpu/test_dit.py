"""DiT (arch, dit_specs, dit Anima/MOSS Edit + SLG) and UNet ControlNet forward parity tests."""
import types
import unittest
from unittest import mock

import tests.cpu._stubs  # noqa: F401
import torch
import torch.nn as nn

from trt_unet import arch as arch_mod
from trt_unet import compat
from trt_unet.dit import models as dit, specs as dit_specs
from trt_unet.speed import unet as speed


class _RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps


class _TinyAnima(nn.Module):
    """Minimal 1-block Anima module (dim=8, heads=2, head_dim=4) for traceable_forward + Edit parity."""
    def __init__(self):
        super().__init__()
        d, ctx_d, n_h, hd = 8, 4, 2, 4
        self.in_channels = 2
        self.out_channels = 2
        self.patch_spatial = 2
        self.patch_temporal = 1
        self.concat_padding_mask = True
        in_flat = self.in_channels * 4 + 1
        self.x_embedder = nn.Module()
        self.x_embedder.dim = in_flat
        self.x_embedder.proj = nn.ModuleList([nn.Identity(), nn.Linear(in_flat, d, bias=False)])

        t0 = nn.Module()
        t0.num_channels = d
        self.t_embedder = nn.ModuleList([t0, _AnimaTimeEmbed(d)])
        self.t_embedding_norm = _RMSNorm(d)

        blk = nn.Module()
        blk.adaln_modulation_self_attn = nn.Sequential(nn.Identity(), nn.Linear(d, 3 * d, bias=False))
        blk.adaln_modulation_cross_attn = nn.Sequential(nn.Identity(), nn.Linear(d, 3 * d, bias=False))
        blk.adaln_modulation_mlp = nn.Sequential(nn.Identity(), nn.Linear(d, 3 * d, bias=False))
        for attr, kv_in in (("self_attn", d), ("cross_attn", ctx_d)):
            a = nn.Module()
            a.n_heads, a.head_dim = n_h, hd
            a.q_proj = nn.Linear(d, d, bias=False)
            a.k_proj = nn.Linear(kv_in, d, bias=False)
            a.v_proj = nn.Linear(kv_in, d, bias=False)
            a.output_proj = nn.Linear(d, d, bias=False)
            a.q_norm = _RMSNorm(hd)
            a.k_norm = _RMSNorm(hd)
            setattr(blk, attr, a)
        blk.mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([blk])

        fl = nn.Module()
        fl.hidden_size = d
        fl.adaln_modulation = nn.Sequential(nn.Identity(), nn.Linear(d, 2 * d, bias=False))
        fl.linear = nn.Linear(d, self.out_channels * 4)
        self.final_layer = fl


class _AnimaTimeEmbed(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin1 = nn.Linear(d, d)
        self.lin2 = nn.Linear(d, 3 * d)

    def forward(self, x):
        h = self.lin1(x)
        return h, self.lin2(h)


class _TinyMoss(nn.Module):
    """Minimal 1-layer MOSS module (dim=8, heads=2, head_dim=4) for SLG + ref_kv Edit parity."""
    def __init__(self):
        super().__init__()
        d, ctx_d, n_h, hd, lc = 8, 4, 2, 4, 2
        self.dim = d
        self.num_heads = n_h
        self.latent_channels = lc
        self.time_embedding = nn.Linear(256, d)
        self.shared_block_modulation = nn.Linear(d, 6 * d)
        self.video_head_modulation = nn.Linear(d, 2 * d)
        self.video_embedder = nn.Linear(lc, d)

        te = nn.Module()
        te.proj = nn.Linear(ctx_d, d)
        tb = nn.Module()
        tb.num_heads = n_h
        tb.norm1, tb.norm2 = _RMSNorm(d), _RMSNorm(d)
        tb.qkv = nn.Linear(d, 3 * d, bias=False)
        tb.proj = nn.Linear(d, d, bias=False)
        tb.q_norm, tb.k_norm = _RMSNorm(hd), _RMSNorm(hd)
        tb.ffn_up = nn.Linear(d, d, bias=False)
        tb.ffn_gate = nn.Linear(d, d, bias=False)
        tb.ffn_down = nn.Linear(d, d, bias=False)
        te.blocks = nn.ModuleList([tb])
        self.text_embedder = te

        blk = nn.Module()
        blk.num_heads = n_h
        blk.fused_qkv = False
        blk.norm1, blk.norm2 = _RMSNorm(d), _RMSNorm(d)
        blk.q_norm, blk.k_norm = _RMSNorm(hd), _RMSNorm(hd)
        blk.proj = nn.ModuleDict({
            "q": nn.Linear(d, d, bias=False),
            "k": nn.Linear(d, d, bias=False),
            "v": nn.Linear(d, d, bias=False),
            "o": nn.Linear(d, d, bias=False),
            "ffn_up_gate": nn.Linear(d, 2 * d, bias=False),
            "ffn_down": nn.Linear(d, d, bias=False),
        })
        self.layers = nn.ModuleList([blk])
        self.final_norm_video = _RMSNorm(d)
        self.final_linear_video = nn.Linear(d, lc)
        angles = torch.arange(4, dtype=torch.float32)[:, None] * 0.1
        pe = torch.zeros(1, 4, 1, 2, 2, 2, dtype=torch.float32)
        pe[..., 0, 0] = torch.cos(angles)[None, :, None, :].expand(1, 4, 1, 2)
        pe[..., 1, 0] = torch.sin(angles)[None, :, None, :].expand(1, 4, 1, 2)
        self._pe_cache = pe

    def rope(self, h, w, txt_len, device=None, ref_shapes=None):
        n = sum(rh * rw for rh, rw in ref_shapes) if ref_shapes else (h * w + txt_len)
        return self._pe_cache[:, :n]


class _MiniBlock(nn.Module):
    def __init__(self, c_in, c_out, down=False):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, 3, stride=2 if down else 1, padding=1)

    def forward(self, x, emb=None, context=None, options=None, output_shape=None):
        if output_shape is not None:
            x = torch.nn.functional.interpolate(x, size=output_shape[-2:], mode="nearest")
        return self.conv(x)


class _MiniUNet(nn.Module):
    def __init__(self, mult=(1, 2), model_ch=2):
        super().__init__()
        self.model_channels = model_ch
        self.channel_mult = tuple(mult)
        self.num_res_blocks = 1
        self.num_classes = None
        self.out_channels = 2
        self.time_embed = nn.Linear(model_ch, model_ch)
        in_blocks = [_MiniBlock(2, model_ch)]
        chs = [model_ch]
        ch = model_ch
        for lvl, m in enumerate(mult):
            out_ch = model_ch * m
            in_blocks.append(_MiniBlock(ch, out_ch))
            ch = out_ch
            chs.append(ch)
            if lvl != len(mult) - 1:
                in_blocks.append(_MiniBlock(ch, ch, down=True))
                chs.append(ch)
        self.input_blocks = nn.ModuleList(in_blocks)
        self.middle_block = _MiniBlock(ch, ch)
        out_blocks, cur = [], ch
        for skip_ch in reversed(chs):
            out_blocks.append(_MiniBlock(cur + skip_ch, skip_ch))
            cur = skip_ch
        self.output_blocks = nn.ModuleList(out_blocks)
        self.out = nn.Conv2d(cur, 2, 1)


class TestDiTAndControlNet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.anima = _TinyAnima().eval()
        cls.moss = _TinyMoss().eval()
        cls.unet = _MiniUNet(mult=(1, 2), model_ch=2).eval()

    def test_edit_dims_all_families(self):
        r5 = torch.empty(1, 16, 2, 8, 8)
        self.assertEqual(dit_specs.edit_dims(dit_specs.spec_for("anima"), 8, 8, [r5]), {"img_tokens": 16 + 32})
        r4 = torch.empty(1, 16, 8, 8)
        self.assertEqual(dit_specs.edit_dims(dit_specs.spec_for("flux2"), 8, 8, [r4]), {"img_tokens": 64 + 64})
        self.assertEqual(dit_specs.edit_dims(dit_specs.spec_for("krea2"), 8, 8, [r4]), {"img_tokens": 16 + 16})
        self.assertEqual(dit_specs.edit_dims(dit_specs.spec_for("moss_image"), 8, 8, [r4]), {"ref_tokens": 64})
        self.assertEqual(dit_specs.edit_dims(dit_specs.spec_for("qwen21"), 8, 8, [r4]), {"ref_tokens": 64})
        self.assertEqual(dit_specs.edit_dims(dit_specs.spec_for("lumina2"), 8, 8, [r4]), {})

        # Qwen21 Edit must reorder reference latents alongside out-of-order image_slots.
        qmod = types.SimpleNamespace(
            pe_embedder=lambda ids: torch.zeros((ids.shape[0], ids.shape[1], 1, 2, 2, 2)),
            patch_size=2,
        )
        res = dit.qwen21_edit_inputs(
            qmod, 2, 2, 4, [torch.full((1, 4, 2, 2), 10.0), torch.full((1, 4, 2, 2), 20.0)], [3, 1], 4, torch.float32, torch.device("cpu"),
        )
        self.assertEqual((float(res["ref_tokens"][0, 0, 0]), float(res["ref_tokens"][0, 4, 0])), (20.0, 10.0))

    def test_anima_traceable_forward_std_and_edit_t2(self):
        # 2x4 spatial (patch_spatial=2) -> 2 tokens std, 4 tokens Edit T=2
        x_flat = torch.randn(1, 2, 8)
        t = torch.tensor([0.5])
        ctx = torch.randn(1, 2, 4)
        rope1 = torch.zeros(1, 2, 1, 2, 2)
        rope1[..., 0] = 1.0
        rope2 = torch.zeros(1, 4, 1, 2, 2)
        rope2[..., 0] = 1.0
        with torch.no_grad():
            out1 = dit.anima_traceable_forward(self.anima, x_flat, t, ctx, rope1)
            unpacked1 = dit.anima_unpack(out1, 2, 4, 2, 2)
            self.assertEqual(unpacked1.shape, (1, 2, 1, 2, 4))
            self.assertTrue(torch.isfinite(unpacked1).all())

            out2 = dit.anima_traceable_forward(self.anima, torch.cat([x_flat, torch.randn_like(x_flat)], dim=1), t, ctx, rope2)
            unpacked2 = dit.anima_unpack(out2, 2, 4, 2, 2)
            self.assertEqual(unpacked2.shape, (1, 2, 1, 2, 4))
            self.assertFalse(torch.allclose(unpacked1, unpacked2))

    def test_moss_traceable_forward_slg_and_ref_kv(self):
        x = torch.randn(2, 2, 1, 2)
        t = torch.tensor([0.5, 0.5])
        ctx = torch.randn(2, 1, 4)
        rope_img = torch.zeros(1, 1, 2, 2, 2)
        rope_img[..., 0] = 1.0
        rope_txt = torch.zeros(1, 1, 1, 2, 2)
        rope_txt[..., 0] = 1.0
        skip_none = torch.zeros(1, dtype=torch.bool)
        skip_blk0 = torch.tensor([True], dtype=torch.bool)

        with torch.no_grad():
            y_base = dit.moss_traceable_forward(self.moss, x, t, ctx, rope_img, rope_txt, skip=skip_none)
            y_slg = dit.moss_traceable_forward(self.moss, x[:1], t[:1], ctx[:1], rope_img, rope_txt, skip=skip_blk0)
            self.assertEqual(y_base.shape, x.shape)
            self.assertFalse(torch.allclose(y_base[:1], y_slg))

            r1 = torch.randn(1, 2, 1, 2)
            rkv1 = dit.moss_preprocess_refs(self.moss, [r1], torch.float32, torch.device("cpu"))
            self.assertEqual(rkv1.shape, (1, 1, 2, 2, 8))
            y_ref1 = dit.moss_traceable_forward(self.moss, x, t, ctx, rope_img, rope_txt, skip=skip_none, ref_kv=rkv1)
            self.assertFalse(torch.allclose(y_base, y_ref1))

            rkv2 = dit.moss_preprocess_refs(self.moss, [r1.expand(2, -1, -1, -1)], torch.float32, torch.device("cpu"))
            self.assertEqual(rkv2.shape, (2, 1, 2, 2, 8))
            y_ref2 = dit.moss_traceable_forward(self.moss, x, t, ctx, rope_img, rope_txt, skip=skip_none, ref_kv=rkv2)
            self.assertTrue(torch.allclose(y_ref1, y_ref2, atol=1e-5))

    def test_unet_controlnet_slot_discovery_and_parity(self):
        with (
            mock.patch.object(compat, "forward_block", side_effect=lambda m, h, emb, ctx, opts, out_shape=None: m(h, emb, ctx, opts, out_shape)),
            mock.patch.object(compat, "timestep_embedding", side_effect=lambda t, dim, repeat_only=False: torch.zeros(t.shape[0], dim, dtype=t.dtype)),
        ):
            slots = speed.control_slots_from_unet(self.unet)
            self.assertTrue(slots)
            x = torch.randn(1, 2, 2, 2)
            t = torch.tensor([500.0])
            ctx = torch.zeros(1, 1, 2)

            with torch.no_grad():
                y_no_ctrl, _ = speed.full_forward(self.unet, x, t, ctx)
                zero_mid = torch.zeros(1, 4, 1, 1)
                y_zero_ctrl, _ = speed.full_forward(self.unet, x, t, ctx, ctrl_mid=zero_mid)
                self.assertTrue(torch.allclose(y_no_ctrl, y_zero_ctrl, atol=1e-5))

                y_nz_ctrl, _ = speed.full_forward(self.unet, x, t, ctx, ctrl_mid=torch.full((1, 4, 1, 1), 0.5))
                self.assertFalse(torch.allclose(y_no_ctrl, y_nz_ctrl))

    def test_arch_detect_unet_and_inpaint(self):
        class _FakeUNet(nn.Module):
            def __init__(self, in_ch):
                super().__init__()
                self.in_channels = in_ch
                self.w = nn.Parameter(torch.zeros(4, 4))

        class _FakeSDXLConfig:
            unet_config = {"in_channels": 4, "context_dim": 2048, "num_classes": "sequential", "adm_in_channels": 2816, "channel_mult": [1, 2, 4]}

        class _FakeInpaintConfig:
            unet_config = {"in_channels": 9, "context_dim": 768, "adm_in_channels": None, "channel_mult": [1, 2, 4, 4]}

        def _patcher(cfg_cls):
            dm = _FakeUNet(cfg_cls.unet_config["in_channels"])
            return types.SimpleNamespace(
                model=types.SimpleNamespace(diffusion_model=dm, model_config=cfg_cls()),
                backup={},
            )

        with mock.patch.object(compat, "unet_class", return_value=_FakeUNet):
            a_sdxl = arch_mod.detect(_patcher(_FakeSDXLConfig))
            self.assertIsNotNone(a_sdxl)
            self.assertFalse(a_sdxl.is_dit)
            self.assertEqual(a_sdxl.in_channels, 4)
            self.assertEqual(a_sdxl.adm_channels, 2816)

            a_inp = arch_mod.detect(_patcher(_FakeInpaintConfig))
            self.assertIsNotNone(a_inp)
            self.assertEqual(a_inp.in_channels, 9)

    def test_split_depth_forward_parity_and_specs(self):
        self.assertEqual(dit.core_bounds(10), (2, 6))
        self.assertIsNone(dit.core_bounds(9))

        # Anima & MOSS Split-Depth: core_mode="full" and core_mode="shallow" must match core_mode=None.
        t = torch.tensor([0.5])
        with torch.no_grad(), mock.patch.object(dit, "core_bounds", return_value=(1, 2)):
            x_a = torch.randn(1, 1, 8)
            ctx_a = torch.randn(1, 1, 4)
            rope_a = torch.zeros(1, 1, 1, 2, 2)
            rope_a[..., 0] = 1.0
            with mock.patch.object(self.anima, "blocks", nn.ModuleList([self.anima.blocks[0]] * 3)):
                y_ref = dit.anima_traceable_forward(self.anima, x_a, t, ctx_a, rope_a)
                y_full, cd = dit.anima_traceable_forward(self.anima, x_a, t, ctx_a, rope_a, core_mode="full")
                y_sh = dit.anima_traceable_forward(self.anima, x_a, t, ctx_a, rope_a, core_mode="shallow", core_delta=cd)
            self.assertEqual(tuple(cd.shape), (1, 1, 8))
            self.assertTrue(torch.allclose(y_ref, y_full, atol=1e-5))
            self.assertTrue(torch.allclose(y_ref, y_sh, atol=1e-5))

            x_m = torch.randn(1, 2, 1, 1)
            ctx_m = torch.randn(1, 1, 4)
            rope_img = torch.zeros(1, 1, 1, 2, 2)
            rope_img[..., 0] = 1.0
            rope_txt = torch.zeros(1, 1, 1, 2, 2)
            rope_txt[..., 0] = 1.0
            skip_none = torch.zeros(3, dtype=torch.bool)
            with mock.patch.object(self.moss, "layers", nn.ModuleList([self.moss.layers[0]] * 3)):
                ym_ref = dit.moss_traceable_forward(self.moss, x_m, t, ctx_m, rope_img, rope_txt, skip=skip_none)
                ym_full, cdm = dit.moss_traceable_forward(self.moss, x_m, t, ctx_m, rope_img, rope_txt, skip=skip_none, core_mode="full")
                ym_sh = dit.moss_traceable_forward(self.moss, x_m, t, ctx_m, rope_img, rope_txt, skip=skip_none, core_mode="shallow", core_delta=cdm)
            self.assertEqual(tuple(cdm.shape), (1, 2, 8))
            self.assertTrue(torch.allclose(ym_ref, ym_full, atol=1e-5))
            self.assertTrue(torch.allclose(ym_ref, ym_sh, atol=1e-5))

        # Split-Depth eligibility & token-count shapes across all 9 supported DiT families (and PixelDiT rejection).
        self.assertFalse(dit_specs.supports_core_split("pid", types.SimpleNamespace(blocks=[None] * 20)))
        self.assertFalse(dit_specs.supports_core_split("anima", types.SimpleNamespace(blocks=[None] * 8)))
        self.assertTrue(dit_specs.supports_core_split("anima", types.SimpleNamespace(blocks=[None] * 12)))
        self.assertTrue(dit_specs.supports_core_split("lumina2", types.SimpleNamespace(layers=[None] * 10)))
        self.assertTrue(dit_specs.supports_core_split("qwen21", types.SimpleNamespace(transformer_blocks=[None] * 12)))
        self.assertTrue(dit_specs.supports_core_split("chroma", types.SimpleNamespace(
            double_blocks=[None] * 6, single_blocks=[None] * 10, skip_mmdit=(0,), skip_dit=(0, 1),
        )))
        self.assertFalse(dit_specs.supports_core_split("chroma", types.SimpleNamespace(
            double_blocks=[None] * 3, single_blocks=[None] * 4, skip_mmdit=(0, 1), skip_dit=(),
        )))

        family_cases = [
            ("anima", {"sample": [[1, 16, 8]] * 3}, 16),
            ("moss_image", {"sample": [[1, 4, 4, 4]] * 3, "encoder_hidden_states": [[1, 5, 8]] * 3}, 21),
            ("flux", {"sample": [[1, 16, 8]] * 3, "encoder_hidden_states": [[1, 7, 8]] * 3}, 23),
            ("flux2", {"sample": [[1, 16, 8]] * 3, "encoder_hidden_states": [[1, 7, 8]] * 3}, 23),
            ("qwen", {"sample": [[1, 16, 8]] * 3, "encoder_hidden_states": [[1, 7, 8]] * 3}, 23),
            ("krea2", {"sample": [[1, 16, 8]] * 3, "encoder_hidden_states": [[1, 7, 8]] * 3}, 23),
            ("chroma", {"sample": [[1, 4, 4, 4]] * 3, "encoder_hidden_states": [[1, 6, 8]] * 3, "rope_img": [[1, 4, 4, 2, 2]] * 3}, 22),
            ("lumina2", {"sample": [[1, 4, 4, 4]] * 3, "rope_cap": [[1, 5, 1, 2, 2]] * 3, "rope_img": [[1, 16, 1, 2, 2]] * 3}, 21),
            ("qwen21", {"sample": [[1, 4, 4, 4]] * 3, "rope_txt": [[1, 6, 1, 2, 2]] * 3}, 22),
        ]
        for kind, shapes, exp_tok in family_cases:
            sh = dit_specs.dit_shallow_shapes(kind, shapes, hidden_dim=32)
            self.assertEqual(sh["core_delta"], [[1, exp_tok, 32]] * 3)
            feed = {k: torch.empty(v[0]) for k, v in shapes.items()}
            self.assertEqual(dit_specs.dit_core_tokens(kind, feed), exp_tok)


if __name__ == "__main__":
    unittest.main()
