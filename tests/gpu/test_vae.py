import unittest
from unittest import mock

from tests.gpu import _harness as H
import torch


class TestSdxlVaeGPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        H.require_gpu(min_sm=75, need_host=True)
        cls._store_ctx = H.isolated_store("sdxl-vae")
        cls._store_ctx.__enter__()
        try:
            from trt_unet.profiles import Profile

            path = H.fetch_checkpoint("madebyollin/sdxl-vae-fp16-fix", "sdxl_vae.safetensors", host_subdirs=("VAE",))
            cls.vae = H.load_vae(path)
            cls.profile = Profile(width=(256, 384, 384), height=(256, 384, 384), batch=(1, 1, 1), tokens=(75, 75, 75))
            cls.arch, cls.record = H.load_or_build_vae(cls.vae, "gpu-test-sdxl-vae", cls.profile)
        except BaseException:
            cls._store_ctx.__exit__(None, None, None)
            H.cleanup_gpu()
            raise

    @classmethod
    def tearDownClass(cls):
        H.cleanup_gpu()
        cls._store_ctx.__exit__(None, None, None)

    def test_whole_decode_and_encode_parity(self):
        from trt_unet import arch as arch_mod
        from trt_unet.vae import run as vae_run

        self.assertIsNotNone(self.record.encoder)
        torch.manual_seed(11)
        z = torch.randn(1, 4, 48, 48, dtype=torch.float32) * 0.5
        with torch.inference_mode():
            ref_img = self.vae.decode(z)
        with mock.patch.object(arch_mod, "detect", return_value=self.arch):
            trt_img = vae_run.decode(self.vae, z)
        self.assertIsNotNone(trt_img)
        H.assert_parity(self, ref_img, trt_img, cos_min=0.999, mae_max=0.01, label="sdxl_vae_decode_whole")

        torch.manual_seed(111)
        with torch.inference_mode():
            ref_lat = self.vae.encode(ref_img)
        torch.manual_seed(111)
        with mock.patch.object(arch_mod, "detect", return_value=self.arch):
            trt_lat = vae_run.encode(self.vae, ref_img)
        self.assertIsNotNone(trt_lat)
        if self.record.dtype == torch.bfloat16:
            # SDXL encoder mid-block reaches ~1e3 where 1 BF16 ULP is ~4-8; verify TRT BF16 tracks FP32 as tightly as PyTorch BF16.
            H.assert_parity(self, ref_lat, trt_lat, cos_min=0.98, mae_max=0.15, label="sdxl_vae_encode_whole")
            prev_dt = self.vae.vae_dtype
            self.vae.first_stage_model.float()
            self.vae.vae_dtype = torch.float32
            try:
                torch.manual_seed(111)
                with torch.inference_mode():
                    fp32_lat = self.vae.encode(ref_img)
            finally:
                self.vae.first_stage_model.to(prev_dt)
                self.vae.vae_dtype = prev_dt
            pt_mae = float((fp32_lat - ref_lat).abs().mean().item())
            trt_mae = float((fp32_lat - trt_lat).abs().mean().item())
            self.assertLessEqual(trt_mae, pt_mae * 1.25 + 0.02, f"sdxl_vae_encode_whole: trt_mae={trt_mae:.5f} vs pt_mae={pt_mae:.5f}")
        else:
            H.assert_parity(self, ref_lat, trt_lat, cos_min=0.995, mae_max=0.05, label="sdxl_vae_encode_whole")

    def test_strip_decode_and_encode_match_whole(self):
        from trt_unet import arch as arch_mod
        from trt_unet.vae import run as vae_run

        self.assertTrue(self.record.strips, "SDXL VAE build did not produce decode strip engines")
        self.assertTrue(self.record.encoder_strips, "SDXL VAE build did not produce encode strip engines")
        torch.manual_seed(12)
        z = torch.randn(1, 4, 48, 48, dtype=torch.float32) * 0.5
        with mock.patch.object(arch_mod, "detect", return_value=self.arch):
            whole_img = vae_run.decode(self.vae, z)
        self.assertIsNotNone(whole_img)

        found_dec = vae_run._find_strips(self.vae, self.record, False, 4, 48, 48)
        self.assertIsNotNone(found_dec)
        strip_img = vae_run._start(self.vae, self.record, False, (48, 48), False, found_dec, z)
        self.assertIsNotNone(strip_img)
        H.assert_parity(self, whole_img, strip_img, cos_min=0.999, mae_max=0.01, label="sdxl_vae_decode_strips")

        torch.manual_seed(121)
        with mock.patch.object(arch_mod, "detect", return_value=self.arch):
            whole_lat = vae_run.encode(self.vae, whole_img)
        self.assertIsNotNone(whole_lat)
        pixels = whole_img.movedim(-1, 1)
        found_enc = vae_run._find_strips(self.vae, self.record, True, 3, 384, 384)
        self.assertIsNotNone(found_enc)
        torch.manual_seed(121)
        strip_lat = vae_run._start(self.vae, self.record, True, (48, 48), False, found_enc, pixels)
        self.assertIsNotNone(strip_lat)
        is_bf16 = self.record.dtype == torch.bfloat16
        H.assert_parity(
            self, whole_lat, strip_lat,
            cos_min=0.985 if is_bf16 else 0.998,
            mae_max=0.08 if is_bf16 else 0.03,
            label="sdxl_vae_encode_strips",
        )

    def test_triton_one_pass_and_two_pass_attention_parity(self):
        from trt_unet.vae import run as vae_run

        dev = torch.device("cuda", torch.cuda.current_device())
        torch.manual_seed(13)
        # 64x64 (n=4096) hits 1-pass Triton softmax; 72x72 (n=5184) hits 2-pass online Triton softmax.
        for hw, tag in ((64, "1pass"), (72, "2pass")):
            q = torch.randn(1, 512, hw, hw, device=dev, dtype=torch.float16) * 0.2
            k = torch.randn(1, 512, hw, hw, device=dev, dtype=torch.float16) * 0.2
            v = torch.randn(1, 512, hw, hw, device=dev, dtype=torch.float16) * 0.2
            n = hw * hw
            qf = q.float().reshape(1, 512, n).transpose(1, 2)
            kf = k.float().reshape(1, 512, n).transpose(1, 2)
            vf = v.float().reshape(1, 512, n).transpose(1, 2)
            ref = torch.nn.functional.scaled_dot_product_attention(qf, kf, vf).transpose(1, 2).reshape(1, 512, hw, hw)
            got = vae_run._bmm_attention(q.clone(), k, v)
            H.assert_parity(self, ref, got, cos_min=0.9999, mae_max=5e-3, label=f"vae_triton_attn_{tag}")


class TestWanVaeGPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        H.require_gpu(min_sm=75, need_host=True)
        cls._store_ctx = H.isolated_store("wan-vae")
        cls._store_ctx.__enter__()
        try:
            from trt_unet.profiles import Profile

            path = H.fetch_checkpoint("circlestone-labs/Anima", "split_files/vae/qwen_image_vae.safetensors", host_subdirs=("VAE",))
            cls.vae = H.load_vae(path)
            cls.profile = Profile(width=(256, 384, 384), height=(256, 384, 384), batch=(1, 1, 1), tokens=(75, 75, 75))
            cls.arch, cls.record = H.load_or_build_vae(cls.vae, "gpu-test-wan-vae", cls.profile)
        except BaseException:
            cls._store_ctx.__exit__(None, None, None)
            H.cleanup_gpu()
            raise

    @classmethod
    def tearDownClass(cls):
        H.cleanup_gpu()
        cls._store_ctx.__exit__(None, None, None)

    def test_whole_and_halo_strip_decode_encode_parity(self):
        from trt_unet import arch as arch_mod
        from trt_unet.vae import run as vae_run, wan as wan_vae

        self.assertTrue(self.record.is_wan)
        self.assertIsNotNone(self.record.encoder)
        z_ch = int(self.record.meta["config"]["latent_channels"])
        torch.manual_seed(21)
        z = torch.randn(1, z_ch, 1, 48, 48, dtype=torch.float32) * 0.5
        with torch.inference_mode():
            ref_img = self.vae.decode(z)
        with mock.patch.object(arch_mod, "detect", return_value=self.arch):
            trt_img = vae_run.decode(self.vae, z)
        self.assertIsNotNone(trt_img)
        H.assert_parity(self, ref_img, trt_img, cos_min=0.999, mae_max=0.015, label="wan_vae_decode_whole")

        # Force 2 overlapping Wan halo strips by capping max_h to 36 (min valid strip height is 32 latent rows).
        orig_bounds = wan_vae.strip_bounds

        def _capped_bounds(cfg, main_span, limit_h, *, encoding=False):
            min_h, max_h, top_h, bot_h, ok = orig_bounds(cfg, main_span, limit_h, encoding=encoding)
            return min_h, min(max_h, 36), top_h, bot_h, ok

        with mock.patch.object(wan_vae, "strip_bounds", side_effect=_capped_bounds):
            strip_img = vae_run._start(self.vae, self.record, False, (48, 48), False, True, z.squeeze(2))
        self.assertIsNotNone(strip_img)
        ref_4d = trt_img.squeeze(1) if trt_img.ndim == 5 else trt_img
        H.assert_parity(self, ref_4d, strip_img, cos_min=0.999, mae_max=0.01, label="wan_vae_decode_strips")

        img_4d = ref_img.squeeze(1) if ref_img.ndim == 5 else ref_img
        with torch.inference_mode():
            ref_lat = self.vae.encode(img_4d)
        with mock.patch.object(arch_mod, "detect", return_value=self.arch):
            trt_lat = vae_run.encode(self.vae, img_4d)
        self.assertIsNotNone(trt_lat)
        H.assert_parity(self, ref_lat, trt_lat, cos_min=0.998, mae_max=0.05, label="wan_vae_encode_whole")

        with mock.patch.object(wan_vae, "strip_bounds", side_effect=_capped_bounds):
            strip_lat = vae_run._start(self.vae, self.record, True, (48, 48), False, True, img_4d.movedim(-1, 1))
        self.assertIsNotNone(strip_lat)
        whole_4d = trt_lat.squeeze(2) if trt_lat.ndim == 5 else trt_lat
        H.assert_parity(self, whole_4d, strip_lat, cos_min=0.999, mae_max=0.03, label="wan_vae_encode_strips")


class TestFlux2VaeGPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        H.require_gpu(min_sm=75, need_host=True)
        cls._store_ctx = H.isolated_store("flux2-vae")
        cls._store_ctx.__enter__()
        try:
            from trt_unet.profiles import Profile

            path = H.fetch_checkpoint("Comfy-Org/MOSS-Image", "vae/flux2-vae.safetensors", host_subdirs=("VAE",))
            cls.vae = H.load_vae(path)
            cls.profile = Profile(width=(256, 256, 256), height=(256, 256, 256), batch=(1, 1, 1), tokens=(75, 75, 75))
            cls.arch, cls.record = H.load_or_build_vae(cls.vae, "gpu-test-flux2-vae", cls.profile, build_strips=False)
        except BaseException:
            cls._store_ctx.__exit__(None, None, None)
            H.cleanup_gpu()
            raise

    @classmethod
    def tearDownClass(cls):
        H.cleanup_gpu()
        cls._store_ctx.__exit__(None, None, None)

    def test_whole_decode_and_encode_parity(self):
        from trt_unet import arch as arch_mod
        from trt_unet.vae import run as vae_run

        self.assertIsNotNone(self.record.encoder)
        fsm = self.vae.first_stage_model
        in_ch = 32 if getattr(fsm, "mugen", False) else int(fsm.bn.running_mean.shape[0])
        h_lat = 32 if in_ch == 32 else 16
        torch.manual_seed(31)
        z = torch.randn(1, in_ch, h_lat, h_lat, dtype=torch.float32) * 0.5
        with torch.inference_mode():
            ref_img = self.vae.decode(z)
        with mock.patch.object(arch_mod, "detect", return_value=self.arch):
            trt_img = vae_run.decode(self.vae, z)
        self.assertIsNotNone(trt_img)
        H.assert_parity(self, ref_img, trt_img, cos_min=0.999, mae_max=0.015, label="flux2_vae_decode_whole")

        torch.manual_seed(311)
        with torch.inference_mode():
            ref_lat = self.vae.encode(ref_img)
        torch.manual_seed(311)
        with mock.patch.object(arch_mod, "detect", return_value=self.arch):
            trt_lat = vae_run.encode(self.vae, ref_img)
        self.assertIsNotNone(trt_lat)
        H.assert_parity(self, ref_lat, trt_lat, cos_min=0.998, mae_max=0.05, label="flux2_vae_encode_whole")


if __name__ == "__main__":
    unittest.main()
