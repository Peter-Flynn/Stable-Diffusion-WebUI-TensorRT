import unittest

from tests.gpu import _harness as H
import torch


def _run_pt_unet(patcher, x, t, ctx, y, *, control=None, shallow_deep=None):
    from trt_unet.speed import unet as speed

    dev = torch.device("cuda", torch.cuda.current_device())
    dm = patcher.model.diffusion_model
    dm.to(dev)
    try:
        with torch.inference_mode():
            if shallow_deep is not None:
                return speed.shallow_forward(dm, x, t, ctx, y, shallow_deep).detach().clone()
            if control is not None:
                ctrl_mid = control["middle"][-1] if control.get("middle") else None
                out_list = control.get("output") or ()
                ctrl_out = {i: out_list[len(out_list) - 1 - i] for i in range(len(out_list)) if out_list[len(out_list) - 1 - i] is not None}
                out, _ = speed.full_forward(dm, x, t, ctx, y, ctrl_mid=ctrl_mid, ctrl_out=ctrl_out)
                return out.detach().clone()
            return dm(x, t, context=ctx, y=y).detach().clone()
    finally:
        dm.to("cpu")
        torch.cuda.empty_cache()


class TestSdxlUnetGPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        H.require_gpu(min_sm=75, need_host=True)
        cls._store_ctx = H.isolated_store("sdxl-unet-fp16")
        cls._store_ctx.__enter__()
        try:
            from trt_unet import common
            from trt_unet.build import quant
            from trt_unet.engine.weights import EffectiveWeights
            from trt_unet.profiles import Profile
            from trt_unet.runtime import feeds, trt_model

            ckpt = H.fetch_checkpoint(
                "stabilityai/stable-diffusion-xl-base-1.0",
                "sd_xl_base_1.0.safetensors",
                host_subdirs=("Stable-diffusion",),
            )
            cls.sd_model, cls.patcher, cls.arch = H.load_diffusion_patcher(ckpt, unet_prefix="model.diffusion_model.")
            # Dynamic 384..512 (48x48..64x64 latents) exercises TRT 11 dynamic GroupNorm and B=1/B=2 alternation fast.
            cls.profile = Profile(width=(384, 512, 512), height=(384, 512, 512), batch=(1, 1, 1), tokens=(75, 75, 75))
            cls.record = H.load_or_build_engine(cls.arch, cls.patcher, cls.profile, quant.FP16, need_shallow=True)
            cls.trt_model = trt_model.model_for(cls.record)
            cls.trt_model.weights = EffectiveWeights(cls.patcher)
            cls.trt_model.want_shallow = True
            common.register(cls.trt_model)
            cls.feed_builder = feeds.FeedBuilder(cls.arch, cls.patcher.model.diffusion_model, None, cls.record)
        except BaseException:
            cls._store_ctx.__exit__(None, None, None)
            H.cleanup_gpu()
            raise

    @classmethod
    def tearDownClass(cls):
        H.cleanup_gpu()
        cls._store_ctx.__exit__(None, None, None)

    def _make_inputs(self, b: int, hw: int, seed: int):
        dev = self.trt_model.load_device
        torch.manual_seed(seed)
        x = torch.randn(b, 4, hw, hw, device=dev, dtype=torch.float16)
        t = torch.full((b,), 500.0, device=dev, dtype=torch.float16)
        ctx = torch.randn(b, 77, self.arch.context_dim, device=dev, dtype=torch.float16) * 0.2
        y = torch.randn(b, self.arch.adm_channels, device=dev, dtype=torch.float16) * 0.2
        return x, t, ctx, y

    def test_eager_cuda_graph_twin_context_and_dynamic_gn_parity(self):
        dev = self.trt_model.load_device
        stream = torch.cuda.current_stream(dev).cuda_stream
        eng = self.trt_model.engine
        self.assertTrue(eng.loaded)

        x2, t2, ctx2, y2 = self._make_inputs(2, 64, seed=101)
        ref2 = _run_pt_unet(self.patcher, x2, t2, ctx2, y2)

        # Call 1 (eager) -> Call 2 (CUDA graph capture) -> Call 3 (CUDA graph replay).
        for step in range(3):
            feed = self.feed_builder.build(self.trt_model, x2, t2, ctx2, y2, 2, 64, 64, 2, 1)
            out = eng.infer(feed, 0, stream)["latent"]
            H.assert_parity(self, ref2, out, cos_min=0.999, mae_max=0.02, label=f"sdxl_b2_64_step{step}")
        self.assertIsNotNone(eng._graph)

        # Alternate B=1 -> B=2 to exercise lazy twin IExecutionContext.
        x1, t1, ctx1, y1 = self._make_inputs(1, 64, seed=102)
        ref1 = _run_pt_unet(self.patcher, x1, t1, ctx1, y1)
        out1 = eng.infer(self.feed_builder.build(self.trt_model, x1, t1, ctx1, y1, 1, 64, 64, 1, 1), 0, stream)["latent"]
        H.assert_parity(self, ref1, out1, cos_min=0.999, mae_max=0.02, label="sdxl_b1_64_alt")
        out2_again = eng.infer(self.feed_builder.build(self.trt_model, x2, t2, ctx2, y2, 2, 64, 64, 2, 1), 0, stream)["latent"]
        H.assert_parity(self, ref2, out2_again, cos_min=0.999, mae_max=0.02, label="sdxl_b2_64_after_alt")

        # Dynamic 48x48 spatial size (384px) catches TRT 11 Myelin dynamic GroupNorm corruption on input_blocks.7.0.
        x48, t48, ctx48, y48 = self._make_inputs(1, 48, seed=103)
        ref48 = _run_pt_unet(self.patcher, x48, t48, ctx48, y48)
        out48 = eng.infer(self.feed_builder.build(self.trt_model, x48, t48, ctx48, y48, 1, 48, 48, 1, 1), 0, stream)["latent"]
        H.assert_parity(self, ref48, out48, cos_min=0.999, mae_max=0.02, label="sdxl_b1_48_dynamic_gn")

    def test_controlnet_zero_slab_and_injection_parity(self):
        dev = self.trt_model.load_device
        stream = torch.cuda.current_stream(dev).cuda_stream
        eng = self.trt_model.engine
        self.assertTrue(self.record.ctrl_slots, "SDXL engine missing ControlNet slots")

        x, t, ctx, y = self._make_inputs(1, 64, seed=104)
        mid_slot = next(s for s in self.record.ctrl_slots if s[1] == "middle")
        out_slots = [s for s in self.record.ctrl_slots if s[1] == "output"]
        n_out = len(self.patcher.model.diffusion_model.output_blocks)
        torch.manual_seed(105)
        c_mid = torch.randn(1, mid_slot[3], 64 // mid_slot[4], 64 // mid_slot[4], device=dev, dtype=torch.float16) * 0.15
        out_list = [None] * n_out
        first_out = out_slots[0]
        c_out0 = torch.randn(1, first_out[3], 64 // first_out[4], 64 // first_out[4], device=dev, dtype=torch.float16) * 0.15
        out_list[n_out - 1 - first_out[2]] = c_out0
        control = {"input": [], "middle": [c_mid], "output": out_list}

        ref = _run_pt_unet(self.patcher, x, t, ctx, y, control=control)
        feed = self.feed_builder.build(self.trt_model, x, t, ctx, y, 1, 64, 64, 1, 1, extra_conds={"control": control})
        out = eng.infer(feed, 0, stream)["latent"]
        H.assert_parity(self, ref, out, cos_min=0.999, mae_max=0.02, label="sdxl_controlnet_inject")

    def test_deepcache_shallow_engine_parity(self):
        from trt_unet import compat
        from trt_unet.speed import fresh

        self.assertIsNotNone(self.record.shallow_plan)
        self.assertIsNotNone(self.trt_model.shallow)
        self.assertTrue(self.trt_model.shallow.loaded)

        dev = self.trt_model.load_device
        stream = torch.cuda.current_stream(dev).cuda_stream
        x, t, ctx, y = self._make_inputs(1, 64, seed=106)
        full_feed = self.feed_builder.build(self.trt_model, x, t, ctx, y, 1, 64, 64, 1, 1)
        full_out = self.trt_model.engine.infer(full_feed, 0, stream)
        deep = full_out["deep"]

        sampling = compat.model_sampling(self.patcher.model)
        hist = fresh.Tracker(sampling, dev, 4)
        shallow_feed = {"sample": x, "timesteps": t, "encoder_hidden_states": ctx, "y": y, "deep": deep, **hist.inputs(None, 0, x)}
        shallow_out = self.trt_model.shallow.infer(shallow_feed, 0, stream)["latent"]
        ref_shallow = _run_pt_unet(self.patcher, x, t, ctx, y, shallow_deep=deep)
        H.assert_parity(self, ref_shallow, shallow_out, cos_min=0.999, mae_max=0.02, label="sdxl_deepcache_shallow")

    def test_real_lora_refit_parity(self):
        lora_path = H.fetch_checkpoint("ByteDance/SDXL-Lightning", "sdxl_lightning_4step_lora.safetensors", host_subdirs=("Lora",))
        dev = self.trt_model.load_device
        stream = torch.cuda.current_stream(dev).cuda_stream
        H.load_lora_into_patcher(self.patcher, lora_path, strength=1.0)
        try:
            refit = self.trt_model.sync(quiet=True)
            self.assertIsNotNone(refit)
            self.assertGreater(refit["patched"], 0)

            x, t, ctx, y = self._make_inputs(1, 64, seed=107)
            feed = self.feed_builder.build(self.trt_model, x, t, ctx, y, 1, 64, 64, 1, 1)
            trt_out = self.trt_model.engine.infer(feed, 0, stream)["latent"]

            self.patcher.patch_model(dev)
            try:
                with torch.inference_mode():
                    ref_out = self.patcher.model.diffusion_model(x, t, context=ctx, y=y).detach().clone()
            finally:
                self.patcher.unpatch_model(torch.device("cpu"))
                torch.cuda.empty_cache()

            H.assert_parity(self, ref_out, trt_out, cos_min=0.998, mae_max=0.03, label="sdxl_lightning_lora_refit")
        finally:
            self.patcher.patches.clear()
            self.trt_model.sync(quiet=True)


class TestSdxlUnetFp8GPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        H.require_gpu(min_sm=89, need_host=True)
        cls._store_ctx = H.isolated_store("sdxl-unet-fp8")
        cls._store_ctx.__enter__()
        try:
            from trt_unet import common
            from trt_unet.build import quant
            from trt_unet.engine.weights import EffectiveWeights
            from trt_unet.profiles import Profile
            from trt_unet.runtime import feeds, trt_model

            ckpt = H.fetch_checkpoint(
                "stabilityai/stable-diffusion-xl-base-1.0",
                "sd_xl_base_1.0.safetensors",
                host_subdirs=("Stable-diffusion",),
            )
            cls.sd_model, cls.patcher, cls.arch = H.load_diffusion_patcher(ckpt, unet_prefix="model.diffusion_model.")
            cls.profile = Profile(width=(256, 256, 256), height=(256, 256, 256), batch=(1, 1, 1), tokens=(75, 75, 75))
            cls.record = H.load_or_build_engine(cls.arch, cls.patcher, cls.profile, quant.FP8, need_shallow=False)
            cls.trt_model = trt_model.model_for(cls.record)
            cls.trt_model.weights = EffectiveWeights(cls.patcher)
            cls.trt_model.want_shallow = False
            common.register(cls.trt_model)
            cls.feed_builder = feeds.FeedBuilder(cls.arch, cls.patcher.model.diffusion_model, None, cls.record)
        except BaseException:
            cls._store_ctx.__exit__(None, None, None)
            H.cleanup_gpu()
            raise

    @classmethod
    def tearDownClass(cls):
        H.cleanup_gpu()
        cls._store_ctx.__exit__(None, None, None)

    def test_fp8_quantized_refit_and_parity(self):
        dev = self.trt_model.load_device
        stream = torch.cuda.current_stream(dev).cuda_stream
        torch.manual_seed(108)
        x = torch.randn(1, 4, 32, 32, device=dev, dtype=torch.float16)
        t = torch.full((1,), 500.0, device=dev, dtype=torch.float16)
        ctx = torch.randn(1, 77, self.arch.context_dim, device=dev, dtype=torch.float16) * 0.2
        y = torch.randn(1, self.arch.adm_channels, device=dev, dtype=torch.float16) * 0.2

        ref = _run_pt_unet(self.patcher, x, t, ctx, y)
        feed = self.feed_builder.build(self.trt_model, x, t, ctx, y, 1, 32, 32, 1, 1)
        out = self.trt_model.engine.infer(feed, 0, stream)["latent"]
        H.assert_parity(self, ref, out, cos_min=0.99, mae_max=0.10, label="sdxl_unet_fp8")


if __name__ == "__main__":
    unittest.main()
