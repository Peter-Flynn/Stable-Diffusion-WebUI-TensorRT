import unittest

from tests.gpu import _harness as H
import torch


def _run_pt_dit(patcher, fn):
    dev = torch.device("cuda", torch.cuda.current_device())
    dm = patcher.model.diffusion_model
    dm.to(dev)
    try:
        with torch.inference_mode():
            return fn(dm, dev).detach().clone()
    finally:
        dm.to("cpu")
        torch.cuda.empty_cache()


class TestAnimaDitGPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        H.require_gpu(min_sm=80, need_host=True)
        cls._store_ctx = H.isolated_store("anima-bf16")
        cls._store_ctx.__enter__()
        try:
            from trt_unet import common
            from trt_unet.build import quant
            from trt_unet.dit import specs as dit_specs
            from trt_unet.engine.weights import EffectiveWeights
            from trt_unet.profiles import Profile
            from trt_unet.runtime import feeds, trt_model

            ckpt = H.fetch_checkpoint(
                "circlestone-labs/Anima",
                "split_files/diffusion_models/anima-base-v1.0.safetensors",
                host_subdirs=("Stable-diffusion", "diffusion_models"),
            )
            cls.sd_model, cls.patcher, cls.arch = H.load_diffusion_patcher(ckpt)
            cls.spec = dit_specs.spec_for(cls.arch.kind)
            # 256x256 (32x32 latent -> 256 patch tokens; Edit Mode T=2 -> 512 tokens) compiles 2-3x faster with full coverage.
            cls.profile = Profile(width=(256, 256, 256), height=(256, 256, 256), batch=(1, 1, 1), tokens=(16, 16, 16))
            cls.record = H.load_or_build_engine(cls.arch, cls.patcher, cls.profile, quant.BF16)
            cls.trt_model = trt_model.model_for(cls.record)
            cls.trt_model.weights = EffectiveWeights(cls.patcher)
            common.register(cls.trt_model)
            cls.feed_builder = feeds.FeedBuilder(cls.arch, cls.patcher.model.diffusion_model, cls.spec, cls.record)
        except BaseException:
            cls._store_ctx.__exit__(None, None, None)
            H.cleanup_gpu()
            raise

    @classmethod
    def tearDownClass(cls):
        H.cleanup_gpu()
        cls._store_ctx.__exit__(None, None, None)

    def test_bf16_dma_refit_cuda_graph_and_edit_mode_parity(self):
        dev = self.trt_model.load_device
        stream = torch.cuda.current_stream(dev).cuda_stream
        eng = self.trt_model.engine
        self.assertTrue(eng.loaded)

        torch.manual_seed(201)
        x = torch.randn(1, self.arch.in_channels, 1, 32, 32, device=dev, dtype=torch.bfloat16)
        t = torch.tensor([0.5], device=dev, dtype=torch.float32)
        ctx = torch.randn(1, 16, self.arch.context_dim, device=dev, dtype=torch.bfloat16) * 0.2

        ref_std = _run_pt_dit(self.patcher, lambda dm, _d: dm(x, t, ctx))
        for step in range(3):
            feed = self.feed_builder.build(self.trt_model, x, t, ctx, None, 1, 32, 32, 1, 1)
            raw = eng.infer(feed, 0, stream)["latent"]
            out = self.spec.unpack_output(self.patcher.model.diffusion_model, self.arch, raw, 32, 32)
            H.assert_parity(self, ref_std, out, cos_min=0.998, mae_max=0.05, label=f"anima_bf16_std_step{step}")
        self.assertIsNotNone(eng._graph)

        # Edit Mode (flat_tokens T=2) concatenates reference latent tokens and unpacks target slice.
        ref_lat = torch.randn(1, self.arch.in_channels, 1, 32, 32, device=dev, dtype=torch.bfloat16) * 0.5
        ref_edit = _run_pt_dit(self.patcher, lambda dm, _d: dm(torch.cat([x, ref_lat], dim=2), t, ctx)[:, :, :1])
        feed_edit = self.feed_builder.build(
            self.trt_model, x, t, ctx, None, 1, 32, 32, 1, 1, extra_conds={"ref_latents": [ref_lat]}
        )
        raw_edit = eng.infer(feed_edit, 0, stream)["latent"]
        out_edit = self.spec.unpack_output(self.patcher.model.diffusion_model, self.arch, raw_edit, 32, 32)
        H.assert_parity(self, ref_edit, out_edit, cos_min=0.998, mae_max=0.05, label="anima_bf16_edit_t2")

    def test_dit_speed_hacks_on_gpu(self):
        from trt_unet import compat
        from trt_unet.speed import dit as dit_speed

        dev = self.trt_model.load_device
        pred = compat.model_sampling(self.patcher.model)
        n_steps = 12
        sigmas = [1.0 - i / n_steps for i in range(n_steps + 1)]
        sched = dit_speed.DiTSchedule(pred, warmup=0.15, tail=0.05, quality=0.8)
        sched.sigmas = sigmas
        torch.manual_seed(202)
        x = torch.randn(1, self.arch.in_channels, 1, 16, 16, device=dev, dtype=torch.bfloat16)
        v_c = torch.randn_like(x) * 0.2
        v_u = v_c + torch.randn_like(x) * 0.05
        out2 = torch.cat([v_c, v_u], dim=0)
        ctx2 = torch.randn(2, 8, self.arch.context_dim, device=dev, dtype=torch.bfloat16)
        seen_modes = set()
        try:
            for step in range(n_steps):
                s = sigmas[step]
                st = torch.tensor([s, s], device=dev, dtype=torch.float32)
                x2 = x.expand(2, -1, -1, -1, -1)
                sched.begin(step, n_steps, n_steps, step, st[:1], cond_scale=5.0)
                if sched.done and not sched.tail_cfg_active():
                    sched.full_calls += 1
                    continue
                plan = sched.plan_call(x2, st, ctx2, [0, 1], ())
                mode = plan["mode"]
                seen_modes.add(mode)
                if mode == "skip_all":
                    pred_out = sched.forecast_step(plan, x2, st)
                    self.assertEqual(tuple(pred_out.shape), tuple(x2.shape))
                    self.assertTrue(bool(torch.isfinite(pred_out).all()))
                    sched.note_counts("skip_all")
                elif mode in ("batched_cfg_drop", "batched_fastercache"):
                    for slc, bkey, is_u, _ in plan["groups"]:
                        if not is_u:
                            sched.record_full(bkey, x2[slc], st[slc], v_c, ctx2[slc], plan["u"])
                    synth = sched.synthesize_uncond(plan["skey"], mode, v_c, x.dtype)
                    self.assertEqual(tuple(synth.shape), tuple(v_c.shape))
                    self.assertTrue(bool(torch.isfinite(synth).all()))
                    sched.note_counts(mode)
                else:
                    for slc, bkey, _, _ in plan["groups"]:
                        sched.record_full(bkey, x2[slc], st[slc], out2[slc], ctx2[slc], plan["u"], same_latent=True, wiener_x_ref=x)
                    sched.note_counts("full")
                x = x - (1.0 / n_steps) * v_c
            self.assertGreater(sched.shallow_calls + sched.tier1_calls, 0)
            self.assertIn("skip_all", seen_modes)
        finally:
            sched.release()


class TestAnimaDitFp8GPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        H.require_gpu(min_sm=89, need_host=True)
        cls._store_ctx = H.isolated_store("anima-fp8")
        cls._store_ctx.__enter__()
        try:
            from trt_unet import common
            from trt_unet.build import quant
            from trt_unet.dit import specs as dit_specs
            from trt_unet.engine.weights import EffectiveWeights
            from trt_unet.profiles import Profile
            from trt_unet.runtime import feeds, trt_model

            ckpt = H.fetch_checkpoint(
                "circlestone-labs/Anima",
                "split_files/diffusion_models/anima-base-v1.0.safetensors",
                host_subdirs=("Stable-diffusion", "diffusion_models"),
            )
            cls.sd_model, cls.patcher, cls.arch = H.load_diffusion_patcher(ckpt)
            cls.spec = dit_specs.spec_for(cls.arch.kind)
            cls.profile = Profile(width=(256, 256, 256), height=(256, 256, 256), batch=(1, 1, 1), tokens=(16, 16, 16))
            cls.record = H.load_or_build_engine(cls.arch, cls.patcher, cls.profile, quant.FP8)
            cls.trt_model = trt_model.model_for(cls.record)
            cls.trt_model.weights = EffectiveWeights(cls.patcher)
            common.register(cls.trt_model)
            cls.feed_builder = feeds.FeedBuilder(cls.arch, cls.patcher.model.diffusion_model, cls.spec, cls.record)
        except BaseException:
            cls._store_ctx.__exit__(None, None, None)
            H.cleanup_gpu()
            raise

    @classmethod
    def tearDownClass(cls):
        H.cleanup_gpu()
        cls._store_ctx.__exit__(None, None, None)

    def test_fp8_quantized_refit_parity(self):
        dev = self.trt_model.load_device
        stream = torch.cuda.current_stream(dev).cuda_stream
        torch.manual_seed(203)
        x = torch.randn(1, self.arch.in_channels, 1, 32, 32, device=dev, dtype=torch.bfloat16)
        t = torch.tensor([0.5], device=dev, dtype=torch.float32)
        ctx = torch.randn(1, 16, self.arch.context_dim, device=dev, dtype=torch.bfloat16) * 0.2

        ref = _run_pt_dit(self.patcher, lambda dm, _d: dm(x, t, ctx))
        feed = self.feed_builder.build(self.trt_model, x, t, ctx, None, 1, 32, 32, 1, 1)
        raw = self.trt_model.engine.infer(feed, 0, stream)["latent"]
        out = self.spec.unpack_output(self.patcher.model.diffusion_model, self.arch, raw, 32, 32)
        H.assert_parity(self, ref, out, cos_min=0.99, mae_max=0.12, label="anima_fp8")


class TestMossDitGPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        H.require_gpu(min_sm=80, need_host=True)
        cls._store_ctx = H.isolated_store("moss-int8-bf16")
        cls._store_ctx.__enter__()
        try:
            from trt_unet import common
            from trt_unet.build import quant
            from trt_unet.dit import specs as dit_specs
            from trt_unet.engine.weights import EffectiveWeights
            from trt_unet.profiles import Profile
            from trt_unet.runtime import feeds, trt_model

            ckpt = H.fetch_checkpoint(
                "Comfy-Org/MOSS-Image",
                "diffusion_models/moss_image_sft_int8_convrot.safetensors",
                host_subdirs=("Stable-diffusion", "diffusion_models"),
            )
            cls.sd_model, cls.patcher, cls.arch = H.load_diffusion_patcher(ckpt)
            cls.spec = dit_specs.spec_for(cls.arch.kind)
            cls.profile = Profile(width=(256, 256, 256), height=(256, 256, 256), batch=(1, 1, 1), tokens=(16, 16, 16))
            cls.record = H.load_or_build_engine(cls.arch, cls.patcher, cls.profile, quant.BF16)
            cls.trt_model = trt_model.model_for(cls.record)
            cls.trt_model.weights = EffectiveWeights(cls.patcher)
            common.register(cls.trt_model)
            cls.feed_builder = feeds.FeedBuilder(cls.arch, cls.patcher.model.diffusion_model, cls.spec, cls.record)
        except BaseException:
            cls._store_ctx.__exit__(None, None, None)
            H.cleanup_gpu()
            raise

    @classmethod
    def tearDownClass(cls):
        H.cleanup_gpu()
        cls._store_ctx.__exit__(None, None, None)

    def test_int8_convrot_refit_slg_and_ref_kv_edit_parity(self):
        from backend.args import dynamic_args

        dev = self.trt_model.load_device
        stream = torch.cuda.current_stream(dev).cuda_stream
        eng = self.trt_model.engine
        self.assertTrue(eng.loaded)

        torch.manual_seed(301)
        x = torch.randn(1, self.arch.in_channels, 16, 16, device=dev, dtype=torch.bfloat16)
        t = torch.tensor([0.5], device=dev, dtype=torch.float32)
        ctx = torch.randn(1, 16, self.arch.context_dim, device=dev, dtype=torch.bfloat16) * 0.1

        # 1. Standard forward from native INT8-ConvRot checkpoint weights refitted into BF16 TRT engine.
        ref_std = _run_pt_dit(self.patcher, lambda dm, _d: dm(x, t, ctx))
        feed_std = self.feed_builder.build(self.trt_model, x, t, ctx, None, 1, 16, 16, 1, 1)
        out_std = eng.infer(feed_std, 0, stream)["latent"]
        H.assert_parity(self, ref_std, out_std, cos_min=0.994, mae_max=0.10, label="moss_int8_convrot_std")

        # 2. SLG skip_blocks mask parity vs PyTorch patches_replace block skip.
        skip_blocks = (6, 7)
        skip_fn = lambda args, extra_args: args
        slg_opts = {"patches_replace": {"dit": {("single_block", idx): skip_fn for idx in skip_blocks}}}
        ref_slg = _run_pt_dit(self.patcher, lambda dm, _d: dm(x, t, ctx, transformer_options=slg_opts))
        feed_slg = self.feed_builder.build(self.trt_model, x, t, ctx, None, 1, 16, 16, 1, 1, skip_blocks=skip_blocks)
        out_slg = eng.infer(feed_slg, 0, stream)["latent"]
        H.assert_parity(self, ref_slg, out_slg, cos_min=0.994, mae_max=0.10, label="moss_int8_convrot_slg")

        # 3. ref_kv Edit Mode (streaming ref prepass + non-empty ref_kv injection, b_ref=1 and b_ref=2).
        ref_img = torch.randn(1, self.arch.in_channels, 8, 8, device=dev, dtype=torch.bfloat16) * 0.5
        prev_refs = list(getattr(dynamic_args, "ref_latents", ()) or ())
        prev_method = getattr(dynamic_args, "moss_reference_method", None)
        prev_rkv = getattr(dynamic_args, "moss_ref_kv", None)
        try:
            dynamic_args.moss_reference_method = "index_timestep_zero_text_start"
            dynamic_args.ref_latents = [ref_img]
            dynamic_args.moss_ref_kv = None
            extra = self.feed_builder.prepare_moss_ref_kv(self.trt_model.weights, {"ref_latents": [ref_img]}, dev, torch.bfloat16)
            feed_edit = self.feed_builder.build(self.trt_model, x, t, ctx, None, 1, 16, 16, 1, 1, extra_conds=extra)
            out_edit = eng.infer(feed_edit, 0, stream)["latent"]
            ref_edit = _run_pt_dit(self.patcher, lambda dm, _d: dm(x, t, ctx))
            H.assert_parity(self, ref_edit, out_edit, cos_min=0.99, mae_max=0.10, label="moss_ref_kv_b1")

            x2 = torch.cat([x, x * 0.8], dim=0)
            t2 = torch.tensor([0.5, 0.5], device=dev, dtype=torch.float32)
            ctx2 = torch.cat([ctx, ctx * 0.8], dim=0)
            ref_img2 = torch.cat([ref_img, ref_img * 0.7], dim=0)
            dynamic_args.ref_latents = [ref_img2]
            dynamic_args.moss_ref_kv = None
            extra2 = self.feed_builder.prepare_moss_ref_kv(self.trt_model.weights, {"ref_latents": [ref_img2]}, dev, torch.bfloat16)
            feed_edit2 = self.feed_builder.build(self.trt_model, x2, t2, ctx2, None, 2, 16, 16, 2, 1, extra_conds=extra2)
            out_edit2 = eng.infer(feed_edit2, 0, stream)["latent"]
            ref_edit2 = _run_pt_dit(self.patcher, lambda dm, _d: dm(x2, t2, ctx2))
            H.assert_parity(self, ref_edit2, out_edit2, cos_min=0.99, mae_max=0.10, label="moss_ref_kv_b2")
        finally:
            dynamic_args.ref_latents = prev_refs
            dynamic_args.moss_reference_method = prev_method
            dynamic_args.moss_ref_kv = prev_rkv


if __name__ == "__main__":
    unittest.main()
