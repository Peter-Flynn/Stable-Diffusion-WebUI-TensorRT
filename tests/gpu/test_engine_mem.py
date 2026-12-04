import unittest

from tests.gpu import _harness as H
import torch


class TestEngineMemoryGPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        H.require_gpu(min_sm=75, need_host=False)

    def test_other_tensorrt_and_allocator_refit_pool(self):
        from trt_unet import common
        from trt_unet.engine import gpu, runner

        self.assertEqual(runner.other_tensorrt(), "")
        rt = runner.runtime()
        self.assertIsNotNone(rt)
        if not gpu.attached():
            self.skipTest("TorchAllocator disabled via TRT_EXTENSION_TORCH_ALLOCATOR=0")

        owner = "gpu-test-allocator"
        alloc = gpu._allocator
        self.assertIsNotNone(alloc)
        gpu.forget(owner)
        with gpu.loading(owner) as info:
            with gpu.refit_pool(budget=32 << 20):
                p1 = alloc.allocate(4 << 20, 256, 0)
                p2 = alloc.allocate(2 << 20, 512, 0)
                self.assertTrue(p1 and p1 % 256 == 0)
                self.assertTrue(p2 and p2 % 512 == 0)
                self.assertGreaterEqual(gpu.ledger(owner), 6 << 20)
                self.assertTrue(alloc.deallocate(p1))
                gpu.promote_pool()
                # Re-allocate <= 4 MiB inside the same refit pool: must reuse the ready slot cleanly.
                p3 = alloc.allocate(4 << 20, 256, 0)
                self.assertTrue(p3 and p3 % 256 == 0)
                self.assertTrue(alloc.deallocate(p2))
                self.assertTrue(alloc.deallocate(p3))
        self.assertEqual(info["failures"], 0)
        self.assertEqual(gpu.ledger(owner), 0)
        gpu.forget(owner)

    def test_weight_stager_double_buffered_dma_and_stage_parity(self):
        from trt_unet.engine import staging

        dev = torch.device("cuda", torch.cuda.current_device())
        torch.manual_seed(0)
        # Exercise ping-pong DMA slots across >1 MiB pageable & pinned tensors plus FusedBase + LoRA staging.
        cpu_tensors = [
            torch.randn(1024, 1024, dtype=torch.float16),
            torch.randn(1024, 1024, dtype=torch.bfloat16),
            torch.randn(1024, 768, dtype=torch.float16).pin_memory(),
            torch.randn(768, 1024, dtype=torch.float16),
        ]
        stager = staging.WeightStager(dev, gpu_size=8 << 20, pin_size=8 << 20, dual_gpu=True, dma=True)
        try:
            gpu_copies = [stager.copy_to_gpu(t) for t in cpu_tensors]
            self.assertTrue(all(g is not None and g.is_cuda for g in gpu_copies))
            torch.cuda.current_stream(dev).wait_stream(stager.copy_stream)
            for ref, got in zip(cpu_tensors, gpu_copies):
                self.assertTrue(torch.equal(ref, got.cpu()))

            # Double-buffered stage() on FusedBase + LoRA items across alternating ping-pong slots.
            p0 = torch.randn(512, 512, dtype=torch.float16)
            p1 = torch.randn(512, 512, dtype=torch.float16)
            up = torch.randn(1024, 8, dtype=torch.float16)
            dn = torch.randn(8, 512, dtype=torch.float16)
            items = [
                (staging.FusedBase((p0, p1)), [(up, dn, 0.5)]),
                (torch.randn(1024, 512, dtype=torch.bfloat16), None),
                (torch.randn(1024, 512, dtype=torch.float16), None),
            ]
            staged = stager.stage(*items[0])
            for idx, (base_ref, lora_ref) in enumerate(items):
                slot, g_base, g_lora = staged
                if idx + 1 < len(items):
                    staged = stager.stage(*items[idx + 1])
                stager.wait_ready(slot)
                if isinstance(base_ref, staging.FusedBase):
                    self.assertIsInstance(g_base, staging.FusedBase)
                    for r_part, g_part in zip(base_ref.parts, g_base.parts):
                        self.assertTrue(torch.equal(r_part, g_part.cpu()))
                    self.assertEqual(len(g_lora), 1)
                    self.assertTrue(torch.equal(lora_ref[0][0], g_lora[0][0].cpu()))
                    self.assertTrue(torch.equal(lora_ref[0][1], g_lora[0][1].cpu()))
                else:
                    self.assertTrue(torch.equal(base_ref, g_base.cpu()))
                stager.mark_used(slot)
            stager.sync_copy()
        finally:
            stager.release()
            staging.trim_pin_pool(force=True)
            self.assertEqual(staging.pin_pool_bytes(), 0)

    def test_arena_grow_reuse_and_release(self):
        from trt_unet.engine.runner import Arena

        arena = Arena()
        try:
            m1 = arena.get(1 << 20)
            v1 = arena.version
            self.assertGreaterEqual(m1.numel(), 1 << 20)
            m2 = arena.get(512 << 10)
            self.assertIs(m2, m1)
            self.assertEqual(arena.version, v1)
            m3 = arena.get(4 << 20)
            self.assertGreaterEqual(m3.numel(), 4 << 20)
            self.assertGreater(arena.version, v1)
        finally:
            v_before = arena.version
            arena.release()
            self.assertIsNone(arena.memory)
            self.assertGreater(arena.version, v_before)


if __name__ == "__main__":
    unittest.main()
