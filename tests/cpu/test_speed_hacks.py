"""UNet Speed Hacks (speed, fresh) and DiT Speed Hacks (dit_math, dit_speed) regression tests."""
import collections
import unittest
from unittest import mock

import tests.cpu._stubs  # noqa: F401
import torch

from trt_unet.speed import dit as dit_speed, dit_math, fresh, unet as speed


class _CpuReadback:
    """Synchronous CPU drop-in for common.Readback (no CUDA driver required)."""
    def __init__(self):
        self._pending = collections.deque()

    def send(self, tag, *values):
        self._pending.append((tag, [v.detach().float().reshape(-1).tolist() for v in values]))

    def ready(self, skip=None):
        while self._pending and (skip is None or self._pending[0][0] != skip):
            yield self._pending.popleft()

    @property
    def pending(self) -> bool:
        return bool(self._pending)

    def wait(self):
        pass

    def clear(self):
        self._pending.clear()


class _LinearRF:
    """Minimal rectified-flow model_sampling predictor (sigma in [0, 1], timesteps = sigma * 1000)."""
    sigma_min = 0.01
    sigma_max = 14.0
    sigmas = torch.linspace(0.0, 1.0, 11)

    def timestep(self, sigma):
        return sigma * 1000.0

    def calculate_input(self, sigma, noise):
        return noise / (sigma.reshape(-1, *([1] * (noise.ndim - 1))) ** 2 + 1.0).sqrt()

    def calculate_denoised(self, sigma, model_output, model_input):
        s = sigma.reshape(-1, *([1] * (model_input.ndim - 1)))
        return model_input - s * model_output


class TestSpeedHacks(unittest.TestCase):
    def test_dit_math_tier_policy_smooth_and_monotone(self):
        qs = [1.0, 0.85, 0.65, 0.4, 0.2, 0.0]
        pols = [dit_math.tier_policy(q) for q in qs]
        for a, b in zip(pols, pols[1:]):
            self.assertLessEqual(a["tolerance"], b["tolerance"] + 1e-9)
            self.assertLessEqual(a["consec_cap"], b["consec_cap"])
            self.assertLessEqual(a["tail_uncond_drop"], b["tail_uncond_drop"] + 1e-9)
        self.assertEqual(pols[0]["consec_cap"], 1)
        self.assertEqual(pols[0]["fc_max_consec"], 0)
        self.assertEqual(pols[-1]["consec_cap"], dit_math.MAX_CONSECUTIVE_CAP)

    def test_unet_speed_schedule_and_tracker(self):
        with mock.patch.object(speed, "Readback", _CpuReadback), mock.patch.object(fresh, "Readback", _CpuReadback):
            sched = speed.Schedule(warmup=0.15, tail=0.05, quality=0.8)
            sigmas = [14.0 * (1.0 - i / 12.0) for i in range(13)]
            sched.sigmas = sigmas
            key = ((2, 4, 2, 2), (0, 1), (2, 2, 4), (), None)
            deep_tensor = torch.ones(2, 4, 2, 2)
            prompt = (torch.zeros(2, 2, 4), None)

            seen_shallow = 0
            for step in range(12):
                sched.begin(step, 12, 12, step, torch.tensor([sigmas[step]]))
                if sched.done:
                    break
                slot, deep, origin, stale, kind = sched.call(key)
                if deep is not None:
                    seen_shallow += 1
                else:
                    if kind == "probe":
                        sched.mark_probed()
                    elif kind == "check" and stale is not None:
                        sched.checked(torch.tensor(0.01), step - stale[1])
                    sched.keep(slot, key, deep_tensor, prompt)
            self.assertGreater(seen_shallow, 0)
            self.assertGreater(sched.shallow_calls, 0)

            sched.reset_weights()
            self.assertEqual(len(sched.deep), 0)

            ms = _LinearRF()
            tr = fresh.Tracker(ms, torch.device("cpu"), 4)
            x = torch.randn(2, 4, 2, 2)
            tr.begin(0, x)
            tr.see(x, torch.tensor([0.8, 0.8]))
            entry = tr.call(x, 2)
            self.assertIsNotNone(entry)
            tr.after_call(entry, torch.randn_like(x), [0, 1])
            vals = tr.inputs(entry, 0, x)
            self.assertIn("tables", vals)
            tr.release()

    def test_dit_speed_euler_cfg_short_steps_and_ref_sig(self):
        pred = _LinearRF()
        n_steps = 10
        sigmas = [1.0 - i / n_steps for i in range(n_steps + 1)]
        torch.manual_seed(0)
        ctx_c = torch.randn(1, 1, 2)
        ctx_u = torch.randn(1, 1, 2)
        ctx_2 = torch.cat([ctx_c, ctx_u], dim=0)

        with mock.patch.object(dit_speed, "Readback", _CpuReadback):
            sched = dit_speed.DiTSchedule(pred, warmup=0.15, tail=0.05, quality=0.8)
            sched.sigmas = sigmas
            x = torch.randn(1, 1, 2, 2)
            v_c = torch.randn_like(x) * 0.2
            v_u = v_c + torch.randn_like(x) * 0.05
            out2 = torch.cat([v_c, v_u], dim=0)
            seen_modes = set()
            for step in range(n_steps):
                s = sigmas[step]
                st = torch.tensor([s, s])
                x2 = x.expand(2, -1, -1, -1)
                sched.begin(step, n_steps, n_steps, step, st[:1], cond_scale=5.0)
                if sched.done and not sched.tail_cfg_active():
                    sched.full_calls += 1
                    continue
                plan = sched.plan_call(x2, st, ctx_2, [0, 1], ())
                mode = plan["mode"]
                seen_modes.add(mode)
                if mode == "skip_all":
                    out = sched.forecast_step(plan, x2, st)
                    self.assertEqual(out.shape, x2.shape)
                    sched.note_counts("skip_all")
                elif mode in ("batched_cfg_drop", "batched_fastercache"):
                    for slc, bkey, is_u, _ in plan["groups"]:
                        if not is_u:
                            sched.record_full(bkey, x2[slc], st[slc], v_c, ctx_2[slc], plan["u"])
                    synth = sched.synthesize_uncond(plan["skey"], mode, v_c, x.dtype)
                    self.assertEqual(synth.shape, v_c.shape)
                    sched.note_counts(mode)
                else:
                    for slc, bkey, _, _ in plan["groups"]:
                        sched.record_full(bkey, x2[slc], st[slc], out2[slc], ctx_2[slc], plan["u"], same_latent=True, wiener_x_ref=x)
                    sched.note_counts("full")
                x = x - (1.0 / n_steps) * v_c
            self.assertIn("skip_all", seen_modes)
            self.assertGreater(sched.shallow_calls + sched.tier1_calls, 0)

            s75 = torch.tensor([0.75])
            sched_c1 = dit_speed.DiTSchedule(pred, warmup=0.15, tail=0.05, quality=0.8)
            sched_c1.sigmas = sigmas
            sched_c1.begin(5, n_steps, n_steps, 5, s75, cond_scale=1.0)
            self.assertFalse(sched_c1._cfg_shortcuts_allowed())

            sched_short = dit_speed.DiTSchedule(pred, warmup=0.15, tail=0.05, quality=0.8)
            sched_short.sigmas = [1.0 - i / 8.0 for i in range(9)]
            sched_short.begin(2, 8, 8, 2, s75, cond_scale=5.0)
            p_short = sched_short.plan_call(x, s75, ctx_c, [0], ())
            self.assertEqual(p_short["mode"], "full")

            s80 = torch.tensor([0.8])
            sched_r = dit_speed.DiTSchedule(pred, warmup=0.15, tail=0.05, quality=0.8)
            sched_r.sigmas = sigmas
            sched_r.begin(4, n_steps, n_steps, 4, s80, cond_scale=5.0)
            p1 = sched_r.plan_call(x, s80, ctx_c, [0], (), ref_sig=("refA",))
            p2 = sched_r.plan_call(x, s80, ctx_c, [0], (), ref_sig=("refB",))
            self.assertNotEqual(p1["groups"][0][1], p2["groups"][0][1])

            sched.reset_weights()
            self.assertEqual(len(sched.branches), 0)
            sched.release()


if __name__ == "__main__":
    unittest.main()
