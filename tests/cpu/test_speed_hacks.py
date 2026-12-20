"""UNet Speed Hacks (unet, fresh), DiT Speed Hacks (dit_math, dit), and Layer 2 BCV/SSSI regression tests."""
import collections
import math
import types
import unittest
from unittest import mock

import tests.cpu._stubs  # noqa: F401
import torch

from trt_unet.speed import bcv, dit as dit_speed, dit_math, fresh, unet as speed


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
    prediction_type = "const"
    sigma_min = 0.01
    sigma_max = 1.0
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

        # Split-Depth policy: pure core shallow for q in [0.45, 1.0), monotone core_max_consec / core_max_dlam.
        spols = [dit_math.tier_policy(q, has_shallow=True) for q in (0.95, 0.80, 0.65, 0.45, 0.20, 0.0)]
        for a, b in zip(spols, spols[1:]):
            self.assertLessEqual(a["core_max_consec"], b["core_max_consec"])
            self.assertLessEqual(a["core_max_dlam"], b["core_max_dlam"] + 1e-9)
        for p in spols[:4]:
            self.assertEqual(p["consec_cap"], 0)
            self.assertGreaterEqual(p["core_max_consec"], 1)

        # Above q=1.0, Layer 2 BCV/SSSI owns quality; never drop full steps or run core shallow.
        for hs in (False, True):
            hi = dit_math.tier_policy(1.2, has_shallow=hs)
            self.assertEqual((hi["consec_cap"], hi["core_max_consec"], hi["tail_uncond_drop"]), (0, 0, 0.0))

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

            # q > 1.0 idles UNet DeepCache; warmup == 0.0 honors explicit override; steep log-sigma jumps block shallow.
            hi = speed.Schedule(warmup=0.15, tail=0.05, quality=1.2)
            hi.sigmas = sigmas
            hi.begin(5, 12, 12, 5, torch.tensor([sigmas[5]]))
            self.assertTrue(hi.idle)
            self.assertFalse(hi.region)
            self.assertEqual(speed.Schedule(warmup=0.0, tail=0.05, quality=0.8)._eff_warmup, 0.0)

            steep = speed.Schedule(warmup=0.15, tail=0.05, quality=0.8)
            steep_sigmas = [14.0 * math.exp(-0.62 * i) for i in range(12)] + [0.0]
            steep.sigmas = steep_sigmas
            steep_shallow = 0
            for step in range(12):
                steep.begin(step, 12, 12, step, torch.tensor([steep_sigmas[step]]))
                if steep.done:
                    break
                slot, deep, _, stale, kind = steep.call(key)
                if deep is not None:
                    steep_shallow += 1
                else:
                    if kind == "probe":
                        steep.mark_probed()
                    elif kind == "check" and stale is not None:
                        steep.checked(torch.tensor(0.01), step - stale[1])
                    steep.keep(slot, key, deep_tensor, prompt)
            self.assertEqual(steep_shallow, 0)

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

    def test_dit_split_depth_schedule_and_phase_locking(self):
        pred = _LinearRF()
        n_steps = 12
        sigmas = [0.90 - i * 0.07 for i in range(n_steps)] + [0.0]
        torch.manual_seed(1)
        x = torch.randn(1, 2, 2, 2)
        ctx_c = torch.randn(1, 2, 4)
        ctx_u = torch.randn(1, 2, 4)
        out_c, out_u = torch.randn_like(x), torch.randn_like(x)
        cd_c, cd_u = torch.ones(1, 4, 8), torch.full((1, 4, 8), 2.0)

        with mock.patch.object(dit_speed, "Readback", _CpuReadback):
            sched = dit_speed.DiTSchedule(pred, warmup=0.15, tail=0.05, quality=0.8)
            sched.set_has_shallow(True)
            sched.sigmas = sigmas
            self.assertGreater(sched.core_max_consec, 0)

            # Seed two unbatched full steps (warmup + anchor) with core_delta.
            for step in range(3):
                st = torch.tensor([sigmas[step]])
                sched.begin(step, n_steps, n_steps, step, st, cond_scale=5.0)
                pc = sched.plan_call(x, st, ctx_c, [0], ())
                sched.record_full(pc["groups"][0][1], x, st, out_c, ctx_c, pc["u"], core_delta=cd_c * (step + 1))
                pu = sched.plan_call(x, st, ctx_u, [1], ())
                sched.record_full(pu["groups"][0][1], x, st, out_u, ctx_u, pu["u"], core_delta=cd_u * (step + 1))

            # Step 3: both COND and UNCOND plan shallow with extrapolated core_delta; next begin() stays symmetric.
            st3 = torch.tensor([sigmas[3]])
            sched.begin(3, n_steps, n_steps, 3, st3, cond_scale=5.0)
            pc3 = sched.plan_call(x, st3, ctx_c, [0], ())
            self.assertEqual(pc3["mode"], "shallow")
            cd_pred = sched.prepare_core_delta(pc3, dtype=torch.float32, expected_tokens=4)
            self.assertEqual(tuple(cd_pred.shape), (1, 4, 8))
            sched.note_shallow_group(pc3["groups"][0][1], x, out_c)
            pu3 = sched.plan_call(x, st3, ctx_u, [1], ())
            self.assertEqual(pu3["mode"], "shallow")
            sched.note_shallow_group(pu3["groups"][0][1], x, out_u)

            # Step 4: in-place prompt mutation on COND forces full AND phase-locks UNCOND to full (no mixed full/shallow CFG).
            st4 = torch.tensor([sigmas[4]])
            sched.begin(4, n_steps, n_steps, 4, st4, cond_scale=5.0)
            self.assertFalse(sched._asymmetric_cfg)
            ctx_c.add_(5.0)
            pc4 = sched.plan_call(x, st4, ctx_c, [0], ())
            self.assertEqual(pc4["mode"], "full")
            sched.record_full(pc4["groups"][0][1], x, st4, out_c, ctx_c, pc4["u"], core_delta=cd_c)
            pu4 = sched.plan_call(x, st4, ctx_u, [1], ())
            self.assertEqual(pu4["mode"], "full")
            sched.release()

    def test_bcv_math_schedule_and_sssi_parity(self):
        self.assertTrue(bcv.wants_bcv_rts(True, 1.0))
        self.assertFalse(bcv.wants_bcv_rts(False, 1.0))
        self.assertTrue(bcv.wants_bcv_rts(False, 1.2, "euler_ancestral"))
        self.assertFalse(bcv.wants_bcv_rts(False, 1.2, "dpmpp_2m"))
        self.assertFalse(bcv.wants_bcv_rts(True, 0.8))
        self.assertEqual(bcv.sssi_strength_for(1.0), 0.0)
        self.assertGreater(bcv.sssi_strength_for(0.8), 0.0)
        self.assertGreater(bcv.sssi_strength_for(1.2), bcv.sssi_strength_for(1.1))

        p_dit10 = bcv.plan_bcv_schedule(20, 0.15, 0.05, 1.0, is_dit=True, kind="euler")
        self.assertIsNone(p_dit10["tail_from"])
        self.assertEqual(p_dit10["sssi_strength"], 0.0)
        self.assertEqual(p_dit10["extra_steps"], set())
        self.assertTrue({0, 1, 2, 3, 4}.issubset(p_dit10["u_anchors"]))

        p_w0 = bcv.plan_bcv_schedule(20, 0.0, 0.05, 1.2, is_dit=True, kind="euler")
        self.assertIn(0, p_w0["u_anchors"])
        self.assertIn(1, p_w0["u_anchors"])
        self.assertNotIn(2, p_w0["u_anchors"])
        self.assertTrue(p_w0["extra_steps"] and p_w0["extra_steps"].issubset(p_w0["u_anchors"]))

        p_partial = bcv.plan_bcv_schedule(12, 0.15, 0.05, 1.2, is_dit=True, kind="dpmpp_2m", allow_tail_drop=False)
        self.assertIsNone(p_partial["tail_from"])
        p_short = bcv.plan_bcv_schedule(8, 0.5, 0.05, 1.2, is_dit=True, kind="euler")
        self.assertTrue(p_short["tail_from"] is None or p_short["tail_from"] < 8)

        # bcv_rts exact endpoints & 5D handling.
        torch.manual_seed(2)
        va = torch.randn(1, 1, 1, 8, 8)
        vb = torch.randn(1, 1, 1, 8, 8)
        self.assertTrue(torch.allclose(bcv.bcv_rts([0.0, 1.0], [va * 0.5, va], 2.0, vb, 1.0), va, atol=1e-5))
        self.assertTrue(torch.allclose(bcv.bcv_rts([0.0, 1.0], [va * 0.5, va], 2.0, vb, 2.0), vb, atol=1e-5))

        # SSSI-Stein: DC/CFG preservation, runaway energy guard, and dense vs scatter_add_ exact parity.
        x = torch.randn(1, 1, 8, 8)
        x0_c = x * 0.25
        cfg_delta = torch.randn(1, 1, 8, 8) * 0.1
        y_chord = 0.5 * x + 0.5 * x0_c + cfg_delta
        y_dense = bcv.sssi_stein_midhf(y_chord, x, x0_c, 0.8, 0.4, is_flow=True)
        self.assertTrue(torch.allclose(y_dense.mean(dim=(-2, -1)), y_chord.mean(dim=(-2, -1)), atol=1e-5))
        y_dense_5d = bcv.sssi_stein_midhf(y_chord.unsqueeze(2), x.unsqueeze(2), x0_c.unsqueeze(2), 0.8, 0.4, is_flow=True)
        self.assertTrue(torch.allclose(y_dense_5d[:, :, 0], y_dense, atol=1e-5))

        bcv._sssi_rings.cache_clear()
        try:
            with mock.patch.object(bcv, "_PROJ_MAX_BINS", 0):
                y_scatter = bcv.sssi_stein_midhf(y_chord, x, x0_c, 0.8, 0.4, is_flow=True)
            self.assertTrue(torch.allclose(y_dense, y_scatter, atol=1e-5))
        finally:
            bcv._sssi_rings.cache_clear()

        y_hot = y_chord * 20.0
        self.assertTrue(torch.allclose(bcv.sssi_stein_midhf(y_hot, x, x0_c, 0.8, 0.4, is_flow=True), y_hot, atol=1e-5))

        # GPU-adaptive rho budget scaling, smooth q ramp, _RhoTimer full drain, and highpass_fft zero-DC invariance.
        cands = [6, 8, 10, 12, 14, 16]
        k50 = len(bcv.select_extra_steps("mid_b1", cands, 20, 9, 1.0, rho=0.50))
        k75 = len(bcv.select_extra_steps("mid_b1", cands, 20, 9, 1.0, rho=0.75))
        k95 = len(bcv.select_extra_steps("mid_b1", cands, 20, 9, 1.0, rho=0.95))
        k_half = len(bcv.select_extra_steps("mid_b1", cands, 20, 9, 0.5, rho=0.50))
        self.assertEqual(k50, 5)
        self.assertGreaterEqual(k50, k75)
        self.assertGreaterEqual(k75, k95)
        self.assertEqual(k95, 0)
        self.assertLess(k_half, k50)
        self.assertEqual(len(bcv.select_extra_steps("hybrid_b2", cands, 20, 9, 1.0, rho=0.50)), 4)

        class _Ev:
            def __init__(self, t):
                self.t = t
            def synchronize(self):
                pass
            def query(self):
                return False
            def elapsed_time(self, e):
                return e.t - self.t

        rt = bcv._RhoTimer(torch.device("cpu"))
        rt._pending = [(True, _Ev(0.0), _Ev(100.0)), (True, _Ev(0.0), _Ev(50.0)), (False, _Ev(0.0), _Ev(30.0))]
        self.assertAlmostEqual(rt.rho(sync_first=True, min_b1=1), 0.6, places=6)
        self.assertEqual(rt._pending, [])

        hp = dit_math.highpass_fft(torch.full((1, 2, 8, 8), 3.0) + torch.randn(1, 2, 8, 8) * 0.2, cutoff=bcv.SHSLG_CUTOFF)
        self.assertTrue(torch.allclose(hp.mean(dim=(-2, -1)), torch.zeros(1, 2), atol=1e-5))

    def test_bcv_controller_samplers_and_host_compat(self):
        def edit_strength_pre_cfg(args):
            return args

        edit_strength_pre_cfg.__module__ = "modules_forge.forge_sampler"
        self.assertFalse(bcv._opts_block_bcv({"sampler_pre_cfg_function": [edit_strength_pre_cfg]}))
        self.assertTrue(bcv._opts_block_bcv({"sampler_pre_cfg_function": [lambda a: a]}))
        self.assertTrue(bcv._opts_block_bcv({"sampler_cfg_function": lambda a: a}))
        self.assertTrue(bcv._is_plain_cond_pair([{"strength": 1.0}], [{}], {}))
        self.assertFalse(bcv._is_plain_cond_pair([{"strength": 0.5}], [{}], {}))
        self.assertFalse(bcv._is_plain_cond_pair([{"control": object()}], [{}], {}))

        m_cfg = types.SimpleNamespace(
            cfg=7.0,
            cond_scale_miltiplier=0.5,
            _refiner_cfg_scale=4.0,
            p=types.SimpleNamespace(is_hr_pass=True, hr_cfg=6.0),
        )
        self.assertAlmostEqual(bcv._read_effective_cfg(m_cfg, {}), 2.0)

        ctrl = bcv.BcvController()
        torch.manual_seed(3)
        x0 = torch.randn(1, 1, 8, 8)
        sigmas = torch.linspace(0.9, 0.0, 9)
        patcher_model = types.SimpleNamespace()

        def _run_one(kind: str, *, q: float, is_dit: bool, is_flow: bool, list_return: bool, sigs=sigmas, mask=None, cfg_val: float = 5.0):
            stats = []
            shslg_weights = []
            pass_obj = types.SimpleNamespace(
                patcher=types.SimpleNamespace(model=patcher_model, model_options={}),
                bcv_owns=False,
                set_bcv_shslg=lambda w: shslg_weights.append(float(w)),
                note_bcv_stats=lambda *a: stats.append(a),
            )
            orig_calls = []

            def _orig(model, x, s, **kw):
                orig_calls.append(1)
                return x

            def _base_calc(m, c, u, x_in, t, opts):
                oc = x_in * 0.7 + 0.05
                ou = None if u is None else (x_in * 0.65 - 0.02)
                return (oc, ou)

            def _base_calc_list(m, conds, x_in, t, opts):
                oc, ou = _base_calc(m, conds[0], conds[1], x_in, t, opts)
                return [oc, ou]

            class _Model:
                cfg = cfg_val
                step = 0

                def __init__(self):
                    self.mask = mask

                def __call__(self, x_in, sigma_in, **kw):
                    self.step += 1
                    res = ctrl.handle_calc_cond(
                        _base_calc_list if list_return else _base_calc,
                        patcher_model, [{}], [{}], x_in, sigma_in, {}, list_return=list_return,
                    )
                    oc, ou = res[0], res[1]
                    return ou + self.cfg * (oc - ou)

            mdl = _Model()
            cb_steps = []
            out = ctrl.run_sampler(
                kind, _orig, mdl, x0.clone(), sigs,
                pass_obj=pass_obj, is_dit=is_dit, is_flow=is_flow,
                warmup=0.15, tail=0.05, quality=q,
                get_prompt_sig=lambda: (0,), is_pass_live=lambda: True,
                callback=lambda d: cb_steps.append(d["i"]), disable=True,
                orig_args=(mdl, x0, sigs),
            )
            return out, stats, cb_steps, orig_calls, mdl.step, pass_obj.bcv_owns, shslg_weights

        # BCV-RTS across active q=1.2 regimes (DiT deterministic Euler/2M, DiT ancestral Hybrid, UNet 1st-order ShSLG).
        cases = (
            ("euler", True, True, False),
            ("dpmpp_2m", True, True, False),
            ("euler_ancestral_RF", True, True, True),
            ("euler_ancestral", False, False, False),
        )
        for kind, is_dit, is_flow, list_ret in cases:
            out, stats, cb, orig_c, final_step, owns, sh_w = _run_one(kind, q=1.2, is_dit=is_dit, is_flow=is_flow, list_return=list_ret)
            self.assertEqual(orig_c, [])
            self.assertEqual(len(cb), 8)
            self.assertEqual(final_step, 8)  # midpoint/substep must restore model.step
            self.assertFalse(owns)
            self.assertTrue(torch.isfinite(out).all())
            b2, b1, corr, sssi = stats[-1]
            self.assertGreater(b2, 0)
            self.assertGreater(b1, 0)
            self.assertGreater(sssi, 0)
            if is_dit:
                self.assertGreater(corr, 0)
            else:
                self.assertEqual(corr, 0)
                self.assertTrue(any(w > 0.0 for w in sh_w))
                self.assertEqual(sh_w[-1], 0.0)

        # Internal ancestral sub-steps must use a local RNG so the outer PyTorch RNG state matches q=1.0 identically.
        torch.manual_seed(77)
        _run_one("euler_ancestral_RF", q=1.0, is_dit=True, is_flow=True, list_return=False)
        rng_10 = torch.get_rng_state()
        torch.manual_seed(77)
        _run_one("euler_ancestral_RF", q=1.2, is_dit=True, is_flow=True, list_return=False)
        self.assertTrue(torch.equal(rng_10, torch.get_rng_state()))

        # Confirmed negative boundaries at q=1.2: UNet DPM++ 2M and CFG=1.0 DiTs pass straight through.
        _, _, _, orig_u2m, _, _, _ = _run_one("dpmpp_2m", q=1.2, is_dit=False, is_flow=False, list_return=False)
        self.assertEqual(len(orig_u2m), 1)
        _, _, _, orig_cfg1, _, _, _ = _run_one("euler", q=1.2, is_dit=True, is_flow=True, list_return=False, cfg_val=1.0)
        self.assertEqual(len(orig_cfg1), 1)

        # Passive SSSI on Euler vs direct pass-through on DPM++ 2M at q<1.0, plus mask bypass and partial schedule.
        sig2 = torch.tensor([0.9, 0.5, 0.0])
        _, st_pass, _, orig_e, _, _, _ = _run_one("euler", q=0.8, is_dit=True, is_flow=True, list_return=False, sigs=sig2)
        self.assertEqual(orig_e, [])
        self.assertEqual(st_pass[-1][:2], (0, 0))
        self.assertGreater(st_pass[-1][3], 0)

        _, _, _, orig_d, _, _, _ = _run_one("dpmpp_2m", q=0.8, is_dit=False, is_flow=False, list_return=False, sigs=sig2)
        self.assertEqual(len(orig_d), 1)

        _, _, _, orig_m, _, _, _ = _run_one("euler", q=1.2, is_dit=True, is_flow=True, list_return=False, sigs=sig2, mask=torch.ones_like(x0))
        self.assertEqual(len(orig_m), 1)

        _, st_part, _, _, _, _, _ = _run_one("dpmpp_2m", q=1.2, is_dit=True, is_flow=False, list_return=False, sigs=torch.linspace(0.9, 0.2, 9))
        self.assertGreater(st_part[-1][0], 4)


if __name__ == "__main__":
    unittest.main()
