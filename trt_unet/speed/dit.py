# DiT Speed Hacks: Split-Depth core-delta shallow scheduling, VDE/FreqCa forecasting, Wiener gating, and CFG shortcuts.
import math

import torch
import torch.nn.functional as F

from . import bcv, unet as speed
from ..common import Readback, tensor_version
from .dit_math import (
    DEFAULT_METHOD,
    HISTORY_LEN,
    MIN_STEPS,
    _kalman_update,
    _x0_scales,
    freqca_forecast,
    from_x0,
    propagation_gain,
    tier_policy,
    to_x0,
    to_x0_with_delta,
    vde_decompose,
    vde_predict,
    wiener_rfft_latent,
    wiener_spec_dist,
    wiener_spec_norm,
)


class _BranchState:
    __slots__ = (
        "us", "ys", "hist_indices", "prompt", "prompt_norm", "prompt_ver", "last_full_index", "last_seen_index", "last_full_u",
        "last_err", "last_err_du", "consec_skips", "accum_err", "last_skip",
        "kf_primary", "kf_primary_var", "kf_vde", "kf_vde_var",
        "vde_us", "vde_alphas", "vde_betas", "vde_indices", "vde_dir", "wiener_x", "wiener_shape", "wiener_norm", "gen",
        "cd_lams", "cd_vals", "cd_indices", "core_consec",
    )

    def __init__(self):
        self.us, self.ys, self.hist_indices = [], [], []
        self.vde_us, self.vde_alphas, self.vde_betas, self.vde_indices = [], [], [], []
        self.cd_lams, self.cd_vals, self.cd_indices = [], [], []
        self.last_seen_index = -1
        self.gen = 0
        self.reset()

    def clear_history(self):
        for lst in (
            self.us, self.ys, self.hist_indices,
            self.vde_us, self.vde_alphas, self.vde_betas, self.vde_indices,
            self.cd_lams, self.cd_vals, self.cd_indices,
        ):
            lst.clear()
        self.vde_dir = self.wiener_x = self.wiener_shape = self.wiener_norm = None
        self.core_consec = 0

    def reset_kalman(self):
        self.gen += 1
        self.last_err = self.last_err_du = None
        self.kf_primary = self.kf_vde = None
        self.kf_primary_var = self.kf_vde_var = 0.25

    def reset(self):
        self.reset_kalman()
        self.clear_history()
        self.prompt = self.prompt_norm = self.prompt_ver = self.last_full_u = None
        self.last_full_index = -1
        self.consec_skips = 0
        self.accum_err = 0.0
        self.last_skip = None


def _skey_of(bkey: tuple) -> tuple:
    return (bkey[1], bkey[2], bkey[3], bkey[5])


def _same_latent(a: torch.Tensor, b: torch.Tensor, cache: dict = None) -> bool:
    if a is b:
        return True
    if a.shape != b.shape or a.device != b.device or a.dtype != b.dtype:
        return False
    if a.data_ptr() == b.data_ptr() and a.stride() == b.stride():
        return True
    if cache is not None:
        va, vb = tensor_version(a), tensor_version(b)
        pa, pb = a.data_ptr(), b.data_ptr()
        key = (pa, a.stride(), va, pb, b.stride(), vb, a.shape) if pa <= pb else (pb, b.stride(), vb, pa, a.stride(), va, a.shape)
        hit = cache.get(key)
        if hit is not None:
            return hit[0]
        eq = bool(torch.equal(a, b))
        cache[key] = (eq, a, b)
        return eq
    return bool(torch.equal(a, b))


def _push_hist(us: list, cols: tuple, u_now: float, vals: tuple, maxlen: int):
    if us and abs(u_now - us[-1]) <= 1e-7:
        us[-1] = u_now
        for col, v in zip(cols, vals):
            col[-1] = v
    else:
        us.append(u_now)
        for col, v in zip(cols, vals):
            col.append(v)
        if len(us) > maxlen:
            us.pop(0)
            for col in cols:
                col.pop(0)


# High-q unbatched tail uncond-drop convergence bounds: MOSS-Image steps 15-19 measure cos(dd) 0.017-0.060,
# whereas Anima stays 0.125-0.379 while eyes and highlights are still forming.
TAIL_DD_REL_MAX = 0.04
TAIL_DD_COS_MAX = 0.08


class _CfgCache:
    __slots__ = (
        "fresh_cond", "last_uncond", "delta", "dd_lams", "dd_vals", "delta_kf", "delta_consec",
        "cos", "guide_weight", "prev_dd", "tail_ready", "boost_skeys",
        "_skeys", "_epoch", "_tail_epoch", "_skey_gen",
    )

    def __init__(self):
        self.fresh_cond = {}    # skey -> (step_index, out_tensor, eval_kind: "full"|"shallow"|None, x_tensor)
        self.last_uncond = {}   # skey -> (step_index, out_tensor, eval_kind: "full"|"shallow", x_tensor)
        self.delta = {}         # skey -> u - c (FP32)
        self.dd_lams = {}       # skey -> list[float] (len <= 2) of lam_coord for Clean-x0 BCV-SG
        self.dd_vals = {}       # skey -> list[Tensor] (len <= 2) of (u - c)*vs in clean x0 space
        self.delta_kf = {}      # skey -> (rate_est, variance)
        self.delta_consec = {}  # skey -> consecutive FasterCache reuses
        self.cos = {}           # skey -> cos(c, u)
        self.guide_weight = {}  # skey -> spatial guidance-share weight (mean ~ 1.0)
        self.prev_dd = {}       # skey -> previous x0 guidance delta dc - du (FP32)
        self.tail_ready = {}    # skey -> bool: guidance converged below TAIL_DD_* thresholds
        self.boost_skeys = set()
        self._skeys = {}
        self._epoch = self._tail_epoch = 0
        self._skey_gen = {}

    def cfg_gen(self, skey) -> tuple:
        return (self._epoch, self._skey_gen.get(skey, 0))

    def tail_gen(self, skey) -> tuple:
        return (self._tail_epoch, self._skey_gen.get(skey, 0))

    def clear_skey(self, skey):
        # Intentionally preserves fresh_cond / last_uncond for same-step partition mismatch checks.
        self._skey_gen[skey] = self._skey_gen.get(skey, 0) + 1
        for d in (
            self._skeys, self.delta, self.dd_lams, self.dd_vals, self.delta_kf,
            self.delta_consec, self.cos, self.guide_weight, self.prev_dd, self.tail_ready,
        ):
            d.pop(skey, None)
        self.boost_skeys.discard(skey)

    def clear_all(self, *, keep_tail_ready: bool = False):
        self._epoch += 1
        for d in (
            self._skeys, self.delta, self.dd_lams, self.dd_vals, self.delta_kf,
            self.delta_consec, self.cos, self.guide_weight, self.prev_dd, self.boost_skeys,
        ):
            d.clear()
        if not keep_tail_ready:
            self._tail_epoch += 1
            self.tail_ready.clear()
            self._skey_gen.clear()

    def clear_step(self):
        self.fresh_cond.clear()
        self.last_uncond.clear()
        self.boost_skeys.clear()
        while len(self._skeys) > 8:
            self.clear_skey(next(iter(self._skeys)))

    def release(self):
        self.fresh_cond.clear()
        self.last_uncond.clear()
        self.clear_all()

    def fresh_cond_for(self, skey, step_index: int, *, require_real: bool = False, x_slice=None, eq_cache: dict = None):
        entry = self.fresh_cond.get(skey)
        if entry is None or entry[0] != step_index:
            return None
        if require_real and entry[2] not in ("full", "shallow"):
            return None
        if x_slice is not None and not _same_latent(x_slice, entry[3], eq_cache):
            return None
        return entry[1]

    def update_pair(
        self, skey, step_index: int, progress: float, cond_scale: float, adaptive_cos: float, readback, weight_err_fn,
        *, same_latent: bool = False, eq_cache: dict = None, predictor=None, sigma_slice=None, tail_probe_start: float = None,
        store_delta: bool = True, is_flow: bool = False, u_now: float = None, need_guide: bool = True,
    ) -> bool:
        fc, fu = self.fresh_cond.get(skey), self.last_uncond.get(skey)
        if fc is None or fu is None or fc[0] != step_index or fc[2] != "full" or fu[0] != step_index or fu[2] != "full":
            return True
        if not same_latent and not _same_latent(fc[3], fu[3], eq_cache):
            return False
        c_out, u_out = fc[1].float(), fu[1].float()
        delta = u_out - c_out
        if skey not in self._skeys and len(self._skeys) >= 8:
            # Never evict a tile whose COND already ran on this step and whose UNCOND is still pending.
            victim = next((k for k in self._skeys if k not in self.fresh_cond or k in self.last_uncond), None)
            if victim is not None:
                self.clear_skey(victim)
        self._skeys.pop(skey, None)
        self._skeys[skey] = None
        cgen = self.cfg_gen(skey)
        need_tail = tail_probe_start is not None and progress >= tail_probe_start
        dc = dd = None
        if predictor is not None and sigma_slice is not None and (store_delta or need_tail):
            dc, dd = to_x0_with_delta(predictor, sigma_slice, c_out, delta, fc[3])
        if store_delta:
            prev_delta = self.delta.get(skey)
            if progress >= 0.15 and prev_delta is not None and prev_delta.shape == delta.shape:
                readback.send(("delta_err", skey, cgen), weight_err_fn(prev_delta, delta, skey))
            self.delta[skey] = delta
            self.delta_consec[skey] = 0
            if dd is not None and u_now is not None:
                lams = self.dd_lams.setdefault(skey, [])
                vals = self.dd_vals.setdefault(skey, [])
                _push_hist(lams, (vals,), bcv.lam_coord(u_now, is_flow=is_flow), (dd.detach(),), 2)
        if adaptive_cos > 0.0 and progress >= 0.50:
            readback.send(("cfg_cos", skey, cgen), F.cosine_similarity(c_out.flatten(1), u_out.flatten(1), dim=1).min())
        if need_tail and dd is not None and dc is not None:
            prev_dd = self.prev_dd.get(skey)
            if prev_dd is not None and prev_dd.shape == dd.shape:
                dims = tuple(range(1, dd.ndim))
                dd_rel = (torch.linalg.vector_norm(dd, dim=dims) / torch.linalg.vector_norm(dc, dim=dims).clamp_min(1e-6)).max()
                dd_cos = F.cosine_similarity(dd.flatten(1), prev_dd.flatten(1), dim=1).max()
                readback.send(("tail_dd", skey, self.tail_gen(skey)), dd_rel, dd_cos)
            self.prev_dd[skey] = dd.detach()
        if need_guide and cond_scale > 1.01:
            scaled = cond_scale * delta
            guided = u_out - scaled
            cdim = tuple(range(1, c_out.ndim - 2))
            g_mag = torch.linalg.vector_norm(scaled, dim=cdim, keepdim=True)
            v_mag = torch.linalg.vector_norm(guided, dim=cdim, keepdim=True).clamp_min(1e-4)
            rho = g_mag / v_mag
            rho = rho / rho.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
            self.guide_weight[skey] = 1.0 + 0.75 * (rho - 1.0).clamp_min(0.0)
        return True


class DiTSchedule:
    def __init__(
        self,
        predictor,
        warmup: float = speed.WARMUP,
        tail: float = speed.TAIL,
        quality: float = speed.QUALITY,
        method: str = None,
        order: int = 2,
        enable_cfg_tier1: bool = True,
        has_shallow: bool = False,
    ):
        self.predictor = predictor
        self.warmup, self.tail, self.quality = warmup, tail, quality
        self.method = DEFAULT_METHOD if method is None else method
        self.order = order
        self.enable_cfg_tier1 = enable_cfg_tier1
        self.has_shallow = bool(has_shallow)
        self._is_flow = bcv.is_flow_predictor(predictor)
        self._apply_policy()

        self.index = self.sigmas = self._levels = self._undecided = None
        self.region = self.idle = self.done = False
        self._progress = 0.0
        self._progress_offset = 0.0
        self._total_steps = 20
        self._cond_scale = 5.0
        self._asymmetric_cfg = self._step_used_cfg_shortcut = False
        self._prev_u = self._step_u = self._step_sigma = None

        self.branches = {}
        self._tag_counts = {}
        self._step_skip = {}
        self._step_core_shallow = {}
        self._step_slg = set()
        self._step_wiener = {}
        self._step_wiener_ok = {}
        self._step_eq = {}
        self._volatile_skeys = set()
        self._volatile_gkeys = set()
        self._moved = {}
        self._readback = Readback()
        self._cfg = _CfgCache()

        self.full_calls = self.shallow_calls = self.core_shallow_calls = self.cfg_unbatched_calls = self.cfg_batched_calls = 0
        self.checks = []

    def _apply_policy(self):
        pol = tier_policy(self.quality, has_shallow=self.has_shallow)
        self.tolerance = pol["tolerance"]
        self.consec_cap = pol["consec_cap"]
        extra_tail = max(0.0, float(self.tail) - speed.TAIL)
        self.tail_uncond_drop = max(0.0, pol["tail_uncond_drop"] - extra_tail) if self.enable_cfg_tier1 else 0.0
        self.fc_max_consec = pol["fc_max_consec"] if self.enable_cfg_tier1 else 0
        self.fc_start = pol["fc_start"]
        self.fc_tol = pol["fc_tol"]
        self.adaptive_cos = pol["adaptive_cos"] if self.enable_cfg_tier1 else 0.0
        self.wiener_thresh = pol["wiener_thresh"]
        self.core_max_consec = pol["core_max_consec"]
        self.core_max_dlam = pol["core_max_dlam"]

    def set_has_shallow(self, has_shallow: bool):
        flag = bool(has_shallow)
        if flag != self.has_shallow:
            self.has_shallow = flag
            self._apply_policy()

    @property
    def active(self) -> bool:
        return not self.idle and (not self.done or self.tail_cfg_active())

    @property
    def tier1_calls(self) -> int:
        return self.cfg_unbatched_calls + self.cfg_batched_calls

    def fresh_cond_for(self, skey, *, require_real: bool = False, x_slice=None):
        if self.index is None or skey is None:
            return None
        return self._cfg.fresh_cond_for(
            skey, self.index, require_real=require_real, x_slice=x_slice, eq_cache=self._step_eq,
        )

    def has_cfg_delta(self, skey) -> bool:
        return skey is not None and skey in self._cfg.delta

    def _clear_step_caches(self):
        self._tag_counts.clear()
        self._step_skip.clear()
        self._step_core_shallow.clear()
        self._step_slg.clear()
        self._step_wiener.clear()
        self._step_wiener_ok.clear()
        self._step_eq.clear()

    def _disable_cfg(self, *, no_skip: bool = False):
        if no_skip:
            self._asymmetric_cfg = True
            self.done = True
            self.release()
        elif not self._asymmetric_cfg:
            self._asymmetric_cfg = True
            self._cfg.clear_all()

    def note_multi_cond(self):
        self._disable_cfg()

    def note_side_call(self):
        self._disable_cfg(no_skip=True)

    def reset_weights(self):
        # Preserves self._undecided: scheduled LoRA transitions run mid-step after begin() and before plan_call().
        self._release_state()

    def _group_key(self, bkey: tuple) -> tuple:
        return (bkey[3], bkey[5]) if self._asymmetric_cfg else _skey_of(bkey)

    def _active_branches(self, *, skey=None, gkey=None, exclude=()):
        if self.index is None:
            return
        for k, st in self.branches.items():
            if k in exclude or self.index - st.last_seen_index > speed.STALE:
                continue
            if skey is not None and _skey_of(k) != skey:
                continue
            if gkey is not None and self._group_key(k) != gkey:
                continue
            yield k, st

    def _cfg_shortcuts_allowed(self) -> bool:
        return self.enable_cfg_tier1 and not self.idle and self._cond_scale > 1.01 and not self._asymmetric_cfg

    def tail_cfg_active(self) -> bool:
        return self._cfg_shortcuts_allowed() and self.tail_uncond_drop > 0.0

    def begin(self, index: int, total, steps, step, sigma, cond_scale=None):
        if self._tag_counts:
            c_cnt, u_cnt = self._tag_counts.get(0, 0), self._tag_counts.get(1, 0)
            if c_cnt > 0 and u_cnt > 0:
                if c_cnt != u_cnt:
                    self._disable_cfg()
                elif not self._step_used_cfg_shortcut:
                    real_cond = {k for k, v in self._cfg.fresh_cond.items() if v[2] in ("full", "shallow") and k not in self._volatile_skeys}
                    real_uncond = {k for k, v in self._cfg.last_uncond.items() if v[2] in ("full", "shallow") and k not in self._volatile_skeys}
                    if real_cond and real_uncond and real_cond != real_uncond:
                        self._disable_cfg(no_skip=True)
        self.index = index
        if self._step_u is not None:
            self._prev_u = self._step_u
        self._step_u = self._step_sigma = None
        self._clear_step_caches()
        self._cfg.clear_step()
        self._step_used_cfg_shortcut = False
        if cond_scale is not None:
            try:
                if isinstance(cond_scale, torch.Tensor):
                    if cond_scale.numel():
                        self._cond_scale = float(cond_scale.max().item())
                else:
                    self._cond_scale = float(cond_scale)
            except (TypeError, ValueError):
                pass
        if steps:
            self._total_steps = int(steps)
        if self.sigmas is not None and steps and len(self.sigmas) > int(steps) + 1:
            self._progress_offset = max(0.0, min(0.95, 1.0 - int(steps) / float(len(self.sigmas) - 1)))
        else:
            self._progress_offset = 0.0
        prog_step = (step + 1 if index else 0) / max(1, self._total_steps)
        if self._levels is None and total:
            prog_step = max(prog_step, index / max(1, int(total)))
        self._progress = min(1.0, max(0.0, prog_step))
        self._collect()
        self._levels, self.idle, self.done = speed.window_state(
            self.warmup, self.tail, MIN_STEPS, self.sigmas, self._levels, index, total, steps, step, self.done
        )
        self.region = False
        self._undecided = None if self.idle or self.done else (total, steps, step, sigma)
        if self.done:
            self.branches.clear()
            self._cfg.clear_all(keep_tail_ready=True)
        else:
            stale = [k for k, st in self.branches.items() if index - st.last_seen_index > speed.STALE]
            if stale:
                for k in stale:
                    del self.branches[k]
                live_skeys = {_skey_of(k) for k in self.branches}
                for sk in [sk for sk in self._cfg._skeys if sk not in live_skeys]:
                    self._cfg.clear_skey(sk)

    def _ensure_decided(self, sig_val: float = None):
        if self._undecided is None:
            return
        total, steps, step, sigma = self._undecided
        self._undecided = None
        start, end = speed.window_bounds(self.warmup, self.tail, self._levels, total, steps)
        if self._levels is not None:
            sig_arg = sig_val if (sig_val is not None and isinstance(sigma, torch.Tensor)) else sigma
            position = speed.sigma_position(self._levels, sig_arg, step, self.index)
            self.region = start <= position < end
            self._progress = min(1.0, max(0.0, position / max(1, len(self._levels) - 1)))
        else:
            self.region = start <= self.index < end
        self._refresh_fc_boost()

    def _refresh_fc_boost(self):
        # Compute immutable per-step FasterCache boost skeys once per step (before Call 1 & Call 2).
        self._cfg.boost_skeys.clear()
        if not self.region or self.done or not self._cfg_shortcuts_allowed() or self.fc_max_consec <= 0 or self.fc_tol >= math.inf:
            return
        eff_fc_tol, eff_tol = self._effective_tol(self.fc_tol), self._effective_tol(self.tolerance)
        for skey, (est, _) in self._cfg.delta_kf.items():
            if est is None or skey in self._volatile_skeys or skey not in self._cfg.delta:
                continue
            if est <= eff_fc_tol * 0.45:
                self._cfg.boost_skeys.add(skey)
                continue
            if est <= eff_fc_tol * 0.75 and eff_tol < math.inf:
                for bkey, st in self._active_branches(skey=skey):
                    rate = self._best_rate(st, bkey)
                    if (rate is not None and st.last_err_du is not None and st.last_err_du > 1e-8 and rate * st.last_err_du > eff_tol) or (
                        rate is None and st.last_err is not None and st.last_err > eff_tol
                    ):
                        self._cfg.boost_skeys.add(skey)
                        break

    def _collect(self):
        for tag, rows in self._readback.ready():
            kind = tag[0]
            if kind == "tail_dd":
                _, skey, gen = tag
                if skey not in self._volatile_skeys and gen == self._cfg.tail_gen(skey):
                    self._cfg.tail_ready[skey] = float(rows[0][0]) <= TAIL_DD_REL_MAX and float(rows[1][0]) <= TAIL_DD_COS_MAX
                continue
            val = float(rows[0][0])
            if kind == "err":
                _, bkey, du, gen, is_vde, check_info = tag
                st = self.branches.get(bkey)
                if st is None or st.gen != gen:
                    continue
                if not math.isfinite(val):
                    st.reset()
                    continue
                rate = val / max(1e-4, float(du))
                if is_vde:
                    st.kf_vde, st.kf_vde_var = _kalman_update(st.kf_vde, st.kf_vde_var, rate)
                else:
                    st.kf_primary, st.kf_primary_var = _kalman_update(st.kf_primary, st.kf_primary_var, rate)
                if check_info is not None:
                    idx, age = check_info
                    st.last_err, st.last_err_du = val, float(du)
                    self.checks.append((idx, age, val))
            elif kind == "delta_err":
                _, skey, gen = tag
                if skey not in self._volatile_skeys and gen == self._cfg.cfg_gen(skey):
                    if not math.isfinite(val):
                        self._cfg.delta_kf.pop(skey, None)
                        self._cfg.delta.pop(skey, None)
                        self._cfg.dd_lams.pop(skey, None)
                        self._cfg.dd_vals.pop(skey, None)
                    else:
                        self._cfg.delta_kf[skey] = _kalman_update(*self._cfg.delta_kf.get(skey, (None, 0.25)), val)
            elif kind == "cfg_cos":
                _, skey, gen = tag
                if skey not in self._volatile_skeys and gen == self._cfg.cfg_gen(skey):
                    if not math.isfinite(val):
                        self._cfg.cos.pop(skey, None)
                    else:
                        self._cfg.cos[skey] = val
            elif kind == "move":
                _, bkey, origin = tag
                if val <= speed.MOVED:
                    continue
                skey = _skey_of(bkey)
                if speed.is_volatile_move(self._moved, bkey, origin, self.index):
                    self._volatile_skeys.add(skey)
                    self._volatile_gkeys.add((bkey[3], bkey[5]))
                    self._cfg.clear_skey(skey)
                    for k in [k for k in self.branches if self._branch_volatile(k)]:
                        del self.branches[k]
                st = self.branches.get(bkey)
                if st is None:
                    continue
                if st.last_full_index == origin:
                    st.reset()
                    self._cfg.clear_skey(skey)
                elif (st.hist_indices and st.hist_indices[0] <= origin) or (st.cd_indices and st.cd_indices[0] <= origin):
                    # Prune history entries computed under the pre-move prompt while keeping newer steps intact.
                    keep_from = next((i for i, hi in enumerate(st.hist_indices) if hi > origin), len(st.hist_indices))
                    ck = next((i for i, hi in enumerate(st.cd_indices) if hi > origin), len(st.cd_indices))
                    if keep_from >= len(st.hist_indices) and ck >= len(st.cd_indices):
                        st.reset()
                    else:
                        del st.us[:keep_from], st.ys[:keep_from], st.hist_indices[:keep_from]
                        vk = next((i for i, hi in enumerate(st.vde_indices) if hi > origin), len(st.vde_indices))
                        del st.vde_us[:vk], st.vde_alphas[:vk], st.vde_betas[:vk], st.vde_indices[:vk]
                        if not st.vde_us:
                            st.vde_dir = None
                        del st.cd_lams[:ck], st.cd_vals[:ck], st.cd_indices[:ck]
                        if not st.cd_vals:
                            st.core_consec = 0
                        st.reset_kalman()
                    self._cfg.clear_skey(skey)

    def _sched_progress(self) -> float:
        return self._progress_offset + (1.0 - self._progress_offset) * self._progress

    def _effective_tol(self, base_tol: float) -> float:
        return base_tol if (base_tol <= 0.0 or base_tol == math.inf) else base_tol / propagation_gain(self._sched_progress())

    def _active_forecaster(self, st: _BranchState, bkey: tuple = None) -> str:
        if self.method != "auto":
            return self.method
        states = [st]
        if bkey is not None:
            states.extend(other for _, other in self._active_branches(gkey=self._group_key(bkey), exclude=(bkey,)))
        # Pick VDE only when ALL active CFG siblings are VDE-ready and jointly match/beat FreqCa.
        if all(len(s.vde_us) >= 2 and s.vde_dir is not None and s.kf_vde is not None for s in states):
            pri_vals = [s.kf_primary for s in states if s.kf_primary is not None]
            if len(pri_vals) < len(states) or sum(s.kf_vde for s in states) <= sum(pri_vals) * 1.02:
                return "vde"
        return "freqca"

    def _best_rate(self, st: _BranchState, bkey: tuple = None):
        return st.kf_vde if self._active_forecaster(st, bkey) == "vde" else st.kf_primary

    def _pred_step_err(self, st: _BranchState, du: float, bkey: tuple = None):
        rate = self._best_rate(st, bkey)
        if rate is not None:
            return rate * du
        if st.last_err is not None and st.last_err_du is not None and st.last_err_du > 1e-8:
            return st.last_err * (max(0.25, du / st.last_err_du) ** 1.5)
        return None

    def _wiener_spec(self, x_slice: torch.Tensor, u_now: float, *, need_norm: bool = False) -> tuple:
        ver = tensor_version(x_slice)
        key = (x_slice.data_ptr(), x_slice.stride(), tuple(x_slice.shape), x_slice.dtype, x_slice.device, u_now)
        hit = self._step_wiener.get(key)
        if hit is not None and hit[1] == ver:
            spec, w_dim, norm = hit[2], hit[3], hit[4]
            if need_norm and norm is None:
                norm = wiener_spec_norm(spec, w_dim).clamp_min(1e-6)
                self._step_wiener[key] = (x_slice, ver, spec, w_dim, norm)
            return spec, w_dim, norm
        spec, w_dim = wiener_rfft_latent(x_slice, u_now)
        norm = wiener_spec_norm(spec, w_dim).clamp_min(1e-6) if need_norm else None
        self._step_wiener[key] = (x_slice, ver, spec, w_dim, norm)
        return spec, w_dim, norm

    def _wiener_ok(self, st: _BranchState, x_slice: torch.Tensor, u_now: float) -> bool:
        if self.wiener_thresh == math.inf or st.wiener_x is None or st.wiener_norm is None or st.wiener_shape != tuple(x_slice.shape):
            return True
        ver = tensor_version(x_slice)
        ckey = (id(st.wiener_x), id(st.wiener_norm), x_slice.data_ptr(), x_slice.stride(), tuple(x_slice.shape), x_slice.dtype, x_slice.device, ver, u_now)
        if ckey in self._step_wiener_ok:
            return self._step_wiener_ok[ckey][0]
        spec, w_dim, _ = self._wiener_spec(x_slice, u_now, need_norm=False)
        ok = float((wiener_spec_dist(spec, st.wiener_x, w_dim) / st.wiener_norm).item()) <= self._effective_tol(self.wiener_thresh)
        self._step_wiener_ok[ckey] = (ok, x_slice, st.wiener_x, st.wiener_norm)
        return ok

    def _branch_volatile(self, bkey: tuple) -> bool:
        return (
            _skey_of(bkey) in self._volatile_skeys
            or (self._asymmetric_cfg and (bkey[3], bkey[5]) in self._volatile_gkeys)
        )

    def _is_upward_jump(self, u_now: float, st: _BranchState = None) -> bool:
        if self._prev_u is not None and u_now > self._prev_u + 1e-7:
            return True
        if st is None:
            return False
        prev = st.us[-1] if st.us else st.last_full_u
        return prev is not None and u_now > prev + 1e-7

    def _flow_sigma_blocked(self, u_now: float) -> bool:
        if self.quality < 0.85 or not self._is_flow:
            return False
        # Regime-I speciation guard for shifted Flow schedules: protect sigma >= 0.90 at q >= 0.90.
        ceil = 0.895 if self.quality >= 0.90 else 0.95 - 0.055 * ((self.quality - 0.85) / 0.05)
        return u_now > ceil

    def _branch_can_skip(self, bkey: tuple, u_now: float, x_slice=None) -> bool:
        if not self.region or self.idle or self.done or self._branch_volatile(bkey) or self._flow_sigma_blocked(u_now):
            return False
        st = self.branches.get(bkey)
        if st is None or len(st.ys) < 2 or st.last_full_u is None or self._is_upward_jump(u_now, st):
            return False
        du = st.last_full_u - u_now
        if du <= 1e-7 or st.consec_skips >= self.consec_cap:
            return False
        if self.tolerance == math.inf:
            return True
        # Cheap CPU Kalman/step gate runs BEFORE the GPU Wiener cuFFT + .item() sync.
        pred = self._pred_step_err(st, du, bkey)
        if pred is None:
            if self.quality >= 0.90 or not (len(st.ys) >= 3 and st.consec_skips == 0):
                return False
        elif not ((st.accum_err + pred) <= self._effective_tol(self.tolerance)):
            return False
        if x_slice is not None and not self._wiener_ok(st, x_slice, u_now):
            return False
        return True

    def _branch_can_core_shallow(self, bkey: tuple, u_now: float) -> bool:
        if (
            not self.has_shallow
            or not self.region
            or self.idle
            or self.done
            or self.core_max_consec <= 0
            or self._branch_volatile(bkey)
        ):
            return False
        if self._is_flow and self.quality >= 0.70 and self.warmup > 0.0 and u_now > 0.93:
            return False
        st = self.branches.get(bkey)
        if st is None or not st.cd_vals or st.last_full_index == self.index or self._is_upward_jump(u_now, st):
            return False
        if st.core_consec >= self.core_max_consec:
            return False
        lam_now = bcv.lam_coord(u_now, is_flow=self._is_flow)
        return abs(lam_now - st.cd_lams[-1]) <= self.core_max_dlam

    def _can_tail_drop_uncond(self, skey=None, *, batched: bool = False) -> bool:
        if not (
            self._cfg_shortcuts_allowed()
            and self.tail_uncond_drop > 0.0
            and skey not in self._volatile_skeys
            and (self.region or self.done)
            and self._progress >= (1.0 - self.tail_uncond_drop) - 1e-6
        ):
            return False
        if self.quality >= 0.90:
            # Batched FP8 engines incur a B=2->B=1 quant shift on cond-only calls; keep full CFG on batched high-q.
            return (not batched) and bool(self._cfg.tail_ready.get(skey, False))
        return True

    def _can_adaptive_drop_uncond(self, skey) -> bool:
        if (
            not self._cfg_shortcuts_allowed()
            or not self.region
            or self.done
            or self.adaptive_cos <= 0.0
            or self._sched_progress() < 0.50
            or skey in self._volatile_skeys
        ):
            return False
        c = self._cfg.cos.get(skey)
        return c is not None and c >= self.adaptive_cos

    def _can_fastercache_uncond(self, skey) -> bool:
        if (
            not self._cfg_shortcuts_allowed()
            or self.done
            or not self.region
            or self.fc_max_consec <= 0
            or skey in self._volatile_skeys
            or skey not in self._cfg.delta
        ):
            return False
        boosted = skey in self._cfg.boost_skeys
        fc_max = min(4, self.fc_max_consec + 1) if boosted else self.fc_max_consec
        fc_start = min(self.fc_start, max(self.warmup + 0.05, self.fc_start - 0.10)) if boosted else self.fc_start
        if self._sched_progress() < fc_start - 1e-6 or self._cfg.delta_consec.get(skey, 0) >= fc_max:
            return False
        if self.fc_tol < math.inf:
            kf = self._cfg.delta_kf.get(skey)
            if kf is not None and kf[0] is not None and not (kf[0] <= self._effective_tol(self.fc_tol)):
                return False
        return True

    def _check_prompt_move(self, bkey: tuple, st: _BranchState, prompt_tensor: torch.Tensor) -> bool:
        if st.prompt is None or prompt_tensor is None:
            return True
        status, dist, st.prompt_norm = speed.prompt_diff(prompt_tensor, st.prompt, st.prompt_norm, st.prompt_ver)
        if status == "changed":
            st.reset()
            self._cfg.clear_skey(_skey_of(bkey))
            return False
        if status == "check":
            self._readback.send(("move", bkey, st.last_full_index), dist)
        return True

    def _phase_lock_groups(
        self,
        raw_groups: list,
        step_cache: dict,
        *,
        blocked: bool,
        batched_1to1: bool,
        batched_drop: bool,
        drop_uncond: bool,
        n_groups: int,
        chunk: int,
        check_fn,
        sibling_check_fn,
        unbatched_u_override=None,
    ) -> list:
        flags = []
        for slc, bkey, is_u in raw_groups:
            if blocked or (batched_drop and is_u):
                ok = False
            elif batched_1to1 and not batched_drop and flags and not flags[0]:
                ok = False
            elif not batched_1to1 and step_cache.get(self._group_key(bkey)) is False:
                ok = False
            elif unbatched_u_override is not None and is_u and unbatched_u_override(bkey):
                ok = True
            else:
                ok = check_fn(slc, bkey)
            flags.append(ok)
        # Phase-lock across split calls (unbatched MOSS, multi-cond A AND B, Perp-Neg).
        if not batched_1to1 and not blocked:
            group_keys = {g[1] for g in raw_groups}
            for gi, (slc, bkey, _) in enumerate(raw_groups):
                gkey = self._group_key(bkey)
                if gkey not in step_cache:
                    if n_groups == 1 and bkey[0] == 0 and drop_uncond:
                        step_cache[gkey] = flags[gi]
                    else:
                        same_g_ok = all(ok for g, ok in zip(raw_groups, flags) if self._group_key(g[1]) == gkey)
                        step_cache[gkey] = same_g_ok and all(
                            k[2] == chunk and sibling_check_fn(k, slc)
                            for k, _ in self._active_branches(gkey=gkey, exclude=group_keys)
                        )
                if not step_cache[gkey]:
                    flags[gi] = False
        return flags

    def plan_call(
        self,
        x: torch.Tensor,
        sigma: torch.Tensor,
        context: torch.Tensor,
        cond_or_uncond,
        prompt_ids: tuple,
        skip_blocks: tuple = (),
        ref_sig: tuple = (),
    ) -> dict:
        if self.index is None:
            return {"mode": "full", "groups": [], "u": 0.0, "skey": None, "batched_1to1": False, "same_latent": False}
        sver = tensor_version(sigma) if isinstance(sigma, torch.Tensor) else None
        skey_t = (sigma.data_ptr(), sigma.dtype, sigma.device, sver) if isinstance(sigma, torch.Tensor) else None
        if skey_t is not None and self._step_sigma is not None and self._step_sigma[1] == skey_t:
            u_now = self._step_u
        else:
            u_now = float(torch.as_tensor(sigma).reshape(-1)[0].item())
            self._step_u = u_now
            self._step_sigma = (sigma, skey_t) if skey_t is not None else None
        self._ensure_decided(u_now)
        cond_key = (prompt_ids, ref_sig) if ref_sig else prompt_ids
        b = x.shape[0]
        spatial = tuple(x.shape[1:])
        tags = list(cond_or_uncond) if cond_or_uncond else [0]
        if cond_or_uncond and b % len(tags) != 0:
            self._disable_cfg()
            return {"mode": "full", "groups": [], "u": u_now, "skey": None, "batched_1to1": False, "same_latent": False}
        n_groups = len(tags)
        chunk = b // n_groups

        raw_groups, occs = [], []
        upward_jump = self._is_upward_jump(u_now)
        skip_changed = prompt_changed = False
        ctx_b = context if context.shape[0] == b else context.expand(b, *context.shape[1:])
        ctx_shape = tuple(ctx_b.shape[1:])
        for gi, tag in enumerate(tags):
            start, end = gi * chunk, (gi + 1) * chunk
            slc = slice(start, end)
            itag = int(tag)
            if itag not in (0, 1):
                self._disable_cfg()
            occ = self._tag_counts.get(itag, 0)
            self._tag_counts[itag] = occ + 1
            occs.append(occ)
            bkey = (itag, occ, chunk, spatial, ctx_shape, cond_key)
            st = self.branches.get(bkey)
            if st is not None:
                st.last_seen_index = self.index
                if st.last_skip is not None and st.last_skip != skip_blocks:
                    st.reset()
                    self._cfg.clear_skey(_skey_of(bkey))
                    skip_changed = True
                elif not self._check_prompt_move(bkey, st, ctx_b[slc]):
                    prompt_changed = True
                elif self._is_upward_jump(u_now, st):
                    upward_jump = True
            else:
                sk = _skey_of(bkey)
                stale_ctx = [k for k in self.branches if k[0] == itag and _skey_of(k) == sk]
                if stale_ctx:
                    for k in stale_ctx:
                        del self.branches[k]
                    self._cfg.clear_skey(sk)
            raw_groups.append((slc, bkey, itag == 1))

        occ_match = len(set(occs)) == 1
        skey = (occs[0], chunk, spatial, cond_key) if occ_match else None
        if skip_blocks and skey is not None:
            self._step_slg.add(skey)
        need_latent_eq = self.consec_cap > 0 or self.tail_uncond_drop > 0.0 or self.fc_max_consec > 0 or self.adaptive_cos > 0.0
        unbatched_fc = None
        if need_latent_eq and n_groups == 1 and raw_groups[0][2] and skey is not None:
            fc_chk = self._cfg.fresh_cond.get(skey)
            if fc_chk is not None and fc_chk[0] == self.index:
                if _same_latent(x[0:chunk], fc_chk[3], self._step_eq):
                    unbatched_fc = fc_chk
                else:
                    self._disable_cfg(no_skip=True)

        batched_1to1 = (
            need_latent_eq
            and occ_match
            and n_groups == 2
            and not self._asymmetric_cfg
            and not (self.done and self.quality >= 0.90)
            and {raw_groups[0][1][0], raw_groups[1][1][0]} == {0, 1}
            and _same_latent(x[raw_groups[0][0]], x[raw_groups[1][0]], self._step_eq)
        )
        same_latent = batched_1to1 or (unbatched_fc is not None)
        # Never drop UNCOND = COND while SLG is skipping layers on this call or an active sibling (dropping erases SLG guidance).
        slg_active = bool(skip_blocks) or skip_changed or (
            skey is not None and (skey in self._step_slg or any(st.last_skip for _, st in self._active_branches(skey=skey)))
        )
        pair_cfg_ok = occ_match and not prompt_changed and (n_groups == 1 or batched_1to1)
        tail_drop = pair_cfg_ok and not upward_jump and not slg_active and (self._can_tail_drop_uncond(skey, batched=batched_1to1) or self._can_adaptive_drop_uncond(skey))
        fc_ok = pair_cfg_ok and not upward_jump and not skip_changed and self._can_fastercache_uncond(skey)
        prefer_unbatched_tail = self.quality >= 0.90 and n_groups == 1 and tail_drop

        # When batched_1to1 holds, both halves share the identical latent so one Wiener rfft2 serves both groups.
        canon_x = x[raw_groups[0][0]] if batched_1to1 else None
        skip_blocked = self.done or prefer_unbatched_tail or prompt_changed or self.consec_cap <= 0
        drop_any = tail_drop or fc_ok
        skip_flags = self._phase_lock_groups(
            raw_groups, self._step_skip,
            blocked=skip_blocked, batched_1to1=batched_1to1, batched_drop=batched_1to1 and drop_any,
            drop_uncond=drop_any, n_groups=n_groups, chunk=chunk,
            check_fn=lambda slc, bkey: self._branch_can_skip(bkey, u_now, x_slice=canon_x if canon_x is not None else x[slc]),
            sibling_check_fn=lambda k, slc: self._branch_can_skip(k, u_now, x_slice=x[slc]),
            unbatched_u_override=(
                lambda bkey: not batched_1to1 and n_groups == 1 and skey is not None and drop_any
                and bool(self._step_skip.get(self._group_key(bkey))) and unbatched_fc is not None
            ),
        )
        groups = [(slc, bkey, is_u, ok) for (slc, bkey, is_u), ok in zip(raw_groups, skip_flags)]

        if not skip_blocked:
            if all(skip_flags) or (batched_1to1 and drop_any and any(g[1][0] == 0 and g[3] for g in groups)):
                return {"mode": "skip_all", "groups": groups, "u": u_now, "skey": skey, "tail_drop": tail_drop, "fc_ok": fc_ok, "batched_1to1": batched_1to1, "same_latent": same_latent}

        if unbatched_fc is not None and (
            (tail_drop and unbatched_fc[2] in ("full", "shallow"))
            or (fc_ok and unbatched_fc[2] == "full")
        ):
            return {"mode": "unbatched_cfg_drop" if tail_drop else "unbatched_fastercache", "groups": groups, "u": u_now, "skey": skey, "batched_1to1": False, "same_latent": True}

        if self.has_shallow and self.core_max_consec > 0 and not self.done and not prefer_unbatched_tail and groups:
            batched_tail = batched_1to1 and tail_drop
            core_blocked = prompt_changed or upward_jump
            core_ok = self._phase_lock_groups(
                raw_groups, self._step_core_shallow,
                blocked=core_blocked, batched_1to1=batched_1to1, batched_drop=batched_tail,
                drop_uncond=tail_drop, n_groups=n_groups, chunk=chunk,
                check_fn=lambda _slc, bkey: self._branch_can_core_shallow(bkey, u_now),
                sibling_check_fn=lambda k, _slc: self._branch_can_core_shallow(k, u_now),
            )
            if batched_tail and any(g[1][0] == 0 and ok for g, ok in zip(groups, core_ok)):
                all_core = all(self._branch_can_core_shallow(bkey, u_now) for _, bkey, _, _ in groups)
                return {
                    "mode": "batched_shallow_cfg",
                    "cfg_kind": "batched_cfg_drop",
                    "shallow_fallback": all_core,
                    "groups": groups, "u": u_now, "skey": skey, "batched_1to1": True, "same_latent": True,
                }
            if not batched_tail and all(core_ok):
                return {"mode": "shallow", "groups": groups, "u": u_now, "skey": skey, "batched_1to1": batched_1to1, "same_latent": same_latent}

        if batched_1to1 and drop_any:
            return {"mode": "batched_cfg_drop" if tail_drop else "batched_fastercache", "groups": groups, "u": u_now, "skey": skey, "batched_1to1": True, "same_latent": True}

        return {"mode": "full", "groups": groups, "u": u_now, "skey": skey, "batched_1to1": batched_1to1, "same_latent": same_latent}

    def prepare_core_delta(self, plan: dict, *, groups=None, dtype: torch.dtype, expected_tokens: int):
        target_groups = plan["groups"] if groups is None else groups
        if not target_groups or expected_tokens <= 0:
            return None
        lam_now = bcv.lam_coord(plan["u"], is_flow=self._is_flow)
        exp_tok = int(expected_tokens)
        parts = []
        for entry in target_groups:
            st = self.branches.get(entry[1])
            if st is None or not st.cd_vals:
                return None
            last = st.cd_vals[-1]
            if last.ndim != 3 or int(last.shape[1]) != exp_tok:
                return None
            cd = last
            if len(st.cd_vals) >= 2 and last.shape == st.cd_vals[-2].shape:
                dl = st.cd_lams[-1] - st.cd_lams[-2]
                if abs(dl) > 1e-6:
                    s = max(0.0, min(1.0, (lam_now - st.cd_lams[-1]) / dl))
                    if s > 1e-6:
                        cd = last.float().mul(1.0 + s).sub_(st.cd_vals[-2].float(), alpha=s)
            if cd.dtype != dtype:
                if dtype == torch.float16:
                    cd = torch.where(cd.abs() > 65504.0, torch.sign(cd) * 65504.0, cd)
                cd = cd.to(dtype)
            parts.append(cd)
        return (parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)).contiguous()

    def note_shallow_group(self, bkey: tuple, x_slice: torch.Tensor = None, out_slice: torch.Tensor = None):
        st = self.branches.get(bkey)
        if st is not None:
            st.core_consec += 1
        if x_slice is not None and out_slice is not None and self.index is not None:
            if bkey[0] == 0:
                self._cfg.fresh_cond[_skey_of(bkey)] = (self.index, out_slice.detach(), "shallow", x_slice.detach())
            elif bkey[0] == 1:
                self._cfg.last_uncond[_skey_of(bkey)] = (self.index, out_slice.detach(), "shallow", x_slice.detach())

    def synthesize_uncond(self, skey, mode: str, cond_out: torch.Tensor, x_dtype: torch.dtype, *, sigma_slice=None, u_now: float = None) -> torch.Tensor:
        if mode in ("unbatched_cfg_drop", "batched_cfg_drop"):
            return cond_out.to(x_dtype)
        self._cfg.delta_consec[skey] = self._cfg.delta_consec.get(skey, 0) + 1
        dd_v = self._cfg.dd_vals.get(skey)
        dd_l = self._cfg.dd_lams.get(skey)
        if dd_v and dd_l and sigma_slice is not None and u_now is not None:
            dd_hat = bcv.bcv_causal(dd_l, dd_v, bcv.lam_coord(u_now, is_flow=self._is_flow))
            _, vs = _x0_scales(self.predictor, sigma_slice, cond_out)
            return (cond_out.float() + dd_hat / vs.clamp_min(1e-6)).to(x_dtype)
        return (cond_out.float() + self._cfg.delta[skey]).to(x_dtype)

    def forecast_step(self, plan: dict, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        skey, groups, u_now = plan["skey"], plan["groups"], plan["u"]
        tail_drop, fc_ok = bool(plan.get("tail_drop", False)), bool(plan.get("fc_ok", False))
        batched_1to1 = bool(plan.get("batched_1to1", False))
        same_latent = bool(plan.get("same_latent", batched_1to1))
        assembled = [None] * len(groups)
        can_couple = skey is not None and (len(groups) == 1 or (len(groups) == 2 and {groups[0][1][0], groups[1][1][0]} == {0, 1}))
        c_hat = c_x = None
        for gi, (slc, bkey, is_u, _) in enumerate(groups):
            if not is_u:
                pred_out = self.forecast_slice(bkey, x[slc], sigma[slc], u_now)
                assembled[gi] = pred_out
                if bkey[0] == 0 and can_couple:
                    c_hat, c_x = pred_out, x[slc]
                    # eval_kind=None ensures record_full never mistakes forecasted c_hat for a real eval.
                    self._cfg.fresh_cond[skey] = (self.index, c_hat.detach(), None, c_x.detach())
        want_couple = can_couple and (tail_drop or (fc_ok and skey in self._cfg.delta))
        for gi, (slc, bkey, is_u, _) in enumerate(groups):
            if is_u:
                c_ref = None
                if want_couple:
                    if c_hat is not None and (batched_1to1 or _same_latent(x[slc], c_x, self._step_eq)):
                        c_ref = c_hat
                    elif c_hat is None:
                        c_ref = self.fresh_cond_for(skey, x_slice=None if same_latent else x[slc])
                if c_ref is not None and tail_drop:
                    assembled[gi] = c_ref.to(x.dtype)
                elif c_ref is not None and fc_ok and skey in self._cfg.delta:
                    assembled[gi] = self.synthesize_uncond(skey, "unbatched_fastercache", c_ref, x.dtype, sigma_slice=sigma[slc], u_now=u_now)
                else:
                    assembled[gi] = self.forecast_slice(bkey, x[slc], sigma[slc], u_now)
        return assembled[0] if len(assembled) == 1 else torch.cat(assembled, dim=0)

    def forecast_slice(self, bkey: tuple, x_slice: torch.Tensor, sigma_slice: torch.Tensor, u_now: float) -> torch.Tensor:
        st = self.branches[bkey]
        if self._active_forecaster(st, bkey) == "vde" and len(st.vde_us) >= 2 and st.vde_dir is not None:
            v_pred = vde_predict(st.vde_us, st.vde_alphas, st.vde_betas, st.vde_dir, x_slice, u_now)
        else:
            v_pred = from_x0(self.predictor, sigma_slice, freqca_forecast(st.us, st.ys, u_now, order=self.order), x_slice)
        base_u = st.last_full_u if st.last_full_u is not None else u_now
        pred = self._pred_step_err(st, max(1e-7, base_u - u_now), bkey)
        if pred is not None:
            st.accum_err += pred
        st.consec_skips += 1
        return v_pred.to(x_slice.dtype)

    def _weighted_rel_err(self, pred: torch.Tensor, target: torch.Tensor, skey) -> torch.Tensor:
        wmap = self._cfg.guide_weight.get(skey)
        if wmap is not None and wmap.shape[-2:] == target.shape[-2:] and wmap.shape[0] == target.shape[0]:
            return (pred - target).square_().mul_(wmap).sum().sqrt() / target.square().mul_(wmap).sum().sqrt().clamp_min(1e-6)
        return torch.dist(pred, target) / target.norm().clamp_min(1e-6)

    def record_full(
        self,
        bkey: tuple,
        x_slice: torch.Tensor,
        sigma_slice: torch.Tensor,
        out_slice: torch.Tensor,
        context_slice: torch.Tensor,
        u_now: float,
        *,
        same_latent: bool = False,
        batched: bool = None,
        wiener_x_ref: torch.Tensor = None,
        skip_blocks: tuple = (),
        core_delta: torch.Tensor = None,
    ):
        if self.index is None or self._branch_volatile(bkey) or (self.done and not self.tail_cfg_active()):
            return
        gkey = self._group_key(bkey)
        self._step_skip[gkey] = self._step_core_shallow[gkey] = False
        tag, skey = bkey[0], _skey_of(bkey)
        if tag == 0:
            self._cfg.fresh_cond[skey] = (self.index, out_slice.detach(), "full", x_slice.detach())
        elif tag == 1:
            self._cfg.last_uncond[skey] = (self.index, out_slice.detach(), "full", x_slice.detach())
        if self.done:
            return

        st = self.branches.get(bkey)
        if st is None:
            st = self.branches[bkey] = _BranchState()
        if st.last_skip is not None and st.last_skip != skip_blocks:
            st.reset()
            self._cfg.clear_skey(skey)
        if self._is_upward_jump(u_now, st):
            st.clear_history()
            self._cfg.clear_skey(skey)

        need_skip = self.consec_cap > 0
        need_guide = need_skip or self.fc_max_consec > 0
        if tag in (0, 1) and skey not in self._volatile_skeys and not self._asymmetric_cfg:
            is_batched = same_latent if batched is None else batched
            tail_probe = max(0.50, 1.0 - self.tail_uncond_drop - 0.15) if (not is_batched and self.quality >= 0.90 and self.tail_uncond_drop > 0.0) else None
            store_delta = self.fc_max_consec > 0
            if (store_delta or self.adaptive_cos > 0.0 or tail_probe is not None or need_guide) and not self._cfg.update_pair(
                skey, self.index, self._sched_progress(), self._cond_scale, self.adaptive_cos, self._readback, self._weighted_rel_err,
                same_latent=same_latent, eq_cache=self._step_eq, predictor=self.predictor, sigma_slice=sigma_slice, tail_probe_start=tail_probe,
                store_delta=store_delta, is_flow=self._is_flow, u_now=u_now, need_guide=need_guide,
            ):
                self._disable_cfg(no_skip=True)
                return

        if need_skip:
            target = to_x0(self.predictor, sigma_slice, out_slice, x_slice)
            if len(st.ys) >= 2 and st.last_full_u is not None and (st.last_full_u - u_now) > 1e-7:
                du, age, idx_now = st.last_full_u - u_now, st.consec_skips + 1, self.index
                if self.method in ("auto", "freqca"):
                    pred_primary = freqca_forecast(st.us, st.ys, u_now, order=self.order)
                    self._readback.send(("err", bkey, du, st.gen, False, (idx_now, age)), self._weighted_rel_err(pred_primary, target, skey))
                if self.method in ("auto", "vde") and len(st.vde_us) >= 2 and st.vde_dir is not None:
                    v_vde = vde_predict(st.vde_us, st.vde_alphas, st.vde_betas, st.vde_dir, x_slice, u_now)
                    rel_vde = self._weighted_rel_err(to_x0(self.predictor, sigma_slice, v_vde, x_slice), target, skey)
                    self._readback.send(("err", bkey, du, st.gen, True, (idx_now, age) if self.method == "vde" else None), rel_vde)

            _push_hist(st.us, (st.ys, st.hist_indices), u_now, (target, self.index), HISTORY_LEN)
            if self.method in ("auto", "vde"):
                alpha, beta, u_dir = vde_decompose(x_slice, out_slice)
                _push_hist(st.vde_us, (st.vde_alphas, st.vde_betas, st.vde_indices), u_now, (alpha, beta, self.index), 2)
                st.vde_dir = u_dir
            if self.wiener_thresh < math.inf and len(st.ys) >= 2:
                w_src = wiener_x_ref if wiener_x_ref is not None else x_slice
                spec, _, norm = self._wiener_spec(w_src, u_now, need_norm=True)
                st.wiener_x, st.wiener_shape, st.wiener_norm = spec, tuple(x_slice.shape), norm
        if core_delta is not None:
            lam_now = bcv.lam_coord(u_now, is_flow=self._is_flow)
            cd = core_delta.detach()
            if cd.untyped_storage().nbytes() > cd.numel() * cd.element_size():
                cd = cd.clone()
            _push_hist(st.cd_lams, (st.cd_vals, st.cd_indices), lam_now, (cd, self.index), 2)
            st.core_consec = 0

        st.prompt, st.prompt_norm, st.prompt_ver = context_slice.detach(), None, tensor_version(context_slice)
        st.last_full_index = st.last_seen_index = self.index
        st.last_full_u = u_now
        st.consec_skips, st.accum_err = 0, 0.0
        st.last_skip = skip_blocks

    def note_counts(self, mode: str):
        if mode == "skip_all":
            self.shallow_calls += 1
        elif mode == "shallow":
            self.core_shallow_calls += 1
        elif mode == "batched_shallow_cfg":
            self._step_used_cfg_shortcut = True
            self.core_shallow_calls += 1
            self.cfg_batched_calls += 1
        elif mode in ("unbatched_cfg_drop", "unbatched_fastercache"):
            self._step_used_cfg_shortcut = True
            self.cfg_unbatched_calls += 1
        elif mode in ("batched_cfg_drop", "batched_fastercache"):
            self._step_used_cfg_shortcut = True
            self.cfg_batched_calls += 1
            self.full_calls += 1
        else:
            self.full_calls += 1

    def _release_state(self):
        self.branches.clear()
        self._clear_step_caches()
        self._moved.clear()
        self._readback.clear()
        self._cfg.release()
        self._prev_u = self._step_u = self._step_sigma = None

    def release(self):
        self._release_state()
        self._undecided = None
