# Clean-x0 Bidirectional Control Variate (BCV-SG / BCV-RTS), Stein-pure SSSI-Safe spectral restoration,
# and Layer 2 sampler/CFG orchestration shared by UNet and DiT Speed Hacks on both Forge Neo and reForge.
import functools
import inspect
import math

import torch

from . import dit_math

SUPPORTED_SAMPLERS = (
    "sample_euler",
    "sample_euler_ancestral",
    "sample_euler_ancestral_RF",
    "sample_dpmpp_2m",
)
SSSI_DEFAULT_STRENGTH = 0.85
SSSI_G_MAX = 1.15
SSSI_RINGS = 16
SSSI_MIN_RING = 3  # Low-frequency rings k < 3 stay strictly untouched so composition/contrast never shifts.
MIN_BCV_STEPS = 8
_PROJ_MAX_BINS = 65536  # Above this (e.g. PixelDiT pixel-space grids), use scatter_add_ instead of a dense proj matrix.
_BLOCKING_MODEL_OPTS = (
    "model_function_wrapper",
    "sampler_calc_cond_batch_function",
    "sampler_cfg_function",
    "sampler_post_cfg_function",
    "conditioning_modifiers",
)


def _squeeze_5d(t: torch.Tensor) -> tuple:
    if t.ndim == 5 and t.shape[2] == 1:
        return t[:, :, 0], True
    return t, False


def _unsqueeze_5d(t: torch.Tensor, was_5d: bool) -> torch.Tensor:
    return t.unsqueeze(2) if was_5d else t


def is_flow_predictor(predictor) -> bool:
    if predictor is None:
        return False
    is_const = getattr(predictor, "prediction_type", None) == "const" or any(
        cls.__name__ == "CONST" for cls in type(predictor).__mro__
    )
    if not is_const:
        return False
    smax = getattr(predictor, "sigma_max", None)
    return float(smax) <= 1.05 if smax is not None else True


def lam_coord(sigma: float, *, is_flow: bool) -> float:
    if is_flow:
        s = max(1e-5, min(1.0 - 1e-5, float(sigma)))
        return math.log((1.0 - s) / s)
    return -math.log(max(float(sigma), 1e-5))


def bcv_causal(lams: list, vals: list, lam_t: float) -> torch.Tensor:
    if len(vals) == 1:
        return vals[-1]
    dl = lams[-1] - lams[-2]
    if abs(dl) < 1e-6:
        return vals[-1]
    s = max(-1.5, min(1.5, (lam_t - lams[-1]) / dl))
    return dit_math.spectral_combine(vals[-1], vals[-1] + s * (vals[-1] - vals[-2]))


def bcv_rts(lams_a: list, vals_a: list, lam_b: float, val_b: torch.Tensor, lam_t: float) -> torch.Tensor:
    lam_a, val_a = lams_a[-1], vals_a[-1]
    denom = lam_b - lam_a
    if abs(denom) < 1e-6:
        return val_a
    tau = max(0.0, min(1.0, (lam_t - lam_a) / denom))
    lf_lin = (1.0 - tau) * val_a + tau * val_b
    dl0 = (lam_a - lams_a[-2]) if len(lams_a) >= 2 else 0.0
    if abs(dl0) > 1e-6 and denom * dl0 > 0.0:
        l0, l1, l2 = lams_a[-2], lam_a, lam_b
        w0 = max(-0.35, min(0.35, ((lam_t - l1) * (lam_t - l2)) / ((l0 - l1) * (l0 - l2))))
        w1 = ((lam_t - l0) * (lam_t - l2)) / ((l1 - l0) * (l1 - l2))
        w2 = ((lam_t - l0) * (lam_t - l1)) / ((l2 - l0) * (l2 - l1))
        rem = 1.0 - w0
        s12 = w1 + w2
        w1, w2 = (w1 * (rem / s12), w2 * (rem / s12)) if abs(s12) > 1e-6 else (rem * (1.0 - tau), rem * tau)
        return dit_math.spectral_combine(lf_lin, w0 * vals_a[-2] + w1 * val_a + w2 * val_b)
    return lf_lin


@functools.lru_cache(maxsize=16)
def _sssi_rings(h: int, w: int, n_rings: int, device) -> tuple:
    r = dit_math._radial_freq_grid(h, w, device)
    pw = dit_math._parseval_weights(w, device)
    idx = (r * (n_rings / math.sqrt(2.0))).long().clamp(0, n_rings - 1)
    idx_flat = idx.reshape(-1)
    pw_2d = pw.unsqueeze(0).expand(h, -1).reshape(-1)
    dof = torch.zeros(n_rings, device=device, dtype=torch.float32)
    dof.scatter_add_(0, idx_flat, pw_2d)
    n_bins = h * (w // 2 + 1)
    if n_bins <= _PROJ_MAX_BINS:
        proj = torch.zeros(n_rings, n_bins, device=device, dtype=torch.float32)
        proj.scatter_(0, idx_flat.unsqueeze(0), pw_2d.unsqueeze(0))
        return idx, None, None, proj.t().contiguous(), dof
    return idx, idx_flat, pw_2d, None, dof


def _ring_sum(vals: torch.Tensor, n_rings: int, idx_flat: torch.Tensor, pw_2d: torch.Tensor, proj_t) -> torch.Tensor:
    if proj_t is not None:
        return vals @ proj_t
    out = torch.zeros((vals.shape[0], n_rings), device=vals.device, dtype=torch.float32)
    out.scatter_add_(1, idx_flat.unsqueeze(0).expand(vals.shape[0], -1), vals * pw_2d.unsqueeze(0))
    return out


def sssi_stein_midhf(
    y_chord: torch.Tensor,
    x_cur: torch.Tensor,
    x0_c: torch.Tensor,
    sigma_cur: float,
    sigma_down: float,
    *,
    is_flow: bool,
    n_rings: int = SSSI_RINGS,
    g_max: float = SSSI_G_MAX,
    strength: float = SSSI_DEFAULT_STRENGTH,
) -> torch.Tensor:
    # Restores mid/HF (k >= 3) MMSE shell variance strictly on the conditional chord y_chord_c = r*x + (1-r)*x0_c,
    # keeping delta_cfg and low frequencies untouched so CFG amplification and color/contrast shifts cannot occur.
    alpha_cur = (1.0 - sigma_cur) if is_flow else 1.0
    alpha_down = (1.0 - sigma_down) if is_flow else 1.0
    min_step = 0.03 if is_flow else 0.05
    if (
        strength <= 0.0
        or sigma_down <= 1e-5
        or sigma_cur <= 1e-6
        or alpha_cur <= 0.05
        or 1.0 - (sigma_down / sigma_cur) < min_step
    ):
        return y_chord
    orig_dtype = y_chord.dtype
    y4, was_5d = _squeeze_5d(y_chord.float())
    x4, _ = _squeeze_5d(x_cur.float())
    dc4, _ = _squeeze_5d(x0_c.float())
    if y4.ndim != 4 or x4.shape != y4.shape or dc4.shape != y4.shape:
        return y_chord
    b, c, h, w = y4.shape
    if h < 8 or w < 8:
        return y_chord
    r_ratio = sigma_down / sigma_cur
    idx, idx_flat, pw_2d, proj_t, dof = _sssi_rings(h, w, n_rings, y4.device)
    fall = torch.fft.rfft2(torch.cat((x4, dc4, y4), dim=0), norm="ortho")
    fx, fdc, fy = fall[:b], fall[b : 2 * b], fall[2 * b :]
    fref = r_ratio * fx + (1.0 - r_ratio) * fdc
    cross = (fx.real * fdc.real + fx.imag * fdc.imag).sum(dim=1).reshape(b, -1)
    y_pow = (fy.real.square() + fy.imag.square()).sum(dim=1).reshape(b, -1)
    ref_pow = (fref.real.square() + fref.imag.square()).sum(dim=1).reshape(b, -1)
    rings_all = _ring_sum(torch.cat((cross, y_pow, ref_pow), dim=0), n_rings, idx_flat, pw_2d, proj_t)
    e_x0, e_y, e_ref = rings_all[:b], rings_all[b : 2 * b], rings_all[2 * b :]
    if is_flow:
        e_x0 = e_x0 / alpha_cur
    e_x0 = e_x0.clamp_min(0.0)
    # Guard against high-CFG / DeepCache runaway: never inject energy into rings where y_chord already meets e_shell.
    e_cur = torch.maximum(e_y, e_ref).clamp_min(1e-8)
    e_shell = (alpha_down * alpha_down) * e_x0 + (sigma_down * sigma_down) * (c * dof).unsqueeze(0)
    dg = (torch.sqrt((e_shell / e_cur).clamp_min(1e-6)).clamp(1.0, g_max) - 1.0) * strength
    dg[:, :SSSI_MIN_RING] = 0.0
    out4 = y4 + torch.fft.irfft2(fref * dg[:, idx].unsqueeze(1), s=(h, w), norm="ortho")
    return _unsqueeze_5d(out4, was_5d).to(orig_dtype)


def sssi_strength_for(quality: float) -> float:
    q = float(quality)
    if q <= 0.90:
        return SSSI_DEFAULT_STRENGTH
    if q < 1.0:
        return SSSI_DEFAULT_STRENGTH * max(0.0, (1.0 - q) / 0.10)
    if q <= 1.0 + 1e-6:
        return 0.0
    return SSSI_DEFAULT_STRENGTH * min(1.0, (q - 1.0) / 0.20)


def wants_bcv_rts(is_dit: bool, quality: float) -> bool:
    q = float(quality)
    return q > 1.0 + 1e-6 or (is_dit and q >= 1.0 - 1e-6)


def plan_bcv_schedule(
    n_steps: int,
    warmup: float,
    tail: float,
    quality: float,
    *,
    is_dit: bool,
    allow_corrector: bool = False,
    allow_tail_drop: bool = True,
) -> dict:
    n = int(n_steps)
    q = float(quality)
    w_frac = max(0.0, min(1.0, float(warmup)))
    t_frac = max(0.0, min(1.0, float(tail)))
    dit_identity = is_dit and q <= 1.0 + 1e-6
    t_hi = 0.0 if dit_identity else max(0.0, min(1.0, (q - 1.0) / 0.20))

    # DiT q=1.0 uses head >= 25% (~65% full-CFG / 35% cond-only, zero tail drop, zero SSSI); q > 1.0 uses >= 30%.
    # Explicit warmup == 0.0 honors user override down to the 2-step minimum required to seed BCV history.
    head_floor = 0.25 if dit_identity else 0.30
    head_frac = max(w_frac, head_floor) if w_frac > 0.0 else 0.0
    head_end = min(n, max(2, round(head_frac * n)))

    tail_from = None
    if allow_tail_drop and not dit_identity:
        if t_frac <= 0.05 + 1e-6:
            drop_frac = 0.05 + (0.15 if is_dit else 0.05) * t_hi
            tail_from = max(head_end + 1, n - max(1, int(drop_frac * n + 0.49)))
        elif not is_dit and t_frac < 0.15:
            drop_cnt = max(0, round((0.15 - t_frac) * n * t_hi))
            if drop_cnt > 0:
                tail_from = max(head_end + 1, n - drop_cnt)

    if tail_from is not None and tail_from >= n:
        tail_from = None

    if tail_from is not None:
        mid_end = tail_from
        tail_anchors = ()
    else:
        mid_end = max(head_end, n - max(1, round(t_frac * n)))
        tail_anchors = range(mid_end, n)

    anchors = set(range(head_end))
    anchors.update(i for i in range(head_end, mid_end) if (i - head_end) % 2 == 1)
    if tail_from is not None and mid_end > head_end and (mid_end - head_end) % 2 == 1:
        anchors.add(mid_end - 1)  # close the final mid bridge before tail_from so no cond_only step goes unsmoothed
    anchors.update(tail_anchors)

    corr_steps = set()
    if allow_corrector and t_hi > 0.0:
        saved_uncond = n - len(anchors)
        max_corr = max(0, (saved_uncond + 1) // 2)
        cands = sorted(i for i in anchors if (head_end - 1) <= i < (mid_end - 1))
        n_corr = min(len(cands), round(t_hi * min(len(cands), max_corr)))
        if n_corr > 0:
            if n_corr >= len(cands):
                corr_steps = set(cands)
            else:
                step = len(cands) / float(n_corr)
                corr_steps = {cands[min(len(cands) - 1, int(k * step))] for k in range(n_corr)}

    return {
        "u_anchors": anchors,
        "tail_from": tail_from,
        "corr_steps": corr_steps,
        "sssi_strength": 0.0 if dit_identity else sssi_strength_for(q),
    }


def _ancestral_step(sigma_from: float, sigma_to: float, eta: float) -> tuple:
    if sigma_from <= 0.0 or sigma_to <= 0.0 or eta <= 0.0 or sigma_to >= sigma_from:
        return sigma_to, 0.0
    s_up = min(sigma_to, eta * math.sqrt((sigma_to * sigma_to) * (sigma_from * sigma_from - sigma_to * sigma_to) / (sigma_from * sigma_from)))
    s_down = math.sqrt(max(0.0, sigma_to * sigma_to - s_up * s_up))
    return s_down, s_up


def _euler_step_params(eff_kind: str, sc: float, sn: float, eta: float, is_flow: bool) -> tuple:
    if eff_kind == "euler":
        return sn, 0.0, 1.0, is_flow
    if eff_kind == "euler_ancestral":
        s_down, s_up = _ancestral_step(sc, sn, eta)
        return s_down, s_up, 1.0, False
    s_down = sn * (1.0 + (sn / sc - 1.0) * eta)
    alpha_ip1, alpha_down = 1.0 - sn, 1.0 - s_down
    renoise = math.sqrt(max(0.0, sn * sn - (s_down * s_down) * (alpha_ip1 * alpha_ip1) / max(alpha_down * alpha_down, 1e-12)))
    scale_rf = (alpha_ip1 / alpha_down) if alpha_down > 1e-6 else 1.0
    return s_down, (renoise if eta > 0.0 else 0.0), scale_rf, True


def _dpm2m_step(xv: torch.Tensor, dv: torch.Tensor, od, sc: float, sn: float, sp) -> torch.Tensor:
    if sn <= 0.0 or sc <= 0.0:
        return dv
    tc, tn = -math.log(sc), -math.log(sn)
    h = tn - tc
    if od is None or sp is None or sp <= 0.0 or abs(h) < 1e-8:
        return (sn / sc) * xv - math.expm1(-h) * dv
    r = (tc - (-math.log(sp))) / h
    if abs(r) < 1e-6:
        return (sn / sc) * xv - math.expm1(-h) * dv
    den_d = (1.0 + 1.0 / (2.0 * r)) * dv - (1.0 / (2.0 * r)) * od
    return (sn / sc) * xv - math.expm1(-h) * den_d


def _etd2rk_step(xv: torch.Tensor, d1: torch.Tensor, d2: torch.Tensor, sc: float, sn: float) -> torch.Tensor:
    if sn <= 0.0 or sc <= 0.0:
        return d1
    h = -math.log(sn) - (-math.log(sc))
    phi1 = -math.expm1(-h)
    if abs(h) < 1e-6:
        return (sn / sc) * xv + phi1 * d1
    phi2 = 1.0 - phi1 / h
    return (sn / sc) * xv + (phi1 - phi2) * d1 + phi2 * d2


def _default_noise_sampler(x: torch.Tensor, original=None, seed=None):
    # Unwrap @torch.no_grad() so __globals__ resolves to k_diffusion.sampling (where TorchHijack(p) replaces torch).
    fn_orig = inspect.unwrap(original) if original is not None else None
    g = getattr(fn_orig, "__globals__", None) or {}
    fn = g.get("default_noise_sampler")
    if callable(fn):
        if seed is not None:
            try:
                if "seed" in inspect.signature(fn).parameters:
                    return fn(x, seed=seed)
            except (TypeError, ValueError):
                pass
        return fn(x)
    t_mod = g.get("torch", torch)
    return lambda sigma, sigma_next: t_mod.randn_like(x)


def _resolve_trange(original):
    fn_orig = inspect.unwrap(original) if original is not None else None
    tr = (getattr(fn_orig, "__globals__", None) or {}).get("trange")
    if callable(tr):
        return tr
    try:
        from tqdm.auto import trange as _trange

        return _trange
    except Exception:
        return lambda n, disable=False: range(n)


def _is_reforge_noop_pre_cfg(fn) -> bool:
    # Modern reForge unconditionally attaches edit_strength_pre_cfg, which is a no-op when prompt strength == 1.0.
    return getattr(fn, "__name__", None) == "edit_strength_pre_cfg" and getattr(fn, "__module__", None) == "modules_forge.forge_sampler"


def _opts_block_bcv(opts) -> bool:
    if not opts:
        return False
    if any(opts.get(k) for k in _BLOCKING_MODEL_OPTS):
        return True
    pre = opts.get("sampler_pre_cfg_function")
    if pre:
        items = pre if isinstance(pre, (list, tuple)) else (pre,)
        if any(not _is_reforge_noop_pre_cfg(fn) for fn in items):
            return True
    return False


def _is_plain_cond_pair(cond, uncond, model_options: dict) -> bool:
    if _opts_block_bcv(model_options):
        return False
    if not (isinstance(cond, (list, tuple)) and isinstance(uncond, (list, tuple)) and len(cond) == 1 and len(uncond) == 1):
        return False
    c0, u0 = cond[0], uncond[0]
    if not (isinstance(c0, dict) and isinstance(u0, dict)):
        return False
    if not math.isclose(float(c0.get("strength", 1.0)), 1.0, rel_tol=1e-4, abs_tol=1e-4):
        return False
    return not any(
        item.get(k) is not None
        for item in (c0, u0)
        for k in ("control", "batch_indices", "area", "mask", "hooks", "timestep_start", "timestep_end")
    )


def _read_effective_cfg(model, extra_args: dict = None, *, cond_scale=None, multi_max: bool = False):
    c_scale = cond_scale if cond_scale is not None else (extra_args or {}).get("cond_scale")
    if c_scale is None:
        c_scale = getattr(model, "cfg", None)
        if c_scale is None:
            c_scale = getattr(getattr(model, "inner_model", None), "cfg", None)
    proc = getattr(model, "p", None)
    if proc is not None:
        if getattr(proc, "is_hr_pass", False) and (hr_cfg := getattr(proc, "hr_cfg", None)):
            c_scale = hr_cfg
        if getattr(model, "_refiner_pass", False) and (ref_cfg := getattr(proc, "refiner_cfg", None)):
            c_scale = ref_cfg
    if (ref_scale := getattr(model, "_refiner_cfg_scale", None)) is not None:
        c_scale = ref_scale
    try:
        mult_raw = getattr(model, "cond_scale_miltiplier", None)
        mult = 1.0 if mult_raw is None else float(mult_raw)
        if isinstance(c_scale, torch.Tensor):
            if c_scale.numel() == 1:
                return float(c_scale.reshape(-1)[0].item()) * mult
            if multi_max and c_scale.numel() > 1:
                return float(c_scale.max().item()) * mult
            return None
        return float(c_scale) * mult if c_scale is not None else None
    except (TypeError, ValueError):
        return None


def _has_active_refiner(model) -> bool:
    proc = getattr(model, "p", None)
    if proc is not None and getattr(proc, "refiner_checkpoint_info", None) is not None:
        return True
    return getattr(model, "refiner_checkpoint_info", None) is not None


class BcvController:
    def __init__(self):
        self.reset()

    def reset(self):
        self.mode = "off"  # "off" | "passive_sssi" | "anchor" | "cond_only" | "corrector"
        self._in_call = False
        self.dd = None
        self.last_dc = None
        self.last_du = None
        self.expected_model = None
        self.aborted = False
        self.b2_calls = 0
        self.b1_calls = 0
        self.corr_calls = 0
        self.sssi_calls = 0

    def handle_calc_cond(self, original, model, cond, uncond, x_in, timestep, model_options, *, list_return: bool = False):
        def _call(c, u):
            return original(model, [c, u], x_in, timestep, model_options) if list_return else original(model, c, u, x_in, timestep, model_options)

        mode = self.mode
        if self._in_call or mode == "off" or self.aborted or (self.expected_model is not None and model is not self.expected_model):
            return _call(cond, uncond)

        self._in_call = True
        try:
            if mode == "passive_sssi":
                res = _call(cond, uncond)
                if cond:
                    oc = res[0]
                    self.last_dc = oc.float().detach() if isinstance(oc, torch.Tensor) else None
                return res

            if not _is_plain_cond_pair(cond, uncond, model_options) or (
                mode in ("cond_only", "corrector") and self.dd is not None and tuple(self.dd.shape) != tuple(x_in.shape)
            ):
                self.aborted = True
                self.last_dc = self.last_du = None
                return _call(cond, uncond)

            if mode in ("cond_only", "corrector"):
                res = _call(cond, None)
                oc = res[0]
                self.last_dc = oc.float().detach()
                dd = self.dd
                ou = oc if dd is None else (oc.float() - dd).to(oc.dtype)
                if mode == "corrector":
                    self.corr_calls += 1
                else:
                    self.b1_calls += 1
                return [oc, ou] if list_return else (oc, ou)

            res = _call(cond, uncond)
            oc, ou = res[0], res[1]
            self.last_dc = oc.float().detach()
            self.last_du = ou.float().detach() if isinstance(ou, torch.Tensor) else None
            self.b2_calls += 1
            return res
        finally:
            self._in_call = False

    @torch.no_grad()
    def run_sampler(
        self,
        kind: str,
        original,
        model,
        x: torch.Tensor,
        sigmas: torch.Tensor,
        *,
        pass_obj,
        is_dit: bool,
        is_flow: bool,
        warmup: float,
        tail: float,
        quality: float,
        allow_corrector: bool,
        get_prompt_sig,
        is_pass_live,
        extra_args=None,
        callback=None,
        disable=None,
        eta: float = 1.0,
        s_noise: float = 1.0,
        s_churn: float = 0.0,
        rf_noise_scale: float = 1.0,
        noise_sampler=None,
        orig_args=(),
        orig_kwargs=None,
    ):
        orig_kwargs = {} if orig_kwargs is None else orig_kwargs
        n = len(sigmas) - 1
        if (
            n < 1
            or s_churn > 0.0
            or getattr(model, "classic_ddim_eps_estimation", False)
            or getattr(model, "image_cfg_scale", None) is not None
            or getattr(model, "mask", None) is not None
        ):
            return original(*orig_args, **orig_kwargs)

        eff_kind = "euler_ancestral_RF" if (kind == "euler_ancestral" and is_flow) else kind
        use_bcv = wants_bcv_rts(is_dit, quality)
        sssi_str = sssi_strength_for(quality) if eff_kind != "dpmpp_2m" else 0.0
        c_scale = _read_effective_cfg(model, extra_args)
        extra_args = {} if extra_args is None else extra_args

        if use_bcv:
            proc = getattr(model, "p", None)
            perp_scale = (
                getattr(proc, "hr_perp_neg_scale", 0.0) if getattr(proc, "is_hr_pass", False) else getattr(proc, "perp_neg_scale", 0.0)
            ) if proc is not None else 0.0
            if (
                n < MIN_BCV_STEPS
                or c_scale is None
                or c_scale <= 1.01
                or (perp_scale or 0.0) > 0.0
                or (extra_args.get("s_min_uncond") or 0.0) > 0.0
                or _opts_block_bcv(getattr(pass_obj.patcher, "model_options", None))
            ):
                use_bcv = False
            else:
                try:
                    from modules import shared

                    if (
                        (getattr(shared.opts, "skip_early_cond", 0.0) or 0.0) > 0.0
                        or (getattr(shared.opts, "s_min_uncond", 0.0) or 0.0) > 0.0
                        or getattr(shared.opts, "epsilon_scaling_enabled", False)
                    ):
                        use_bcv = False
                except Exception:
                    pass

        if not use_bcv and sssi_str <= 0.0:
            return original(*orig_args, **orig_kwargs)

        # Single D2H read avoids 2 GPU syncs per step inside the sampler loop.
        sig_vals = sigmas.detach().float().cpu().tolist()
        s_in = x.new_ones([x.shape[0]])
        eff_s_noise = s_noise * rf_noise_scale if eff_kind == "euler_ancestral_RF" else s_noise
        is_anc = eff_kind in ("euler_ancestral", "euler_ancestral_RF")
        ns = _default_noise_sampler(x, original, seed=extra_args.get("seed")) if (noise_sampler is None and is_anc) else noise_sampler
        trange_fn = _resolve_trange(original)

        def _emit_cb(i: int, den: torch.Tensor):
            if callback is not None:
                callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigmas[i], "denoised": den})

        def _draw_noise(i: int, sc: float, sn: float):
            if not is_anc or sn <= 0.0 or sc <= 0.0:
                return None
            if eff_kind == "euler_ancestral_RF":
                return ns(sigmas[i], sigmas[i + 1]) if eta > 0.0 else None
            s_down, s_up = _ancestral_step(sc, sn, eta)
            return ns(sigmas[i], sigmas[i + 1]) if (s_down > 0.0 and s_up > 0.0) else None

        def _integrate(xv, den, dc, dc2, den2, sc, sn, z, od, sp, *, sssi_active: bool, sssi_w: float, count_sssi: bool = False):
            if sn <= 0.0 or sc <= 0.0:
                return den
            if eff_kind == "dpmpp_2m":
                return _etd2rk_step(xv, den, den2, sc, sn) if (dc2 is not None and den2 is not None) else _dpm2m_step(xv, den, od, sc, sn, sp)
            s_down, s_up, scale_rf, sssi_flow = _euler_step_params(eff_kind, sc, sn, eta, is_flow)
            if eff_kind == "euler_ancestral" and s_down <= 0.0:
                return den
            if dc2 is not None and den2 is not None and s_down > 0.0:
                d1 = (xv - den) / sc
                x_pred = xv + d1 * (s_down - sc)
                d2 = (x_pred - den2) / s_down
                yc = xv + 0.5 * (d1 + d2) * (s_down - sc)
                dc_eff = 0.5 * (dc + dc2) if dc is not None else dc2
            elif eff_kind == "euler_ancestral_RF":
                r = s_down / sc
                yc = r * xv + (1.0 - r) * den
                dc_eff = dc
            else:
                yc = xv + ((xv - den) / sc) * (s_down - sc)
                dc_eff = dc
            if sssi_active and dc_eff is not None and s_down > 0.0:
                yc_out = sssi_stein_midhf(yc, xv, dc_eff, sc, s_down, is_flow=sssi_flow, strength=sssi_w)
                if count_sssi and yc_out is not yc:
                    self.sssi_calls += 1
                yc = yc_out
            if scale_rf != 1.0:
                yc = scale_rf * yc
            if s_up > 0.0 and z is not None:
                return yc + z * eff_s_noise * s_up
            return yc

        self.reset()
        self.expected_model = pass_obj.patcher.model

        if not use_bcv:
            c_is_one = c_scale is not None and abs(c_scale - 1.0) <= 0.01
            try:
                for i in trange_fn(n, disable=disable):
                    sc, sn = sig_vals[i], sig_vals[i + 1]
                    live = is_pass_live()
                    self.mode = "passive_sssi" if live else "off"
                    self.last_dc = None
                    den = model(x, sigmas[i] * s_in, **extra_args)
                    _emit_cb(i, den)
                    dc = self.last_dc if self.last_dc is not None else (den.float() if c_is_one else None)
                    z_i = _draw_noise(i, sc, sn)
                    x = _integrate(
                        x, den, dc, None, None, sc, sn, z_i, None, None,
                        sssi_active=live and is_pass_live(), sssi_w=sssi_str, count_sssi=True,
                    )
                return x
            finally:
                if self.expected_model is pass_obj.patcher.model:
                    pass_obj.note_bcv_stats(self.b2_calls, self.b1_calls, self.corr_calls, self.sssi_calls)
                self.reset()

        allow_tail_drop = sig_vals[-1] <= 1e-4
        plan = plan_bcv_schedule(
            n, warmup, tail, quality, is_dit=is_dit, allow_corrector=allow_corrector, allow_tail_drop=allow_tail_drop,
        )
        u_set = plan["u_anchors"]
        tail_from = plan["tail_from"]
        corr_set = plan["corr_steps"]
        last_anchor = max((k for k in u_set if tail_from is None or k < tail_from), default=-1)
        use_sssi = eff_kind != "dpmpp_2m" and plan["sssi_strength"] > 0.0
        sssi_str = plan["sssi_strength"]
        has_refiner = _has_active_refiner(model)

        dd_l, dd_v = [], []
        b_state, bridge, bridge_prompt = None, [], None
        last_prompt, prompt_changes = None, 0
        old_den = s_prev = None

        def _note_prompt():
            nonlocal last_prompt, prompt_changes
            cur = get_prompt_sig()
            if cur is not None and last_prompt is not None and cur != last_prompt:
                prompt_changes += 1
                dd_l.clear()
                dd_v.clear()
                if prompt_changes >= 2:
                    self.aborted = True
            if cur is not None:
                last_prompt = cur
            return cur

        def _corrector_call(xv, den, sc, sn, od, sp):
            if sc <= 0.0 or sn <= 0.0:
                return None, None
            if eff_kind == "dpmpp_2m":
                s2 = sn
                x_pred = _dpm2m_step(xv, den, od, sc, sn, sp)
            else:
                s2, _, _, _ = _euler_step_params(eff_kind, sc, sn, eta, is_flow)
                if s2 <= 0.0:
                    return None, None
                x_pred = xv + ((xv - den) / sc) * (s2 - sc)
            self.mode = "corrector"
            self.dd = None if not dd_l else bcv_causal(dd_l, dd_v, lam_coord(s2, is_flow=is_flow))
            self.last_dc = None
            saved_step = getattr(model, "step", None)
            if saved_step is not None:
                model.step = max(0, saved_step - 1)
            try:
                den2 = model(x_pred, sigmas.new_tensor(s2) * s_in, **extra_args)
            finally:
                if saved_step is not None:
                    model.step = saved_step
            return self.last_dc, den2

        pass_obj.bcv_owns = True
        try:
            for i in trange_fn(n, disable=disable):
                sc, sn = sig_vals[i], sig_vals[i + 1]
                live = is_pass_live() and not self.aborted
                if not live:
                    bridge.clear()
                    dd_l.clear()
                    dd_v.clear()
                    b_state = None
                    self.mode = "off"
                    pass_obj.bcv_owns = False
                    den = model(x, sigmas[i] * s_in, **extra_args)
                    _emit_cb(i, den)
                    z_i = _draw_noise(i, sc, sn)
                    x = _integrate(x, den, None, None, None, sc, sn, z_i, old_den, s_prev, sssi_active=False, sssi_w=0.0)
                    old_den, s_prev = den, sc
                    continue

                li = lam_coord(sc, is_flow=is_flow)
                is_tail = tail_from is not None and i >= tail_from
                is_u = ((i in u_set) and not is_tail) or (not dd_l and not is_tail)

                if is_u:
                    self.mode = "anchor"
                    self.dd = self.last_dc = self.last_du = None
                    den = model(x, sigmas[i] * s_in, **extra_args)
                    _emit_cb(i, den)
                    dc, du = self.last_dc, self.last_du
                    z_i = _draw_noise(i, sc, sn)
                    if self.aborted or dc is None or du is None or not is_pass_live():
                        bridge.clear()
                        dd_l.clear()
                        dd_v.clear()
                        b_state = None
                        x = _integrate(
                            x, den, dc, None, None, sc, sn, z_i, old_den, s_prev,
                            sssi_active=use_sssi and is_pass_live() and not self.aborted, sssi_w=sssi_str, count_sssi=True,
                        )
                        old_den, s_prev = den, sc
                        continue
                    dd = dc - du
                    cur_prompt = _note_prompt()
                    if not self.aborted and bridge and dd_l and cur_prompt == bridge_prompt:
                        if eff_kind == "dpmpp_2m":
                            xr, od_r, sp_r = b_state
                        else:
                            xr, od_r, sp_r = b_state, None, None
                        for (bs, bsn, bdc, bz, bc_scale) in bridge:
                            dd_r = bcv_rts(dd_l, dd_v, li, dd, lam_coord(bs, is_flow=is_flow))
                            den_r = (bdc + (bc_scale - 1.0) * dd_r).to(x.dtype)
                            xr = _integrate(xr, den_r, bdc, None, None, bs, bsn, bz, od_r, sp_r, sssi_active=use_sssi, sssi_w=sssi_str)
                            od_r, sp_r = den_r, bs
                        x = xr
                        if eff_kind == "dpmpp_2m":
                            old_den, s_prev = od_r, sp_r
                    bridge.clear()
                    b_state = None
                    bridge_prompt = cur_prompt
                    if not self.aborted:
                        dd_l.append(li)
                        dd_v.append(dd)
                        if len(dd_l) > 2:
                            dd_l.pop(0)
                            dd_v.pop(0)
                    dc2 = den2 = None
                    if i in corr_set and sn > 0.0 and not has_refiner and is_pass_live() and not self.aborted:
                        dc2, den2 = _corrector_call(x, den, sc, sn, old_den, s_prev)
                    x = _integrate(
                        x, den, dc, dc2, den2, sc, sn, z_i, old_den, s_prev,
                        sssi_active=use_sssi and is_pass_live() and not self.aborted, sssi_w=sssi_str, count_sssi=True,
                    )
                    old_den, s_prev = den, sc
                else:
                    can_bridge = not is_tail and i < last_anchor
                    if not bridge and can_bridge:
                        b_state = (x, old_den, s_prev) if eff_kind == "dpmpp_2m" else x
                        if bridge_prompt is None:
                            bridge_prompt = get_prompt_sig()
                    self.mode = "cond_only"
                    self.dd = None if (is_tail or not dd_l) else bcv_causal(dd_l, dd_v, li)
                    self.last_dc = None
                    den = model(x, sigmas[i] * s_in, **extra_args)
                    _emit_cb(i, den)
                    dc = self.last_dc
                    z_i = _draw_noise(i, sc, sn)
                    cur_prompt = _note_prompt()
                    if self.aborted or cur_prompt != bridge_prompt:
                        bridge.clear()
                        b_state = None
                    elif can_bridge and dc is not None and b_state is not None and is_pass_live():
                        cfg_step = _read_effective_cfg(model, extra_args)
                        bridge.append((sc, sn, dc, z_i, c_scale if cfg_step is None else cfg_step))
                    x = _integrate(
                        x, den, dc, None, None, sc, sn, z_i, old_den, s_prev,
                        sssi_active=use_sssi and is_pass_live() and not self.aborted, sssi_w=sssi_str, count_sssi=True,
                    )
                    old_den, s_prev = den, sc
            return x
        finally:
            pass_obj.bcv_owns = False
            if self.expected_model is pass_obj.patcher.model:
                pass_obj.note_bcv_stats(self.b2_calls, self.b1_calls, self.corr_calls, self.sssi_calls)
            self.reset()
