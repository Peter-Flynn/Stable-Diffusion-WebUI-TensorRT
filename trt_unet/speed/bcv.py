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
SSSI_DIT_EULER_STRENGTH = 1.10
SSSI_DIT_EULER_G_MAX = 1.22
SSSI_RINGS = 16
# Low-frequency rings k < 3 stay untouched so composition and contrast never shift.
SSSI_MIN_RING = 3
SHSLG_WEIGHT = 0.45
SHSLG_BLUR_ALPHA = 0.75
SHSLG_CUTOFF = 0.20
HYBRID_REGIME_SPLIT = 0.62
RHO_MIN, RHO_MAX = 0.50, 1.0
MIN_BCV_STEPS = 8
# Above this bin count (e.g. PixelDiT pixel-space grids), scatter_add_ avoids allocating a dense projection matrix.
_PROJ_MAX_BINS = 65536
_BLOCKING_MODEL_OPTS = (
    "model_function_wrapper",
    "tiled_diffusion",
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


def _sigma_mid(sc: float, s_end: float, *, is_flow: bool) -> float:
    if is_flow:
        lm = 0.5 * (lam_coord(sc, is_flow=True) + lam_coord(s_end, is_flow=True))
        return 1.0 / (1.0 + math.exp(max(-40.0, min(40.0, lm))))
    return math.sqrt(max(sc * s_end, 0.0))


def _local_randn(x: torch.Tensor, step: int, base_seed: int) -> torch.Tensor:
    # Step-indexed local generator preserves the host sampler's outer RNG stream across q in [1.0, 1.2].
    seed = ((int(base_seed) & 0xFFFFFFFF) * 2654435761 + (int(step) + 1) * 1013904223) & 0x7FFFFFFF
    try:
        gen = torch.Generator(device=x.device)
        gen.manual_seed(seed)
        return torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=gen)
    except (RuntimeError, TypeError):
        gen = torch.Generator()
        gen.manual_seed(seed)
        return torch.randn(x.shape, dtype=x.dtype, generator=gen).to(x.device)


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
    min_step: float = None,
    ref_chord: torch.Tensor = None,
) -> torch.Tensor:
    # Restores mid/HF (k >= 3) MMSE shell variance strictly on the conditional reference chord (or 2M conditional
    # trajectory step when ref_chord is provided), keeping delta_cfg and low frequencies untouched.
    alpha_cur = (1.0 - sigma_cur) if is_flow else 1.0
    alpha_down = (1.0 - sigma_down) if is_flow else 1.0
    step_floor = (0.03 if is_flow else 0.05) if min_step is None else float(min_step)
    if (
        strength <= 0.0
        or sigma_down <= 1e-5
        or sigma_cur <= 1e-6
        or sigma_down >= sigma_cur
        or alpha_cur <= 0.05
        or (step_floor > 0.0 and 1.0 - (sigma_down / sigma_cur) < step_floor)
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
    ref4 = None
    if ref_chord is not None:
        r4, _ = _squeeze_5d(ref_chord.float())
        if r4.shape == y4.shape:
            ref4 = r4
    idx, idx_flat, pw_2d, proj_t, dof = _sssi_rings(h, w, n_rings, y4.device)
    if ref4 is not None:
        fall = torch.fft.rfft2(torch.cat((x4, dc4, y4, ref4), dim=0), norm="ortho")
        fx, fdc, fy, fref = fall[:b], fall[b : 2 * b], fall[2 * b : 3 * b], fall[3 * b :]
    else:
        fall = torch.fft.rfft2(torch.cat((x4, dc4, y4), dim=0), norm="ortho")
        fx, fdc, fy = fall[:b], fall[b : 2 * b], fall[2 * b :]
        r_ratio = sigma_down / sigma_cur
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


def wants_bcv_rts(is_dit: bool, quality: float, kind: str = "") -> bool:
    q = float(quality)
    if not is_dit and kind == "dpmpp_2m":
        return False
    return q > 1.0 + 1e-6 or (is_dit and q >= 1.0 - 1e-6)


def _hi_strategy(is_dit: bool, kind: str) -> str:
    if is_dit:
        return "hybrid_b2" if kind in ("euler_ancestral", "euler_ancestral_RF") else "mid_b1"
    return "" if kind == "dpmpp_2m" else "shslg"


def _pick_even(cands: list, count: int) -> set:
    m = len(cands)
    if count <= 0 or m == 0:
        return set()
    if count >= m:
        return set(cands)
    if count == 1:
        return {cands[m // 2]}
    return {cands[round(k * (m - 1) / float(count - 1))] for k in range(count)}


def select_extra_steps(
    strategy: str,
    cands: list,
    n_steps: int,
    saved_uncond: int,
    t_hi: float,
    rho: float = RHO_MIN,
    *,
    used: int = 0,
) -> set:
    if not strategy or not cands or t_hi <= 0.0:
        return set()
    n = int(n_steps)
    s = max(0, int(saved_uncond))
    r = max(RHO_MIN, min(RHO_MAX, float(rho)))
    if strategy == "mid_b1":
        target = round(round(0.55 * s) * t_hi)
        cap = max(0, math.floor(((1.0 - r) * s - 0.05 * n) / r))
        total = min(target, cap)
    elif strategy == "hybrid_b2":
        target = round(int(0.45 * s) * t_hi)
        # 2.5% floor preserves K=4/9 on L4 (rho~0.50 -> 1.03-1.05x) while trimming K on higher-rho GPUs.
        cap = max(0, math.floor((1.0 - r) * s - 0.025 * n))
        total = min(target, cap)
    elif strategy == "shslg":
        total = round(0.48 * n * t_hi)
    else:
        return set()
    return _pick_even(cands, max(0, total - int(used)))


def plan_bcv_schedule(
    n_steps: int,
    warmup: float,
    tail: float,
    quality: float,
    *,
    is_dit: bool,
    kind: str = "euler",
    allow_tail_drop: bool = True,
    rho: float = RHO_MIN,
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
        # Close the final mid bridge before tail_from so no cond_only step goes unsmoothed.
        anchors.add(mid_end - 1)
    anchors.update(tail_anchors)

    strategy = _hi_strategy(is_dit, kind) if t_hi > 0.0 else ""
    saved_uncond = max(0, n - len(anchors))
    if strategy in ("mid_b1", "hybrid_b2"):
        extra_cands = sorted(
            i for i in anchors
            if i >= head_end and i < n - 1 and (tail_from is None or i < tail_from) and 0.30 - 1e-9 <= (i / float(n)) <= 0.86 + 1e-9
        )
    elif strategy == "shslg":
        shslg_start = max(0.15, w_frac)
        extra_cands = [
            i for i in range(n - 1)
            if (tail_from is None or i < tail_from) and shslg_start - 1e-9 <= (i / float(n)) <= 0.88 + 1e-9
        ]
    else:
        extra_cands = []

    extra_steps = select_extra_steps(strategy, extra_cands, n, saved_uncond, t_hi, rho)
    if dit_identity or t_hi <= 0.0:
        sssi_str, sssi_g_max = (0.0 if dit_identity else sssi_strength_for(q)), SSSI_G_MAX
    elif is_dit and kind == "euler":
        sssi_str, sssi_g_max = SSSI_DIT_EULER_STRENGTH * t_hi, SSSI_DIT_EULER_G_MAX
    elif strategy:
        sssi_str, sssi_g_max = SSSI_DEFAULT_STRENGTH * t_hi, SSSI_G_MAX
    else:
        sssi_str, sssi_g_max = 0.0, SSSI_G_MAX

    return {
        "u_anchors": anchors,
        "head_end": head_end,
        "tail_from": tail_from,
        "strategy": strategy,
        "t_hi": t_hi,
        "extra_cands": extra_cands,
        "extra_steps": extra_steps,
        "sssi_strength": sssi_str,
        "sssi_g_max": sssi_g_max,
        "shslg_weight": SHSLG_WEIGHT * t_hi if strategy == "shslg" else 0.0,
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


class _RhoTimer:
    # Samples up to 3 warm B=2 and 4 B=1 calls with async CUDA events; min() discards cold Myelin/graph-capture spikes.
    __slots__ = ("_dev", "_pending", "_q_b2", "_q_b1", "n_b1", "t_b2", "t_b1")

    def __init__(self, device):
        self._dev = device
        self._pending = []
        self._q_b2 = self._q_b1 = self.n_b1 = 0
        self.t_b2 = self.t_b1 = None

    def _record(self, is_b2: bool, dt: float):
        if dt <= 0.0:
            return
        if is_b2:
            self.t_b2 = dt if self.t_b2 is None else min(self.t_b2, dt)
        else:
            self.n_b1 += 1
            self.t_b1 = dt if self.t_b1 is None else min(self.t_b1, dt)

    def call(self, is_b2: bool, skip: bool, fn):
        if skip or (self._q_b2 >= 3 if is_b2 else self._q_b1 >= 4):
            return fn()
        if is_b2:
            self._q_b2 += 1
        else:
            self._q_b1 += 1
        stream = torch.cuda.current_stream(self._dev)
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record(stream)
        out = fn()
        e.record(stream)
        self._pending.append((is_b2, s, e))
        return out

    def rho(self, *, sync_first: bool = False, min_b1: int = 1):
        if self._pending:
            rest = []
            for is_b2, s, e in self._pending:
                if e.query():
                    self._record(is_b2, float(s.elapsed_time(e)))
                else:
                    rest.append((is_b2, s, e))
            self._pending = rest
            if sync_first and (self.t_b2 is None or self.n_b1 < min_b1) and self._pending:
                still = []
                for is_b2, s, e in self._pending:
                    if (is_b2 and self.t_b2 is None) or (not is_b2 and self.n_b1 < min_b1):
                        e.synchronize()
                        self._record(is_b2, float(s.elapsed_time(e)))
                    else:
                        still.append((is_b2, s, e))
                self._pending = still
        if self.t_b2 is None or self.t_b1 is None or self.n_b1 < min_b1 or self.t_b2 <= 0.0:
            return None
        return max(RHO_MIN, min(RHO_MAX, self.t_b1 / self.t_b2))


class BcvController:
    def __init__(self):
        self.reset()

    def reset(self):
        self.mode = "off"  # "off" | "passive_sssi" | "anchor" | "cond_only" | "corrector" | "corrector_b2"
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

    @property
    def is_bcv_active(self) -> bool:
        return self.mode not in ("off", "passive_sssi")

    def abort_if_active(self, model):
        if self.is_bcv_active and not self._in_call and (self.expected_model is None or model is self.expected_model):
            self.aborted = True
            self.last_dc = self.last_du = None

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
            if mode == "corrector_b2":
                self.corr_calls += 1
            else:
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
        is_hi = float(quality) > 1.0 + 1e-6
        use_bcv = wants_bcv_rts(is_dit, quality, eff_kind)
        sssi_str = sssi_strength_for(quality) if (not is_hi and eff_kind != "dpmpp_2m") else 0.0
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

        # At q > 1.0, never fall into passive_sssi when BCV stands down (e.g. CFG=1.0 DiTs or UNet DPM++ 2M).
        if not use_bcv and (is_hi or sssi_str <= 0.0):
            return original(*orig_args, **orig_kwargs)

        # Single D2H read avoids 2 GPU syncs per step inside the sampler loop.
        sig_vals = sigmas.detach().float().cpu().tolist()
        s_in = x.new_ones([x.shape[0]])
        eff_s_noise = s_noise * rf_noise_scale if eff_kind == "euler_ancestral_RF" else s_noise
        is_anc = eff_kind in ("euler_ancestral", "euler_ancestral_RF")
        raw_seed = extra_args.get("seed")
        if raw_seed is None:
            proc = getattr(model, "p", None)
            seeds = getattr(proc, "seeds", None)
            raw_seed = seeds[0] if isinstance(seeds, (list, tuple)) and seeds else getattr(proc, "seed", None)
        base_seed = int(raw_seed) if isinstance(raw_seed, (int, float)) else 0
        ns = _default_noise_sampler(x, original, seed=extra_args.get("seed")) if (noise_sampler is None and is_anc) else noise_sampler
        trange_fn = _resolve_trange(original)
        set_shslg = getattr(pass_obj, "set_bcv_shslg", None)
        if not callable(set_shslg):
            set_shslg = None

        sssi_g_max = SSSI_G_MAX
        sssi_min_step = 0.0 if is_hi else None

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

        def _apply_sssi(yc, xv, x0_c, sc_s: float, sd_s: float, *, sssi_flow: bool, sssi_w: float, ref_chord=None, count_sssi: bool = False):
            if x0_c is None or sd_s <= 0.0 or sssi_w <= 0.0:
                return yc
            yc_out = sssi_stein_midhf(
                yc, xv, x0_c, sc_s, sd_s,
                is_flow=sssi_flow, g_max=sssi_g_max, strength=sssi_w, min_step=sssi_min_step, ref_chord=ref_chord,
            )
            if count_sssi and yc_out is not yc:
                self.sssi_calls += 1
            return yc_out

        def _integrate(xv, den, dc, sc: float, sn: float, z, od, odc, sp, *, sssi_active: bool, sssi_w: float, eta_override=None, count_sssi: bool = False):
            if sn <= 0.0 or sc <= 0.0:
                return den
            if eff_kind == "dpmpp_2m":
                yc = _dpm2m_step(xv, den, od, sc, sn, sp)
                if sssi_active and dc is not None:
                    ref_c = _dpm2m_step(xv, dc, odc, sc, sn, sp)
                    yc = _apply_sssi(yc, xv, dc, sc, sn, sssi_flow=is_flow, sssi_w=sssi_w, ref_chord=ref_c, count_sssi=count_sssi)
                return yc
            cur_eta = eta if eta_override is None else eta_override
            s_down, s_up, scale_rf, sssi_flow = _euler_step_params(eff_kind, sc, sn, cur_eta, is_flow)
            if eff_kind == "euler_ancestral" and s_down <= 0.0:
                return den
            r = s_down / sc
            yc = r * xv + (1.0 - r) * den
            if sssi_active and dc is not None and s_down > 0.0:
                yc = _apply_sssi(yc, xv, dc, sc, s_down, sssi_flow=sssi_flow, sssi_w=sssi_w, count_sssi=count_sssi)
            if scale_rf != 1.0:
                yc = scale_rf * yc
            if s_up > 0.0 and z is not None:
                return yc + z * eff_s_noise * s_up
            return yc

        self.reset()
        self.expected_model = pass_obj.patcher.model
        pass_obj.bcv_owns = use_bcv
        rho_timer = None
        rho_key = tuple(x.shape)
        rho_min_samples = 3 if n >= 12 else 2
        try:
            if not use_bcv:
                c_is_one = c_scale is not None and abs(c_scale - 1.0) <= 0.01
                for i in trange_fn(n, disable=disable):
                    sc, sn = sig_vals[i], sig_vals[i + 1]
                    live = is_pass_live()
                    self.mode = "passive_sssi" if live else "off"
                    self.last_dc = None
                    den = model(x, sigmas[i] * s_in, **extra_args)
                    _emit_cb(i, den)
                    dc, self.last_dc = self.last_dc, None
                    if dc is None and live and c_is_one:
                        dc = den.float()
                    z_i = _draw_noise(i, sc, sn)
                    x = _integrate(
                        x, den, dc, sc, sn, z_i, None, None, None,
                        sssi_active=live and is_pass_live(), sssi_w=sssi_str, count_sssi=True,
                    )
                return x

            trt_m = getattr(pass_obj, "model", None)
            rho_cache = getattr(trt_m, "_rho_cache", None)
            cached_rho = rho_cache.get(rho_key) if isinstance(rho_cache, dict) else None
            init_rho = RHO_MIN if cached_rho is None else cached_rho

            allow_tail_drop = sig_vals[-1] <= 1e-4
            plan = plan_bcv_schedule(
                n, warmup, tail, quality, is_dit=is_dit, kind=eff_kind, allow_tail_drop=allow_tail_drop, rho=init_rho,
            )
            u_set = plan["u_anchors"]
            head_end = plan["head_end"]
            tail_from = plan["tail_from"]
            strategy = plan["strategy"]
            t_hi = plan["t_hi"]
            extra_cands = plan["extra_cands"]
            extra_steps = plan["extra_steps"]
            shslg_w = plan["shslg_weight"]
            saved_uncond = max(0, n - len(u_set))
            last_anchor = max((k for k in u_set if tail_from is None or k < tail_from), default=-1)
            sssi_str = plan["sssi_strength"]
            sssi_g_max = plan["sssi_g_max"]
            use_sssi = sssi_str > 0.0
            has_refiner = _has_active_refiner(model)
            if strategy == "shslg" and hasattr(pass_obj, "bcv_shslg_needed"):
                pass_obj.bcv_shslg_needed = True

            rho_timer = _RhoTimer(x.device) if (x.is_cuda and strategy in ("mid_b1", "hybrid_b2") and extra_cands) else None
            first_cand = extra_cands[0] if extra_cands else n
            rho_synced = cached_rho is not None
            last_rho = init_rho
            extra_used = 0

            dd_l, dd_v = [], []
            b_state, bridge, bridge_prompt = None, [], None
            last_prompt, prompt_changes = None, 0
            old_den = old_dc = s_prev = None

            def _clear_bridge(*, drop_history: bool = False):
                nonlocal b_state
                bridge.clear()
                b_state = None
                if drop_history:
                    dd_l.clear()
                    dd_v.clear()

            def _push_dd(lam_v: float, dd_t: torch.Tensor):
                if dd_l and lam_v <= dd_l[-1] + 1e-6:
                    return
                dd_l.append(lam_v)
                dd_v.append(dd_t)
                if len(dd_l) > 2:
                    dd_l.pop(0)
                    dd_v.pop(0)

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

            def _call_model(is_b2: bool, skip_timing: bool, x_in, s_tensor):
                if rho_timer is None:
                    return model(x_in, s_tensor, **extra_args)
                return rho_timer.call(is_b2, skip_timing, lambda: model(x_in, s_tensor, **extra_args))

            def _midpoint_call(x_mid, s_mid: float, *, b2: bool):
                self.mode = "corrector_b2" if b2 else "corrector"
                self.dd = None if (b2 or not dd_l) else bcv_causal(dd_l, dd_v, lam_coord(s_mid, is_flow=is_flow))
                self.last_dc = self.last_du = None
                saved_step = getattr(model, "step", None)
                if saved_step is not None:
                    model.step = max(0, saved_step - 1)
                try:
                    s_t = sigmas.new_tensor(s_mid) * s_in
                    den_m = model(x_mid, s_t, **extra_args) if b2 else _call_model(False, False, x_mid, s_t)
                finally:
                    if saved_step is not None:
                        model.step = saved_step
                dc_m, du_m = self.last_dc, self.last_du
                self.last_dc = self.last_du = None
                return dc_m, du_m, den_m

            for i in trange_fn(n, disable=disable):
                sc, sn = sig_vals[i], sig_vals[i + 1]
                dc = None
                step_done = False
                if not (is_pass_live() and not self.aborted):
                    self.aborted = True
                    _clear_bridge(drop_history=True)
                    self.mode = "off"
                    pass_obj.bcv_owns = False
                    if hasattr(pass_obj, "bcv_shslg_needed"):
                        pass_obj.bcv_shslg_needed = False
                    if set_shslg is not None:
                        set_shslg(0.0)
                    den = model(x, sigmas[i] * s_in, **extra_args)
                    _emit_cb(i, den)
                    z_i = _draw_noise(i, sc, sn)
                    sssi_on = False
                else:
                    li = lam_coord(sc, is_flow=is_flow)
                    is_tail = tail_from is not None and i >= tail_from
                    is_u = ((i in u_set) and not is_tail) or (not dd_l and not is_tail)
                    if set_shslg is not None:
                        set_shslg(shslg_w if (strategy == "shslg" and i in extra_steps) else 0.0)
                    if is_u:
                        self.mode = "anchor"
                        self.dd = self.last_dc = self.last_du = None
                        den = _call_model(True, i == 0 and head_end > 2, x, sigmas[i] * s_in)
                        _emit_cb(i, den)
                        dc, du = self.last_dc, self.last_du
                        self.last_dc = self.last_du = None
                        z_i = _draw_noise(i, sc, sn)
                        if self.aborted or dc is None or du is None or not is_pass_live():
                            _clear_bridge(drop_history=True)
                        else:
                            dd = dc - du
                            cur_prompt = _note_prompt()
                            if not self.aborted and bridge and dd_l and cur_prompt == bridge_prompt:
                                if eff_kind == "dpmpp_2m":
                                    xr, od_r, odc_r, sp_r = b_state
                                else:
                                    xr, od_r, odc_r, sp_r = b_state, None, None, None
                                for (bs, bsn, bdc, bz, bc_scale) in bridge:
                                    dd_r = bcv_rts(dd_l, dd_v, li, dd, lam_coord(bs, is_flow=is_flow))
                                    den_r = (bdc + (bc_scale - 1.0) * dd_r).to(x.dtype)
                                    xr = _integrate(xr, den_r, bdc, bs, bsn, bz, od_r, odc_r, sp_r, sssi_active=use_sssi, sssi_w=sssi_str)
                                    od_r, odc_r, sp_r = den_r, bdc, bs
                                x = xr
                                if eff_kind == "dpmpp_2m":
                                    old_den, old_dc, s_prev = od_r, odc_r, sp_r
                            _clear_bridge()
                            bridge_prompt = cur_prompt
                            if not self.aborted:
                                _push_dd(li, dd)

                            if rho_timer is not None and i >= first_cand:
                                # Wait for >= rho_min_samples B=1 calls before first sync so cold Myelin/capture spikes don't slash K.
                                can_sync = not rho_synced and rho_timer._q_b1 >= rho_min_samples
                                cur_rho = rho_timer.rho(sync_first=can_sync, min_b1=rho_min_samples)
                                if cur_rho is not None:
                                    rho_synced = True
                                    if abs(cur_rho - last_rho) > 1e-4:
                                        last_rho = cur_rho
                                        rem_cands = [c for c in extra_cands if c >= i]
                                        extra_steps = select_extra_steps(
                                            strategy, rem_cands, n, saved_uncond, t_hi, cur_rho, used=extra_used,
                                        )

                            if (
                                strategy in ("mid_b1", "hybrid_b2")
                                and i in extra_steps
                                and sc > sn > 1e-5
                                and not has_refiner
                                and is_pass_live()
                                and not self.aborted
                            ):
                                if strategy == "mid_b1":
                                    s_mid = _sigma_mid(sc, sn, is_flow=is_flow)
                                    if sn < s_mid < sc:
                                        x_mid = _integrate(
                                            x, den, dc, sc, s_mid, None, old_den, old_dc, s_prev,
                                            sssi_active=use_sssi, sssi_w=sssi_str, count_sssi=True,
                                        )
                                        dc_mid, _, den_mid = _midpoint_call(x_mid, s_mid, b2=False)
                                        if not self.aborted and den_mid is not None:
                                            extra_used += 1
                                            r = sn / sc
                                            yc = r * x + (1.0 - r) * den_mid
                                            if use_sssi and is_pass_live():
                                                yc = _apply_sssi(
                                                    yc, x, dc_mid if dc_mid is not None else dc, sc, sn,
                                                    sssi_flow=is_flow, sssi_w=sssi_str, count_sssi=True,
                                                )
                                            x, step_done = yc, True
                                else:
                                    p_prog = i / float(n)
                                    if p_prog < HYBRID_REGIME_SPLIT and eta > 0.0:
                                        s_mid = _sigma_mid(sc, sn, is_flow=is_flow)
                                        if sn < s_mid < sc:
                                            eta_sub = eta * math.sqrt(0.5 * (1.0 + sn / sc))
                                            z1 = _local_randn(x, i, base_seed)
                                            x_mid = _integrate(
                                                x, den, dc, sc, s_mid, z1, None, None, None,
                                                sssi_active=use_sssi, sssi_w=sssi_str, eta_override=eta_sub, count_sssi=True,
                                            )
                                            dc_mid, du_mid, den_mid = _midpoint_call(x_mid, s_mid, b2=True)
                                            if not self.aborted and den_mid is not None:
                                                extra_used += 1
                                                if dc_mid is not None and du_mid is not None and is_pass_live():
                                                    _push_dd(lam_coord(s_mid, is_flow=is_flow), dc_mid - du_mid)
                                                x = _integrate(
                                                    x_mid, den_mid, dc_mid if dc_mid is not None else dc, s_mid, sn, z_i,
                                                    None, None, None,
                                                    sssi_active=use_sssi and is_pass_live() and not self.aborted,
                                                    sssi_w=sssi_str, eta_override=eta_sub, count_sssi=True,
                                                )
                                                step_done = True
                                    else:
                                        s_down, _, _, sssi_flow = _euler_step_params(eff_kind, sc, sn, eta, is_flow)
                                        if s_down > 1e-5 and s_down < sc:
                                            s_mid = _sigma_mid(sc, s_down, is_flow=is_flow)
                                            if s_down < s_mid < sc:
                                                r_mid = s_mid / sc
                                                x_mid = r_mid * x + (1.0 - r_mid) * den
                                                if use_sssi:
                                                    x_mid = _apply_sssi(
                                                        x_mid, x, dc, sc, s_mid,
                                                        sssi_flow=sssi_flow, sssi_w=sssi_str, count_sssi=True,
                                                    )
                                                dc_mid, du_mid, den_mid = _midpoint_call(x_mid, s_mid, b2=True)
                                                if not self.aborted and den_mid is not None:
                                                    extra_used += 1
                                                    if s_mid > sn + 1e-6 and dc_mid is not None and du_mid is not None and is_pass_live():
                                                        _push_dd(lam_coord(s_mid, is_flow=is_flow), dc_mid - du_mid)
                                                    x = _integrate(
                                                        x, den_mid, dc_mid if dc_mid is not None else dc, sc, sn, z_i,
                                                        None, None, None,
                                                        sssi_active=use_sssi and is_pass_live(), sssi_w=sssi_str, count_sssi=True,
                                                    )
                                                    step_done = True
                    else:
                        can_bridge = not is_tail and i < last_anchor
                        if not bridge and can_bridge:
                            b_state = (x, old_den, old_dc, s_prev) if eff_kind == "dpmpp_2m" else x
                            if bridge_prompt is None:
                                bridge_prompt = get_prompt_sig()
                        self.mode = "cond_only"
                        self.dd = None if (is_tail or not dd_l) else bcv_causal(dd_l, dd_v, li)
                        self.last_dc = None
                        den = _call_model(False, False, x, sigmas[i] * s_in)
                        _emit_cb(i, den)
                        dc, self.last_dc = self.last_dc, None
                        z_i = _draw_noise(i, sc, sn)
                        cur_prompt = _note_prompt()
                        if self.aborted or cur_prompt != bridge_prompt:
                            _clear_bridge()
                        elif can_bridge and dc is not None and b_state is not None and is_pass_live():
                            cfg_step = _read_effective_cfg(model, extra_args)
                            bridge.append((sc, sn, dc, z_i, c_scale if cfg_step is None else cfg_step))
                    sssi_on = use_sssi and is_pass_live() and not self.aborted
                if not step_done:
                    x = _integrate(
                        x, den, dc, sc, sn, z_i, old_den, old_dc, s_prev,
                        sssi_active=sssi_on, sssi_w=sssi_str, count_sssi=True,
                    )
                old_den, old_dc, s_prev = den, dc, sc
            return x
        finally:
            if rho_timer is not None:
                final_rho = rho_timer.rho(sync_first=False, min_b1=rho_min_samples)
                trt_m = getattr(pass_obj, "model", None)
                rc = getattr(trt_m, "_rho_cache", None)
                if final_rho is not None and isinstance(rc, dict):
                    if len(rc) >= 16:
                        rc.pop(next(iter(rc)))
                    rc[rho_key] = final_rho
            if set_shslg is not None:
                set_shslg(0.0)
            pass_obj.bcv_owns = False
            if hasattr(pass_obj, "bcv_shslg_needed"):
                pass_obj.bcv_shslg_needed = False
            if self.expected_model is pass_obj.patcher.model:
                pass_obj.note_bcv_stats(self.b2_calls, self.b1_calls, self.corr_calls, self.sssi_calls)
            self.reset()
