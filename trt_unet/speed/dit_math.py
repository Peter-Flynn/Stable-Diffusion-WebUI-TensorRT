# Stateless DiT Speed Hacks math: spectral filtering, predictor transforms, Hermite/FreqCa/VDE forecasters, and policy.
import functools
import math

import torch

DEFAULT_METHOD = "auto"  # "auto" | "vde" | "freqca"
HISTORY_LEN = 3  # Order-2 Hermite only reads the last 3 points (us[-1], us[-2], us[-3])
MIN_STEPS = 10
# Canonical scaled physicist Hermite point: 2*sigma^2 == 1 (exact linear reproduction, zero 2nd-diff noise at s == 1).
HERMITE_SIGMA = 1.0 / math.sqrt(2.0)
FREQCA_CUTOFF = 0.20
KALMAN_Q = 0.05
KALMAN_R = 0.05
MAX_CONSECUTIVE_CAP = 6
DIT_CORE_SIGNATURE = {"kind": "dit_core", "version": 1}


@functools.lru_cache(maxsize=32)
def _radial_freq_grid(h: int, w: int, device) -> torch.Tensor:
    fy = torch.fft.fftfreq(h, device=device, dtype=torch.float32) * 2.0
    fx = torch.fft.rfftfreq(w, device=device, dtype=torch.float32) * 2.0
    return torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2).detach()


@functools.lru_cache(maxsize=32)
def _lf_mask(h: int, w: int, cutoff: float, device) -> torch.Tensor:
    r = _radial_freq_grid(h, w, device)
    lo, hi = cutoff * 0.8, cutoff * 1.2
    t = ((r - lo) / max(1e-6, hi - lo)).clamp(0.0, 1.0)
    return (0.5 * (1.0 + torch.cos(math.pi * t))).detach()


@functools.lru_cache(maxsize=32)
def _parseval_weights(w: int, device) -> torch.Tensor:
    rw = w // 2 + 1
    weights = torch.full((rw,), 2.0, device=device, dtype=torch.float32)
    weights[0] = 1.0
    if w % 2 == 0 and rw > 1:
        weights[-1] = 1.0
    return weights


def _wiener_gain(h: int, w: int, sigma: float, device) -> torch.Tensor:
    r = _radial_freq_grid(h, w, device)
    sx = 1.0 / (r * r + 0.04)
    s_clamped = max(0.0, min(0.999, float(sigma)))
    a, b = max(1e-3, 1.0 - s_clamped), max(1e-3, s_clamped)
    gain = (a * sx) / (a * a * sx + b * b)
    return gain / gain.mean().clamp_min(1e-6)


def wiener_rfft_latent(x: torch.Tensor, sigma: float) -> tuple:
    # Returns (filtered_rfft_or_spatial, w_dim_or_None); Parseval's theorem avoids irfft2.
    xf = x.float()
    h, w = xf.shape[-2], xf.shape[-1]
    if h < 4 or w < 4:
        return xf, None
    return torch.fft.rfft2(xf) * _wiener_gain(h, w, sigma, xf.device), w


def wiener_spec_norm(spec: torch.Tensor, w_dim) -> torch.Tensor:
    if w_dim is None:
        return spec.norm()
    pw = _parseval_weights(w_dim, spec.device)
    return spec.real.square().add_(spec.imag.square()).mul_(pw).sum().sqrt()


def wiener_spec_dist(a: torch.Tensor, b: torch.Tensor, w_dim) -> torch.Tensor:
    return wiener_spec_norm(a - b, w_dim)


def _broadcast_sigma(sigma, ref: torch.Tensor) -> torch.Tensor:
    s = torch.as_tensor(sigma, device=ref.device, dtype=torch.float32).reshape(-1)
    if s.numel() == 1:
        s = s.expand(ref.shape[0])
    elif s.numel() != ref.shape[0]:
        s = s[:1].expand(ref.shape[0])
    return s.view(ref.shape[0], *([1] * (ref.ndim - 1)))


def _x0_scales(predictor, sigma: torch.Tensor, ref: torch.Tensor) -> tuple:
    sf = _broadcast_sigma(sigma, ref)
    if getattr(predictor, "prediction_type", "const") == "v_prediction":
        sd = float(getattr(predictor, "sigma_data", 1.0) or 1.0)
        denom = sf * sf + sd * sd
        return sd * sd / denom, sf * sd / denom.sqrt()
    return None, sf


def to_x0(predictor, sigma: torch.Tensor, model_output: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    xf, vf = x.float(), model_output.float()
    xs, vs = _x0_scales(predictor, sigma, xf)
    return (xf * xs if xs is not None else xf) - vf * vs


def to_x0_with_delta(predictor, sigma: torch.Tensor, c_out: torch.Tensor, delta: torch.Tensor, x: torch.Tensor) -> tuple:
    xf, cf = x.float(), c_out.float()
    xs, vs = _x0_scales(predictor, sigma, xf)
    return (xf * xs if xs is not None else xf) - cf * vs, delta * vs


def from_x0(predictor, sigma: torch.Tensor, x0: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    xf, x0f = x.float(), x0.float()
    xs, vs = _x0_scales(predictor, sigma, xf)
    return ((xf * xs if xs is not None else xf) - x0f) / vs.clamp_min(1e-6)


def sigma_from_timesteps(predictor, timesteps: torch.Tensor) -> torch.Tensor:
    return timesteps.reshape(-1).float() / float(getattr(predictor, "multiplier", 1.0) or 1.0)


def vde_decompose(x: torch.Tensor, v: torch.Tensor) -> tuple:
    xf, vf = x.float(), v.float()
    dims = tuple(range(1, xf.ndim))
    x_norm = torch.linalg.vector_norm(xf, dim=dims, keepdim=True).clamp_min(1e-6)
    alpha = (vf * xf).sum(dim=dims, keepdim=True) / (x_norm * x_norm)
    orth = vf - alpha * xf
    orth_norm = torch.linalg.vector_norm(orth, dim=dims, keepdim=True).clamp_min(1e-8)
    return alpha, orth_norm / x_norm, orth / orth_norm


def vde_predict(vde_us: list, vde_alphas: list, vde_betas: list, vde_dir: torch.Tensor, x_now: torch.Tensor, u_now: float) -> torch.Tensor:
    u2, u1 = float(vde_us[-1]), float(vde_us[-2])
    du1 = u2 - u1
    s = max(-3.0, min(3.0, (float(u_now) - u2) / du1)) if abs(du1) > 1e-8 else 0.0
    a_last, b_last = vde_alphas[-1], vde_betas[-1]
    a_hat = a_last + s * (a_last - vde_alphas[-2])
    b_hat = (b_last + s * (b_last - vde_betas[-2])).clamp_min(0.0).minimum((b_last * 2.5).clamp_min(1e-4))
    xf = x_now.float()
    x_norm = torch.linalg.vector_norm(xf, dim=tuple(range(1, xf.ndim)), keepdim=True)
    return a_hat * xf + b_hat * x_norm * vde_dir


def forecast_weights(us: list, target_u: float, *, order: int = 2, hermite_sigma: float = HERMITE_SIGMA) -> list:
    k = len(us)
    if k == 0:
        raise ValueError("empty history")
    if k == 1:
        return [1.0]
    u_last, u_prev = float(us[-1]), float(us[-2])
    du_prev, du = u_last - u_prev, float(target_u) - u_last
    if abs(du_prev) < 1e-8 or abs(du) < 1e-12:
        return [0.0] * (k - 1) + [1.0]

    s = du / du_prev
    if abs(s) > 4.0:
        s = math.copysign(4.0, s)
    s2 = hermite_sigma * hermite_sigma
    c1 = 2.0 * s2 * s
    w = [0.0] * k
    du0 = (u_prev - float(us[-3])) if (k > 2 and order > 1) else 0.0
    if abs(du0) < 1e-8:
        w[-1], w[-2] = 1.0 + c1, -c1
        return w
    r = max(0.25, min(4.0, du_prev / du0))
    c2 = max(-0.5, min(2.5, 2.0 * (s2 * s2) * (s * s) - s2)) * (2.0 / (1.0 + r))
    # Delta_2 = (y2 - y1) - r * (y1 - y0) is identically 0 on any linear trajectory.
    w[-1], w[-2], w[-3] = 1.0 + c1 + c2, -c1 - c2 * (1.0 + r), c2 * r
    return w


def eval_linear_combination(tensors: list, weights: list) -> torch.Tensor:
    active = [(t, float(w)) for t, w in zip(tensors, weights) if abs(w) > 1e-12]
    if not active:
        return tensors[-1].float()
    t0, w0 = active[0]
    acc = t0.float().mul(w0) if abs(w0 - 1.0) >= 1e-7 else (t0.float().clone() if len(active) > 1 else t0.float())
    for t, w in active[1:]:
        acc.add_(t.float(), alpha=w)
    return acc


def spectral_combine(lf_part: torch.Tensor, hf_part: torch.Tensor, cutoff: float = FREQCA_CUTOFF) -> torch.Tensor:
    lf, hf = lf_part.float(), hf_part.float()
    h, w_dim = lf.shape[-2], lf.shape[-1]
    if h < 4 or w_dim < 4:
        return hf
    m_lf = _lf_mask(h, w_dim, cutoff, lf.device)
    # By FFT linearity: m*F(lf) + (1-m)*F(hf) == F(hf) + m*F(lf - hf) (2 FFTs instead of 3).
    return hf + torch.fft.irfft2(m_lf * torch.fft.rfft2(lf - hf), s=(h, w_dim))


def highpass_fft(u: torch.Tensor, cutoff: float = FREQCA_CUTOFF) -> torch.Tensor:
    uf = u.float()
    h, w_dim = uf.shape[-2], uf.shape[-1]
    if h < 4 or w_dim < 4:
        return uf
    m_lf = _lf_mask(h, w_dim, cutoff, uf.device)
    return uf - torch.fft.irfft2(m_lf * torch.fft.rfft2(uf), s=(h, w_dim))


def freqca_forecast(us: list, ys: list, target_u: float, *, order: int = 2, cutoff: float = FREQCA_CUTOFF) -> torch.Tensor:
    y_last = ys[-1].float()
    if len(ys) < 2:
        return y_last
    ws = forecast_weights(us, target_u, order=order)
    if ws[-1] == 1.0 and all(w == 0.0 for w in ws[:-1]):
        return y_last
    return spectral_combine(y_last, eval_linear_combination(ys, ws), cutoff=cutoff)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * max(0.0, min(1.0, t))


_POLICY_KEYS = (
    "tolerance", "consec_cap", "tail_uncond_drop", "fc_max_consec",
    "fc_start", "fc_tol", "adaptive_cos", "wiener_thresh",
    "core_max_consec", "core_max_dlam",
)


def _policy(*vals) -> dict:
    return dict(zip(_POLICY_KEYS, vals))


def tier_policy(quality: float, *, has_shallow: bool = False) -> dict:
    raw_q = float(quality)
    if raw_q > 1.0 + 1e-6:
        # Above q=1.0, Layer 2 BCV/SSSI owns quality enhancement; never drop full steps if CFG=1.0 falls through.
        return _policy(0.0, 0, 0.0, 0, 1.0, 0.0, 0.0, math.inf, 0, 0.0)
    q = max(0.0, min(1.0, raw_q))
    if has_shallow and q < 1.0:
        # Pure matched-batch Split-Depth Δh_core shallow from 0.45..0.99 (no BCV-SG contrast clash on shallow x0_c).
        if q >= 0.85:
            t = (1.0 - q) / 0.15
            return _policy(0.0, 0, 0.0, 0, 1.0, 0.0, 0.0, math.inf, 1, _lerp(0.85, 1.35, t))
        if q >= 0.78:
            t = (0.85 - q) / 0.07
            return _policy(0.0, 0, 0.0, 0, 1.0, 0.0, 0.0, math.inf, 2, _lerp(1.35, 1.50, t))
        if q >= 0.65:
            t = (0.78 - q) / 0.13
            return _policy(0.0, 0, _lerp(0.0, 0.10, t), 0, 1.0, 0.0, 0.0, math.inf, 3, _lerp(1.65, 2.05, t))
        if q >= 0.45:
            t = (0.65 - q) / 0.20
            return _policy(0.0, 0, _lerp(0.10, 0.25, t), 0, 1.0, 0.0, 0.0, math.inf, 3 if q >= 0.55 else 4, _lerp(2.05, 3.00, t))
        if q >= 0.20:
            t = (0.45 - q) / 0.25
            return _policy(
                _lerp(0.16, 0.55, t),
                1 if q >= 0.32 else 2,
                _lerp(0.25, 0.38, t),
                1 if q >= 0.32 else 2,
                _lerp(0.30, 0.20, t),
                _lerp(0.80, 1.45, t),
                _lerp(0.975, 0.94, t),
                _lerp(0.38, 0.68, t),
                4,
                _lerp(3.00, 4.20, t),
            )
        t = (0.20 - q) / 0.20
        tc = t * (0.55 + 0.45 * t)
        return _policy(
            math.inf if q <= 0.0 else _lerp(0.55, 1.80, tc),
            3 if q > 0.10 else MAX_CONSECUTIVE_CAP,
            _lerp(0.38, 0.46, t),
            3 if q > 0.10 else 4,
            _lerp(0.20, 0.15, t),
            math.inf if q <= 0.0 else _lerp(1.45, 2.40, tc),
            _lerp(0.94, 0.90, t),
            math.inf if q <= 0.10 else _lerp(0.68, 1.15, (0.20 - q) / 0.10),
            5 if q > 0.10 else MAX_CONSECUTIVE_CAP,
            math.inf,
        )
    if q >= 0.85:
        t = (1.0 - q) / 0.15
        return _policy(_lerp(0.06, 0.15, t), 1 if q >= 0.95 else 2, 0.20, 0, 1.0, 0.0, 0.0, _lerp(0.20, 0.25, t), 0, 0.0)
    if q >= 0.65:
        t = (0.85 - q) / 0.20
        return _policy(_lerp(0.15, 0.27, t), 3, _lerp(0.20, 0.29, t), 1, _lerp(0.38, 0.26, t), _lerp(0.60, 0.88, t), 0.0, _lerp(0.25, 0.34, t), 0, 0.0)
    if q >= 0.40:
        t = (0.65 - q) / 0.25
        return _policy(_lerp(0.27, 0.48, t), 3 if q >= 0.55 else 4, _lerp(0.29, 0.38, t), 2, _lerp(0.26, 0.20, t), _lerp(0.88, 1.25, t), _lerp(0.97, 0.945, t), _lerp(0.34, 0.56, t), 0, 0.0)
    t = (0.40 - q) / 0.40
    tc = t * (0.55 + 0.45 * t)
    return _policy(
        math.inf if q <= 0.0 else _lerp(0.48, 1.80, tc),
        4 if q > 0.28 else (5 if q > 0.12 else MAX_CONSECUTIVE_CAP),
        _lerp(0.38, 0.46, t),
        3 if q > 0.15 else 4,
        _lerp(0.20, 0.15, t),
        math.inf if q <= 0.0 else _lerp(1.25, 2.40, tc),
        _lerp(0.945, 0.90, t),
        math.inf if q <= 0.10 else _lerp(0.56, 1.15, (0.40 - q) / 0.30),
        0,
        0.0,
    )


def propagation_gain(progress: float) -> float:
    rem = max(0.05, 1.0 - max(0.0, min(1.0, float(progress))))
    return 0.35 + 1.45 * (rem ** 1.2)


def _kalman_update(prev_val, prev_var: float, obs: float) -> tuple:
    if prev_val is None:
        return obs, 0.10
    p_pred = prev_var + KALMAN_Q
    k = p_pred / (p_pred + KALMAN_R)
    return (1.0 - k) * prev_val + k * obs, (1.0 - k) * p_pred
