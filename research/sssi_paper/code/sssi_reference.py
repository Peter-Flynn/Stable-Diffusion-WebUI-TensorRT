"""Reference implementation of Self-Calibrating Spectral Shell Injection (SSSI).

Self-contained PyTorch implementation of Algorithm 1 alongside a closed-form
synthetic 2D Gaussian oracle verification suite for Proposition 1 (Universal
MMSE Spectral Shell Deficit), Corollary 1 (Up to 4x Ancestral Amplification),
Proposition 2 (Per-Ring Cross-Spectrum Identity), and Proposition 3
(Single-Sample Ring Concentration and SNR-Dependent Instance Sensitivity).
"""

import functools
import math

import torch


@functools.lru_cache(maxsize=32)
def _sssi_ring_tables(h: int, w: int, n_rings: int, device_str: str) -> tuple:
    device = torch.device(device_str)
    fy = torch.fft.fftfreq(h, device=device, dtype=torch.float32) * 2.0
    fx = torch.fft.rfftfreq(w, device=device, dtype=torch.float32) * 2.0
    rho = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)

    rw = w // 2 + 1
    pw = torch.full((rw,), 2.0, device=device, dtype=torch.float32)
    pw[0] = 1.0
    if w % 2 == 0 and rw > 1:
        pw[-1] = 1.0

    idx = (rho * (n_rings / math.sqrt(2.0))).long().clamp(0, n_rings - 1)
    idx_flat = idx.reshape(-1)
    pw_2d = pw.unsqueeze(0).expand(h, -1).reshape(-1)

    dof = torch.zeros(n_rings, device=device, dtype=torch.float32)
    dof.scatter_add_(0, idx_flat, pw_2d)

    n_bins = h * rw
    if n_bins <= 65536:
        proj = torch.zeros(n_rings, n_bins, device=device, dtype=torch.float32)
        proj.scatter_(0, idx_flat.unsqueeze(0), pw_2d.unsqueeze(0))
        proj_t = proj.t().contiguous()
    else:
        proj_t = None
    return idx, idx_flat, pw_2d, proj_t, dof


def _ring_sum(vals: torch.Tensor, n_rings: int, idx_flat: torch.Tensor, pw_2d: torch.Tensor, proj_t) -> torch.Tensor:
    if proj_t is not None:
        return vals @ proj_t
    out = torch.zeros((vals.shape[0], n_rings), device=vals.device, dtype=torch.float32)
    out.scatter_add_(1, idx_flat.unsqueeze(0).expand(vals.shape[0], -1), vals * pw_2d.unsqueeze(0))
    return out


def sssi_project(
    y_chord: torch.Tensor,
    x_cur: torch.Tensor,
    x0_cond: torch.Tensor,
    sigma_cur: float,
    sigma_down: float,
    *,
    alpha_cur: float = 1.0,
    alpha_down: float = 1.0,
    strength: float = 0.85,
    g_max: float = 1.15,
    n_rings: int = 16,
    min_ring: int = 3,
    min_rel_step: float = 0.0,
) -> torch.Tensor:
    """Apply CFG-guarded Self-Calibrating Spectral Shell Injection to a pre-renoise chord state.

    Supports VE/EDM (alpha_cur=alpha_down=1.0), Rectified Flow (alpha=1-sigma),
    and VP/DDPM (alpha=sqrt(alpha_bar)) via the unified forward marginal
    x_t = alpha_t * x_0 + sigma_t * eps.
    """
    sigma_cur = float(sigma_cur)
    sigma_down = float(sigma_down)
    alpha_cur = float(alpha_cur)
    alpha_down = float(alpha_down)
    if (
        strength <= 0.0
        or sigma_cur <= 1e-6
        or sigma_down <= 1e-5
        or sigma_down >= sigma_cur
        or alpha_cur <= 0.05
    ):
        return y_chord
    r_ratio = sigma_down / sigma_cur
    if 1.0 - r_ratio < min_rel_step:
        return y_chord

    orig_dtype = y_chord.dtype
    was_5d = y_chord.ndim == 5 and y_chord.shape[2] == 1
    y4 = y_chord[:, :, 0].float() if was_5d else y_chord.float()
    x4 = x_cur[:, :, 0].float() if was_5d else x_cur.float()
    dc4 = x0_cond[:, :, 0].float() if was_5d else x0_cond.float()
    b, c, h, w = y4.shape
    if h < 8 or w < 8:
        return y_chord

    idx, idx_flat, pw_2d, proj_t, dof = _sssi_ring_tables(h, w, n_rings, str(y4.device))
    fall = torch.fft.rfft2(torch.cat((x4, dc4, y4), dim=0), norm="ortho")
    fx, fdc, fy = fall[:b], fall[b : 2 * b], fall[2 * b :]

    gamma = alpha_down - r_ratio * alpha_cur
    fref = r_ratio * fx + gamma * fdc

    cross = (fx.real * fdc.real + fx.imag * fdc.imag).sum(dim=1).reshape(b, -1)
    y_pow = (fy.real.square() + fy.imag.square()).sum(dim=1).reshape(b, -1)
    ref_pow = (fref.real.square() + fref.imag.square()).sum(dim=1).reshape(b, -1)

    rings = _ring_sum(torch.cat((cross, y_pow, ref_pow), dim=0), n_rings, idx_flat, pw_2d, proj_t)
    e_x0 = (rings[:b] / alpha_cur).clamp_min(0.0)
    e_cur = torch.maximum(rings[b : 2 * b], rings[2 * b :]).clamp_min(1e-8)
    e_shell = (alpha_down * alpha_down) * e_x0 + (sigma_down * sigma_down) * (c * dof).unsqueeze(0)

    dg = (torch.sqrt((e_shell / e_cur).clamp_min(1e-6)).clamp(1.0, g_max) - 1.0) * strength
    dg[:, :min_ring] = 0.0

    out4 = y4 + torch.fft.irfft2(fref * dg[:, idx].unsqueeze(1), s=(h, w), norm="ortho")
    out = out4.unsqueeze(2) if was_5d else out4
    return out.to(orig_dtype)


def verify_theorems_synthetic(n_trials: int = 256, c: int = 16, h: int = 64, w: int = 64, seed: int = 0) -> dict:
    """Numerically verify Propositions 1--3 and Corollary 1 on an exact Gaussian prior.

    Constructs a 1/rho^2-like stationary 2D Gaussian image field with closed-form
    per-frequency power spectrum S(u, v) and exact Bayes MMSE denoiser D*(x_t).
    """
    gen = torch.Generator().manual_seed(seed)
    n_rings = 16
    idx, idx_flat, pw_2d, proj_t, dof = _sssi_ring_tables(h, w, n_rings, "cpu")
    fy = torch.fft.fftfreq(h, dtype=torch.float32) * 2.0
    fx = torch.fft.rfftfreq(w, dtype=torch.float32) * 2.0
    rho2 = fy[:, None] ** 2 + fx[None, :] ** 2
    s_psd = 1.0 / (rho2 + 0.04)  # Power-law prior S(rho)

    results = {}
    for name, alpha_cur, sigma_cur, sigma_next in [
        ("EDM_VE", 1.0, 2.0, 1.4),
        ("RectifiedFlow", 0.45, 0.55, 0.40),
        ("VP_DDPM", math.sqrt(0.35), math.sqrt(0.65), math.sqrt(0.45)),
    ]:
        alpha_next = 1.0 if name == "EDM_VE" else (1.0 - sigma_next if name == "RectifiedFlow" else math.sqrt(1.0 - sigma_next**2))
        r_ode = sigma_next / sigma_cur
        sigma_down_anc = (sigma_next * sigma_next) / sigma_cur
        # Rescaled unit-variance VP chord matching Appendix A.4 (native DDIM uses alpha_down = alpha_next; see Contract #1)
        alpha_down_anc = 1.0 if name == "EDM_VE" else (1.0 - sigma_down_anc if name == "RectifiedFlow" else math.sqrt(1.0 - sigma_down_anc**2))
        r_anc = sigma_down_anc / sigma_cur

        # Sample true clean field x0 and Gaussian noise eps in spatial domain
        w0 = torch.randn((n_trials, c, h, w), generator=gen, dtype=torch.float32)
        eps = torch.randn((n_trials, c, h, w), generator=gen, dtype=torch.float32)
        fx0 = torch.fft.rfft2(w0, norm="ortho") * torch.sqrt(s_psd)
        x0 = torch.fft.irfft2(fx0, s=(h, w), norm="ortho")
        x_t = alpha_cur * x0 + sigma_cur * eps
        fx_t = torch.fft.rfft2(x_t, norm="ortho")

        # Exact Bayes MMSE denoiser D*(x_t) = E[x_0 | x_t] in Fourier basis
        wiener = (alpha_cur * s_psd) / (alpha_cur * alpha_cur * s_psd + sigma_cur * sigma_cur)
        fd_star = wiener * fx_t
        d_star = torch.fft.irfft2(fd_star, s=(h, w), norm="ortho")

        # Proposition 2: exact ring energies E[||P_k x0||^2] vs cross-spectrum vs naive ||P_k D*||^2
        p_x0 = _ring_sum((fx0.real**2 + fx0.imag**2).sum(dim=1).reshape(n_trials, -1), n_rings, idx_flat, pw_2d, proj_t).mean(0)
        p_cross = _ring_sum((fx_t.real * fd_star.real + fx_t.imag * fd_star.imag).sum(dim=1).reshape(n_trials, -1), n_rings, idx_flat, pw_2d, proj_t).mean(0) / alpha_cur
        p_naive = _ring_sum((fd_star.real**2 + fd_star.imag**2).sum(dim=1).reshape(n_trials, -1), n_rings, idx_flat, pw_2d, proj_t).mean(0)
        p_mmse = _ring_sum(((fx0 - fd_star).real**2 + (fx0 - fd_star).imag**2).sum(dim=1).reshape(n_trials, -1), n_rings, idx_flat, pw_2d, proj_t).mean(0)

        # Proposition 1 & Corollary 1: ODE vs Ancestral chord deficit
        gamma_ode = alpha_next - r_ode * alpha_cur
        gamma_anc = alpha_down_anc - r_anc * alpha_cur
        y_ode = r_ode * x_t + gamma_ode * d_star
        y_anc = r_anc * x_t + gamma_anc * d_star
        fy_ode = torch.fft.rfft2(y_ode, norm="ortho")
        fy_anc = torch.fft.rfft2(y_anc, norm="ortho")
        e_y_ode = _ring_sum((fy_ode.real**2 + fy_ode.imag**2).sum(dim=1).reshape(n_trials, -1), n_rings, idx_flat, pw_2d, proj_t).mean(0)
        e_y_anc = _ring_sum((fy_anc.real**2 + fy_anc.imag**2).sum(dim=1).reshape(n_trials, -1), n_rings, idx_flat, pw_2d, proj_t).mean(0)

        e_shell_ode = (alpha_next**2) * p_x0 + (sigma_next**2) * (c * dof)
        e_shell_anc = (alpha_down_anc**2) * p_x0 + (sigma_down_anc**2) * (c * dof)
        emp_def_ode = e_shell_ode - e_y_ode
        th_def_ode = (gamma_ode**2) * p_mmse
        emp_def_anc = e_shell_anc - e_y_anc
        th_def_anc = (gamma_anc**2) * p_mmse

        # Proposition 3: single-sample shell RSE for rings k >= 3
        single_cross = _ring_sum((fx_t.real * fd_star.real + fx_t.imag * fd_star.imag).sum(dim=1).reshape(n_trials, -1), n_rings, idx_flat, pw_2d, proj_t) / alpha_cur
        single_shell_err = ((alpha_down_anc**2) * (single_cross - p_x0[None, :])).std(0) / e_shell_anc

        # Proposition 3 (instance sensitivity): conditional expectation for a +50% energy clean image
        # E_eps[E_hat(x_t) | x0_pert] = E[E_x0] * (1 + 0.5 * SNR_k / (1 + SNR_k))
        fx0_pert = fx0 * math.sqrt(1.5)
        fx_t_pert = alpha_cur * fx0_pert + sigma_cur * torch.fft.rfft2(eps, norm="ortho")
        fd_pert = wiener * fx_t_pert
        p_pert_est = _ring_sum((fx_t_pert.real * fd_pert.real + fx_t_pert.imag * fd_pert.imag).sum(dim=1).reshape(n_trials, -1), n_rings, idx_flat, pw_2d, proj_t).mean(0) / alpha_cur
        snr_grid = (alpha_cur * alpha_cur * s_psd) / (sigma_cur * sigma_cur)
        shrink_theory = _ring_sum((s_psd * snr_grid / (1.0 + snr_grid)).reshape(1, -1), n_rings, idx_flat, pw_2d, proj_t)[0] / _ring_sum(s_psd.reshape(1, -1), n_rings, idx_flat, pw_2d, proj_t)[0]
        emp_excess_ratio = ((p_pert_est[3:] / p_x0[3:]) - 1.0) / 0.5

        results[name] = {
            "prop1_ode_rel_err_k3plus": float(((emp_def_ode[3:] - th_def_ode[3:]).abs() / e_shell_ode[3:]).max().item()),
            "prop1_anc_rel_err_k3plus": float(((emp_def_anc[3:] - th_def_anc[3:]).abs() / e_shell_anc[3:]).max().item()),
            "cor1_emp_ratio_anc_vs_ode": float((emp_def_anc[3:].sum() / emp_def_ode[3:].sum()).item()),
            "cor1_theory_ratio": float((gamma_anc**2) / (gamma_ode**2)),
            "prop2_cross_rel_err_k3plus": float(((p_cross[3:] - p_x0[3:]).abs() / p_x0[3:]).max().item()),
            "prop2_naive_bias_k3plus": float(((p_x0[3:] - p_naive[3:]) / p_x0[3:]).mean().item()),
            "prop3_single_sample_shell_rse_max": float(single_shell_err[3:].max().item()),
            "prop3_single_sample_shell_rse_mean": float(single_shell_err[3:].mean().item()),
            "prop3_instance_slope_emp_k3plus": float(emp_excess_ratio.mean().item()),
            "prop3_instance_slope_theory_k3plus": float(shrink_theory[3:].mean().item()),
        }
    return results


if __name__ == "__main__":
    res = verify_theorems_synthetic()
    for k, v in res.items():
        print(f"=== {k} ===")
        for mk, mv in v.items():
            print(f"  {mk}: {mv:.6f}")
