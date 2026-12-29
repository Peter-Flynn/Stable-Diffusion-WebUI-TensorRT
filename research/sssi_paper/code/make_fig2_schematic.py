"""Generate Figure 2a: Vector geometric schematic of Nested Hyper-Cylinder Shells,
MMSE Chord Contraction (Proposition 1), and SSSI CFG-Guarded Additive Restoration.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle, Polygon

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

NAVY = "#1F4E79"
SLATE = "#334155"
MUTED = "#64748B"
RED = "#C0392B"
TEAL = "#0F766E"
AMBER = "#B45309"


def make_fig2_schematic(out_pdf: str, out_png: str):
    # Native 1:1 size matching 0.43\linewidth (~2.88 in) and Fig 2b height (2.35 in)
    fig, ax = plt.subplots(figsize=(2.95, 2.35), dpi=240)
    ax.set_aspect("equal")
    ax.set_xlim(-0.78, 3.45)
    ax.set_ylim(-0.68, 3.05)
    ax.axis("off")

    r_cur = 2.75
    r_down = 1.88
    r_m = 0.27

    theta = np.linspace(0.02, np.pi / 2 + 0.06, 300)

    # True radial shell thickness band (constant width across all angles)
    dr = 0.065
    outer_pts = np.column_stack([(r_down + dr) * np.cos(theta), (r_down + dr) * np.sin(theta)])
    inner_pts = np.column_stack([(r_down - dr) * np.cos(theta[::-1]), (r_down - dr) * np.sin(theta[::-1])])
    band = Polygon(np.vstack([outer_pts, inner_pts]), closed=True, facecolor="#CCFBF1", edgecolor="none", alpha=0.75, zorder=1)
    ax.add_patch(band)

    ax.plot(r_cur * np.cos(theta), r_cur * np.sin(theta), color=NAVY, lw=1.45, zorder=2)
    ax.plot(r_down * np.cos(theta), r_down * np.sin(theta), color=TEAL, lw=1.65, zorder=2)

    # Clean manifold core M_k at origin
    core = Circle((0.0, 0.0), r_m, facecolor="#FEF3C7", edgecolor=AMBER, lw=1.3, zorder=4)
    ax.add_patch(core)
    ax.text(0.0, -0.01, r"$\mathcal{M}_k$", fontsize=8.5, fontweight="bold", color=AMBER, ha="center", va="center", zorder=5)

    # Key points along radial direction ang_x = 58 deg
    ang_x = np.deg2rad(58)
    x_cur = np.array([r_cur * np.cos(ang_x), r_cur * np.sin(ang_x)])

    # Chord contracts strictly INSIDE S_down due to gamma^2 * MMSE_k deficit
    y_ref = 0.42 * x_cur
    y_dir = y_ref / np.linalg.norm(y_ref)

    # CFG extrapolation vector (tangential along shell)
    cfg_vec = np.array([0.56, -0.34])
    y_cfg = y_ref + cfg_vec

    # Exact guarded SSSI gain: E_cur = max(||y_cfg||^2, ||y_ref||^2), guaranteeing ||y_out|| <= r_down by triangle inequality
    e_cur_norm = max(float(np.linalg.norm(y_cfg)), float(np.linalg.norm(y_ref)))
    dg = r_down / e_cur_norm - 1.0
    delta_vec = dg * y_ref
    y_sssi = y_ref + delta_vec
    y_out = y_cfg + delta_vec  # IDENTICAL additive SSSI vector, strictly inside/on target shell!

    # Dashed chord ray from M_k to x_cur
    ax.plot([r_m * np.cos(ang_x), x_cur[0]], [r_m * np.sin(ang_x), x_cur[1]], color="#94A3B8", lw=0.95, ls="--", zorder=2)

    # Arrow: Vanilla step x_cur -> y_ref
    ax.add_patch(FancyArrowPatch(
        tuple(x_cur), tuple(y_ref),
        arrowstyle="-|>,head_length=4.8,head_width=2.7",
        color=RED, lw=1.6, shrinkA=3.5, shrinkB=4.0, zorder=6,
    ))

    # Arrow: SSSI radial shell restoration y_ref -> y_sssi
    perp = np.array([-y_dir[1], y_dir[0]]) * 0.08
    ax.add_patch(FancyArrowPatch(
        tuple(y_ref + perp), tuple(y_sssi + perp),
        arrowstyle="-|>,head_length=4.8,head_width=2.7",
        color=TEAL, lw=1.7, shrinkA=3.5, shrinkB=4.0, zorder=7,
    ))

    # CFG parallelogram: preserves Delta_CFG identically!
    ax.add_patch(FancyArrowPatch(
        tuple(y_ref), tuple(y_cfg),
        arrowstyle="-|>,head_length=4.2,head_width=2.3",
        color=AMBER, lw=1.25, ls="--", shrinkA=3.5, shrinkB=4.0, zorder=5,
    ))
    ax.add_patch(FancyArrowPatch(
        tuple(y_sssi), tuple(y_out),
        arrowstyle="-|>,head_length=4.2,head_width=2.3",
        color=AMBER, lw=1.25, ls="--", shrinkA=3.5, shrinkB=4.0, zorder=5,
    ))
    ax.add_patch(FancyArrowPatch(
        tuple(y_cfg), tuple(y_out),
        arrowstyle="-|>,head_length=4.8,head_width=2.7",
        color=TEAL, lw=1.7, shrinkA=3.5, shrinkB=4.0, zorder=7,
    ))

    # Plot dots cleanly
    for pt, col, sz in [
        (x_cur, NAVY, 28),
        (y_ref, RED, 28),
        (y_sssi, TEAL, 28),
        (y_cfg, RED, 26),
        (y_out, TEAL, 32),
    ]:
        ax.scatter([pt[0]], [pt[1]], s=sz, color=col, edgecolor="white", linewidth=0.85, zorder=8)

    # Crisp 1:1 readable labels (>=7.0 pt, zero overlaps)
    ax.text(x_cur[0] + 0.12, x_cur[1] + 0.08, r"$P_k x_{\mathrm{cur}}$", fontsize=8.2, fontweight="bold", color=NAVY, ha="left", va="bottom")

    ax.text(y_ref[0] - 0.14, y_ref[1] - 0.08, r"$P_k y_{\mathrm{ref}}$" + "\n(deficit)", fontsize=7.6, fontweight="bold", color=RED, ha="right", va="center", linespacing=1.05)

    # Placed cleanly inside-left of teal arc without touching it
    ax.text(y_sssi[0] - 0.18, y_sssi[1] + 0.07, r"$P_k y_{\mathrm{ref}}^{\star}$", fontsize=8.0, fontweight="bold", color=TEAL, ha="right", va="bottom")

    ax.text(y_cfg[0] - 0.06, y_cfg[1] - 0.17, r"$P_k y_{\mathrm{chord}}$", fontsize=7.6, fontweight="bold", color=RED, ha="center", va="top")

    ax.text(y_out[0] + 0.42, y_out[1] + 0.08, r"$P_k y_{\mathrm{out}}$" + "\n(SSSI)", fontsize=7.6, fontweight="bold", color=TEAL, ha="left", va="center", linespacing=1.05)

    # Vector annotations centered cleanly in open whitespace between arcs
    ax.text(1.55, 1.78, r"$\Delta_{\mathrm{CFG}}$" + "\npreserved", fontsize=6.8, fontweight="bold", color=AMBER, ha="center", va="center", linespacing=1.03)

    ax.text(2.14, 0.42, r"$+\Delta g_k$" + "\n" + r"$P_k y_{\mathrm{ref}}$", fontsize=7.1, fontweight="bold", color=TEAL, ha="center", va="center", linespacing=1.03)

    # Shell labels cleanly OUTSIDE outer arc and BELOW bottom edge
    ax.text(r_cur * np.cos(0.18) + 0.08, r_cur * np.sin(0.18) + 0.04, r"$\mathcal{S}_k(\sigma_{\mathrm{cur}})$", fontsize=8.0, fontweight="bold", color=NAVY, ha="left", va="center")
    ax.text(
        1.50, -0.34,
        r"Target $\mathcal{S}_k(\sigma_{\mathrm{down}})$: $\widehat{E}_{\mathrm{shell}} = \alpha_{\mathrm{down}}^2 \widehat{E}_{x_0} + \sigma_{\mathrm{down}}^2 C d_k$",
        fontsize=7.0, color=TEAL, fontweight="bold", ha="center", va="top",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDFA", edgecolor="#99F6E4", lw=0.7),
    )

    # Top-left theory callout box (Prop. 1 + Cor. 1, crisp 7.1 pt)
    ax.text(
        -0.74, 2.98,
        r"$\mathbf{Ring}\ k \geq 3\ \mathbf{(Prop.\ 1)}$" + "\n"
        r"$\Delta E_k = \gamma^2\,\mathrm{MMSE}_k(\sigma_{\mathrm{cur}})$" + "\n"
        r"Ancestral $\Rightarrow$ up to $\mathbf{4\times}$",
        fontsize=7.1, color=SLATE, va="top", ha="left", linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7),
    )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.03)
    if out_png:
        fig.savefig(out_png, bbox_inches="tight", pad_inches=0.03, dpi=240)
    plt.close(fig)
    print("Wrote clean", out_pdf)


if __name__ == "__main__":
    base = "/home/antigravity/Peter-Flynn/Stable-Diffusion-WebUI-TensorRT/research/sssi_paper/figs"
    make_fig2_schematic(f"{base}/fig2a_shell_geometry.pdf", "")
