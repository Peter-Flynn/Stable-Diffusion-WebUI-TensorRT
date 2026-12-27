"""Generate Figure 2a: Vector geometric schematic of Nested Hyper-Cylinder Shells,
MMSE Chord Contraction (Theorem 2), and SSSI CFG-Safe Additive Restoration.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle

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
    fig, ax = plt.subplots(figsize=(5.8, 4.4), dpi=220)
    ax.set_aspect("equal")
    ax.set_xlim(-0.85, 3.85)
    ax.set_ylim(-0.55, 3.25)
    ax.axis("off")

    r_cur = 2.85
    r_down = 1.92
    r_m = 0.25

    theta = np.linspace(-0.04, np.pi / 2 + 0.08, 300)

    # Shaded typical thickness band around target shell S_k(sigma_down)
    ax.fill_between(
        r_down * np.cos(theta),
        r_down * np.sin(theta) - 0.045,
        r_down * np.sin(theta) + 0.045,
        color="#CCFBF1", alpha=0.65, zorder=1,
    )
    ax.plot(r_cur * np.cos(theta), r_cur * np.sin(theta), color=NAVY, lw=1.8, zorder=2)
    ax.plot(r_down * np.cos(theta), r_down * np.sin(theta), color=TEAL, lw=2.0, zorder=2)

    # Clean manifold core M_k at origin
    core = Circle((0.0, 0.0), r_m, facecolor="#FEF3C7", edgecolor=AMBER, lw=1.6, zorder=4)
    ax.add_patch(core)
    ax.text(0.0, -0.01, r"$\mathcal{M}_k$", fontsize=11, fontweight="bold", color=AMBER, ha="center", va="center", zorder=5)

    # Key points along radial direction ang_x = 58 deg
    ang_x = np.deg2rad(58)
    x_cur = np.array([r_cur * np.cos(ang_x), r_cur * np.sin(ang_x)])
    d_star = np.array([0.0, 0.0])

    # Chord contracts strictly INSIDE S_down due to (1-r)^2 MMSE_k deficit
    y_ref = 0.50 * x_cur
    y_dir = y_ref / np.linalg.norm(y_ref)
    y_sssi = r_down * y_dir

    # CFG extrapolation vector (nearly tangential along shell)
    cfg_vec = np.array([0.74, -0.44])
    y_cfg = y_ref + cfg_vec
    y_out = y_cfg + (y_sssi - y_ref)  # IDENTICAL additive SSSI vector!

    # Dashed chord ray from M_k to x_cur
    ax.plot([r_m * np.cos(ang_x), x_cur[0]], [r_m * np.sin(ang_x), x_cur[1]], color="#94A3B8", lw=1.1, ls="--", zorder=2)

    # Arrow: Vanilla step x_cur -> y_ref (overshoots inside S_down!)
    ax.add_patch(FancyArrowPatch(
        tuple(x_cur), tuple(y_ref),
        arrowstyle="-|>,head_length=6.5,head_width=3.6",
        color=RED, lw=2.1, zorder=6,
    ))

    # Arrow: SSSI radial shell restoration y_ref -> y_sssi (slight parallel offset so both arrowheads read cleanly)
    perp = np.array([-y_dir[1], y_dir[0]]) * 0.045
    ax.add_patch(FancyArrowPatch(
        tuple(y_ref + perp), tuple(y_sssi + perp),
        arrowstyle="-|>,head_length=6.5,head_width=3.6",
        color=TEAL, lw=2.2, zorder=7,
    ))

    # CFG parallelogram: preserves Delta_CFG identically!
    ax.add_patch(FancyArrowPatch(
        tuple(y_ref), tuple(y_cfg),
        arrowstyle="-|>,head_length=5.5,head_width=3.0",
        color=AMBER, lw=1.5, ls="--", zorder=5,
    ))
    ax.add_patch(FancyArrowPatch(
        tuple(y_sssi), tuple(y_out),
        arrowstyle="-|>,head_length=5.5,head_width=3.0",
        color=AMBER, lw=1.5, ls="--", zorder=5,
    ))
    ax.add_patch(FancyArrowPatch(
        tuple(y_cfg), tuple(y_out),
        arrowstyle="-|>,head_length=6.5,head_width=3.6",
        color=TEAL, lw=2.2, zorder=7,
    ))

    # Plot dots cleanly
    for pt, col, sz in [
        (x_cur, NAVY, 52),
        (y_ref, RED, 52),
        (y_sssi, TEAL, 52),
        (y_cfg, RED, 48),
        (y_out, TEAL, 58),
    ]:
        ax.scatter([pt[0]], [pt[1]], s=sz, color=col, edgecolor="white", linewidth=1.1, zorder=8)

    # Zero-overlap, spacious labels
    ax.text(x_cur[0] + 0.14, x_cur[1] + 0.12, r"$P_k x_{\mathrm{cur}}$", fontsize=9.5, fontweight="bold", color=NAVY, ha="left", va="bottom")

    ax.text(y_ref[0] - 0.14, y_ref[1] - 0.04, r"$P_k y_{\mathrm{ref}}$" + "\n(chord deficit)", fontsize=8.4, fontweight="bold", color=RED, ha="right", va="center")

    ax.text(y_sssi[0] - 0.24, y_sssi[1] + 0.16, r"$P_k y_{\mathrm{ref}}^{\star}$", fontsize=9.0, fontweight="bold", color=TEAL, ha="right", va="bottom")

    ax.text(y_cfg[0] - 0.08, y_cfg[1] - 0.22, r"$P_k y_{\mathrm{chord}}$ (CFG)", fontsize=8.4, fontweight="bold", color=RED, ha="center", va="top")

    ax.text(y_out[0] + 0.12, y_out[1] + 0.02, r"$P_k y_{\mathrm{out}}$" + "\n(SSSI)", fontsize=8.6, fontweight="bold", color=TEAL, ha="left", va="center")

    # Vector annotations along arrows (well separated)
    mid_cfg = 0.5 * (y_sssi + y_out)
    ax.text(mid_cfg[0] + 0.08, mid_cfg[1] + 0.11, r"$\Delta_{\mathrm{CFG}}$ preserved", fontsize=7.8, fontweight="bold", color=AMBER, ha="left", va="bottom", rotation=-30)

    mid_add = 0.5 * (y_cfg + y_out)
    ax.text(mid_add[0] + 0.12, mid_add[1] - 0.18, r"$+\Delta g_k P_k y_{\mathrm{ref}}$", fontsize=8.0, fontweight="bold", color=TEAL, ha="left", va="top")

    # Shell labels cleanly OUTSIDE outer arc / BELOW bottom edge
    ax.text(r_cur * np.cos(0.18) + 0.09, r_cur * np.sin(0.18) + 0.04, r"$\mathcal{S}_k(\sigma_{\mathrm{cur}})$", fontsize=9.5, fontweight="bold", color=NAVY, ha="left", va="center")
    ax.text(
        r_down, -0.22,
        r"Target Shell $\mathcal{S}_k(\sigma_{\mathrm{down}})$:  $E_{\mathrm{shell}} = \alpha_{\downarrow}^2 \widehat{E}_{x_0} + \sigma_{\downarrow}^2 C d_k$",
        fontsize=8.0, color=TEAL, fontweight="bold", ha="center", va="top",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F0FDFA", edgecolor="#99F6E4", lw=0.8),
    )

    # Top-left theory callout box (never touches arcs)
    ax.text(
        -0.80, 3.16,
        r"$\mathbf{Ring}\ k \geq 3\ \mathbf{Subspace\ (Thm.\ 2)}$" + "\n"
        r"$\Delta E_k = (1 - r)^2\,\mathrm{MMSE}_k(\sigma_{\mathrm{cur}})$" + "\n"
        r"Ancestral: $r_{\mathrm{anc}} = r_{\mathrm{ODE}}^2 \Rightarrow \mathbf{4\times}$ deficit",
        fontsize=8.0, color=SLATE, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
    )

    fig.tight_layout(pad=0.15)
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight", dpi=220)
    plt.close(fig)
    print("Wrote clean", out_pdf)


if __name__ == "__main__":
    base = "/home/antigravity/Peter-Flynn/Stable-Diffusion-WebUI-TensorRT/research/sssi_paper/figs"
    make_fig2_schematic(f"{base}/fig2a_shell_geometry.pdf", f"{base}/fig2a_shell_geometry.png")
