r"""Post-processing, statistical analysis, and publication figure builder for the SSSI arXiv paper.

Generates:
  1. Blind 100%-zoom curation strips (for human-in-the-loop showcase selection).
  2. Figure 2b: Empirical per-ring spectral ratio E_rev(k) / E_fwd(k) on UNet & Flow DiT.
  3. High-resolution side-by-side figure panels with colored 1:1 native-pixel callout boxes
     and zoomed insets for Figures 1, 3, 4, 5, and 6 (metadata subtexts are rendered as native
     LaTeX vector text via \sssimeta{} directly beneath each panel).
  4. Table 3 statistical summary: means, paired win-rates (%), 95% bootstrap CIs, two-sided
     Wilcoxon signed-rank p-values, per-genre stratification, anti-gaming checks, and CUDA timings.
"""
import argparse
import json
import os
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#94A3B8",
    "axes.linewidth": 0.8,
})

NAVY = "#1F4E79"
SLATE = "#334155"
RED = "#C0392B"
TEAL = "#0F766E"
AMBER = "#B45309"


def bootstrap_winrate_ci(a: np.ndarray, b: np.ndarray, higher_is_better: bool = True, n_boot: int = 2000, seed: int = 42) -> tuple:
    """Paired win-rate of b over a (ties counted as 0.5) with 95% bootstrap CI and Wilcoxon p-value."""
    diff = (b - a) if higher_is_better else (a - b)
    wins = (diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)
    mean_wr = 100.0 * float(wins.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(wins), size=(n_boot, len(wins)))
    boot = 100.0 * wins[idx].mean(axis=1)
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    try:
        nonzero = diff[np.abs(diff) > 1e-12]
        pval = float(stats.wilcoxon(nonzero).pvalue) if len(nonzero) >= 10 else 1.0
    except Exception:
        pval = 1.0
    return mean_wr, lo, hi, pval


def summarize_part2(part2_dir: str, out_json: str) -> dict:
    """Aggregate Part 2 JSONL files into exact Table 3 statistics & per-genre breakdowns."""
    rows = []
    for fn in sorted(os.listdir(part2_dir)):
        if fn.endswith(".jsonl"):
            with open(os.path.join(part2_dir, fn)) as f:
                for line in f:
                    if line.strip():
                        rows.append(json.loads(line))
    if not rows:
        print("No Part 2 JSONL records found in", part2_dir)
        return {}

    metrics_spec = [
        ("spec_err_lf", False),
        ("spec_err_hf", False),
        ("dists_ref", False),
        ("lpips_ref", False),
        ("hpsv3", True),
        ("pickscore", True),
        ("imagereward", True),
        ("clipiqa_plus", True),
        ("musiq", True),
        ("clip", True),
        ("sat_mean", None),
        ("clip_rate", False),
        ("total_ms", False),
        ("overhead_ms", False),
        ("overhead_pct", False),
    ]

    groups = {}
    for r in rows:
        for gkey in (
            f"suite:{r['split']}",
            f"model:{r['model']}",
            f"suite_genre:{r['split']}:{r['genre']}",
        ):
            groups.setdefault(gkey, []).append(r)

    summary = {}
    for gkey, grows in sorted(groups.items()):
        methods = list(grows[0]["results"].keys())
        g_out = {"n": len(grows), "methods": {}}
        for m in methods:
            m_stats = {}
            for mname, hib in metrics_spec:
                vals = [r["results"][m][mname] for r in grows if m in r["results"] and mname in r["results"][m]]
                if not vals:
                    continue
                arr = np.asarray(vals, dtype=np.float64)
                entry = {"mean": float(arr.mean()), "std": float(arr.std()), "n": len(vals)}
                if m != "vanilla" and hib is not None:
                    v_vals = [r["results"]["vanilla"][mname] for r in grows if m in r["results"] and "vanilla" in r["results"] and mname in r["results"][m] and mname in r["results"]["vanilla"]]
                    if len(v_vals) == len(vals) and len(vals) >= 10:
                        wr, lo, hi, pval = bootstrap_winrate_ci(np.asarray(v_vals), arr, higher_is_better=hib)
                        entry.update({"winrate_vs_vanilla": wr, "ci_lo": lo, "ci_hi": hi, "wilcoxon_p": pval})
                m_stats[mname] = entry
            g_out["methods"][m] = m_stats
        summary[gkey] = g_out

    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote statistical summary for {len(rows)} rows to {out_json}")
    return summary


def make_fig2b_empirical_spectra(part1_dir: str, out_pdf: str, out_png: str):
    """Plot measured per-ring spectral ratio E_rev(k) / E_fwd(k) for Vanilla vs SSSI on UNet & Flow DiT."""
    panels = []
    for mkey, label in [("juggernaut", "Juggernaut-XL-v9 (UNet, Euler a 14st)"), ("moss", "MOSS-Image (5B Flow DiT, Euler a RF 16st)")]:
        mdir = os.path.join(part1_dir, mkey)
        if not os.path.isdir(mdir):
            continue
        fwd_files = sorted(f for f in os.listdir(mdir) if f.startswith("spec_fwd_") and f.endswith(".json"))
        if not fwd_files:
            continue
        ratios_v, ratios_s = [], []
        for ff in fwd_files:
            base = ff[len("spec_fwd_") : -len(".json")]
            fv = os.path.join(mdir, f"spec_{base}_vanilla.json")
            fs = os.path.join(mdir, f"spec_{base}_sssi.json")
            if not (os.path.isfile(fv) and os.path.isfile(fs)):
                continue
            fwd = json.load(open(os.path.join(mdir, ff)))["fwd"]
            sv = json.load(open(fv))["spectra"]
            ss = json.load(open(fs))["spectra"]
            # Focus on mid-to-late steps (30%..90% progress) where signal transitions into HF crystallization
            n = min(len(fwd), len(sv), len(ss))
            lo_s, hi_s = max(1, int(0.30 * n)), max(2, int(0.90 * n))
            for idx in range(lo_s, hi_s):
                ef = np.maximum(np.asarray(fwd[idx]["e_fwd"], dtype=np.float64), 1e-10)
                ev = np.maximum(np.asarray(sv[idx]["e_y"], dtype=np.float64), 1e-10)
                es = np.maximum(np.asarray(ss[idx]["e_out"], dtype=np.float64), 1e-10)
                ratios_v.append(ev / ef)
                ratios_s.append(es / ef)
        if ratios_v:
            panels.append((label, np.mean(ratios_v, axis=0), np.mean(ratios_s, axis=0)))

    if not panels:
        print("No empirical spectral traces found in", part1_dir)
        return

    # Native 1:1 display size matching 0.55\linewidth (~3.70 in) and Fig 2a rendered height
    fig, axes = plt.subplots(1, len(panels), figsize=(3.75, 2.68), dpi=240, sharey=True)
    if len(panels) == 1:
        axes = [axes]
    rings = np.arange(16)
    short_titles = ["Juggernaut-XL (UNet 14st)", "MOSS-Image (DiT 16st)"]
    for p_i, (ax, (title, rv, rs)) in enumerate(zip(axes, panels)):
        ax.axvspan(-0.5, 2.5, color="#F1F5F9", zorder=0, label="LF Locked ($k<3$)")
        ax.axhline(1.0, color="#64748B", lw=1.0, ls="--", zorder=1, label="Forward Marginal ($1.0$)")
        ax.plot(rings, rv, color=RED, marker="o", ms=3.0, lw=1.45, label="Vanilla Reverse", zorder=3)
        ax.plot(rings, rs, color=TEAL, marker="s", ms=3.0, lw=1.55, label="SSSI (Ours)", zorder=4)
        ax.fill_between(rings[3:], rv[3:], rs[3:], color="#99F6E4", alpha=0.40, zorder=2)
        ax.set_title(short_titles[p_i] if p_i < len(short_titles) else title, fontsize=7.6, fontweight="bold", color=SLATE, pad=4)
        ax.set_xticks([0, 3, 6, 9, 12, 15])
        ax.tick_params(labelsize=6.8)
        ax.grid(True, axis="y", color="#E2E8F0", lw=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if p_i == 0:
            ax.annotate("~18% deficit", xy=(9.5, float(rv[9])), xytext=(4.5, 0.858),
                        fontsize=6.6, color=RED, fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color=RED, lw=0.8))
        elif p_i == 1:
            ax.annotate("~3–4% deficit", xy=(9.0, float(rv[9])), xytext=(4.8, 0.905),
                        fontsize=6.6, color=RED, fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color=RED, lw=0.8))
    axes[0].set_ylabel(r"Power Ratio $E_{\mathrm{rev}}(k)/E_{\mathrm{fwd}}(k)$", fontsize=7.4, color=SLATE)
    axes[-1].legend(fontsize=6.2, frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="lower left", handlelength=1.4, borderpad=0.35, labelspacing=0.25)
    fig.supxlabel("Radial Fourier Ring Index $k$", fontsize=7.4, color=SLATE, y=0.02)
    fig.subplots_adjust(left=0.14, right=0.99, top=0.91, bottom=0.17, wspace=0.08)
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.03)
    if out_png:
        fig.savefig(out_png, bbox_inches="tight", pad_inches=0.03, dpi=240)
    plt.close(fig)
    print("Wrote empirical spectral figure:", out_pdf)


def make_comparison_panel_with_zoom(
    img_paths: list,
    col_labels: list,
    crop_box: tuple,          # (x0, y0, x1, y1) in native image pixels
    out_path: str,
    box_color: tuple = (31, 78, 121),
    panel_w: int = 512,
):
    """Compose clean publication panel: top row = full frames with colored ROI box, bottom row = 1:1 zoomed ROI."""
    imgs = [Image.open(p).convert("RGB") for p in img_paths]
    orig_w, orig_h = imgs[0].size
    scale = panel_w / orig_w
    panel_h = int(round(orig_h * scale))
    cx0, cy0, cx1, cy1 = crop_box
    crop_w, crop_h = cx1 - cx0, cy1 - cy0
    zoom_h = int(round(panel_w * (crop_h / max(crop_w, 1))))

    pad = 10
    hdr_h = 30
    total_w = len(imgs) * panel_w + (len(imgs) - 1) * pad
    total_h = hdr_h + panel_h + pad + zoom_h
    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except Exception:
        font = ImageFont.load_default()

    for i, (im, lbl) in enumerate(zip(imgs, col_labels)):
        x_off = i * (panel_w + pad)
        # Header label
        bbox = draw.textbbox((0, 0), lbl, font=font)
        tw = bbox[2] - bbox[0]
        draw.text((x_off + (panel_w - tw) // 2, 4), lbl, fill=(30, 41, 59), font=font)

        # Full frame with colored ROI rectangle
        full_rs = im.resize((panel_w, panel_h), Image.Resampling.LANCZOS)
        d_full = ImageDraw.Draw(full_rs)
        rx0, ry0 = int(round(cx0 * scale)), int(round(cy0 * scale))
        rx1, ry1 = int(round(cx1 * scale)), int(round(cy1 * scale))
        d_full.rectangle([rx0, ry0, rx1, ry1], outline=box_color, width=3)
        canvas.paste(full_rs, (x_off, hdr_h))

        # Native-pixel zoomed crop (nearest/lanczos crisp border)
        crop = im.crop((cx0, cy0, cx1, cy1)).resize((panel_w, zoom_h), Image.Resampling.BICUBIC)
        d_crop = ImageDraw.Draw(crop)
        d_crop.rectangle([0, 0, panel_w - 1, zoom_h - 1], outline=box_color, width=3)
        canvas.paste(crop, (x_off, hdr_h + panel_h + pad))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    canvas.save(out_path, quality=96)
    print("Wrote panel:", out_path)


def _load_scored_map(part1_dir: str) -> dict:
    p = os.path.join(part1_dir, "part1_scored.jsonl")
    out = {}
    if os.path.isfile(p):
        with open(p) as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    out[d["key"]] = d
    return out


def make_fig5_sampler_sweep(part1_dir: str, out_pdf: str, out_png: str):
    """Build Figure 5: (a) 2x4 1:1 native-pixel zoom crops across steps/samplers on Juggernaut-XL-v9;
    (b) measured HF spectral error decay across 12/20/50 steps for UNet (Juggernaut) & Flow DiT (MOSS).
    """
    scored = _load_scored_map(part1_dir)
    if not scored:
        print("Missing part1_scored.jsonl in", part1_dir)
        return

    from matplotlib.gridspec import GridSpec

    fig = plt.figure(figsize=(6.7, 4.75), dpi=240)

    # Top (a): 2x4 native-pixel 1:1 crops aligned cleanly across full textwidth
    fig.text(0.51, 0.982, "(a) Visual Convergence Across Step Counts & Samplers (Juggernaut-XL-v9, 1:1 Crops)",
             fontsize=8.2, fontweight="bold", color=SLATE, ha="center", va="top")
    crop_box = (240, 230, 600, 465)
    cols = [
        ("Euler a (12 st)", "juggernaut/sweep_euler_a_12st_vanilla.png", "juggernaut/sweep_euler_a_12st_sssi.png"),
        ("Euler a (20 st)", "juggernaut/sweep_euler_a_20st_vanilla.png", "juggernaut/sweep_euler_a_20st_sssi.png"),
        ("Euler a (50 st)", "juggernaut/sweep_euler_a_50st_vanilla.png", "juggernaut/sweep_euler_a_50st_sssi.png"),
        ("Euler ODE (12 st)", "juggernaut/sweep_euler_12st_vanilla.png", "juggernaut/sweep_euler_12st_sssi.png"),
    ]
    gs_top = GridSpec(2, 4, figure=fig, left=0.055, right=0.99, top=0.922, bottom=0.558, wspace=0.035, hspace=0.045)
    for c_idx, (title, p_van, p_sssi) in enumerate(cols):
        for r_idx, (path, rlbl, rcol) in enumerate([(p_van, "Vanilla", RED), (p_sssi, "SSSI (Ours)", TEAL)]):
            ax = fig.add_subplot(gs_top[r_idx, c_idx])
            im = Image.open(os.path.join(part1_dir, path)).convert("RGB").crop(crop_box)
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(rcol if r_idx == 1 else "#CBD5E1")
                sp.set_linewidth(1.25 if r_idx == 1 else 0.75)
            if r_idx == 0:
                ax.set_title(title, fontsize=7.8, fontweight="bold", color=SLATE, pad=3.5)
            if c_idx == 0:
                ax.set_ylabel(rlbl, fontsize=7.8, fontweight="bold", color=rcol, labelpad=4)

    # Bottom (b): Quantitative HF spectral error vs step count on UNet & Flow DiT with ONE shared legend
    fig.text(0.51, 0.510, "(b) Quantitative High-Frequency Spectral Error Decay (Ancestral vs. Deterministic ODE)",
             fontsize=8.2, fontweight="bold", color=SLATE, ha="center", va="top")
    gs_bot = GridSpec(1, 2, figure=fig, left=0.085, right=0.99, top=0.352, bottom=0.095, wspace=0.15)
    steps_x = [12, 20, 50]
    specs = [
        ("juggernaut", "Juggernaut-XL-v9 (UNet, CFG 5.0)", "euler_a", "euler"),
        ("moss", "MOSS-Image (5B Flow DiT, CFG 4.0)", "euler_a_rf", "euler"),
    ]
    legend_handles = None
    for p_idx, (mkey, title, anc_name, ode_name) in enumerate(specs):
        ax = fig.add_subplot(gs_bot[0, p_idx])
        def _vals(sampler, method):
            return [scored[f"sweep:{mkey}:{sampler}:{st}st:{method}"]["metrics"]["spec_err_hf"] for st in steps_x]

        h1, = ax.plot(steps_x, _vals(anc_name, "vanilla"), color=RED, ls="--", marker="o", ms=4.3, lw=1.6, label="Ancestral Vanilla")
        h2, = ax.plot(steps_x, _vals(anc_name, "sssi"), color=TEAL, ls="-", marker="s", ms=4.5, lw=1.9, label="Ancestral + SSSI")
        h3, = ax.plot(steps_x, _vals(ode_name, "vanilla"), color=AMBER, ls=":", marker="^", ms=4.3, lw=1.45, label="Euler ODE Vanilla")
        h4, = ax.plot(steps_x, _vals(ode_name, "sssi"), color=NAVY, ls="-.", marker="D", ms=3.9, lw=1.55, label="Euler ODE + SSSI")
        if p_idx == 0:
            legend_handles = [h1, h2, h3, h4]

        ax.set_title(title, fontsize=7.9, fontweight="bold", color=SLATE, pad=4)
        ax.set_xlabel("Sampling Steps $N$", fontsize=7.8, color=SLATE)
        ax.set_xticks(steps_x)
        ax.set_ylim(0.0, 0.35 if p_idx == 0 else 0.23)
        from matplotlib.ticker import FormatStrFormatter
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.grid(True, axis="y", color="#E2E8F0", lw=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=7.3)
        if p_idx == 0:
            ax.set_ylabel(r"HF Error $\Delta_{\mathrm{spec}}^{\mathrm{HF}}$ ($\downarrow$)", fontsize=7.8, color=SLATE)

    fig.legend(
        handles=legend_handles, ncol=4, loc="upper center", bbox_to_anchor=(0.53, 0.474),
        fontsize=7.0, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        columnspacing=1.2, handlelength=2.1, borderpad=0.35,
    )

    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04)
    if out_png:
        fig.savefig(out_png, bbox_inches="tight", pad_inches=0.04, dpi=240)
    plt.close(fig)
    print("Wrote Figure 5:", out_pdf)


def make_fig6_ablations(part1_dir: str, out_pdf: str, out_png: str):
    """Build Figure 6: (a) 5 native-pixel 1:1 visual ablation crops on Juggernaut-XL-v9;
    (b-d) sensitivity sweeps for strength s, gain cap g_max, and LF cutoff k_min on Juggernaut & MOSS.
    """
    scored = _load_scored_map(part1_dir)
    if not scored:
        print("Missing part1_scored.jsonl in", part1_dir)
        return

    from matplotlib.gridspec import GridSpec

    fig = plt.figure(figsize=(6.7, 4.45), dpi=240)

    # Top (a): 5 1:1 crops aligned cleanly across full width, with CFG 5 | CFG 9 visual separator
    fig.text(0.50, 0.980, "(a) Visual Component Ablations — Stein Estimator (CFG 5) & CFG-Safe Guard (CFG 9)",
             fontsize=8.2, fontweight="bold", color=SLATE, ha="center", va="top")
    crop_box = (240, 210, 600, 520)
    panels = [
        ("Vanilla\n(CFG 5)", "juggernaut/show_photo_fisherman_s42107_vanilla.png", "HF 0.284\nDISTS 0.263", "#94A3B8"),
        (r"Naive $\Vert P_k D_c \Vert^2$" + "\n(CFG 5)", "juggernaut/abl_naive_est.png", "HF 0.285\nDISTS 0.263", RED),
        ("SSSI Default\n(CFG 5)", "juggernaut/show_photo_fisherman_s42107_sssi.png", "HF 0.119\nDISTS 0.157", TEAL),
        ("Unsafe Direct\n(CFG 9)", "juggernaut/abl_hicfg_unsafe_direct.png", "clip 1.77%\nsat 0.355", RED),
        ("SSSI CFG-Safe\n(CFG 9)", "juggernaut/abl_hicfg_sssi_safe.png", "clip 0.30%\nsat 0.331", NAVY),
    ]
    gs_top = GridSpec(1, 6, figure=fig, width_ratios=[1, 1, 1, 0.16, 1, 1],
                      left=0.01, right=0.99, top=0.885, bottom=0.585, wspace=0.08)
    col_map = [0, 1, 2, 4, 5]
    for idx_p, (title, rel_p, sub, ecol) in enumerate(panels):
        ax = fig.add_subplot(gs_top[0, col_map[idx_p]])
        im = Image.open(os.path.join(part1_dir, rel_p)).convert("RGB").crop(crop_box)
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(ecol)
            sp.set_linewidth(1.35 if ecol in (TEAL, NAVY, RED) else 0.8)
        ax.set_title(title, fontsize=7.4, fontweight="bold", color=SLATE, pad=4.0)
        ax.set_xlabel(sub, fontsize=6.7, color=SLATE, labelpad=3.5)

    # Subtle vertical dashed divider separating CFG 5 (left 3) from CFG 9 (right 2)
    ax_sep = fig.add_subplot(gs_top[0, 3])
    ax_sep.axis("off")
    ax_sep.plot([0.5, 0.5], [0.02, 0.98], color="#CBD5E1", ls="--", lw=1.0, transform=ax_sep.transAxes)

    # Bottom (b, c, d): 3 quantitative sensitivity panels (tight vertical rhythm, aligned right edge)
    gs_bot = GridSpec(1, 3, figure=fig, left=0.085, right=0.99, top=0.425, bottom=0.105, wspace=0.32)

    def _m(key, metric):
        return scored[key]["metrics"][metric]

    # (b) Strength s
    ax_s = fig.add_subplot(gs_bot[0, 0])
    s_vals = [0.0, 0.50, 0.85, 1.00, 1.25]
    j_s_keys = [
        "show:juggernaut:photo_fisherman:s42107:vanilla",
        "abl:juggernaut:str_050",
        "show:juggernaut:photo_fisherman:s42107:sssi",
        "abl:juggernaut:str_100",
        "abl:juggernaut:str_125",
    ]
    m_s_keys = [
        "show:moss:photo_fisherman:s42107:vanilla",
        "abl:moss:str_050",
        "show:moss:photo_fisherman:s42107:sssi",
        "abl:moss:str_100",
        "abl:moss:str_125",
    ]
    ax_s.axvline(0.85, color="#94A3B8", ls=":", lw=1.0)
    ax_s.plot(s_vals, [_m(k, "spec_err_hf") for k in j_s_keys], color=NAVY, marker="o", ms=4.2, lw=1.7, label="Juggernaut")
    ax_s.plot(s_vals, [_m(k, "spec_err_hf") for k in m_s_keys], color=TEAL, marker="s", ms=4.0, lw=1.7, label="MOSS-Image")
    ax_s.set_title("(b) Strength $s$", fontsize=8.0, fontweight="bold", color=SLATE, pad=4)
    ax_s.set_xlabel("Strength $s$ (default $0.85$)", fontsize=7.4, color=SLATE)
    ax_s.set_ylabel(r"HF Error $\Delta_{\mathrm{spec}}^{\mathrm{HF}}$ ($\downarrow$)", fontsize=7.4, color=SLATE)
    ax_s.set_xticks([0.0, 0.5, 0.85, 1.25])
    ax_s.grid(True, axis="y", color="#E2E8F0", lw=0.6)
    ax_s.spines["top"].set_visible(False)
    ax_s.spines["right"].set_visible(False)
    ax_s.tick_params(labelsize=7.0)
    ax_s.legend(fontsize=6.4, frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper right")

    # (c) Gain cap g_max (categorical spacing + explicit axis-break marker between 1.30 and 2.00)
    ax_g = fig.add_subplot(gs_bot[0, 1])
    gx = [0, 1, 2, 3]
    g_lbls = ["1.05", "1.15", "1.30", "2.00"]
    j_g_keys = ["abl:juggernaut:gmax_105", "show:juggernaut:photo_fisherman:s42107:sssi", "abl:juggernaut:gmax_130", "abl:juggernaut:gmax_200"]
    m_g_keys = ["abl:moss:gmax_105", "show:moss:photo_fisherman:s42107:sssi", "abl:moss:gmax_130", "abl:moss:gmax_200"]
    ax_g.axvline(1, color="#94A3B8", ls=":", lw=1.0)
    ax_g.plot(gx, [_m(k, "spec_err_hf") for k in j_g_keys], color=NAVY, marker="o", ms=4.2, lw=1.7)
    ax_g.plot(gx, [_m(k, "spec_err_hf") for k in m_g_keys], color=TEAL, marker="s", ms=4.0, lw=1.7)
    ax_g.annotate("Self-bounded\nplateau", xy=(2.1, _m(j_g_keys[2], "spec_err_hf") + 0.005), xytext=(1.32, 0.163),
                  fontsize=6.6, color=NAVY, fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.9))
    ax_g.text(2.5, 0.0, "//", fontsize=7.5, color="#64748B", ha="center", va="center",
              bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none"), clip_on=False)
    ax_g.set_title(r"(c) Gain Cap $g_{\max}$", fontsize=8.0, fontweight="bold", color=SLATE, pad=4)
    ax_g.set_xlabel(r"Gain Cap $g_{\max}$ (default $1.15$)", fontsize=7.4, color=SLATE)
    ax_g.set_ylim(0.0, 0.21)
    ax_g.set_xticks(gx)
    ax_g.set_xticklabels(g_lbls)
    ax_g.grid(True, axis="y", color="#E2E8F0", lw=0.6)
    ax_g.spines["top"].set_visible(False)
    ax_g.spines["right"].set_visible(False)
    ax_g.tick_params(labelsize=7.0)

    # (d) Low-frequency lock k_min (clear shaded band label + non-overlapping legend)
    ax_k = fig.add_subplot(gs_bot[0, 2])
    k_vals = [0, 1, 3, 5]
    m_k_keys = ["abl:moss:no_lf_lock_k0", "abl:moss:kmin_1", "show:moss:photo_fisherman:s42107:sssi", "abl:moss:kmin_5"]
    j_k_keys = ["abl:juggernaut:no_lf_lock_k0", "abl:juggernaut:kmin_1", "show:juggernaut:photo_fisherman:s42107:sssi", "abl:juggernaut:kmin_5"]
    ax_k.axvspan(-0.35, 2.5, color="#FEF2F2", zorder=0)
    ax_k.axvline(3, color="#94A3B8", ls=":", lw=1.0)
    ax_k.text(1.05, 0.137, "LF unlocked", fontsize=6.4, fontstyle="italic", color=RED, ha="center", va="top")
    ax_k.plot(k_vals, [_m(k, "spec_err_lf") for k in m_k_keys], color=TEAL, marker="s", ms=4.2, lw=1.7, label="MOSS LF Err.")
    ax_k.plot(k_vals, [_m(k, "spec_err_hf") for k in j_k_keys], color=AMBER, ls="--", marker="^", ms=4.0, lw=1.5, label="Jugg HF Err.")
    ax_k.set_title(r"(d) LF Lock $k_{\min}$", fontsize=8.0, fontweight="bold", color=SLATE, pad=4)
    ax_k.set_xlabel(r"Min Ring $k_{\min}$ (default $3$)", fontsize=7.4, color=SLATE)
    ax_k.set_ylabel(r"Spectral Error ($\downarrow$)", fontsize=7.4, color=SLATE)
    ax_k.set_xticks([0, 1, 3, 5])
    ax_k.set_ylim(0.042, 0.145)
    ax_k.grid(True, axis="y", color="#E2E8F0", lw=0.6)
    ax_k.spines["top"].set_visible(False)
    ax_k.spines["right"].set_visible(False)
    ax_k.tick_params(labelsize=7.0)
    ax_k.legend(fontsize=6.2, frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="center left", bbox_to_anchor=(0.02, 0.56))

    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04)
    if out_png:
        fig.savefig(out_png, bbox_inches="tight", pad_inches=0.04, dpi=240)
    plt.close(fig)
    print("Wrote Figure 6:", out_pdf)


def _load_font(size: int, bold: bool = True):
    path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def compose_teaser_figure(items: list, out_path: str, col_w: int = 760):
    """Build Figure 1 (3-genre Page-1 Teaser):
    Each item dict: {title, vanilla_path, sssi_path, crop_box: (x0,y0,x1,y1), accent: (r,g,b)}.
    Layout per column: Title -> Full Frame (SSSI) with ROI box -> Side-by-side Vanilla | SSSI 1:1 zoom crops.
    """
    n = len(items)
    pad_col = 22
    pad_inner = 10
    title_h = 54
    sub_h = 42
    full_h = int(round(col_w * 0.78))
    zoom_w = (col_w - pad_inner) // 2
    zoom_h = zoom_w  # square 1:1 zoom display

    total_w = n * col_w + (n - 1) * pad_col
    total_h = title_h + full_h + pad_inner + sub_h + zoom_h
    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(35, bold=True)
    f_sub = _load_font(29, bold=True)

    for i, it in enumerate(items):
        x0 = i * (col_w + pad_col)
        im_v = Image.open(it["vanilla_path"]).convert("RGB")
        im_s = Image.open(it["sssi_path"]).convert("RGB")
        cx0, cy0, cx1, cy1 = it["crop_box"]
        accent = tuple(it.get("accent", (15, 118, 110)))

        # Center-crop full frame slightly if needed to match unified full_h aspect cleanly, keeping ROI visible
        ow, oh = im_s.size
        target_ar = col_w / full_h
        cur_ar = ow / oh
        if cur_ar > target_ar:
            nw = int(round(oh * target_ar))
            rcx = (cx0 + cx1) // 2
            fx0 = it["full_x0"] if "full_x0" in it else max(0, min(ow - nw, rcx - nw // 2))
            fx0 = max(0, min(ow - nw, fx0))
            fy0, fx1, fy1 = 0, fx0 + nw, oh
        else:
            nh = int(round(ow / target_ar))
            rcy = (cy0 + cy1) // 2
            fy0 = it["full_y0"] if "full_y0" in it else max(0, min(oh - nh, rcy - nh // 2))
            fy0 = max(0, min(oh - nh, fy0))
            fx0, fx1, fy1 = 0, ow, fy0 + nh
        full_crop = im_s.crop((fx0, fy0, fx1, fy1)).resize((col_w, full_h), Image.Resampling.LANCZOS)
        sx, sy = col_w / (fx1 - fx0), full_h / (fy1 - fy0)
        d_full = ImageDraw.Draw(full_crop)
        rx0, ry0 = int(round((cx0 - fx0) * sx)), int(round((cy0 - fy0) * sy))
        rx1, ry1 = int(round((cx1 - fx0) * sx)), int(round((cy1 - fy0) * sy))
        d_full.rectangle([rx0 - 3, ry0 - 3, rx1 + 3, ry1 + 3], outline=(255, 255, 255), width=3)
        d_full.rectangle([rx0, ry0, rx1, ry1], outline=accent, width=5)
        d_full.rectangle([0, 0, col_w - 1, full_h - 1], outline=(203, 213, 225), width=2)

        # Title
        tb = draw.textbbox((0, 0), it["title"], font=f_title)
        draw.text((x0 + (col_w - (tb[2] - tb[0])) // 2, 7), it["title"], fill=(30, 41, 59), font=f_title)
        canvas.paste(full_crop, (x0, title_h))

        # Side-by-side Vanilla vs SSSI zoom crops
        zy = title_h + full_h + pad_inner
        for j, (lbl, im_src, bcol) in enumerate([
            ("Vanilla", im_v, (192, 57, 43)),
            ("SSSI (Ours)", im_s, accent),
        ]):
            zx = x0 + j * (zoom_w + pad_inner)
            sb = draw.textbbox((0, 0), lbl, font=f_sub)
            draw.text((zx + (zoom_w - (sb[2] - sb[0])) // 2, zy + 4), lbl, fill=bcol, font=f_sub)
            zc = im_src.crop((cx0, cy0, cx1, cy1)).resize((zoom_w, zoom_h), Image.Resampling.BICUBIC)
            dz = ImageDraw.Draw(zc)
            dz.rectangle([0, 0, zoom_w - 1, zoom_h - 1], outline=bcol, width=5 if j == 1 else 3)
            canvas.paste(zc, (zx, zy + sub_h))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    canvas.save(out_path, quality=95, subsampling=0)
    print("Wrote Teaser Figure:", out_path, canvas.size)


def compose_4way_figure(rows: list, out_path: str, cell_w: int = 440):
    """Build multi-row 4-way baseline comparison figure (Figures 4 & 5):
    Each row dict: {row_label, vanilla, eps_scale, wpp, sssi, crop_box: (x0,y0,x1,y1), accent: (r,g,b)}.
    Columns: [Full Frame + ROI] | [Vanilla] | [eps-Scaling] | [W++] | [SSSI (Ours)].
    """
    pad_x = 12
    pad_y = 32
    hdr_h = 60
    row_lbl_h = 48
    cell_h = cell_w

    cols = ["Full Frame (ROI)", "Vanilla", "ε-Scaling", "W++", "SSSI (Ours)"]
    total_w = 5 * cell_w + 4 * pad_x
    total_h = hdr_h + 10 + len(rows) * (row_lbl_h + cell_h) + (len(rows) - 1) * pad_y
    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_hdr = _load_font(33, bold=True)
    f_row = _load_font(27, bold=True)

    for c_i, col_lbl in enumerate(cols):
        cx = c_i * (cell_w + pad_x)
        col_fill = (15, 118, 110) if c_i == 4 else (30, 41, 59)
        tb = draw.textbbox((0, 0), col_lbl, font=f_hdr)
        draw.text((cx + (cell_w - (tb[2] - tb[0])) // 2, 6), col_lbl, fill=col_fill, font=f_hdr)
    # Clean hairline divider separating global column headers from Row 1
    draw.line([(0, hdr_h - 4), (total_w, hdr_h - 4)], fill=(203, 213, 225), width=2)

    for r_i, row in enumerate(rows):
        y_top = hdr_h + 10 + r_i * (row_lbl_h + cell_h + pad_y)
        draw.text((2, y_top + 6), row["row_label"], fill=(31, 78, 121), font=f_row)
        y_img = y_top + row_lbl_h
        cx0, cy0, cx1, cy1 = row["crop_box"]
        accent = tuple(row.get("accent", (15, 118, 110)))

        im_s = Image.open(row["sssi"]).convert("RGB")
        # Full-frame square-cropped context centered on ROI
        ow, oh = im_s.size
        side = min(ow, oh)
        rcx, rcy = (cx0 + cx1) // 2, (cy0 + cy1) // 2
        fx0 = row["full_x0"] if "full_x0" in row else max(0, min(ow - side, rcx - side // 2))
        fy0 = row["full_y0"] if "full_y0" in row else max(0, min(oh - side, rcy - side // 2))
        fx0 = max(0, min(ow - side, fx0))
        fy0 = max(0, min(oh - side, fy0))
        full_sq = im_s.crop((fx0, fy0, fx0 + side, fy0 + side)).resize((cell_w, cell_h), Image.Resampling.LANCZOS)
        sc = cell_w / side
        df = ImageDraw.Draw(full_sq)
        rx0, ry0 = int((cx0 - fx0) * sc), int((cy0 - fy0) * sc)
        rx1, ry1 = int((cx1 - fx0) * sc), int((cy1 - fy0) * sc)
        df.rectangle([rx0 - 3, ry0 - 3, rx1 + 3, ry1 + 3], outline=(255, 255, 255), width=3)
        df.rectangle([rx0, ry0, rx1, ry1], outline=accent, width=4)
        df.rectangle([0, 0, cell_w - 1, cell_h - 1], outline=(203, 213, 225), width=2)
        canvas.paste(full_sq, (0, y_img))

        for c_i, mkey in enumerate(("vanilla", "eps_scale", "wpp", "sssi"), start=1):
            im_m = Image.open(row[mkey]).convert("RGB")
            zc = im_m.crop((cx0, cy0, cx1, cy1)).resize((cell_w, cell_h), Image.Resampling.BICUBIC)
            dz = ImageDraw.Draw(zc)
            ecol = accent if mkey == "sssi" else ((192, 57, 43) if mkey == "vanilla" else (203, 213, 225))
            dz.rectangle([0, 0, cell_w - 1, cell_h - 1], outline=ecol, width=5 if mkey == "sssi" else 2)
            canvas.paste(zc, (c_i * (cell_w + pad_x), y_img))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    canvas.save(out_path, quality=95, subsampling=0)
    print("Wrote 4-Way Figure:", out_path, canvas.size)


def print_part2_tables(summary_path: str):
    """Print clean console & LaTeX-ready summary rows from summary_table3.json."""
    s = json.load(open(summary_path))
    for gkey, g in sorted(s.items()):
        print(f"\n=== {gkey} (n={g['n']}) ===")
        for m in ("vanilla", "eps_scale", "wpp", "sssi"):
            if m not in g["methods"]:
                continue
            md = g["methods"][m]
            def _v(k, fmt=".4f"):
                return f"{md[k]['mean']:{fmt}}" if k in md else "-"
            def _wr(k):
                if k in md and "winrate_vs_vanilla" in md[k]:
                    p = md[k]["wilcoxon_p"]
                    ps = "<1e-4" if p < 1e-4 else f"{p:.3g}"
                    return f"{md[k]['winrate_vs_vanilla']:.1f}% [{md[k]['ci_lo']:.1f},{md[k]['ci_hi']:.1f}] p={ps}"
                return "-"
            print(
                f"  {m:10s} | LF={_v('spec_err_lf')} HF={_v('spec_err_hf')} "
                f"DISTS={_v('dists_ref')} LPIPS={_v('lpips_ref')} "
                f"HPSv3={_v('hpsv3','.3f')} Pick={_v('pickscore','.3f')} ImgR={_v('imagereward','.3f')} "
                f"CIQA={_v('clipiqa_plus')} MUSIQ={_v('musiq','.2f')} CLIP={_v('clip')} "
                f"sat={_v('sat_mean')} clip%={100*md['clip_rate']['mean']:.3f}% ov={_v('overhead_pct','.3f')}%"
            )
            if m == "sssi":
                print(
                    f"    WR vs Van: HF={_wr('spec_err_hf')} | DISTS={_wr('dists_ref')} | "
                    f"HPSv3={_wr('hpsv3')} | Pick={_wr('pickscore')} | ImgR={_wr('imagereward')} | CIQA={_wr('clipiqa_plus')}"
                )


def _load_dedup_jsonl(path: str) -> list:
    if not os.path.isfile(path):
        return []
    seen = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                seen[r["idx"]] = r
    return list(seen.values())


def make_fig_real_latent_probe(r2_out_dir: str, out_pdf: str, out_png: str = "", r3_out_dir: str = ""):
    """Build Real-Latent Estimator Validation figure (Exp R2-A + Route #3 Kodak & uncond probes)."""
    models = [
        ("juggernaut", "Juggernaut-XL (UNet)", NAVY, "o"),
        ("noobai", "NoobAI-XL (UNet)", "#2563EB", "^"),
        ("moss", "MOSS-Image (5B DiT)", TEAL, "s"),
        ("zimage", "Z-Image (6B DiT)", AMBER, "D"),
        ("anima", "Anima (2B DiT)", "#7C3AED", "v"),
    ]
    loaded = []
    for mkey, lbl, col, mk in models:
        p = os.path.join(r2_out_dir, f"r2a_real_latent_{mkey}.json")
        if os.path.isfile(p):
            loaded.append((mkey, lbl, col, mk, json.load(open(p)), False))
    if r3_out_dir:
        pk = os.path.join(r3_out_dir, "r3_kodak_probe.json")
        if os.path.isfile(pk):
            kd = json.load(open(pk))["uncond"]
            loaded.append(("kodak_uncond", "Kodak Photos (uncond)", "#0F172A", "*", kd, True))
        pu = os.path.join(r3_out_dir, "r3_jugg_uncond_probe.json")
        if os.path.isfile(pu):
            ud = json.load(open(pu))
            loaded.append(("jugg_uncond", "Juggernaut (uncond)", "#64748B", "P", ud, True))
    if not loaded:
        print("No r2a_real_latent_*.json found in", r2_out_dir)
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.7, 2.95), dpi=240)
    legend_handles = []
    for mkey, lbl, col, mk, d, is_r3 in loaded:
        is_flow = bool(d.get("is_flow", False))
        xs, rc, rn, pr = [], [], [], []
        for sk in sorted(d["sigmas"].keys(), key=lambda x: float(x)):
            sv = float(sk)
            av = (1.0 - sv) if is_flow else 1.0
            if av <= 0.05:
                continue
            s = d["sigmas"][sk]
            xs.append(sv / av)
            rc.append(s["hf_ens_ratio_cross"])
            rn.append(s["hf_ens_ratio_naive"])
            pr.append(s["hf_per_img_r"])
        order = np.argsort(xs)
        xs = np.asarray(xs)[order]
        rc = np.asarray(rc)[order]
        rn = np.asarray(rn)[order]
        pr = np.asarray(pr)[order]
        lw = 1.85 if mkey == "kodak_uncond" else (1.35 if mkey == "jugg_uncond" else 1.55)
        ms = 5.0 if mkey == "kodak_uncond" else 3.7
        ls = "-." if mkey == "jugg_uncond" else "-"
        zo = 6 if mkey == "kodak_uncond" else (3 if mkey == "jugg_uncond" else 4)
        h, = ax1.plot(xs, rc, color=col, marker=mk, ms=ms, lw=lw, ls=ls, label=lbl, clip_on=True, zorder=zo)
        legend_handles.append(h)
        if mkey in ("juggernaut", "moss", "kodak_uncond"):
            ax1.plot(xs, rn, color=col, marker=mk, ms=3.0, lw=1.05, ls="--", alpha=0.62, clip_on=True, zorder=2)
        ax2.plot(xs, pr, color=col, marker=mk, ms=ms, lw=lw, ls=ls, clip_on=True, zorder=zo)

    ax1.axhline(1.0, color="#64748B", lw=1.0, ls=":", zorder=1)
    h_naive, = ax1.plot([], [], color="#475569", lw=1.2, ls="--", label=r"Naive $\Vert P_k D_\theta \Vert^2$ (a)")
    legend_handles.append(h_naive)
    ax2.axhline(0.0, color="#64748B", lw=1.0, ls=":", zorder=1)

    ax1.set_xscale("log")
    ax1.set_title("(a) Ensemble Ratio $\\mathbb{E}[\\widehat{E}_{x_0}]/\\mathbb{E}[E_{\\mathrm{true}}]$ ($k \\geq 3$)", fontsize=8.0, fontweight="bold", color=SLATE, pad=5)
    ax1.set_xlabel(r"Effective Noise Ratio $\sigma_t / \alpha_t$ (log scale)", fontsize=7.6, color=SLATE)
    ax1.set_ylabel("Ensemble Power Ratio", fontsize=7.6, color=SLATE)
    ax1.set_ylim(0.0, 1.68)
    ax1.annotate("Z-Image: 4.0× / 14.9×\n($\\sigma \\geq 0.88$, guarded)", xy=(3.95, 1.54), xytext=(0.12, 1.32),
                 fontsize=6.7, color=AMBER, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=AMBER, lw=0.9))
    ax1.grid(True, which="major", color="#E2E8F0", lw=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.tick_params(labelsize=7.1)

    ax2.set_xscale("log")
    ax2.set_title("(b) Per-Image Correlation $r(\\widehat{E}_{x_0}, E_{\\mathrm{true}})$ ($k \\geq 3$)", fontsize=8.0, fontweight="bold", color=SLATE, pad=5)
    ax2.set_xlabel(r"Effective Noise Ratio $\sigma_t / \alpha_t$ (log scale)", fontsize=7.6, color=SLATE)
    ax2.set_ylabel("Per-Image Pearson $r$", fontsize=7.6, color=SLATE)
    ax2.set_ylim(-0.06, 1.06)
    ax2.text(0.11, 0.03, "Static prior ($r=0$)", fontsize=6.4, color="#64748B", fontstyle="italic")
    ax2.grid(True, which="major", color="#E2E8F0", lw=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(labelsize=7.1)

    fig.legend(
        handles=legend_handles, ncol=4, loc="upper center", bbox_to_anchor=(0.53, 1.01),
        fontsize=6.6, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        columnspacing=0.9, handlelength=1.65, borderpad=0.30, labelspacing=0.22,
    )
    fig.subplots_adjust(left=0.08, right=0.99, top=0.75, bottom=0.16, wspace=0.20)
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04)
    if out_png:
        fig.savefig(out_png, bbox_inches="tight", pad_inches=0.04, dpi=240)
    plt.close(fig)
    print("Wrote real-latent probe figure:", out_pdf)


def make_fig2b_r2(r2_out_dir: str, out_pdf: str, out_png: str = ""):
    """Upgrade Figure 2b using 10-prompt mean +/- 1 SE spectral ratios from Exp R2-D traces."""
    panels = []
    for mkey, short_title in [("juggernaut", "Juggernaut-XL (UNet, N=10)"), ("moss", "MOSS-Image (DiT, N=10)")]:
        p = os.path.join(r2_out_dir, f"r2d_traces_{mkey}.json")
        if not os.path.isfile(p):
            continue
        traces = json.load(open(p))["traces"]
        per_prompt_v, per_prompt_s = [], []
        for tr in traces:
            fwd, sv, ss = tr["fwd"], tr["vanilla"], tr["sssi"]
            n = min(len(fwd), len(sv), len(ss))
            lo_s, hi_s = max(1, int(0.30 * n)), max(2, int(0.90 * n))
            rv_p, rs_p = [], []
            for idx in range(lo_s, hi_s):
                ef = np.maximum(np.asarray(fwd[idx]["e_fwd"], dtype=np.float64), 1e-10)
                ev = np.maximum(np.asarray(sv[idx]["e_y"], dtype=np.float64), 1e-10)
                es = np.maximum(np.asarray(ss[idx]["e_out"], dtype=np.float64), 1e-10)
                rv_p.append(ev / ef)
                rs_p.append(es / ef)
            if rv_p:
                per_prompt_v.append(np.mean(rv_p, axis=0))
                per_prompt_s.append(np.mean(rs_p, axis=0))
        if per_prompt_v:
            av = np.asarray(per_prompt_v)
            as_ = np.asarray(per_prompt_s)
            se_v = av.std(axis=0, ddof=1) / np.sqrt(len(av)) if len(av) > 1 else np.zeros(16)
            se_s = as_.std(axis=0, ddof=1) / np.sqrt(len(as_)) if len(as_) > 1 else np.zeros(16)
            panels.append((short_title, av.mean(axis=0), se_v, as_.mean(axis=0), se_s))

    if not panels:
        print("No r2d traces found in", r2_out_dir)
        return

    fig, axes = plt.subplots(1, len(panels), figsize=(3.68, 2.50), dpi=240, sharey=True)
    if len(panels) == 1:
        axes = [axes]
    rings = np.arange(16)
    for p_i, (ax, (title, rv, sev, rs, ses)) in enumerate(zip(axes, panels)):
        ax.axvspan(-0.5, 2.5, color="#F1F5F9", zorder=0, label="LF Locked ($k<3$)")
        ax.axhline(1.0, color="#64748B", lw=1.0, ls="--", zorder=1, label="Forward Marginal ($1.0$)")
        ax.plot(rings, rv, color=RED, marker="o", ms=2.8, lw=1.4, label="Vanilla Reverse", zorder=3)
        ax.fill_between(rings, rv - sev, rv + sev, color=RED, alpha=0.16, zorder=2)
        ax.plot(rings, rs, color=TEAL, marker="s", ms=2.8, lw=1.5, label="SSSI (Ours)", zorder=4)
        ax.fill_between(rings, rs - ses, rs + ses, color=TEAL, alpha=0.18, zorder=3)
        ax.fill_between(rings[3:], rv[3:], rs[3:], color="#99F6E4", alpha=0.28, zorder=1)
        ax.set_title(title, fontsize=7.3, fontweight="bold", color=SLATE, pad=4)
        ax.set_xticks([0, 3, 6, 9, 12, 15])
        ax.tick_params(labelsize=7.0)
        ax.grid(True, axis="y", color="#E2E8F0", lw=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        def_pct = 100.0 * (1.0 - float(rv[3:].mean()))
        if p_i == 0:
            ax.annotate(f"~{def_pct:.0f}% deficit", xy=(9.5, float(rv[9])), xytext=(3.6, min(0.87, float(rv[9]) + 0.06)),
                        fontsize=6.8, color=RED, fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color=RED, lw=0.85))
        elif p_i == 1:
            ax.annotate(f"~{def_pct:.1f}% mid-late\n(~20% at step 14)", xy=(11.5, 0.5 * (float(rv[11]) + float(rv[12]))), xytext=(8.6, 1.11),
                        ha="center", fontsize=6.6, color=RED, fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color=RED, lw=0.85, connectionstyle="arc3,rad=-0.10"))
    axes[0].set_ylabel(r"Power Ratio $E_{\mathrm{rev}}(k)/E_{\mathrm{fwd}}(k)$", fontsize=7.4, color=SLATE)
    axes[-1].legend(fontsize=6.4, frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="lower left", handlelength=1.35, borderpad=0.26, labelspacing=0.20)
    fig.supxlabel("Radial Fourier Ring Index $k$", fontsize=7.4, color=SLATE, y=0.02)
    fig.subplots_adjust(left=0.145, right=0.99, top=0.90, bottom=0.18, wspace=0.13)
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.03)
    if out_png:
        fig.savefig(out_png, bbox_inches="tight", pad_inches=0.03, dpi=240)
    plt.close(fig)
    print("Wrote 10-prompt Fig 2b:", out_pdf)


def make_fig6_r2(part1_dir: str, r2_out_dir: str, out_pdf: str, out_png: str = "", r3_out_dir: str = ""):
    """Build upgraded Figure 7: (a) 1:1 visual ablation crops + (b-d) multi-seed N=30 sweeps (+/- 1 SE)."""
    j_rows = _load_dedup_jsonl(os.path.join(r2_out_dir, "scored_r2c_abl_juggernaut.jsonl"))
    u_rows_r2 = _load_dedup_jsonl(os.path.join(r2_out_dir, "scored_r2b_juggernaut_unguided.jsonl"))
    u_rows_r3 = _load_dedup_jsonl(os.path.join(r3_out_dir, "scored_r3_jugg_unguided.jsonl")) if r3_out_dir else []
    m_rows = _load_dedup_jsonl(os.path.join(r2_out_dir, "scored_r2bc_moss.jsonl"))
    if not (j_rows and m_rows):
        print("Missing Route #2 multi-seed ablation JSONLs in", r2_out_dir)
        return

    from matplotlib.gridspec import GridSpec

    def _mean_se(rows, tag, metric):
        vals = np.asarray([r["results"][tag][metric] for r in rows if tag in r["results"] and metric in r["results"][tag]], dtype=np.float64)
        return float(vals.mean()), float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0

    fig = plt.figure(figsize=(6.7, 4.82), dpi=240)
    fig.text(0.50, 0.985, "(a) Visual Ablations (Seed 42107; CFG 9 N=30 mean clip: 0.83% Unsafe vs. 0.61% SSSI vs. 0.31% Van.)",
             fontsize=7.6, fontweight="bold", color=SLATE, ha="center", va="top")
    crop_box = (240, 210, 600, 520)
    panels = [
        ("Vanilla\n(CFG 5)", "juggernaut/show_photo_fisherman_s42107_vanilla.png", "HF 0.284\nDISTS 0.263", "#94A3B8"),
        (r"Naive $\Vert P_k D_c \Vert^2$" + "\n(CFG 5)", "juggernaut/abl_naive_est.png", "HF 0.285\nDISTS 0.263", RED),
        ("SSSI Default\n(CFG 5)", "juggernaut/show_photo_fisherman_s42107_sssi.png", "HF 0.119\nDISTS 0.157", TEAL),
        ("Unsafe Direct\n(CFG 9)", "juggernaut/abl_hicfg_unsafe_direct.png", "seed 1.77%\n(N=30: 0.83%)", RED),
        ("SSSI Guarded\n(CFG 9)", "juggernaut/abl_hicfg_sssi_safe.png", "seed 0.30%\n(N=30: 0.61%)", NAVY),
    ]
    gs_top = GridSpec(1, 6, figure=fig, width_ratios=[1, 1, 1, 0.16, 1, 1],
                      left=0.01, right=0.99, top=0.895, bottom=0.615, wspace=0.08)
    col_map = [0, 1, 2, 4, 5]
    for idx_p, (title, rel_p, sub, ecol) in enumerate(panels):
        ax = fig.add_subplot(gs_top[0, col_map[idx_p]])
        im = Image.open(os.path.join(part1_dir, rel_p)).convert("RGB").crop(crop_box)
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(ecol)
            sp.set_linewidth(1.35 if ecol in (TEAL, NAVY, RED) else 0.8)
        ax.set_title(title, fontsize=7.3, fontweight="bold", color=SLATE, pad=4.0)
        ax.set_xlabel(sub, fontsize=6.4, color=SLATE, labelpad=3.2)

    ax_sep = fig.add_subplot(gs_top[0, 3])
    ax_sep.axis("off")
    ax_sep.plot([0.5, 0.5], [0.02, 0.98], color="#CBD5E1", ls="--", lw=1.0, transform=ax_sep.transAxes)

    gs_bot = GridSpec(1, 3, figure=fig, left=0.085, right=0.99, top=0.385, bottom=0.095, wspace=0.22)

    # (b) Strength s: compare blurry Anc-50 ruler vs converged 2M-50 ruler at unguided CFG 1!
    ax_s = fig.add_subplot(gs_bot[0, 0])
    s_vals = [0.0, 0.50, 0.85, 1.00, 1.25]
    j_tags = ["vanilla", "s_050", "sssi_default", "s_100", "s_125"]
    m_tags = ["anc_vanilla", "s_050", "anc_sssi", "s_100", "s_125"]
    jm, je = zip(*[_mean_se(j_rows, t, "spec_hf_anc50") for t in j_tags])
    mm, me = zip(*[_mean_se(m_rows, t, "spec_hf_anc50") for t in m_tags])
    ax_s.axvline(0.85, color="#94A3B8", ls=":", lw=1.0)
    h_j = ax_s.errorbar(s_vals, jm, yerr=je, color=NAVY, marker="o", ms=3.6, lw=1.5, capsize=2.0, label="Jugg CFG 5 (vs Anc-50)")
    h_m = ax_s.errorbar(s_vals, mm, yerr=me, color=TEAL, marker="s", ms=3.5, lw=1.5, capsize=2.0, label="MOSS CFG 4 (vs Anc-50)")
    shared_handles = [h_j, h_m]
    if u_rows_r3 and u_rows_r2:
        # Full 6-point unguided curve vs Anc-50 (0, 0.50, 0.70, 0.85, 1.00 from R3 + 1.25 from R2)
        u_s_a = [0.0, 0.50, 0.70, 0.85, 1.00, 1.25]
        um_a = [
            _mean_se(u_rows_r3, "ung_anc_van", "spec_hf_anc50"),
            _mean_se(u_rows_r3, "ung_anc_sssi_050", "spec_hf_anc50"),
            _mean_se(u_rows_r3, "ung_anc_sssi_070", "spec_hf_anc50"),
            _mean_se(u_rows_r3, "ung_anc_sssi_085", "spec_hf_anc50"),
            _mean_se(u_rows_r3, "ung_anc_sssi_100", "spec_hf_anc50"),
            _mean_se(u_rows_r2, "ung_anc_sssi_125", "spec_hf_anc50"),
        ]
        um_v, ue_v = zip(*um_a)
        h_u = ax_s.errorbar(u_s_a, um_v, yerr=ue_v, color=AMBER, ls="-", marker="^", ms=3.6, lw=1.45, capsize=2.0, label="Jugg CFG 1 (vs Anc-50)")
        # Converged 2M-50 ruler curve for unguided (0.50, 0.70, 0.85, 1.00; s=0 at 0.797 above y-window)
        u_s_2m = [0.50, 0.70, 0.85, 1.00]
        um_2m = [
            _mean_se(u_rows_r3, "ung_anc_sssi_050", "spec_hf_2m50"),
            _mean_se(u_rows_r3, "ung_anc_sssi_070", "spec_hf_2m50"),
            _mean_se(u_rows_r3, "ung_anc_sssi_085", "spec_hf_2m50"),
            _mean_se(u_rows_r3, "ung_anc_sssi_100", "spec_hf_2m50"),
        ]
        u2_v, u2_e = zip(*um_2m)
        h_u2 = ax_s.errorbar(u_s_2m, u2_v, yerr=u2_e, color=RED, ls="--", marker="v", ms=3.6, lw=1.45, capsize=2.0, label="Jugg CFG 1 (vs 2M-50)")
        shared_handles.extend([h_u, h_u2])
    ax_s.set_title(r"(b) Strength $s$: Anc-50 vs. 2M-50", fontsize=7.5, fontweight="bold", color=SLATE, pad=4)
    ax_s.set_xlabel("Strength $s$ (default $0.85$)", fontsize=7.3, color=SLATE)
    ax_s.set_ylabel(r"HF Spectral Error ($\downarrow$)", fontsize=7.3, color=SLATE)
    ax_s.set_xticks([0.0, 0.5, 0.85, 1.25])
    ax_s.set_ylim(0.0, 0.51)
    ax_s.text(0.14, 0.498, r"$\uparrow s{=}0$: 0.54 / 0.80", fontsize=5.5, color=SLATE, ha="left", va="top")
    ax_s.annotate("Monotonic to\ntheory $s{=}1.0$", xy=(1.00, 0.195), xytext=(1.06, 0.395),
                  fontsize=6.2, color=RED, fontweight="bold", ha="center",
                  arrowprops=dict(arrowstyle="->", color=RED, lw=0.85))
    ax_s.grid(True, axis="y", color="#E2E8F0", lw=0.6)
    ax_s.spines["top"].set_visible(False)
    ax_s.spines["right"].set_visible(False)
    ax_s.tick_params(labelsize=6.9)

    # (c) Gain cap g_max (N=30 means +/- 1 SE) with non-linear "//" axis break between 1.15 and 2.00
    ax_g = fig.add_subplot(gs_bot[0, 1])
    gx = [0, 1, 2]
    g_lbls = ["1.05", "1.15", "2.00"]
    jm_g, je_g = zip(*[_mean_se(j_rows, t, "spec_hf_anc50") for t in ("gmax_105", "sssi_default", "gmax_200")])
    mm_g, me_g = zip(*[_mean_se(m_rows, t, "spec_hf_anc50") for t in ("gmax_105", "anc_sssi", "gmax_200")])
    ax_g.axvline(1, color="#94A3B8", ls=":", lw=1.0)
    ax_g.errorbar(gx, jm_g, yerr=je_g, color=NAVY, marker="o", ms=3.8, lw=1.6, capsize=2.0)
    ax_g.errorbar(gx, mm_g, yerr=me_g, color=TEAL, marker="s", ms=3.6, lw=1.6, capsize=2.0)
    ax_g.annotate("Exact plateau\n(0.0000 diff)", xy=(1.55, jm_g[1] + 0.002), xytext=(0.76, jm_g[1] + 0.028),
                  fontsize=6.6, color=NAVY, fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.85))
    ax_g.text(1.5, 0.0, "//", transform=ax_g.get_xaxis_transform(), fontsize=7.5, fontweight="bold",
              color=SLATE, ha="center", va="center", bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none"))
    ax_g.set_title(r"(c) Gain Cap $g_{\max}$ ($N{=}30$)", fontsize=7.5, fontweight="bold", color=SLATE, pad=4)
    ax_g.set_xlabel(r"Gain Cap $g_{\max}$ (default $1.15$)", fontsize=7.3, color=SLATE)
    ax_g.set_ylim(0.0, max(jm_g) * 1.50)
    ax_g.set_xticks(gx)
    ax_g.set_xticklabels(g_lbls)
    ax_g.grid(True, axis="y", color="#E2E8F0", lw=0.6)
    ax_g.spines["top"].set_visible(False)
    ax_g.spines["right"].set_visible(False)
    ax_g.tick_params(labelsize=6.9)

    # (d) Low-frequency lock k_min (N=30 means +/- 1 SE)
    ax_k = fig.add_subplot(gs_bot[0, 2])
    k_vals = [0, 1, 3, 5]
    jm_k, je_k = zip(*[_mean_se(j_rows, t, "spec_hf_anc50") for t in ("kmin_0", "kmin_1", "sssi_default", "kmin_5")])
    mm_k, me_k = zip(*[_mean_se(m_rows, t, "spec_hf_anc50") for t in ("kmin_0", "kmin_1", "anc_sssi", "kmin_5")])
    ax_k.axvspan(-0.35, 2.5, color="#FEF2F2", zorder=0)
    ax_k.axvline(3, color="#94A3B8", ls=":", lw=1.0)
    ax_k.text(1.05, 0.079, "LF unlocked\n(more clip)", fontsize=6.5, fontstyle="italic", color=RED, ha="center", va="top")
    ax_k.errorbar(k_vals, jm_k, yerr=je_k, color=NAVY, marker="o", ms=3.8, lw=1.6, capsize=2.0)
    ax_k.errorbar(k_vals, mm_k, yerr=me_k, color=TEAL, marker="s", ms=3.6, lw=1.6, capsize=2.0)
    ax_k.set_title(r"(d) LF Lock $k_{\min}$ ($N{=}30$)", fontsize=7.5, fontweight="bold", color=SLATE, pad=4)
    ax_k.set_xlabel(r"Min Ring $k_{\min}$ (default $3$)", fontsize=7.3, color=SLATE)
    ax_k.set_xticks([0, 1, 3, 5])
    ax_k.set_ylim(0.002, 0.082)
    ax_k.grid(True, axis="y", color="#E2E8F0", lw=0.6)
    ax_k.spines["top"].set_visible(False)
    ax_k.spines["right"].set_visible(False)
    ax_k.tick_params(labelsize=6.9)

    fig.legend(
        handles=shared_handles, ncol=4, loc="upper center", bbox_to_anchor=(0.535, 0.502),
        fontsize=6.4, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        columnspacing=0.85, handlelength=1.6, borderpad=0.28,
    )

    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04)
    if out_png:
        fig.savefig(out_png, bbox_inches="tight", pad_inches=0.04, dpi=240)
    plt.close(fig)
    print("Wrote multi-seed Figure 6:", out_pdf)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part1-dir", default="")
    ap.add_argument("--part2-dir", default="")
    ap.add_argument("--r2-out-dir", default="")
    ap.add_argument("--r3-out-dir", default="")
    ap.add_argument("--figs-dir", default="/home/antigravity/Peter-Flynn/Stable-Diffusion-WebUI-TensorRT/research/sssi_paper/figs")
    args = ap.parse_args()
    if args.part1_dir:
        make_fig5_sampler_sweep(args.part1_dir, f"{args.figs_dir}/fig5_sampler_sweep.pdf", "")
        if not args.r2_out_dir:
            make_fig2b_empirical_spectra(args.part1_dir, f"{args.figs_dir}/fig2b_empirical_spectra.pdf", f"{args.figs_dir}/fig2b_empirical_spectra.png")
            make_fig6_ablations(args.part1_dir, f"{args.figs_dir}/fig6_ablations.pdf", f"{args.figs_dir}/fig6_ablations.png")
    if args.r2_out_dir:
        make_fig_real_latent_probe(args.r2_out_dir, f"{args.figs_dir}/fig_real_latent_probe.pdf", r3_out_dir=args.r3_out_dir)
        make_fig2b_r2(args.r2_out_dir, f"{args.figs_dir}/fig2b_empirical_spectra.pdf")
        if args.part1_dir:
            make_fig6_r2(args.part1_dir, args.r2_out_dir, f"{args.figs_dir}/fig6_ablations.pdf", r3_out_dir=args.r3_out_dir)
    if args.part2_dir:
        out_j = os.path.join(args.part2_dir, "summary_table3.json")
        summarize_part2(args.part2_dir, out_j)
        if os.path.isfile(out_j):
            print_part2_tables(out_j)
