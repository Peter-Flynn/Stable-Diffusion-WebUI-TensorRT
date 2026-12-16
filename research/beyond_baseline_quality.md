# Exceeding Baseline Diffusion Quality Under Baseline Wall-Clock Time (`q > 1`)

> Empirical and mechanistic study across three iterative GPU rounds (300+ runs on NVIDIA RTX PRO 6000 Blackwell and NVIDIA L4, TensorRT 11.5) covering UNet (`SDXL` anime & photorealistic), `CFG > 1` flow DiTs (`Anima`, `MOSS-Image`), and distilled `CFG = 1.0` DiTs (`Z-Image Turbo`) at `9`, `20`, and `50` steps, validated exclusively via randomized blind A/B/C 100%-zoom human evaluation.

---

## 1. Objective & Experimental Protocol

A continuous quality-speed control defines `q = 1.0` as visually indistinguishable from unaccelerated inference (`Auto`) in less time, and `q > 1.0` (specifically `q = 1.2`) as the **highest human-perceived visual quality achievable in strictly less wall-clock time than `Auto`** without altering the user's configured step count $N$.

Three methodological constraints governed every experiment:

1. **Fixed outer step count $N$:** Inflating the user's step count violates user expectations and confounds scheduler semantics. All extra compute must occur *inside* the user's $N$ steps (multi-stage integration, internal sub-stepping, or auxiliary shallow-branch passes).
2. **Strict wall-clock ceiling:** Every candidate must execute strictly faster than `Auto` on real GPU hardware at the same precision and resolution ($1024 \times 1024$).
3. **Blind human-eye evaluation only:** Quantitative surrogates (LPIPS, PSNR, HF-energy ratio) frequently reward oversharpening or penalize genuine fine-detail improvements. Final selection across Rounds 2 and 3 used single-image 100%-zoom `512 × 512` crop strips with independently randomized `A / B / C` labels, showing only scene, letter, and exact measured generation time—never technique identities or whether `Auto` was present.

---

## 2. The Core Mechanism: Reclaiming Compute via Bidirectional CFG Caching

Under Classifier-Free Guidance ($\omega > 1$), every step evaluates a paired batch ($B = 2$) to obtain conditional and unconditional clean predictions $D_c$ and $D_u$, forming $D_\omega = D_c + (\omega - 1)\,\Delta d$ where $\Delta d = D_c - D_u$.

Because the guidance difference $\Delta d(\lambda)$ evolves much more smoothly in log-SNR coordinate $\lambda$ than $D_c$ itself (where $\lambda = \ln\frac{1-\sigma}{\sigma}$ for Rectified Flow and $\lambda = -\ln\sigma$ for EDM/VP), **Bidirectional CFG-Velocity Caching (BCV)** evaluates full $B=2$ inference on anchor steps and single-branch $B=1$ conditional inference on interior skipped steps:

- **Head protection:** Full $B=2$ on the first ~15–20% of steps (Regime I speciation), where mode bifurcations ($\mu_k > 1$) lock in permanent global layout.
- **Interior alternation:** Alternating $B=2$ anchors and $B=1$ conditional steps through Regime II and early Regime III. Skipped steps use causal extrapolation of $\Delta d(\lambda)$ during the forward pass, then undergo exact **Rauch–Tung–Striebel (RTS) bridge replay** (linearly interpolating $\Delta d$ between the bracketing anchors) as soon as the next anchor arrives.
- **Tail CFG drop (when $\sigma_N \approx 0$):** Pure $B=1$ conditional inference on the final 10–20% of steps (last 2 of 20 steps on UNet; last 4 of 20 on DiT), where CFG contributes little structural value and risks over-saturation.

At `q = 1.2`, BCV reclaims $S = 8\text{--}9$ unconditional evaluations at $N = 20$ and $S = 20\text{--}22$ at $N = 50$ (~40–45% of all unconditional evaluations). Reinvesting a fraction of this saved budget into higher-order integration or shallow-branch self-guidance is what enables `q > 1` to beat `Auto` in *both* visual quality and wall-clock time.

### Hardware-Dependent Cost Ratio

The real wall-clock savings from skipping one unconditional evaluation depend on the batch-scaling ratio:

$$\rho = \frac{t(B = 1)}{t(B = 2)} \in [0.50,\, 0.75].$$

- On compute-bound DiTs (`MOSS-Image`, `Anima`) and mid-tier GPUs (`L4`), $\rho \approx 0.50$: every skipped unconditional half-step buys one full $B=1$ evaluation (or two skipped half-steps buy one full $B=2$ evaluation).
- On high-throughput GPUs running compact UNets (`SDXL` on Blackwell), $\rho \approx 0.65\text{--}0.70$: $B=1$ is only ~30–35% cheaper than $B=2$, leaving much less budget for extra full-UNet stages.

**Implementation consequence:** A production controller should time the first full $B=2$ step and the first $B=1$ step online to measure $\hat{\rho}$, then cap the extra-stage count $K$ so total predicted time stays strictly below $0.95 \times T_{\text{Auto}}$ on any GPU:

$$K_{B=1} \le \left\lfloor \frac{(1 - \hat{\rho})\,S - \text{margin}}{\hat{\rho}} \right\rfloor, \qquad K_{B=2} \le \left\lfloor (1 - \hat{\rho})\,S - \text{margin} \right\rfloor.$$

---

## 3. Winning Techniques, Implementation Specifics & Theoretical Basis

Three distinct architectures and sampler classes emerged with sharply different optimal strategies.

### 3.1 Deterministic `CFG > 1` DiTs (`MOSS-Image`, `Anima` Euler & DPM++ 2M): Full-Anchor `Mid2S + SSSI`

#### Basis
1. **Curvature truncation in Regimes II–III:** First-order Euler integration incurs $O(\Delta\sigma^2)$ local error as trajectory curvature accelerates through semantic refinement and stiff detail crystallization ($\ddot{x} \sim O(1/\sigma)$). Upgrading selected steps to a 2-stage midpoint Runge–Kutta integrator ($c_2 = \frac{1}{2}$, weights $b = [0, 1]$) eliminates second-order ODE truncation error.
2. **Hyper-cylinder shell energy conservation (SSSI):** A discrete chord $y = r\,x + (1 - r)\,D_\omega$ with $r = \sigma_{\text{down}}/\sigma_{\text{cur}}$ systematically undershoots the exact target noise-shell energy $\mathbb{E}[\|x_{\text{down}}\|^2]$ in high frequencies due to cross-term cancellation and MMSE shrinkage. By orthogonality of clean signal and noise, the true clean signal power per radial frequency ring is directly recoverable from the cross-spectrum $\Re\langle \hat{x}, \hat{D}_c \rangle$ (divided by $\alpha_{\text{cur}} = 1 - \sigma_{\text{cur}}$ for Rectified Flow) without knowing $x_0$:
   $$E_{\text{shell}}(r) = \alpha_{\text{down}}^2 E_{x_0}(r) + \sigma_{\text{down}}^2 \cdot C \cdot \text{dof}(r).$$
   Applying a clamped spectral gain $g(r) = 1 + \text{strength} \cdot (\mathrm{clip}(\sqrt{E_{\text{shell}}/E_{\text{cur}}},\, 1,\, g_{\max}) - 1)$ across 16 radial 2D-FFT rings while zeroing the lowest 3 rings preserves global layout while restoring crisp high-frequency energy.
3. **Removing the minimum-step gate:** Standard SSSI skips steps where $(1 - \sigma_{\text{down}}/\sigma_{\text{cur}}) < 0.03\text{--}0.05$. At $N = 50$, nearly all interior steps fall near or below that threshold, silently disabling SSSI precisely when high-frequency detail crystallizes. Setting the minimum-step threshold to $0$ activates SSSI cleanly at both 20 and 50 steps.

#### Implementation Specifics
- **Placement:** Select $K = \lfloor 0.55 \cdot S \rfloor$ steps ($K = 5$ at $N = 20$, $K = 12$ at $N = 50$) evenly spaced **exclusively among full $B = 2$ anchor steps** within normalized step progress $p \in [0.30, 0.86]$. Never place `Mid2S` on cached conditional-only steps.
- **Midpoint coordinate:** $\lambda_{\text{mid}} = \frac{1}{2}(\lambda_i + \lambda_{\text{end}})$ (equivalently $\sigma_{\text{mid}} = (1 + e^{\lambda_{\text{mid}}})^{-1}$ for Rectified Flow, $\sigma_{\text{mid}} = \sqrt{\sigma_i \sigma_{\text{end}}}$ for EDM).
- **Midpoint state & evaluation:** Advance $x_{\text{mid}}$ from $x_i$ to $\sigma_{\text{mid}}$ using the base integrator (Euler or DPM++ 2M predictor) + SSSI, then evaluate $D_c(x_{\text{mid}}, \sigma_{\text{mid}})$ with **single-branch $B = 1$** conditional inference, combining with interpolated $\Delta d(\lambda_{\text{mid}})$ to form $D_{\text{mid}}$. Complete the full step $x_i \to x_{i+1}$ using $D_{\text{mid}}$ and SSSI.
- **SSSI parameters:** 16 radial rings, skip lowest 3 rings, zero minimum-step threshold. On deterministic `Euler`: $g_{\max} = 1.22$, strength $= 1.10$. On `DPM++ 2M`: $g_{\max} = 1.15$, strength $= 0.85$, using the 2M conditional trajectory step as the spectral reference.
- **No shallow engine required:** Pure full-model execution; zero extra VRAM.

#### Empirical Basis (Blind R2 Q2 + R3 Q2)
- Beat `Auto` unanimously in Blind R2 Q2 while running **`1.12×–1.21×` faster** (G4: `3.82s` vs `4.53s` on MOSS, `1.59s` vs `1.79s` on Anima; L4: `26.5s` vs `32.1s` on MOSS, `10.7–11.2s` vs `12.2–12.6s` on Anima).
- In Blind R3 Q2, attempting to consume the remaining 10–19% speed margin with denser all-step `Mid2S` ($K = 8$, including cached conditional-only steps with RTS bridge replay) OR exact $B = 2$ midpoints ($K = 4$) **lost blind to anchor-only `B=1` `Mid2S + SSSI`**. Why: (a) deterministic ODE midpoints stay tightly on-manifold where interpolated $\Delta d$ is already accurate, so paying $2\times$ per midpoint reduces midpoint count for zero visual gain; (b) placing midpoints on cached conditional-only steps compounds causal guidance drift (producing subtle anatomical degradation such as eye squinting on Anima DPM++ 2M).

---

### 3.2 Ancestral `CFG > 1` DiTs (`Anima` `Euler a` RF, 20 & 50 steps): `Exact B=2 Hybrid Sub+Mid`

#### Basis
1. **Regime-split integration:** Ancestral samplers inject stochastic noise at every step, reducing exposure bias and enriching texture during structure formation (Regime II), while high-frequency detail crystallization (Regime III) benefits from smooth deterministic accuracy. Splitting the step internally into two stochastic sub-steps via $\sigma_{\text{mid}}$ with variance-matched noise scale
   $$\eta_{\text{sub}} = \eta \sqrt{\frac{1 + \sigma_{i+1}/\sigma_i}{2}}$$
   halves local SDE step error in Regime II ($p < 0.62$) without changing the user's step count $N$; switching to deterministic `Mid2S` in Regime III ($p \ge 0.62$) avoids late-stage stochastic softening.
2. **Why `B=2` wins on ancestral trajectories (opposite of deterministic ODEs):** Inside an internal ancestral sub-step, injecting fresh Gaussian noise $z_1$ displaces $x_{\text{mid}}$ *off* the deterministic ODE curve by $O(\sqrt{\Delta t})$. Reusing cached $\Delta d(\lambda_i)$ computed at the pre-noise state $x_i$ yields a mismatched guidance direction at the stochastic midpoint. Spending the remaining BCV headroom on **exact paired $B = 2$ CFG** at $x_{\text{mid}}$ achieves a double win:
   - Exact guidance $D_c(x_{\text{mid}}) + (\omega - 1)(D_c - D_u)$ at the noise-perturbed midpoint.
   - Pushing the freshly computed exact $\Delta d(\lambda_{\text{mid}})$ directly into the BCV anchor history, shortening the extrapolation distance for subsequent cached steps.

#### Implementation Specifics
- **Placement:** Select $K = 4$ ($N = 20$) or $K = 9$ ($N = 50$) steps evenly spaced strictly among full $B = 2$ anchor steps in $p \in [0.30, 0.86]$ (scaled online by $\hat{\rho}$ to stay below baseline wall-clock).
- **Regime II ($p < 0.62$):** Internal 2-substep ancestral split ($x_i \xrightarrow{\eta_{\text{sub}}, z_1} x_{\text{mid}} \xrightarrow{\eta_{\text{sub}}, z_i} x_{i+1}$), where $z_1$ is a deterministic step-seeded local normal draw (preserving outer RNG stream parity) and the midpoint evaluation at $(x_{\text{mid}}, \sigma_{\text{mid}})$ uses **exact $B = 2$ CFG** and updates the BCV $\Delta d$ anchor buffer.
- **Regime III ($p \ge 0.62$):** Deterministic `Mid2S` using **exact $B = 2$ CFG** at $(x_{\text{mid}}, \sigma_{\text{mid}})$, also updating the BCV anchor buffer.
- **SSSI:** Zero minimum-step threshold, $g_{\max} = 1.15$, strength $= 0.85$ on every sub-step and outer chord.
- **No shallow engine required.**

#### Empirical Basis (Blind R2 Q3 + R3 Q3)
- In Blind R2 Q3, `B=1` `Hybrid Sub+Mid` beat pure `Substep Exact` and `Substep + DiT ShSLG` at `1.10×–1.13×` faster than `Auto`.
- In Blind R3 Q3, upgrading the hybrid midpoints/substeps to **`Exact B=2 Hybrid Sub+Mid`** (`1.03×–1.05×` faster than `Auto` on L4: `11.75–11.77s` vs `12.11–12.21s` at 20st; `28.29–28.31s` vs `29.76–29.84s` at 50st) **decisively beat both Round 2's `B=1` Hybrid and dense all-step `B=1` Hybrid** across both `20` and `50` steps, while also cutting trajectory drift (lowest LPIPS across all 4 ancestral test cases).

---

### 3.3 1st-Order UNet Samplers (`SDXL` `Euler a`, 20 & 50 steps): Dense High-Frequency Shallow-Branch Self-Guidance (`Dense UNet ShSLG HF`)

#### Basis
UNet architectures exhibit extreme compute asymmetry between encoder/bottleneck and final decoder: caching the deep feature tensor at the last full-resolution skip branch (`64×64` / `128×128`) allows executing a compiled shallow decoder pass in **~3.5–4 ms** (~$22\times$ cheaper than a full $B = 2$ SDXL step).

Perturbing that cached deep feature map with a lightweight spatial $3 \times 3$ box blur before running the shallow decoder produces a systematically degraded clean prediction $D_{\text{sh}}$:

$$\tilde{f}_{\text{deep}} = (1 - \alpha)\,f_{\text{deep}} + \alpha\,\mathrm{AvgPool}_{3\times 3}(f_{\text{deep}}), \qquad \alpha = 0.75.$$

Projecting the difference $D_c - D_{\text{sh}}$ onto high spatial frequencies via a radial 2D-FFT high-pass filter $\mathcal{H}_{f_c}$ ($f_c = 0.20$) and adding it back to the conditional prediction:

$$D_c \leftarrow D_c + w\,\mathcal{H}_{f_c}\!\big(D_c - D_{\text{sh}}\big)$$

creates a nearly free, model-native analogue of Autoguidance / Perturbed-Attention Guidance that sharpens linework, hair, fabric, and micro-texture while strictly preserving low-frequency color, exposure, and composition (zero low-frequency drift). Because each shallow call costs milliseconds, distributing gentler updates across many steps outperforms concentrated high-weight bursts.

#### Implementation Specifics
- **Placement:** Apply across **all interior steps** (both anchor and cached conditional-only steps, excluding the tail CFG-drop window) evenly spaced within $p \in [0.15, 0.88]$: $K = 10$ calls at $N = 20$ and $K = 24$ calls at $N = 50$.
- **Perturbation & guidance weight:** $3 \times 3$ average-pool blend ($\alpha = 0.75$), high-pass FFT cutoff $f_c = 0.20$, guidance weight $w = 0.45$ (softened from $w = 0.60$ used in Round 2's 4/9-step anchor-only configuration).
- **BCV & SSSI:** Standard `q = 1.2` BCV schedule (12 anchors / 8 saved at 20st; 30 anchors / 20 saved at 50st) with zero-threshold SSSI ($g_{\max} = 1.15$, strength $= 0.85$).
- **Optional realism trade-off:** Adding 2 (at 20st) or 4 (at 50st) Regime-II internal ancestral sub-steps ($p \in [0.22, 0.50]$) with tail drop disabled (`1.13×` vs `Auto`) slightly improved fine photographic structure (e.g., thin eyeglass frames and skin depth) while pure dense $3 \times 3$ blur HF was cleaner on illustration and faster overall (`1.20×–1.22×`).

#### Empirical Basis (Blind R2 Q4/Q5 + R3 Q4)
- In Blind R2 Q4 & Q5, UNet `ShSLG HF` established a strict transitive preference over `Mid2S + UNet ShSLG HF`, `Auto`, `Hybrid Sub+Mid`, and `Substep Exact` while running `1.11×–1.12×` faster than `Auto` on Blackwell G4 (`1.42–1.43s` vs `1.59–1.60s`).
- In Blind R3 Q4 on L4, **dense $3 \times 3$ blur HF** (`5.88–5.90s` vs `7.08s` at 20st; `13.53–13.61s` vs `16.54–16.57s` at 50st — **`1.20×–1.22×` faster than `Auto`**) beat compiled spatial-mean Deep-PAG (`C`) and edged `Substep + Dense ShSLG HF` (`B`, leaned `A` overall, noting `A` better for illustration and `B` better for realism). Wider spatial kernels ($5 \times 5$ and multi-scale $3 \times 3 + 7 \times 7$) over-contrasted realistic skin and were rejected during visual screening.

---

## 4. Confirmed Negative Results & Boundaries (Where `q > 1` Should Stand Down)

Two major regimes consistently rejected every `q > 1` intervention in blind testing. Respecting these boundaries is as important as the winning techniques: forcing enhancement where no solver error exists actively degrades perceived quality.

### 4.1 2nd-Order Multistep UNet Solvers (`SDXL` `DPM++ 2M` & `DPM++ 2M SDE`)
- **Finding:** `Auto` won blind on `SDXL DPM++ 2M` across **both** Round 2 (`Q6`, beating `UNet ShSLG HF` and `Mid2S + SSSI`) and Round 3 (`Q5`, beating both `Tight Non-Adjacent BCV + Deep-PAG` and `ETD2RK + Dense ShSLG HF`, with SSSI disabled in both).
- **Basis:** Unlike 1st-order `Euler a`, `DPM++ 2M` already integrates the SDXL ODE to 2nd-order accuracy at 20–50 steps. With discretization error already small, high-frequency shallow boosts read as artificial sharpening against `Auto`'s natural highlight rolloff, and BCV approximation subtly perturbs the multistep derivative $(D_n - D_{n-1})/h$. On `DPM++ 2M SDE`, the doubled noise step $h_\eta = 2h$ amplifies BCV error directly into severe contrast burn (verified in Round 1/2; zero-cost SSSI without BCV remains clean).
- **Policy:** At `q > 1`, cap 2nd-order multistep UNet solvers at clean `q = 1.0` (`Auto`-identical) behavior; keep `DPM++ 2M SDE` off BCV.

### 4.2 Distilled Few-Step `CFG = 1.0` DiTs (`Z-Image Turbo`, 9 steps)
- **Finding:** Without CFG ($B = 2$), BCV recovers zero compute. Funding DiT shallow-branch self-guidance (2/30 layers, ~15 ms on G4 / ~180 ms on L4) requires skipping at least 1 of 9 full steps (11% of the entire trajectory) via shallow feature reuse. While `1Skip + 3× ShSLG Att` (attenuation keep factor $0.65$, $w = 0.45$) narrowly edged `Auto` in Blind R2 Q1 on G4 (`1.23s` vs `1.29s`), **`Auto` beat both `1Skip + 3× ShSLG Att` and `2Skip + Mid2S + 3× ShSLG Att` in Blind R3 Q1 on L4**, and denser 5–6× shallow passes exceeded `Auto` wall-clock on L4 (`8.03–8.22s` vs `7.89–7.93s`).
- **Basis:** Distilled few-step models pack disproportionate trajectory curvature into every single step; trading a full network evaluation for shallow-layer reuse risks subtle detail loss for only ~1–3% speed headroom.
- **Policy:** Keep few-step distilled `CFG = 1.0` DiTs clean at `Auto` / `q = 1.0` when `q > 1`.

### 4.3 Summary of Other Rejected Directions (Rounds 1–3)
| Technique | Reason Rejected |
| :--- | :--- |
| **Restart sampling (1-step / 2-step)** | Hallucinated anatomy and structural artifacts across prompts (Round 1). |
| **DiT Shallow SLG on `CFG > 1` DiTs** | Full-band or HF shallow self-guidance softened fine rain/textures on `MOSS-Image` and lost blind to pure `Mid2S + SSSI` (`R2 Q2`) and `Hybrid` (`R2 Q3`). |
| **`APG`, `FreSca`, `Substep ODE`, `Implicit Tail`, `ShSLG Zero`** | No consistent visual gain over `Auto` or visible artifacts (Rounds 1–2). |
| **`Ralston-2` ($c_2 = 2/3$), Curvature-Adaptive `RK3` / `3-Substep`** | Visually tied or inferior to `Mid2S` / `Exact B=2 Hybrid` at identical compute budget, with higher implementation complexity (Round 3). |
| **Wider UNet Shallow Kernels ($5 \times 5$, multi-scale $3+7$, spatial-mean Deep-PAG)** | $5 \times 5$ and multi-scale $3+7$ over-contrasted realistic skin/wrinkles; spatial-mean Deep-PAG lost blind to $3 \times 3$ blur HF (`R3 Q4`) and `Auto` (`R3 Q5`). |
| **Tight Non-Adjacent BCV on UNet `Euler a`** | Reduced skip budget (`1.09×` vs `1.20×`) and caused structural glitches on 50-step photo glasses frames without beating default BCV + dense $3 \times 3$ blur HF. |

---

## 5. Final Recommended `q = 1.2` Dispatch Matrix

| Architecture & Sampler Class | `q = 1.2` Strategy | Auxiliary Shallow Engine? | Measured Speed vs `Auto` |
| :--- | :--- | :---: | :---: |
| **`CFG > 1` Deterministic DiT** (`Euler`, `DPM++ 2M`, etc.) | **BCV + Anchor-only `B=1` `Mid2S` ($K \approx 0.55 S$) + zero-threshold `SSSI`** | No | **`1.12×–1.21×`** |
| **`CFG > 1` Ancestral DiT** (`Euler a` / RF ancestral) | **BCV + Anchor-only `Exact B=2 Hybrid Sub+Mid` ($p < 0.62$ 2-substep, $p \ge 0.62$ `Mid2S`, pushing $\Delta d$ anchors) + zero-threshold `SSSI`** | No | **`1.03×–1.05×`** |
| **1st-Order `CFG > 1` UNet** (`SDXL` `Euler a`, `Euler`) | **BCV + All-step dense $3 \times 3$ blur HF ($\alpha = 0.75, w = 0.45, f_c = 0.20, K \approx 0.5 N$) + zero-threshold `SSSI`** | Yes (existing shallow decoder) | **`1.20×–1.22×`** |
| **2nd-Order Multistep UNet** (`DPM++ 2M`, `DPM++ 2M SDE`) | **No `q > 1` perturbation** (cap at clean `q = 1.0`; disable BCV on `2M SDE`) | No | **`1.00×–1.15×`** |
| **Distilled Few-Step `CFG = 1.0` DiT** (`Z-Image Turbo`, etc.) | **No `q > 1` perturbation** (pass through to `Auto` / `q = 1.0`) | No | **`1.00×`** |

### Implementation Checklist for Deployment
1. **Zero engine-version change:** DiTs require no shallow engine at all at `q = 1.2`; UNet dense $3 \times 3$ blur HF reuses the existing compiled shallow decoder branch directly.
2. **Online GPU-adaptive budget sizing:** Measure $\hat{\rho} = t(B = 1)/t(B = 2)$ from the first full anchor and first cached conditional step to scale $K$ dynamically so `q = 1.2` never exceeds baseline wall-clock on any GPU tier.
3. **Preserve outer RNG parity:** Generate internal ancestral sub-step noise from a deterministic step-indexed local generator rather than advancing the host sampler's noise stream, ensuring smooth visual interpolation across `q ∈ [1.0, 1.2]`.
4. **Smooth `q ∈ (1.0, 1.2]` interpolation:** Ramp extra-stage count $K$, SSSI strength, and UNet shallow HF weight $w$ smoothly from zero at `q = 1.0` (exact `Auto` visual parity) to full strength at `q = 1.2`.
