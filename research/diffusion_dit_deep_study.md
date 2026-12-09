# First-Principles Mechanistic Blueprint of Diffusion UNets & DiT/MMDiT Inference

> Synthesized exclusively from 40 primary research papers across statistical physics, harmonic analysis, information geometry, numerical ODE/SDE theory, mechanistic interpretability, autoencoder spectral theory, CFG theory, exposure bias, and caching dynamics.

---

## 1. Ambient Geometry: Nested Hyper-Cylinder Shells Around a Crinkled Latent Manifold

1. **The Latent Space Is "Advanced Pixels," Not an Isotropic Gaussian** (`Dieleman 2025`; `Skorokhodov et al. 2025`; `Gu et al. 2026`):
   - A convolutional VAE encoder $E: \mathbb{R}^{3\times H\times W} \to \mathbb{R}^{C \times H/8 \times W/8}$ maps clean images onto a low-dimensional submanifold $\mathcal{M}_0 \subset \mathbb{R}^D$ ($d' \ll D$, e.g., $D = 4\cdot 128^2 = 65\text{k}$ for SDXL; $D = 16\cdot 128^2 = 262\text{k}$ for Flux/SD3/Qwen).
   - Modern VAEs use tiny KL weights ($\sim 10^{-6}$) strictly to suppress outliers, NOT to Gaussianize latents. Higher KL actually *injects* high-frequency noise into latents.
   - Higher-channel VAEs (16-ch vs 4-ch) flatten the spatial 2D DCT power spectrum compared to natural $1/f^\alpha$ RGB images — creating **inordinate high-frequency latent energy** (`Skorokhodov et al. 2025`) that breaks coarse-to-fine scale equivariance.
   - Nonlinear encoder maps inject artificial curvature $\sum_i [s_z]_i \nabla_x^2 E_i$ (**manifold crinkling**, `Gu et al. 2026`). Through the exact I-MMSE identity ($\mathrm{MMSE}(\tau) = \tau k - \tau^2 \mathcal{I}(\mu_\tau)$ and $\frac{d}{d\tau}\mathrm{MMSE} = k - 2\tau\mathcal{I} + \tau^2\mathcal{R}$), this crinkling distorts the Fisher Information Rate $\mathcal{R} = \mathbb{E}[\|\nabla s_\tau\|_F^2]$ by $\delta + \varepsilon/\sqrt{\tau}$ — **diverging as $\tau = \sigma^2 \to 0$** once Gaussian smoothing shrinks below the crinkle radius.

2. **Forward Corruption Forms Nested Hyper-Cylinder Shells** (`Li et al. 2026`; `Chávez 2026`):
   - Under $x_t = c_t x_0 + \sigma_t \epsilon$ ($\epsilon \sim \mathcal{N}(0, I_D)$), orthogonal decomposition $\mathbb{R}^D = \mathbb{R}^{d'} \oplus \mathbb{R}^{D-d'}$ gives:
     $$x_t = \left(c_t x_0^\parallel + \sigma_t z_\parallel,\; \sigma_t z_\perp\right).$$
   - By high-dimensional Gaussian concentration, $x_t$ concentrates tightly on a **$(D-1)$-dimensional hyper-cylinder shell** $\mathcal{M}_t$ at normal radius $r(t) = \sigma_t\sqrt{D - d'}$ and thickness $w(t) \propto \sigma_t\sqrt{D - d'}$.
   - Conventional VP schedules compress $\Delta \sigma_t \to 0$ precisely at large $\sigma_t$ where shell thickness $w(t)$ is largest (causing adjacent noisy shells to overlap), whereas Rectified Flow's OT path ($c_t = 1-t, \sigma_t = t$) maintains uniform radial spacing.
   - Because natural local receptive fields have heterogeneous second moments ($C_{\text{local}} \neq 1$), noisy samples implicitly encode their own noise scale $\sigma_t$ — which is why local conv networks (UNets) are more resilient to timestep mismatch than non-overlapping patch transformers (DiTs).

3. **Spectral Hinge & Soft Coarse-to-Fine Ordering** (`Dieleman 2024`; `Falck et al. 2025`):
   - Natural images obey a steep 2D power law $P(f) \propto f^{-\alpha}$ ($\alpha \approx 2\text{--}2.5$) while white noise is spectrally flat ($\sigma_t^2$).
   - This creates a moving **SNR hinge frequency** $f^*(\sigma_t) \propto \sigma_t^{-2/\alpha}$ partitioning spatial frequencies into three bands at every step:
     - **$f < f^*$ (SNR $\gg 1$, crystallized):** already resolved; denoiser acts near identity.
     - **$f \approx f^*$ (SNR $\sim 1$, active frontier):** where new structure/texture is actively synthesized.
     - **$f > f^*$ (SNR $\ll 1$, submerged):** pure white noise; completely crushed by MMSE denoising.
   - Crucial subtlety (`Falck et al. 2025`): coarse-to-fine ordering is a consequence of **white noise + $1/f^\alpha$ data**, NOT an immutable law of diffusion. White noise starves high frequencies of sampling steps (because 2D frequency area $2\pi f\,df$ packs quadratically more degrees of freedom into the final small-$\sigma$ window!).

---

## 2. Exact Local Mathematics of Every Denoiser Evaluation

1. **Tweedie-Miyasawa & Geometry-Adaptive Harmonic Shrinkage** (`Kadkhodaie, Guth, Simoncelli, Mallat 2024`):
   - For $y = x_0 + \sigma\epsilon$, the Bayes-optimal denoiser $D^\star(y,\sigma) = \mathbb{E}[x_0|y] = y + \sigma^2 \nabla_y \log p_\sigma(y)$ has a **symmetric PSD Jacobian equal to scaled posterior covariance**:
     $$J_D(y,\sigma) = \nabla_y D^\star(y,\sigma) = I + \sigma^2 \nabla_y^2 \log p_\sigma(y) = \frac{1}{\sigma^2}\mathrm{Cov}[x_0 | y] \succeq 0.$$
   - Its eigenvectors form a **Geometry-Adaptive Harmonic Basis (GAHB)** (generalized bandlets oscillating along image contours). Inside a unimodal local patch with mode variance $v_k$, its eigenvalues are exact nonlinear Wiener shrinkage factors:
     $$\mu_k(\sigma) = \frac{v_k}{v_k + \sigma^2} \in [0, 1].$$
   - **Critical bifurcation mechanism:** Whenever the posterior $p(x_0|y)$ is **multimodal** (splitting between competing layouts, object poses, edges, or glyphs), $\mathrm{Var}[x_0|y] > \sigma^2$, so **$\mu_k(\sigma) > 1$**!

2. **Exact Single-Step Perturbation Propagation Law** (unifying `Kadkhodaie 2024`, `Biroli 2024`, `IEC 2026`, `TCEC 2026`):
   - A discrete EDM / Flow Euler step $y_{i+1} = r_i y_i + (1 - r_i) D(y_i, \sigma_i)$ ($r_i = \sigma_{i+1}/\sigma_i \in (0, 1)$) propagates any perturbation $\delta y_i$ via:
     $$\delta y_{i+1} = \underbrace{\big[r_i I + (1 - r_i) J_D(y_i, \sigma_i)\big]}_{A_i + B_i J_i} \delta y_i + (1 - r_i)\varepsilon_i.$$
   - Inspecting the eigenvalues $\lambda_k = r_i + (1 - r_i)\mu_k$:
     - **Manifold-normal / submerged HF ($\mu_k \approx 0$):** $\lambda_k \approx r_i < 1$ (**contracts** off-manifold errors!).
     - **Crystallized tangent / LF ($\mu_k \approx 1$):** $\lambda_k \approx 1$ (**neutral** — layout errors persist forever!).
     - **Active bifurcation / multimodal decision ($\mu_k > 1$):** **$\lambda_k > 1$** (**exponentially amplifies** perturbations!).
     - **Under CFG ($\omega > 1$):** $J_{D_\omega} = J_{D_u} + \omega(J_{D_c} - J_{D_u})$ amplifies mode-difference eigenvalues by $\omega$, pushing $\lambda_k \gg 1$ and creating negative/oscillatory eigenvalues!

3. **Prediction Space vs. Loss Space — The Manifold Bottleneck** (`Li & He JiT 2025`):
   - Clean data $x_0$ lies on low-dim $\mathcal{M}_0$ ($d' \ll D$), whereas $\epsilon$ and $v = x_0 - \epsilon$ fill the **full ambient space $\mathbb{R}^D$**.
   - Therefore, any $\epsilon$-pred or $v$-pred network MUST preserve a full-rank $D$-dimensional identity highway for ambient noise (UNet skip connections; DiT residual stream $h^{(0)} + \sum_l F^{(l)}$) while only the learned nonlinear residual projects onto $\mathcal{M}_0$.

---

## 3. Architectural Internals: How UNets & DiTs Compute the Score

### A. UNets (SD1.5 / SDXL)
- **Multiresolution Haar-like Filterbank** (`Falck et al. 2025`): $2\times$ average pooling is conjugate to Haar wavelet projection — each deeper encoder stage enjoys $4\times$ higher SNR on its low-frequency subspace.
- **Temporal Asymmetry: Slow Encoder/Bottleneck vs. Fast Decoder** (`FasterDiffusion 2024`; `DeepCache 2024`):
  - Encoder $\mathcal{E}$ & bottleneck $\mathcal{B}$ change minimally between adjacent steps ($\Delta_{\mathcal{E}} < 0.4$, Frobenius IQR $< 5$, cosine sim $> 0.95$).
  - Decoder $\mathcal{D}$ changes drastically ($\Delta_{\mathcal{D}} \sim 5$, Frobenius IQR $> 150$) because it reconstructs rapidly evolving noise/detail residuals across resolutions.
- **Skip Connections = Jacobian Complexity Regulators** (`FreeU 2024`; `Skip-Tuning 2024`):
  - Skips act as short-circuit identity paths that lower $\|\nabla_x U(x)\|_2$ so $\epsilon$-pred can pass ambient noise straight through.
  - Attenuating skips ($\rho < 1$) *worsens* pixel & wavelet score-matching MSE yet *lowers* discriminative feature-space score-matching loss (Inception/CLIP). Its optimal schedule **flips with parameterization**: $x_0$-pred needs smaller skips at high noise; $\epsilon$-pred needs smaller skips at low noise.
- **Cross-Attention Convergence Split** (`T-GATE 2024`):
  - Cross-Attention maps converge to a fixed point within the first **20–40% of steps** (semantics-planning phase). In the remaining **60–80%** (fidelity-improving phase), CA is redundant/static while Self-Attention and Conv/ResBlocks drive spatial coherence and texture.

### B. DiTs & MMDiTs (Flux, SD3/3.5, Qwen-Image, Lumina2, Chroma, Anima, MOSS)
- **Three Emergent Functional Depth Zones** (`LayerSync 2026`; `SRA 2025`; `ConceptAttention 2025`; `FasterDiffusion 2024`; `ToCa 2024`; `DiCache 2025`):
  1. **Shallow Zone (~0–20% depth):** processes raw noisy patches. Changes *less* step-to-step than deep layers, yet exhibits **orders-of-magnitude larger final error amplification** when perturbed (`ToCa`) because downstream self-attention broadcasts shallow errors globally. Remarkably, just **1–3 shallow layers** already correlate at Spearman $\approx 0.8$ with the entire 57-layer model's output velocity trajectory (`DiCache`).
  2. **Middle-Deep Semantic Core (~20–75% depth, peaking ~60–75%):** globally coherent semantic synthesis; in MMDiTs, image & text streams interact bidirectionally here (peak semantic alignment in attention output space $o_x o_c^\top$ occurs in deeper dual-stream blocks at **intermediate noise $t \approx 0.5$**, `ConceptAttention`). Evolves slowly across steps (analogous to UNet encoder/bottleneck).
  3. **Final Decoding Head (~last 20–25% depth):** discriminative semantics drop sharply as blocks pivot to rapidly evolving high-frequency latent/velocity decoding (analogous to UNet decoder).
- **Module-Level Functional & Spectral Split** (`EB-Cache 2025`; `U-DiT 2024`; `FreqCa 2025`; `ToCa 2024`):
  - **Self-Attention (~51% wall-clock):** acts as a **spatial low-pass filter**; high inter-step similarity, global error broadcast, spatially redundant (even $2\times$ QKV downsampling preserves quality in `U-DiT`). QK-RMSNorm is essential to prevent late-block attention-logit explosion & entropy collapse (`SD3 2024`).
  - **MLP / SwiGLU (~35% wall-clock):** acts as a **token-local high-frequency texture synthesizer**; lower inter-step similarity, local error only, $>10\times$ variation in per-token sensitivity (`ToCa`).
  - **Cumulative Residual Feature (CRF) Spectral Paradox (`FreqCa 2025`):** compressing $h^{(L)} - h^{(0)} = \sum_l F^{(l)}$ into a single tensor reveals **opposite temporal laws by frequency band**:
    - **Low frequencies:** **HIGH inter-step similarity ($>0.90$)** but **POOR continuity** (jagged mutations $\implies$ direct reuse works, polynomial extrapolation overshoots!).
    - **High frequencies:** **LOW inter-step similarity** but **HIGH continuity** (smooth trajectory $\implies$ direct reuse blurs, 2nd-order Hermite/polynomial forecasting succeeds!).

---

## 4. The Four Dynamical Regimes Along the Reverse Trajectory ($t: T \to 0$)

| Regime | Typical $t$ / $\sigma$ | Dominant Physics | ODE Curvature & Stiffness | Optimal CFG Role | Perturbation / Cache Risk |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **0. Step-1 Seed** | $t = T$ (step 1) | Coarse spatial layout ALREADY emerges in SAE activations (`Tinaz 2025`) from $x_T$'s low-freq projection onto top score PCA axes | Low | Harmful (noise dominates $\Delta\mathcal{J}$) | **Extreme:** alters permanent global layout |
| **I. Speciation** | $t \in [1.0, 0.65]$ | **Landau bifurcation** at $t_S = \frac{1}{2}\log\Lambda$ (`Biroli 2024`); gross layout, pose, composition lock in | Low (`SDM 2026`); 1st-order Euler accurate | **Harmful** (`Interval Guidance`, `IB-CFG`, `Jin Stage I`): norm inflation toward $\omega\bar\mu$, mode drop, off-manifold jump | **Very High:** $\mu_k > 1$ exponentially amplifies layout drift across full trajectory |
| **II. Semantic & Structural Core** | $t \in [0.65, 0.25]$ | Layout locked; style, object anatomy, lighting, typography synthesize; CA converges (`T-GATE`); `ConceptAttention` peaks at $t\approx 0.5$ | Moderate | **Maximally Beneficial** (`Interval Guidance`, `Jin Stage II`, `AutoGuidance`): mode separation + error cancellation; $\epsilon_c-\epsilon_u$ in low/mid freq (`FasterCache`) | **Moderate:** best window for temporal reuse / spatial-spectral shortcuts |
| **III. Stiff Detail Crystallization** | $t \in [0.25, 0.0]$ | Layout & style locked (`Tinaz`); massive HF bandwidth ($2\pi f\,df$) crystallizes edges, pores, fur, text | **EXPLODES** as $\sigma\to 0$: $\ddot{x} \sim O(1/\sigma)$ (`SDM`) + VAE crinkling FIR $\sim \varepsilon/\sqrt{\tau}$ (`Gu 2026`) | **Unnecessary / Harmful** at very low $\sigma$ (`Interval Guidance`, `Jin Stage III`): fries contrast/saturation; $\epsilon_c-\epsilon_u$ shifts to HF (`FasterCache`) | **Extreme (Stiff Zone):** Euler truncation, correlated cache over-denoising, exposure bias $\delta_t$ & HF energy drop peak here |

---

## 5. Classifier-Free Guidance: Six Unified Mechanisms

1. **Predictor-Corrector Reality** (`Bradley & Nakkiran 2024`): CFG does NOT sample $p_0^{1-\omega} p_0(\cdot|c)^\omega$. ODE (`DDIM`, $\mathrm{Var}\propto 2^{-\omega}$) and SDE (`DDPM/Euler A`, $\mathrm{Var}\propto \omega^{-1}$) sample different distributions. In the SDE limit, $\text{CFG}_{\text{DDPM}}(\omega)$ = conditional PF-ODE predictor + 1-step Langevin corrector on sharpened $p_{t,2\omega-1}(x|c)$ — and even unguided $\omega=1$ SDE includes a built-in Langevin corrector that heals score/discretization error.
2. **AutoGuidance Error Cancellation** (`Karras et al. 2024`): Score matching is mass-covering, creating off-manifold outlier tails under finite capacity. CFG accidentally improves quality ONLY because the unconditional branch has a harder, looser density; subtracting it pushes samples inward toward $\mathcal{M}$. Crucially, **both branches must share compatible degradations** — mismatched approximations between `cond` and `uncond` destroy cancellation!
3. **Information Bottleneck Optimality** (`Gao et al. 2026`): Optimal CFG onset occurs when conditional Fisher mutual information $\Delta\mathcal{J}(t) = \mathbb{E}[\|s_c\|^2 - \|s_u\|^2]$ overcomes the noise floor $n/\sigma_t^2$ (naturally recovering `Interval Guidance`, $t^* \approx 0.68$).
4. **Why High CFG "Fries" Images (Three Root Causes)**:
   - *Off-manifold extrapolation & renoising offset* (`CFG++ 2024`; `Rectified-CFG++ 2025`): $\omega > 1$ extrapolates off piecewise-linear $\mathcal{M}$, and renoising with $\hat\epsilon_\omega$ injects offset $\Delta^\omega$. Using $\hat\epsilon_\varnothing$ for renoising (`CFG++`) or taking a half-step conditional predictor before interpolative guidance (`Rectified-CFG++`) stays inside a bounded tubular neighborhood of $\mathcal{M}_t$.
   - *Parallel norm inflation* (`APG 2024`): decomposing $\Delta D = D_c - D_u$ relative to $D_c$, the **parallel** component inflates amplitude/saturation while the **orthogonal** component steers semantic detail cleanly.
   - *Static low-frequency accumulation* (`LF-CFG 2025`): in spatial regions where low-frequency velocity changes slowly across steps, $+\omega\sum_t r^l(t)$ integrates into runaway highlight/color clipping.
5. **Cond-Uncond Spectral Divergence** (`FasterCache 2024`): Within the same step, `cond` and `uncond` are *far closer* than `uncond` across adjacent steps, and their residual $\epsilon_c - \epsilon_u$ migrates systematically from low/mid frequencies (early-mid steps) to high frequencies (late steps).

---

## 6. Exposure Bias, Discretization, Error Propagation & Caching Physics

1. **Dual Face of Exposure Bias** (`Ning et al. 2024` Epsilon Scaling; `Yu & Zhan 2025` W++):
   - Because the MMSE denoiser predicts $\hat{x}_0 = \gamma_t x_0 + \phi_t \epsilon$ with **signal shrinkage $\gamma_t < 1$** AND **estimation error $\phi_t > 0$**, feeding $\hat{x}_0$ into the reverse step produces a state $\hat{x}_{t-1}$ with simultaneously **lower signal energy** ($\gamma < 1$) and **higher noise variance** ($1 - \bar\alpha_{t-1} + (\dots \phi_t)^2$) than training $q(x_{t-1}|x_0)$.
   - Consequently, the true SNR of $\hat{x}_{t-1}$ lags behind its nominal timestep $t-1$, causing $\|\epsilon_\theta(\hat{x}_{t-1}, t-1)\|_2 > \|\epsilon_\theta(x_{t-1}, t-1)\|_2$ (over-predicted noise magnitude), low-frequency energy erosion throughout sampling, and sharp high-frequency energy loss at the end (`W++`).
   - Second-order correction steps (Heun / DPM++ 2M) and stochastic Langevin noise (`Euler A`) actively pull drifted states back onto the trained vector field (`Ning et al. Fig. 6`).
2. **Correlated Cache Errors Grow Quadratically & Over-Denoise** (`EB-Cache 2025`):
   - Independent step errors accumulate variance linearly ($\propto N$), whereas reusing stale cached predictions induces positively correlated errors whose variance grows **quadratically ($\propto N^2$)** AND systematically **over-denoises** (artificially boosting contrast/sharpness — an exposure-bias shift that fools aesthetic metrics like ImageReward while trashing LPIPS/PSNR and real visual fidelity!).
3. **Why Optimal Step Placement & Contractive Anchors Matter** (`OSS 2025`; `SDM 2026`; `IEC 2026`; `Z-Cache 2026`; `SeaCache 2026`; `EpaCache 2026`):
   - Step placement is orthogonal to solver order (`OSS`): dynamic programming against a 200-step teacher reveals universal step concentrations around high-difficulty transitions, and few-step trajectories also suffer late-stage **quantile amplitude collapse** fixable via affine calibration.
   - Raw L1 activation diffs confuse stochastic noise with content drift; weighting by the **timestep-dependent Wiener denoiser** $G_t(f) = \frac{a_t S_x(f)}{a_t^2 S_x(f) + b_t^2}$ isolates content-relevant changes (`SeaCache`).
   - Full-compute anchor steps snap drifted trajectories back toward $\mathcal{M}_t$ (sawtooth error); revisiting provisional steps between past and future anchors (`Z-Cache`) or applying contractive implicit fixed-point updates ($\|\nabla G\| < 1$, `IEC`) converts exponential error growth into linear error growth.

---

## 7. The Final Mile: VAE Decoding ($z_0 \to \text{RGB}$)

- The final latent $z_0$ passes through a convolutional ResNet + GroupNorm + Attention upsampler trained with MSE + LPIPS + PatchGAN.
- Because standard VAEs lack scale equivariance (`Skorokhodov 2025`) and exhibit encoder/decoder manifold crinkling (`Gu 2026`), **any residual latent high-frequency error, exposure-bias amplitude collapse, or off-manifold CFG norm inflation surviving to $t = 0$ is nonlinearly amplified by the PatchGAN decoder** into ringing, waxy blur, color clipping, or gritty synthetic micro-contrast.
- Conversely, arriving at $t = 0$ cleanly on $\mathcal{M}_0$ with accurate high-frequency latent energy and unclipped low-frequency amplitudes lets the VAE synthesize crisp, natural micro-textures effortlessly.
