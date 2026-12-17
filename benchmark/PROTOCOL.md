# `TempWorld-Bench` & `OmniDeg-Bench` Open Evaluation Protocol (`PROTOCOL.md`)

**Protocol Version**: `1.0` (`phase2-lxl-native-v1`)  
**Applies to**: *World Models for Visual Fusion: Persistent Scene Estimation under Sensor Degradation (`OmniSpec-World`)*

---

## 1. Unified Evaluation Metric Specification

All spatial metrics evaluate decoded native-resolution luminance $y \in [0, 1]$ (`0.299 R + 0.587 G + 0.114 B` for RGB outputs) after stripping any method-specific padding back to the original sensor grid. Tracks A–D (VIS-IR) use `omnispec_world.metrics.score_image_pair` (base-2 MI bits and mean two-source VIF), whereas Track E (MFF / MEF / Medical) uses `omnispec_world.metrics.score_crosstask_pair` (CDDFuse / MFF / MEF specialist protocol with natural-log MI, summed VIF, 7×7 box SSIM, and Yang $Q_{\mathrm{Y}}$).

| Metric | Category | Range | Direction | External Net / Flow | Definition & Aggregation |
|---|---|---|---:|---|---|
| $\mathrm{PSNR}_{\max}$ | Spatial Fidelity | $[0, \infty)$ dB | $\uparrow$ Higher | None | $\mathrm{PSNR}(y, \max(x_{\mathrm{clean}}^{\mathrm{vi}}, x_{\mathrm{clean}}^{\mathrm{ir}}))$; paired with two-source structure/edge metrics |
| $\mathrm{SSIM}$ / $\mathrm{SSIM}_{\max}$ | Spatial Structure | $[-1, 1]$ | $\uparrow$ Higher | None | $11{\times}11$ Gaussian ($\sigma{=}1.5$) mean dual-source SSIM and max-salience SSIM |
| $\mathrm{MS\text{-}SSIM}$ / $\mathrm{MS\text{-}SSIM}_{\max}$ | Multiscale Struct. | $[0, 1]$ | $\uparrow$ Higher | None | 5-scale Wang et al. contrast-structure product across native dyadic pyramid |
| $\mathrm{VIF}$ | Visual Info. | $[0, \infty)$ | $\uparrow$ Higher | None | 4-scale Gaussian channel visual information fidelity averaged over VIS & IR |
| $\mathrm{MI}$ / $\mathrm{FMI}$ | Mutual Info. | $[0, \infty)$ bits | $\uparrow$ Higher | None | 256-bin intensity mutual information sum & 64-bin Sobel-edge feature MI |
| $\mathrm{SCD}$ | Diff. Correlation | $[-2, 2]$ | $\uparrow$ Higher | None | Sum of correlations $\mathrm{corr}(y - x^{\mathrm{ir}}, x^{\mathrm{vi}}) + \mathrm{corr}(y - x^{\mathrm{vi}}, x^{\mathrm{ir}})$ |
| $Q_{\mathrm{abf}}$ | Edge Transfer | $[0, 1]$ | $\uparrow$ Higher | None | Petrovic-Xydeas Sobel magnitude & orientation preservation index |
| $N_{\mathrm{abf}}$ | Edge Artifacts | $[0, 1]$ | $\downarrow$ Lower | None | Normalized artifact mass at pixels where fused Sobel gradient exceeds both sources |
| $Q_{\mathrm{MI}}, Q_{\mathrm{G}}, Q_{\mathrm{M}}, Q_{\mathrm{S}}$ | Perceptual Fusion | $[0, 1]$ / $[0, \infty)$ | $\uparrow$ Higher | None | Hossny MI, Petrovic edge, multiscale Wavelet $Q_{\mathrm{M}}$, and Piella $Q_{\mathrm{S}}$ |
| $Q_{\mathrm{CV}}$ | HVS Error | $[0, \infty)$ | $\downarrow$ Lower | None | Chen-Varshney contrast-sensitivity human visual system local regional error |
| $Q_{\mathrm{Y}}$ / $\mathrm{MEF\text{-}SSIM}$ | Cross-Task (Track E) | $[0, 1]$ | $\uparrow$ Higher | None | Yang structural fusion quality (MFF) and Ma multi-exposure patch structural consistency |
| $\mathrm{MS2R}$ | Video Motion | $[0, \infty)$ | $\downarrow$ Lower | RAFT optical flow | Multi-scale warping residual measuring spatio-temporal consistency |
| $\mathrm{MMCI}$ / $J_\alpha$ / $\mathrm{TCPE}$ | Video Trajectory | $[0, \infty)$ | $\downarrow$ Lower | Optical flow | Modal motion consistency index, temporal fusion-weight jump $J_\alpha$, and trajectory error |
| $E_{\mathrm{warp}}$ | Video Continuity | $[0, 1]$ | $\downarrow$ Lower | Farneback flow | Mean L1 luminance warping residual across all consecutive valid frame transitions |
| $R_{\mathrm{seam}}$ | Chunk Seam Ratio | $(0, \infty)$ | ${\approx}1$ (clean), ${\le}1$ (AGC) | None | $\langle\|y_t - y_{t-1}\|_1\rangle_{\mathcal{T}_{\mathrm{seam}}} / \langle\|y_t - y_{t-1}\|_1\rangle_{\mathcal{T}_{\mathrm{in}}}$; ${>}1$ indicates 8-frame chunk-boundary spike amplification, ${\approx}1$ matches normal intra-chunk motion, ${\le}1$ confirms zero seam spike under AGC step jumps |
| $\mathrm{LPIPS}$ | Perceptual Dist. | $[0, 1]$ | $\downarrow$ Lower | Frozen AlexNet/VGG | Learned perceptual patch distance against clean reference during modality blackouts |
| $\mathrm{mIoU}$ (FMB) | Semantic Seg. | $[0, 100]\%$ | $\uparrow$ Higher | Frozen SegFormer-B0 | Mean intersection-over-union across degraded FMB (`280 x 5`), identical thresholds |
| $\mathrm{AP@50}$ (M3FD) | Object Detection | $[0, 1]$ | $\uparrow$ Higher | Frozen YOLOX | Mean average precision at IoU 0.50 across degraded M3FD (`200 x 4`), identical thresholds |
| $\mathrm{MOTA}$ / $\mathrm{IDF1}$ | Blackout Tracking | $(-\infty, 1]$ / $[0, 1]$ | $\uparrow$ Higher | Frozen YOLOX + IoU | Multi-object tracking accuracy & ID F1 over `1,780` GT boxes during 16-frame blackouts |
| $\mathrm{AUROC}$ / $\mathrm{Brier}$ / $\mathrm{ECE}$ | Phase Calibration | $[0, 1]$ | $\uparrow$ / $\downarrow$ / $\downarrow$ | None | Degradation detection AUROC, quadratic Brier score, and 10-bin expected calibration error |

---

## 2. `TempWorld-Bench` Sensor Outage & AGC Flicker Protocol

### 2.1 Four Core Temporal Regimes

1. **Clean Continuous Video (`18` clips $\times$ `24` frames + full `149`-sequence `131,475`-frame suite)**:
   - Evaluates zero-future-frame 8-frame causal chunk streaming ($\mathcal{H}_0 = \emptyset$, rolling $W{=}6$ KV deque).
   - Spatial fidelity scored every 8th frame (`16,494` frames across `149` sequences); $E_{\mathrm{warp}}$ and $R_{\mathrm{seam}}$ aggregate all `131,326` consecutive frame transitions.
2. **Blind Thermal Shutter Blackout (`12` clips $\times$ `13` frames, 4-frame NUC dropout; plus 16-frame & multi-horizon $L \in \{4, 8, 16, 20\}$ rollouts)**:
   - Models mechanical FFC/NUC microbolometer calibration shutter closure ($a_t^{\mathrm{ir}} = 0$, uniform dark shutter plate + read-noise floor).
3. **Visible-Only & Total Dual-Sensor Blackout (`12` unseen `33`-frame sequences)**:
   - **Clean Warm-Up**: Frames $t = 0..8$ (`9` clean frames populate causal latent memory).
   - **Blackout Window**: Frames $t = 9..24$ (`16` consecutive blind frames under `ir_blackout`, `vis_blackout`, or `dual_blackout`).
   - **Post-Outage Recovery**: Frames $t = 25..32$ (`8` live recovery frames verifying state re-locking without hysteresis).
4. **Auto-Gain-Control (`AGC`) Exposure Flicker (`12` clips $\times$ `13` frames)**:
   - Deterministic per-frame multiplicative gain ($g^{\mathrm{vi}} \in [0.58, 1.48]$, $g^{\mathrm{ir}} \in [0.52, 1.55]$) and additive offset pumping starting at $t = 1$.

### 2.2 Object-Level Blackout Tracking & Statistical Confidence

- **VT-MOT Outage Tracking**: Evaluated on `12` object-dense 33-frame VT-MOT test sequences containing `1,780` ground-truth bounding boxes inside the 16-frame blackout window ($t = 9..24$). All compared fusion methods feed the **identical frozen YOLOX detector and IoU `IdentityTracker`** without per-method threshold tuning.
- **Synthetic vs. Hardware Scope**: Flat-shutter blackouts and multiplicative gain steps provide controlled, repeatable ground-truth evaluation (`clean` counterpart known at every blind frame); real field haze, fog, smoke, glare, and thermal drift are jointly evaluated on `HDO`, `M3FD`, and `TNO`.
- **Confidence Intervals**: Paired world-model contrasts ($W{=}6$ vs. $W{=}1$, CN-BDF vs. Gate) report sequence-level 95% non-parametric bootstrap confidence intervals over `5,000` replicates.
