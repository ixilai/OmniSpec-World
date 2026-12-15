# White-Box Reproducibility Reference (`REPRODUCIBILITY.md`)

This document maps every mathematical component, hyperparameter, and evaluation protocol in the `OmniSpec-World` paper directly to its open-source Python implementation.

## 1. Formula-to-Code Crosswalk

| Paper Equation / Module | Exact Specification | Python Module |
|---|---|---|
| **CN-BDF Rational Phase Law** (Eq. 2, Eq. 9–11) | $e_t^m = \max(2\delta_t^m - v_t^m, 0)$, $\phi_t^m = \frac{e_t^m}{1 + e_t^m}$ (analytical dead zone $2\delta_t^m \le v_t^m \Rightarrow \phi_t^m = 0$); $k_t^m = 1 - a_t^m(1 - k_0)(1 - \phi_t^m)$ with inference floor $k_0 = 0$ | `omnispec_world/models/cnbdf.py` |
| **Causal 96-D Reliability Estimator** (§3.1, App. B.2) | `GPUReliabilityNet` (`0.015M` frozen params): Hann-windowed 2D FFT phase correlation `(dx, dy, log_scale, peak)` + two-layer `8->16->16` `SiLU` spatial innovation stem + 7 quantiles `[0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99]` -> `96-D` `LayerNorm + SiLU` descriptor; $\lambda = 12$ ridge regression on `[1, z, |z|, z^2]` for $\delta_t^m$ + 6 sigmoid mechanism heads | `omnispec_world/models/reliability.py` |
| **Shared `Wan2.2-VAE` & Thermal Mapping** (§3.1, App. B.2) | Frozen 48-channel `Wan2.2-VAE` (`705.8M` params): RGB in `[-1, 1]` uses native weights (`native_visible_weights`); single-channel LWIR uses rank-4 causal `Conv3d` encoder LoRA (`LowRankConvWeight`) + calibrated `(mean, inverse_std)` latent affine normalization before the shared frozen decoder | `omnispec_world/models/vae_codec.py` |
| **3D Block-Causal World DiT & Rolling $W{=}6$ Memory** (§3.1, Table 6) | Blocks `0..19` of 30-block `Wan2.2-TI2V-5B` (`2,540,852,096` unmerged params; `22,591,360` trainable = `19,005,440` rank-16 `q,k,v,o`/FFN LoRA + `3,585,920` CN-BDF AdaLN; folds to `2,521,846,656` active DiT params); prior $\pi_t^m = (1 - 0.35 a_t^{\bar{m}})\hat{s}_{t-1}^m + 0.35 a_t^{\bar{m}}\mathcal{B}(z_t^{\bar{m}})$, $v_t^m = 0.025 + 0.25\|\hat{s}_{t-1}^m - \hat{s}_{t-2}^m\|_2^2$; $K{=}8$ fixed-seed Welford posterior re-embedded at $k{=}0$ into rolling $W{=}6$ KV deque | `omnispec_world/models/world_dit.py` |
| **Modality-Asymmetric Zero-Phase Cascade** (§3.2, Eq. 12) | Two 4-scale `BoundedFiLMUNet` stages (`widths=(48,96,192,256)`, `depths=(2,2,3,4)`, `20-ch` Stage A1, `37-ch` Stage A2) conditioned on `34-D` FiLM vector (`[0:25]` 5-ch mean/std/$q_{10,50,90}$, `[25:27]` $\phi_{\max}^{\mathrm{vi/ir}}$, `[27:33]` 6-D mechanisms, `[33]` $\beta$ active $>0.05$). Inactive streams ($\rho_t^m = 0$) route $r_2^m = x_t^m$ with SHA-256 bit-exactness | `omnispec_world/models/readout.py` |
| **Signed Two-Scale Band-Bounded Readout** (§3.3, Eq. 13–16) | Reflect-padded $5{\times}5$ binomial filter $k = (1,4,6,4,1)^\top/16$ defining $\mathcal{B}_1 = I - G$ and $\mathcal{B}_2 = G - G^3$; Sobel ($\tau_1 = 12.0$) and $7{\times}7$ local std ($\tau_2 = 9.0$) routing; bounded gain $\gamma_j = 1.15\,\sigma(g_j) \in (0, 1.15)$; envelope clamp $[-C_j, C_j]$ with $C_j = \max_m |\mathcal{B}_j r_2^m| + 10^{-4}$; gamut-safe visible YCbCr chrominance reconstruction | `omnispec_world/models/readout.py` |
| **8-Frame Causal Streaming & $R_{\mathrm{seam}}$** (App. A) | Non-overlapping 8-frame causal chunks with causal tail padding to $4n{+}1$ and native-length cropping; chunk-boundary jump ratio $R_{\mathrm{seam}} = \langle\|y_t - y_{t-1}\|_1\rangle_{\mathcal{T}_{\mathrm{seam}}} / \langle\|y_t - y_{t-1}\|_1\rangle_{\mathcal{T}_{\mathrm{in}}}$ | `omnispec_world/streaming/causal_runner.py` & `omnispec_world/metrics/evaluators.py` |

## 2. Experimental Wave Alignment Notes

- **Table 13(b) vs. Table 16(a) $H{=}16$ Rollout MSE**: Table 13(b) reports the paired two-seed ($s_{27}, s_{53}$) 3,200-step $W{=}6$ vs. $W{=}1$ contrast (`0.2459` vs. `0.2873` across all `48` paired seed-windows), whereas Table 16(a) reports the full three-seed ($s_{27}, s_{53}, s_{83}$) 3,200-step $W{=}6$ mean (`0.2482`).
- **Matched 3.2k Single-Stage Ablations vs. Final Two-Stage EMA Checkpoint**: To isolate individual readout components and world-state necessity without confounding multi-stage warm-starts, `Full-Matched + W=6` (`Table 4(b)`, `Table 16(b)`, `Table 19`) trains from identical scratch initialization for `3,200` single-stage steps alongside `No-World-Prior` (`30.02%` FMB mIoU; `19.40` vs. `14.40 dB` blackout mean, `+5.00 dB`). Our released `OmniSpec-World` checkpoint completes the two-stage EMA schedule (`2,400` joint orientation-locked updates with EMA `0.992 -> 0.998`), reaching `31.58%` FMB mIoU and `19.85 dB` blackout mean.

## 3. Automated Verification Commands

```bash
# 1. Run all 5 mathematical & systems unit tests
pytest

# 2. Verify Table 5 split isolation manifest & >2.35M evaluation ledger
python benchmark/verify_ledger.py

# 3. Cross-check published tables against archived evaluation reports
python scripts/reproduce_tables/verify_published_tables.py
```
