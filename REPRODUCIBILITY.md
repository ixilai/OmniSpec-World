# White-Box Reproducibility Reference (`REPRODUCIBILITY.md`)

This document maps every mathematical component, hyperparameter, training objective, and evaluation protocol in the `OmniSpec-World` paper (`arXiv:2612.24587`) directly to its open-source Python implementation.

## 1. Formula-to-Code Crosswalk

| Paper Equation / Module | Exact Specification | Python Module |
|---|---|---|
| **CN-BDF Rational Phase Law** (Eq. 2, Eq. 9–11) | $e_t^m = \max(2\delta_t^m - v_t^m, 0)$, $\phi_t^m = \frac{e_t^m}{1 + e_t^m}$ (analytical dead zone $2\delta_t^m \le v_t^m \Rightarrow \phi_t^m = 0$); $k_t^m = 1 - a_t^m(1 - k_0)(1 - \phi_t^m)$ with inference floor $k_0 = 0$ | `omnispec_world/models/cnbdf.py` |
| **Causal Temporal Reliability Estimator** (§3.1, App. B.2) | `GPUReliabilityNet` & 8-member `CalibratedTemporalReliabilityEnsemble` (`reliability_temporal.*`, 95 tensors): Hann-windowed 2D FFT phase correlation + `8->16->16` `SiLU` spatial innovation stem + 7 quantiles -> `96-D` `LayerNorm+SiLU` + calibrated $\lambda=12$ quadratic ridge energy projector | `omnispec_world/models/reliability.py` |
| **Still-Image 6-Mechanism Gate** (§3.1, §3.2) | `SpatialSingleFrameEnergyV4` (`energy_still.*`, 30 tensors + `_variance`): dual patch/image zero-phase dead zone + 6-D physical mechanism posterior `[atmos, particle, vis_noise, ir_noise, illum, temporal]` | `omnispec_world/models/energy_v4.py` |
| **Shared `Wan2.2-VAE` & Thermal Mapping** (§3.1, App. B.2) | Frozen 48-channel `Wan2.2-VAE` (`705.8M` params): RGB uses native weights (`native_visible_weights`); single-channel LWIR uses rank-4 causal `Conv3d` encoder LoRA (`thermal_vae_lora.*`, 52 tensors) + calibrated `(mean, inverse_std)` normalization | `omnispec_world/models/vae_codec.py` |
| **3D Block-Causal World DiT & Rolling $W{=}6$ Memory** (§3.1, Table 6) | Blocks `0..19` of 30-block `Wan2.2-TI2V-5B` (`2,540,852,096` unmerged; `22,591,360` trainable `world.*` LoRA+AdaLN; folds to `2,521,846,656` active DiT params); rolling $W{=}6$ clean-endpoint KV deque & $K{=}8$ fixed-seed Welford posterior | `omnispec_world/models/world_dit.py` |
| **Modality-Asymmetric Zero-Phase Cascade & Signed Band Readout** (§3.2–3.3, Eq. 12–16) | `OmniSpecWorldReadout` (`readout.*`, 701 tensors, `9,515,461` params): two 4-scale `BoundedFiLMUNet` stages with SHA-256 bit-exact bypass + signed 2-scale binomial bands $\mathcal{B}_1 = I - G$, $\mathcal{B}_2 = G - G^3$ clamped inside $[-C_j, C_j]$ | `omnispec_world/models/readout.py` |
| **Track E Cross-Task Readouts** (App. E) | `OmniSpecCrossTask` (`crosstask.*`, 253 tensors, `4,942,768` params): zero-hallucination MFF focus-phase head, MEF scale-invariant guided exposure pyramid, and MIF structural-functional medical head | `omnispec_world/models/crosstask.py` |
| **Unified Checkpoint Loader & Full 2.54B / Isolated Pipelines** | Supports standard 4-shard `omnispec_world_v1.safetensors.index.json` (directory or index), single `.safetensors`, full `--wan-dir` 2.54B pipeline, and lightweight 9.52M isolated readout | `omnispec_world/checkpoint.py`, `omnispec_world/streaming/full_world.py` |
| **8-Frame Causal Streaming & $R_{\mathrm{seam}}$** (App. A) | Non-overlapping 8-frame causal chunks with `4n+1` tail padding and native-length crop; chunk-boundary jump ratio $R_{\mathrm{seam}}$ | `omnispec_world/streaming/causal_runner.py`, `omnispec_world/metrics/evaluators.py` |
| **Stage-1 & Stage-2 Reference Trainers** | Stage-1 3D causal LoRA + CN-BDF training (`configs/world_2p54b_w6.yaml`) and Stage-2 dual-LR Petrovic orientation-locked EMA readout training (`configs/readout_omnispec.yaml`) | `scripts/train_world_lora.py`, `scripts/train_readout.py` |

## 2. Experimental Wave Alignment Notes

- **Table 13(b) vs. Table 16(a) $H{=}16$ Rollout MSE**: Table 13(b) reports the paired two-seed ($s_{27}, s_{53}$) 3,200-step $W{=}6$ vs. $W{=}1$ contrast (`0.2459` vs. `0.2873` across all `48` paired seed-windows), whereas Table 16(a) reports the full three-seed ($s_{27}, s_{53}, s_{83}$) 3,200-step $W{=}6$ mean (`0.2482`).
- **Matched 3.2k Single-Stage Ablations vs. Final Two-Stage EMA Checkpoint**: To isolate individual readout components and world-state necessity without confounding multi-stage warm-starts, `Full-Matched + W=6` (`Table 4(b)`, `Table 16(b)`, `Table 19`) trains from identical scratch initialization for `3,200` single-stage steps alongside `No-World-Prior` (`30.02%` FMB mIoU; `19.40` vs. `14.40 dB` blackout mean, `+5.00 dB`). Our released `OmniSpec-World` checkpoint completes the two-stage EMA schedule (`2,400` joint orientation-locked updates with EMA `0.992 -> 0.998`), reaching `31.58%` FMB mIoU and `19.85 dB` blackout mean.

## 3. Automated Verification Commands

```bash
# 1. Run all 7 mathematical, checkpoint, CLI & training smoke unit tests
pytest -v

# 2. Verify Table 5 split isolation manifest & >2.35M evaluation ledger
python benchmark/verify_ledger.py

# 3. Cross-check published tables against archived evaluation reports
python scripts/reproduce_tables/verify_published_tables.py
```
