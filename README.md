<div align="center">

<img src="project-page/assets/logo/logo-e-blue-2x.png" alt="HKUST(GZ)" height="46" />

# World Models for Visual Fusion
### Persistent Scene Estimation under Sensor Degradation

**Xilai Li**<sup>1</sup> &nbsp;&nbsp;&bull;&nbsp;&nbsp; **Lei Zhu**<sup>1,*</sup>

<sup>1</sup> *The Hong Kong University of Science and Technology (Guangzhou), Guangzhou, China*  
`xli307@connect.hkust-gz.edu.cn` &nbsp;&bull;&nbsp; <sup>*</sup>Corresponding Author: `leizhu@hkust-gz.edu.cn`

[![arXiv](https://img.shields.io/badge/arXiv-2612.24587-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.24587)
[![Project Page](https://img.shields.io/badge/Project_Page-OmniSpec--World-2E6196?style=for-the-badge&logo=githubpages&logoColor=white)](https://ixilai.github.io/OmniSpec-World/)
[![Weights](https://img.shields.io/badge/Weights-Release_v1.0.0_(147_MiB)-D97706?style=for-the-badge&logo=github&logoColor=white)](https://github.com/ixilai/OmniSpec-World/releases/tag/v1.0.0)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF_(22_Pages)-6B589B?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)](https://arxiv.org/pdf/2612.24587)
[![License](https://img.shields.io/badge/License-Apache_2.0-2E7D32?style=for-the-badge)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)

<br />

<img src="project-page/assets/figures/fig1_hero_cover_teaser.png" alt="Figure 1: Overview of OmniSpec-World" width="100%" />

<p align="justify">
<sub><strong>Figure 1. Overview of OmniSpec-World.</strong> A 2.54B-parameter causal scene world model for visual fusion. <em>Top:</em> world-model principles (Fault &ne; World, Causal Dynamics, Outage Imagination, Envelope Readout), scale &amp; verified gains orbiting a 12-regime multispectral world astrolabe. <em>Bottom:</em> daytime adverse-weather restoration, 35mm blind blackout cinema rollout, and perception &amp; cross-task transfer.</sub>
</p>

</div>

---

## Abstract

Visual fusion seeks to recover a coherent physical scene from complementary sensors for dependable open-world perception. Existing methods fuse raw observations directly, causing dynamic degradations and multi-frame blackouts to entangle transient sensor faults with scene structure. Because physical scenes evolve under continuous causal dynamics while corruptions fluctuate locally, modeling the underlying world state offers a natural way to decouple reliability from scene representation. From this perspective, we present **OmniSpec-World**, a visual fusion world model that reframes registered image and video fusion as persistent causal scene estimation. A 2.54B-parameter 3D block-causal world model pairs Continuous Noise-Bridged Diffusion Forcing (CN-BDF) with six-block latent memory, mapping per-sensor reliability into adaptive noise phases to track scene dynamics across videos and stills while predicting missing modalities across blind outages without future frames. Guided by this world state, a modality-asymmetric zero-phase cascade passes clean streams through an exact bypass and restores degraded streams by clearing local interference before global scattering and illumination recovery, followed by signed band-bounded detail readout within source envelopes. Across clean stills, compound corruptions, full-length videos, sensor blackouts, and downstream perception, one unified checkpoint delivers strong fidelity, outage recovery, and semantic utility, while its frozen world encoder with lightweight readouts transfers across multi-focus, multi-exposure, and medical imaging.

---

## World-Modeling Paradigm

<div align="center">
  <img src="project-page/assets/figures/fig1_world_teaser.png" alt="Figure 2: World-Modeling Paradigm" width="100%" />
</div>
<p align="justify">
<sub><strong>Figure 2. World-Modeling Paradigm.</strong> Left: direct pixel blending loses moving targets during blind thermal blackouts (19.0 vs. 20.6 dB) and bakes storm particles into fused frames. Center: 2.54B causal world model with CN-BDF reliability phases and <em>W = 6</em> rollout memory. Right: unified VIS-IR and cross-task gains.</sub>
</p>

## Closed-Loop Architecture

<div align="center">
  <img src="project-page/assets/figures/fig1_omnispec_overview.png" alt="Figure 3: Symmetric Closed-Loop Architecture" width="100%" />
</div>
<p align="justify">
<sub><strong>Figure 3. Closed-Loop Architecture of OmniSpec-World.</strong> Left: (1) Reliability Gate and (2) Modality Masking weight clean, degraded, or blackout latents against feedback world priors. Center: 2.54B Causal Scene World Model executes 3D DiT persistent estimation, blackout imagination, and <em>W = 6</em> memory feedback. Right: (3) Asymmetric Restore and (4) Bounded Fusion render halo-free RGB and flicker-free video.</sub>
</p>

**Three Coupled Core Mechanisms:**

1. **Continuous Noise-Bridged Diffusion Forcing (`CN-BDF`) & *W* = 6 Causal World Memory**: Adapts the 20-block prefix of `Wan2.2-TI2V-5B` (`2.541B` unmerged / `2.522B` merged active DiT parameters, `22.59M` trainable LoRA + CN-BDF weights) with an analytical zero-phase dead zone (`2δ ≤ v ⇒ φ = 0`) and a rolling six-block clean-endpoint KV cache.
2. **Modality-Asymmetric Zero-Phase Restoration Cascade**: Routes uncorrupted streams through a SHA-256 bit-exact bypass (`max |r₂ − x| = 0.0`) while clearing localized particles, sensor noise, and fixed-pattern stripes prior to global atmospheric scattering and illumination recovery.
3. **Signed Two-Scale Band-Bounded Readout**: Transfers dominant fine (*B*<sub>1</sub> = *I* − *G*) and structural (*B*<sub>2</sub> = *G* − *G*<sup>3</sup>) details strictly within pointwise restored source envelopes (|*b̃*<sub>*t,j*</sub>| ≤ *C*<sub>*t,j*</sub>) to eliminate synthetic halo overshoot.

---

## Visual Results & World Outage Imagination

<div align="center">
  <img src="project-page/assets/figures/fig_v51_omnideg_qualitative.png" alt="Figure 4: Multi-Domain Qualitative Comparisons" width="100%" />
</div>
<p align="justify">
<sub><strong>Figure 4. Asymmetric Qualitative Comparison Across Four Imaging Domains.</strong> (a) Headlight glare, joint sensor noise, and raindrops pairing eight 2&times;4 baseline ROI zooms against OmniSpec-World and pixel error maps. (b) Six-method MEF and night-as-day modulation. (c) Six-method PET-MRI and five-method MFF cross-task transfer.</sub>
</p>

<div align="center">
  <img src="project-page/assets/figures/fig5_world_imagination_calibration.png" alt="Figure 5: Causal World Imagination and CN-BDF Calibration" width="100%" />
</div>
<p align="justify">
<sub><strong>Figure 5. Causal World Imagination &amp; CN-BDF Calibration.</strong> (a) 16-frame blind outage timeline (<em>t = 9..24</em>), nighttime pedestrian blackout fusion &amp; blind thermal rollout, and full-frame VIS and dual-camera blackout imagination. (b) Six-block memory widens its blind rollout lead over <em>W = 1</em> up to +1.55 dB at <em>L = 20</em> frames. (c) Monotonic CN-BDF severity calibration (Spearman <em>&rho;<sub>max</sub> = 1.000</em>, zero companion bleed, 0.9813 IR AUROC).</sub>
</p>

<details>
<summary><strong>Click to expand Extended Multi-Dataset Weather, Perception &amp; Scaling Plates (Figures 6&ndash;11)</strong></summary>
<br />

<img src="project-page/assets/figures/fig_app_extended_qualitative.png" alt="Figure 6: Extended Qualitative Comparisons" width="100%" />
<p><sub><strong>Figure 6.</strong> Visible noise, thermal noise, atmospheric sandstorm, MEFB (<code>Arno</code>), MFFW, and Harvard CT-MRI &amp; SPECT-MRI brain fusion.</sub></p>

<img src="project-page/assets/figures/fig_app_multidataset_weather.png" alt="Figure 7: Multi-Dataset Adverse Weather and Smoke" width="100%" />
<p><sub><strong>Figure 7.</strong> Multi-dataset adverse-weather, tactical-smoke, and motion-blur comparisons across TNO, MSRS, AWMM-100K, and HDO.</sub></p>

<img src="project-page/assets/figures/fig_app_perception_multiscene.png" alt="Figure 8: Downstream Perception and Outage Comparisons" width="100%" />
<p><sub><strong>Figure 8.</strong> Downstream M3FD YOLOX detection, FMB SegFormer-B0 segmentation, and M3SVD blind thermal blackout rollout.</sub></p>

<img src="project-page/assets/figures/fig_app_scaling_mechanisms.png" alt="Figure 9: World-Model Scaling and Mechanisms" width="100%" />
<p><sub><strong>Figure 9.</strong> 2.54B world-model depth scaling (<em>d = 20</em>), paired <em>W = 1 &rarr; 6</em> vector-shift plane, multi-horizon rollout curves, and clean vs. outage thermal plane.</sub></p>

<img src="project-page/assets/figures/fig_app_149video_distribution.png" alt="Figure 10: Complete 149-Video Distribution" width="100%" />
<p><sub><strong>Figure 10.</strong> Complete 149-video sole-checkpoint distribution across RefRT (31 sequences, 48,815 frames) and VT-MOT (118 sequences, 82,660 frames).</sub></p>

<img src="project-page/assets/figures/fig_app_perception_closedloop.png" alt="Figure 11: Downstream Perception Synergy and Outage Tracking" width="100%" />
<p><sub><strong>Figure 11.</strong> Degraded FMB segmentation matrix, four-way outage LPIPS distributions, and VT-MOT blackout tracking MOTA vs. LPIPS Pareto plane.</sub></p>

</details>

---

## Key Audited Highlights

| Evaluation Axis | Scope & Protocol | OmniSpec-World Highlight | Reference |
| :--- | :--- | :--- | :--- |
| **Clean & Weather Stills** | Track A (1,958 pairs) & Track B (AWMM-100K / HDO) | **`31.12 dB`** clean PSNR<sub>max</sub> (bit-exact bypass), **`0.1469`** weather *N<sub>abf</sub>* | Table 2 |
| **Blind Compound Corruptions** | Track C OmniDeg-Bench (9 regimes) | **`25.36 dB`** blind PSNR<sub>max</sub>, **`506.6`** *Q<sub>CV</sub>* (beats Oracle Text-IF `544.4`) | Table 1 |
| **Full-Length Causal Video** | 149 native RefRT & VT-MOT videos (131,475 frames) | **`0.1991`** clean MS2R, **`20.55 dB`** blind IR blackout, **`0.8932`** AGC *R<sub>seam</sub>* | Tables 3, 16 |
| **16-Frame Outage Necessity** | IR, VIS & Dual-sensor 16-frame blackouts | **`+5.00 dB`** matched gain over No-World-Prior (`19.40` vs. `14.40 dB`; **`19.85 dB`** EMA) | Table 18 |
| **Downstream Perception** | Frozen SegFormer-B0 (FMB), YOLOX (M3FD), VT-MOT | **`31.58%`** mIoU (`+8.45 pp` vs. VIS), **`0.3027`** AP@50, **`+0.3382`** blackout MOTA | Tables 4a, 17 |
| **Efficiency & Hardware** | Synchronized NVIDIA H100 (`480 × 640`, `bf16`) | **`6.06 FPS`** 8-frame causal video (**`13.39 GiB`**); fits `12 GB` still / `16 GB` video GPUs | Table 11 |

---

## Repository Structure

```text
OmniSpec-World/
├── .github/workflows/        # Automated GitHub Pages deployment for project-page/
├── configs/                  # Stage-1 world, Stage-2 readout, still/video inference & TempWorld-Bench configs
├── omnispec_world/
│   ├── models/               # CN-BDF, GPUReliabilityNet (96-D), Wan2.2-VAE thermal LoRA, CausalWorldDiT, Readout
│   ├── streaming/            # Strictly causal 8-frame chunk runner, 4n+1 tail padding/cropping & W=6 KV cache
│   ├── degradations/         # Deterministic OmniDeg-Bench (9 corruptions) & TempWorld-Bench blackout/AGC generators
│   ├── metrics/              # 21 spatial metrics, VideoMeter (E_warp, R_seam), and reliability calibration metrics
│   └── cli/                  # Image fusion, 8-frame causal video streaming, and W=1 vs W=6 outage demo CLIs
├── benchmark/                # TempWorld-Bench protocol, path-free split manifest, outage generator & ledger auditor
├── scripts/                  # Weight download helper, CLI wrappers, and Table 1-4 / 18-19 reproduction scripts
├── tests/                    # 5 automated pytest suites (causality, bit-exact bypass, CN-BDF, KV cache, band bounds)
├── examples/                 # Sample registered VIS/IR pair and multi-frame thermal blackout sequence
└── project-page/             # Flagship static project homepage & high-resolution paper figures (Figures 1-11)
```

---

## Installation

```bash
git clone https://github.com/ixilai/OmniSpec-World.git
cd OmniSpec-World
pip install -e ".[dev,hub]"
```

Run the automated mathematical and systems verification suite (`0.0` future leakage, SHA-256 bit-exact clean bypass, CN-BDF optimality, rolling *W* = 6 KV cache, and pointwise band envelope bounds):

```bash
pytest
```

---

## Model Weights (Release `v1.0.0` — Complete Verified Checkpoints)

All six trained checkpoints used to produce every table and figure in [arXiv:2612.24587](https://arxiv.org/abs/2612.24587) are publicly released in safe `.safetensors` format (**`147.1 MiB`** total) under **[GitHub Release `v1.0.0`](https://github.com/ixilai/OmniSpec-World/releases/tag/v1.0.0)**, verified bit-exact (`torch.equal`) against the locked evaluation checkpoints and paired automatically with the upstream Apache-2.0 `Wan-AI/Wan2.2-TI2V-5B` base model:

```bash
# Download all 6 OmniSpec-World safetensors + verify SHA-256 + fetch Wan2.2-TI2V-5B
bash scripts/download_weights.sh ./checkpoints

# Or download only the 147.1 MiB OmniSpec-World weights (skip Wan2.2 base download)
bash scripts/download_weights.sh ./checkpoints --skip-wan
```

| Checkpoint (`.safetensors`) | Size | Role | SHA-256 Prefix |
| :--- | ---: | :--- | :--- |
| [`omnispec_world_w6_cnbdf_lora_3200.safetensors`](https://github.com/ixilai/OmniSpec-World/releases/download/v1.0.0/omnispec_world_w6_cnbdf_lora_3200.safetensors) | `86.2 MiB` | Stage-1 2.54B `W=6` CN-BDF LoRA + AdaLN + calibrated bridge/variance (`22.60M`) | `10042e097efb` |
| [`omnispec_thermal_vae_lora_2000.safetensors`](https://github.com/ixilai/OmniSpec-World/releases/download/v1.0.0/omnispec_thermal_vae_lora_2000.safetensors) | `4.3 MiB` | Shared `Wan2.2-VAE` rank-4 causal thermal `Conv3d` encoder LoRA (`1.12M`) | `4352fe5ddfcb` |
| [`omnispec_reliability_v3_temporal.safetensors`](https://github.com/ixilai/OmniSpec-World/releases/download/v1.0.0/omnispec_reliability_v3_temporal.safetensors) | `969 KiB` | 8-member calibrated temporal `GPUReliabilityNet` ensemble + ridge projector (`0.25M`) | `2215584b6567` |
| [`omnispec_energy_v4_still.safetensors`](https://github.com/ixilai/OmniSpec-World/releases/download/v1.0.0/omnispec_energy_v4_still.safetensors) | `420 KiB` | Still-image 6-mechanism `SpatialSingleFrameEnergyV4` gate + `_variance` (`0.11M`) | `12a64436ff22` |
| [`omnispec_world_readout_ema_2400.safetensors`](https://github.com/ixilai/OmniSpec-World/releases/download/v1.0.0/omnispec_world_readout_ema_2400.safetensors) | `36.4 MiB` | Flagship unified VIS-IR two-stage EMA cascade & signed band readout (`9.52M`) | `0fee75c3a091` |
| [`omnispec_crosstask_readouts_track_e.safetensors`](https://github.com/ixilai/OmniSpec-World/releases/download/v1.0.0/omnispec_crosstask_readouts_track_e.safetensors) | `18.9 MiB` | Track E cross-task readouts: MFF (Lytro/MFFW), MEF (MEFB/SICE), Medical CT/PET/SPECT-MRI (`4.94M`) | `e9e024b6c7cd` |

See [MODEL_CARD.md](MODEL_CARD.md) for full 64-character SHA-256 checksums, `strict=True` loader APIs (`omnispec_world.checkpoint`), hardware VRAM budgets (`12 GB` still inference, `16 GB` 8-frame causal video streaming, `24 GB` LoRA reproduction), and operational boundaries.

---

## Quick Start

### 1. Native-Resolution VIS-IR Image Fusion

Single registered pair or directory batch processing (`H_0 = empty` zero-history mode):

```bash
python -m omnispec_world.cli.infer_image \
  --visible examples/image_fusion/visible.png \
  --infrared examples/image_fusion/infrared.png \
  --checkpoint checkpoints/omnispec_world/omnispec_world_readout_ema_2400.safetensors \
  --config configs/inference_image.yaml \
  --output outputs/image_fusion/fused.png \
  --save-intermediates
```

### 2. 8-Frame Causal Streaming Video Fusion

Processes arbitrary-length registered video directories in non-overlapping 8-frame causal chunks (`4n+1` causal tail repeat + native-length crop) while rolling the *W* = 6 clean-endpoint KV cache across chunk boundaries with zero future frames:

```bash
python -m omnispec_world.cli.infer_video \
  --visible-dir examples/thermal_outage/visible \
  --infrared-dir examples/thermal_outage/infrared \
  --checkpoint checkpoints/omnispec_world/omnispec_world_readout_ema_2400.safetensors \
  --output-dir outputs/video_fusion \
  --chunk-size 8 \
  --window 6
```

### 3. Track E Cross-Task Fusion (Multi-Focus, Multi-Exposure & Medical)

Run the released Track E cross-task readouts (`mff`, `mef`, or `mif`; pass `--color-func` for PET-MRI / SPECT-MRI):

```bash
python -m omnispec_world.cli.infer_crosstask \
  --task mef \
  --img-a path/to/under_exposed.png \
  --img-b path/to/over_exposed.png \
  --checkpoint checkpoints/omnispec_world/omnispec_crosstask_readouts_track_e.safetensors \
  --output outputs/crosstask/fused_mef.png
```

### 4. Sensor Blackout & AGC Flicker Demo (`W=1` vs. `W=6`)

Simulate thermal-only (`ir_blackout`), visible-only (`vis_blackout`), dual-sensor (`dual_blackout`), or `agc_flicker` faults over any frame window:

```bash
python -m omnispec_world.cli.outage_demo \
  --sequence-dir examples/thermal_outage \
  --output-dir outputs/outage_demo \
  --mode ir_blackout \
  --outage-start 2 \
  --outage-len 4
```

---

## Reproducing Paper Tables & `TempWorld-Bench`

Verify the complete dataset isolation manifest (`Table 5`), `176` deduplicated held-out video sequences, `>2.35M` cumulative inference ledger, and published benchmark tables (`Table 1`–`Table 4`, `Table 18`–`Table 19`):

```bash
python benchmark/verify_ledger.py
python scripts/reproduce_tables/verify_published_tables.py
```

Full metric specifications (including unified chunk-boundary jump ratio *R*<sub>seam</sub>) are documented in [benchmark/PROTOCOL.md](benchmark/PROTOCOL.md) and [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

---

## Scope & Operational Boundaries

- **Spatially Registered Inputs**: `OmniSpec-World` assumes pixel-aligned (pre-registered) visible and infrared frames at matching spatial dimensions. Unregistered dual-camera rigs require geometric calibration prior to fusion.
- **Visual Scene Estimation vs. Radiometric Thermometry**: During blind thermal shutter blackouts (*a*<sub>*t*</sub><sup>ir</sup> = 0), imagined thermal structures represent learned cross-modal and temporal visual estimates for structural continuity and downstream perception, **not** calibrated physical temperature measurements.
- **Streaming Throughput**: Full 2.52B active DiT + 9.52M readout streaming runs at `6.06 FPS` (`165.1 ms/frame`, `13.39 GiB` VRAM) at `480 × 640` on one NVIDIA H100 (`6.60 FPS` on H200); the isolated 9.52M native readout runs at `13.13 FPS` (`0.95 GiB` VRAM).

---

## Citation

If you find **OmniSpec-World** or **TempWorld-Bench** useful in your research, please cite our [arXiv paper](https://arxiv.org/abs/2612.24587):

```bibtex
@article{li2026omnispecworld,
  title         = {World Models for Visual Fusion: Persistent Scene Estimation under Sensor Degradation},
  author        = {Li, Xilai and Zhu, Lei},
  journal       = {arXiv preprint arXiv:2612.24587},
  year          = {2026},
  eprint        = {2612.24587},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.24587}
}
```

## License

Code and `TempWorld-Bench` evaluation tools are released under the [Apache-2.0 License](LICENSE). Dataset terms are detailed in [DATA_LICENSES.md](DATA_LICENSES.md).
