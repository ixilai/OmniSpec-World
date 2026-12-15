# World Models for Visual Fusion: Persistent Scene Estimation under Sensor Degradation (`OmniSpec-World`)

[![Project Page](https://img.shields.io/badge/Project_Page-OmniSpec--World-2E6196)](https://ixilai.github.io/OmniSpec-World/)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)

Official open-source implementation, **`TempWorld-Bench`** sensor-outage evaluation toolkit, and reproducibility suite for:

> **World Models for Visual Fusion: Persistent Scene Estimation under Sensor Degradation**  
> **Xilai Li**, **Lei Zhu\***  
> *The Hong Kong University of Science and Technology (Guangzhou)*

---

## Overview

Real-world visible and thermal infrared cameras face asymmetric sensor noise, atmospheric scattering, mechanical FFC/NUC shutter blackouts, and Auto-Gain-Control (AGC) exposure pumping. Framewise appearance-blending networks conflate transient sensor faults with persistent physical scene structure (**`Fault != World`**).

**OmniSpec-World** formulates registered visual image and video fusion as **reliability-conditioned causal latent scene state estimation and missing-modality imagination**:

1. **Continuous Noise-Bridged Diffusion Forcing (`CN-BDF`) & $W{=}6$ Causal World Memory**: Adapts the 20-block prefix of `Wan2.2-TI2V-5B` (`2.541B` unmerged / `2.522B` merged active DiT parameters, `22.59M` trainable LoRA + CN-BDF weights) with an analytical zero-phase dead zone ($2\delta_t^m \le v_t^m \Rightarrow \phi_t^m = 0$) and a rolling six-block clean-endpoint KV cache.
2. **Modality-Asymmetric Zero-Phase Restoration Cascade**: Routes uncorrupted streams through a SHA-256 bit-exact bypass ($\max |r_2^m - x_t^m| = 0.0$) while clearing localized particles, sensor noise, and fixed-pattern stripes prior to global atmospheric scattering and illumination recovery.
3. **Signed Two-Scale Band-Bounded Readout**: Transfers dominant fine ($\mathcal{B}_1 = I - G$) and structural ($\mathcal{B}_2 = G - G^3$) details strictly within pointwise restored source envelopes ($|\tilde{b}_{t,j}| \le C_{t,j}$) to prevent synthetic gradient overshoot.

---

## Repository Structure

```text
OmniSpec-World/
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
└── project-page/             # Interactive static project homepage & 1080p dynamic outage demonstration video
```

---

## Installation

```bash
git clone https://github.com/ixilai/OmniSpec-World.git
cd OmniSpec-World
pip install -e ".[dev,hub]"
```

Run the automated mathematical and systems verification suite (`0.0` future leakage, SHA-256 bit-exact clean bypass, CN-BDF optimality, rolling $W{=}6$ KV cache, and pointwise band envelope bounds):

```bash
pytest
```

---

## Model Weights (Clean Adapter Release — Scheme B)

To respect third-party storage efficiency and official Apache-2.0 upstream distribution, `OmniSpec-World` distributes its lightweight ~130 MB proprietary weights (`22.59M` Stage-1 rank-16 LoRA + CN-BDF adapters, `0.015M` `GPUReliabilityNet`, rank-4 thermal VAE encoder LoRA, and `9.52M` final two-stage EMA restoration & signed band readout) and automatically pairs them with the official `Wan-AI/Wan2.2-TI2V-5B` base checkpoint:

```bash
bash scripts/download_weights.sh ./checkpoints
```

See [MODEL_CARD.md](MODEL_CARD.md) for checkpoint SHA-256 records, hardware VRAM budgets (`12 GB` still inference, `16 GB` 8-frame causal video streaming, `24 GB` LoRA reproduction), and operational boundaries.

---

## Quick Start

### 1. Native-Resolution VIS-IR Image Fusion

Single registered pair or directory batch processing (`H_0 = empty` zero-history mode):

```bash
python -m omnispec_world.cli.infer_image \
  --visible examples/image_fusion/visible.png \
  --infrared examples/image_fusion/infrared.png \
  --config configs/inference_image.yaml \
  --output outputs/image_fusion/fused.png \
  --save-intermediates
```

### 2. 8-Frame Causal Streaming Video Fusion

Processes arbitrary-length registered video directories in non-overlapping 8-frame causal chunks (`4n+1` causal tail repeat + native-length crop) while rolling the $W{=}6$ clean-endpoint KV cache across chunk boundaries with zero future frames:

```bash
python -m omnispec_world.cli.infer_video \
  --visible-dir examples/thermal_outage/visible \
  --infrared-dir examples/thermal_outage/infrared \
  --output-dir outputs/video_fusion \
  --chunk-size 8 \
  --window 6
```

### 3. Sensor Blackout & AGC Flicker Demo (`W=1` vs. `W=6`)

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

Full metric specifications (including unified chunk-boundary jump ratio $R_{\mathrm{seam}}$) are documented in [benchmark/PROTOCOL.md](benchmark/PROTOCOL.md) and [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

---

## Scope & Operational Boundaries

- **Spatially Registered Inputs**: `OmniSpec-World` assumes pixel-aligned (pre-registered) visible and infrared frames at matching spatial dimensions. Unregistered dual-camera rigs require geometric calibration prior to fusion.
- **Visual Scene Estimation vs. Radiometric Thermometry**: During blind thermal shutter blackouts ($a_t^{\mathrm{ir}} = 0$), imagined thermal structures represent learned cross-modal and temporal visual estimates for structural continuity and downstream perception, **not** calibrated physical temperature measurements.
- **Streaming Throughput**: Full 2.52B active DiT + 9.52M readout streaming runs at `6.06 FPS` (`165.1 ms/frame`, `13.39 GiB` VRAM) at $480{\times}640$ on one NVIDIA H100 (`6.60 FPS` on H200); the isolated 9.52M native readout runs at `13.13 FPS` (`0.95 GiB` VRAM).

---

## Citation

```bibtex
@article{li2026omnispecworld,
  title   = {World Models for Visual Fusion: Persistent Scene Estimation under Sensor Degradation},
  author  = {Li, Xilai and Zhu, Lei},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

Code and `TempWorld-Bench` evaluation tools are released under the [Apache-2.0 License](LICENSE). Dataset terms are detailed in [DATA_LICENSES.md](DATA_LICENSES.md).
