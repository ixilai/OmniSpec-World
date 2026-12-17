# Model Card: OmniSpec-World

## 1. Model Summary

- **Model Name**: `OmniSpec-World` (*World Models for Visual Fusion: Persistent Scene Estimation under Sensor Degradation*)
- **Paper**: [arXiv:2612.24587](https://arxiv.org/abs/2612.24587) ([PDF](https://arxiv.org/pdf/2612.24587))
- **Project Page**: [https://ixilai.github.io/OmniSpec-World/](https://ixilai.github.io/OmniSpec-World/)
- **Weights Release (`v1.0.0`)**: [GitHub Release v1.0.0](https://github.com/ixilai/OmniSpec-World/releases/tag/v1.0.0)
- **Developers**: Xilai Li and Lei Zhu, The Hong Kong University of Science and Technology (Guangzhou)
- **License**: Apache-2.0 (aligned with upstream `Wan-AI/Wan2.2-TI2V-5B` Apache-2.0 license)
- **Release Strategy**: **Clean Proprietary Adapter & Readout Release (Scheme B)** — distributes all **6** bit-exact experimental `.safetensors` checkpoints (`147.1 MiB` / `154.2 MB` total) via GitHub Release `v1.0.0` paired with automated fetching of the official Apache-2.0 `Wan-AI/Wan2.2-TI2V-5B` base model. Every tensor is verified bit-identical (`torch.equal`) to the locked evaluation checkpoints that generated all tables and figures in `arXiv:2612.24587`.

## 2. Verified Release Artifacts & SHA-256 Checksums (`v1.0.0`)

All six artifacts plus [`SHA256SUMS.txt`](https://github.com/ixilai/OmniSpec-World/releases/download/v1.0.0/SHA256SUMS.txt) are hosted at [`https://github.com/ixilai/OmniSpec-World/releases/tag/v1.0.0`](https://github.com/ixilai/OmniSpec-World/releases/tag/v1.0.0):

| Artifact (`.safetensors`) | Size | Tensors | Parameters | Loader API (`omnispec_world`) | Released SHA-256 |
|---|---:|---:|---:|---|---|
| [`omnispec_world_w6_cnbdf_lora_3200.safetensors`](https://github.com/ixilai/OmniSpec-World/releases/download/v1.0.0/omnispec_world_w6_cnbdf_lora_3200.safetensors) | `86.2 MiB` | `256` | `22,596,256` (`22.59M` LoRA/AdaLN + calibrated `bridge.coef`, `v_data`, `v_bridge`) | `load_world_adapters` | `10042e097efb075f70fa56a000889f8024729bbad16681b82745dbd998533ea4` |
| [`omnispec_thermal_vae_lora_2000.safetensors`](https://github.com/ixilai/OmniSpec-World/releases/download/v1.0.0/omnispec_thermal_vae_lora_2000.safetensors) | `4.3 MiB` | `52` | `1,115,920` (rank-4 causal thermal `Conv3d` VAE encoder LoRA) | `load_thermal_vae_lora` | `4352fe5ddfcb1cac519fb0e52a3052755946439eca54ee360dc5895a6bfd781f` |
| [`omnispec_reliability_v3_temporal.safetensors`](https://github.com/ixilai/OmniSpec-World/releases/download/v1.0.0/omnispec_reliability_v3_temporal.safetensors) | `969 KiB` | `95` | `245,878` (8-member calibrated temporal `GPUReliabilityNet` ensemble + ridge projector) | `load_temporal_reliability` (`strict=True`) | `2215584b6567be854275d4ad6ad55b00ae02aaef24bc260d3ee65776119bb337` |
| [`omnispec_energy_v4_still.safetensors`](https://github.com/ixilai/OmniSpec-World/releases/download/v1.0.0/omnispec_energy_v4_still.safetensors) | `420 KiB` | `31` | `106,874` (`SpatialSingleFrameEnergyV4` 6-mechanism gate + `_variance`) | `load_still_energy_v4` (`strict=True`) | `12a64436ff22cc4255abda5a954c3fb0f87f6720539a0aa2671bd2513e335fe4` |
| [`omnispec_world_readout_ema_2400.safetensors`](https://github.com/ixilai/OmniSpec-World/releases/download/v1.0.0/omnispec_world_readout_ema_2400.safetensors) | `36.4 MiB` | `701` | `9,515,461` (`9.484M` A1/A2 cascade + `0.031M` signed band readout) | `load_readout_weights` (`strict=True`) | `0fee75c3a091c4e705a4cd604b1ce8e6c5fb0b3005b0fcc0764b03a72648aa07` |
| [`omnispec_crosstask_readouts_track_e.safetensors`](https://github.com/ixilai/OmniSpec-World/releases/download/v1.0.0/omnispec_crosstask_readouts_track_e.safetensors) | `18.9 MiB` | `253` | `4,942,768` (Track E MFF + MEF + Medical CT/PET/SPECT-MRI heads) | `load_crosstask_readouts` (`strict=True`) | `e9e024b6c7cd9ed69f46c2975ee179e6cce42bfc3175ef7ea7785146086a55a0` |

### Upstream Base Backbone (Auto-Downloaded by `scripts/download_weights.sh`)

| Component | Unmerged Params | Active Inference Params | Upstream Source |
|---|---:|---:|---|
| `Wan2.2-TI2V` 20-Block Prefix (`0..19`) | `2,518,260,736` | `2,521,846,656` (LoRA folded) | Official `Wan-AI/Wan2.2-TI2V-5B` (`bf16`, Apache-2.0) |
| Shared Frozen `Wan2.2-VAE` (48-ch) | `705,804,588` | `705,804,588` | Official `Wan-AI/Wan2.2-TI2V-5B` + `omnispec_thermal_vae_lora_2000.safetensors` |

- **Primary Unified VIS-IR Checkpoint**: One frozen `OmniSpec-World` checkpoint (`omnispec_world_w6_cnbdf_lora_3200.safetensors` + `omnispec_thermal_vae_lora_2000.safetensors` + `omnispec_reliability_v3_temporal.safetensors` / `omnispec_energy_v4_still.safetensors` + `omnispec_world_readout_ema_2400.safetensors`) produces all results across **Tracks A, B, C, D** and **downstream FMB / M3FD / VT-MOT perception**.
- **Track E Cross-Task Readouts**: `omnispec_crosstask_readouts_track_e.safetensors` bundles the exact locked MFF (Lytro / MFFW), MEF (MEFB / SICE), and Medical (Harvard CT/PET/SPECT-MRI) heads evaluated in the Track E appendix tables.
- **Provenance Metadata**: Every `.safetensors` header embeds `paper="arXiv:2612.24587"`, `license="Apache-2.0"`, and the full SHA-256 digest(s) of the original locked `.pt`/`.npz` training artifacts.

## 3. Input and Output Specifications

- **Inputs**:
  - `visible_rgb`: Spatially registered 3-channel RGB tensor in `[0, 1]`, shape `[B, 3, H, W]` (still) or `[B, 3, T, H, W]` (video).
  - `infrared`: Spatially registered 1-channel LWIR grayscale tensor in `[0, 1]`, matching `H, W` (and `T`).
  - `exposure_beta` (optional): Scalar in `[0, 1]` (`0.0` default blind mode; `> 0.05` enables optional night-as-day shadow lift).
- **Outputs**:
  - `fused_rgb` (`[0, 1]`), `fused_y` (`[0, 1]`), restored intermediate streams (`r2_rgb`, `r2_ir`), world posterior estimates (`world_rgb`, `world_ir`), and CN-BDF reliability phase maps (`phase`).

## 4. Hardware Profile & Verified Runtime (NVIDIA H100 80 GB, `480x640`, `bf16`)

| Execution Mode | Active Parameters | Median Latency | Throughput | Peak Allocated VRAM | Recommended GPU |
|---|---:|---:|---:|---:|---|
| Isolated Native Readout | `9.52M` | `76.2 ms` | `13.13 FPS` | `0.95 GiB` | Any `>= 4 GB` GPU |
| Full Still (`Clean Bypass` / `Active Restore`) | `2.52B + 9.52M` | `266.1` / `269.0 ms` | `3.76` / `3.72 FPS` | `8.75 GiB` | `1 x 12 GB` GPU |
| 8-Frame Causal Streaming Video | `2.52B + 9.52M` | `165.1 ms/frame` | `6.06 FPS` (`6.60` on H200) | `13.39 GiB` | `1 x 16 GB` GPU |
| Full LoRA + Readout Training Reproduction | `22.59M` + `9.52M` | — | — | `< 22 GiB` | `1 x 24 GB` GPU |

## 5. Known Limitations, Failure Modes & Safety Boundaries

1. **No Unregistered Spatial Alignment**: Inputs must be spatially co-registered. Severe geometric parallax or uncalibrated FOV mismatch between RGB and LWIR sensors will degrade edge routing.
2. **Non-Radiometric Blackout Estimation**: Missing-modality predictions during camera blackouts ($a_t^m = 0$) are learned visual scene estimates conditioned on companion cues and up to $W{=}6$ historical blocks; they must **never** be interpreted as calibrated physical temperature measurements in medical fever screening or industrial thermal safety alarms.
3. **Extended Total Dual-Camera Blackouts**: Under simultaneous visible + thermal blackouts ($a_t^{\mathrm{vi}} = a_t^{\mathrm{ir}} = 0$), latent world memory prevents immediate `0.0000` MOTA tracking collapse over 16-frame horizons (`MOTA = +0.0292` to `+0.0320`), but uncertainty grows monotonically if both sensors remain blind indefinitely without new observations.
4. **Responsible Deployment**: Visible-thermal perception assists autonomous driving, low-visibility robotics, and aerial rescue; any deployment in public spaces must comply with applicable privacy, data-protection, and human-oversight regulations.
