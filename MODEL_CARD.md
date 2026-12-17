# Model Card: OmniSpec-World

## 1. Model Summary

- **Model Name**: `OmniSpec-World` (*World Models for Visual Fusion: Persistent Scene Estimation under Sensor Degradation*)
- **Paper**: [arXiv:2612.24587](https://arxiv.org/abs/2612.24587) ([PDF](https://arxiv.org/pdf/2612.24587))
- **Project Page**: [https://ixilai.github.io/OmniSpec-World/](https://ixilai.github.io/OmniSpec-World/)
- **Weights Release (`v1.0.0`)**: [GitHub Release v1.0.0](https://github.com/ixilai/OmniSpec-World/releases/tag/v1.0.0)
- **Developers**: Xilai Li and Lei Zhu, The Hong Kong University of Science and Technology (Guangzhou)
- **License**: Apache-2.0 (aligned with upstream `Wan-AI/Wan2.2-TI2V-5B` Apache-2.0 license)
- **Release Strategy**: **Single Unified Sharded Checkpoint (`omnispec_world_v1.safetensors.index.json`)** — distributes every trained adapter, reliability gate, flagship VIS-IR readout, and Track E cross-task readout as **one unified checkpoint** (`1,388` tensors, `38,523,157` parameters, `147.1 MiB` total stored in standard 4-shard `.safetensors` format) via GitHub Release `v1.0.0`, paired with automated fetching of the frozen upstream Apache-2.0 `Wan-AI/Wan2.2-TI2V-5B` base model. Every tensor is verified bit-identical (`torch.equal`) to the locked evaluation checkpoints that produced all tables and figures in `arXiv:2612.24587`.

## 2. Unified Release Artifacts & SHA-256 Checksums (`v1.0.0`)

Download all shards + index and verify SHA-256 in one command via `bash scripts/download_weights.sh ./checkpoints`. Pass either the folder `checkpoints/omnispec_world` or `checkpoints/omnispec_world/omnispec_world_v1.safetensors.index.json` to any CLI or `omnispec_world.checkpoint` loader.

| File (GitHub Release `v1.0.0`) | Size | Contents | SHA-256 |
|---|---:|---|---|
| [`omnispec_world_v1.safetensors.index.json`](https://github.com/ixilai/OmniSpec-World/releases/download/v1.0.0/omnispec_world_v1.safetensors.index.json) | `126 KiB` | Unified tensor map (`1,388` tensors) & source provenance | `4f39f93006ab7cb0f7a27f8fa0bd859ceca77f4ce21ed1ee20eb6aff56eefa75` |
| [`omnispec_world_v1-00001-of-00004.safetensors`](https://github.com/ixilai/OmniSpec-World/releases/download/v1.0.0/omnispec_world_v1-00001-of-00004.safetensors) | `36.61 MiB` | Unified checkpoint shard `1 / 4` (`658` tensors) | `bc8ec2646bb10ae30296cca6b024ac568962a90d093f783b7f054a1ff1d4dbcf` |
| [`omnispec_world_v1-00002-of-00004.safetensors`](https://github.com/ixilai/OmniSpec-World/releases/download/v1.0.0/omnispec_world_v1-00002-of-00004.safetensors) | `36.20 MiB` | Unified checkpoint shard `2 / 4` (`512` tensors) | `416083587a4fe876218e57633cebf20bbdbb3228a70cef40406f35c72d66751c` |
| [`omnispec_world_v1-00003-of-00004.safetensors`](https://github.com/ixilai/OmniSpec-World/releases/download/v1.0.0/omnispec_world_v1-00003-of-00004.safetensors) | `36.26 MiB` | Unified checkpoint shard `3 / 4` (`120` tensors) | `3fd272711d8ecf186a31bf0cc6a7dd4ebdcc3df7fe469439e9e1126f77129088` |
| [`omnispec_world_v1-00004-of-00004.safetensors`](https://github.com/ixilai/OmniSpec-World/releases/download/v1.0.0/omnispec_world_v1-00004-of-00004.safetensors) | `38.02 MiB` | Unified checkpoint shard `4 / 4` (`98` tensors) | `00019ff1b41b46f6cb8b6375df36d5a38d22d2053d7d08072dc00da80a1d2994` |
| [`SHA256SUMS.txt`](https://github.com/ixilai/OmniSpec-World/releases/download/v1.0.0/SHA256SUMS.txt) | `551 B` | Complete digest manifest (`sha256sum -c SHA256SUMS.txt`) | — |

### Internal Namespaces inside `omnispec_world_v1`

| Internal Namespace | Tensors | Parameters | Module Role in Paper | Loader API (`omnispec_world`) |
|---|---:|---:|---|---|
| `world.*` | `256` | `22,596,256` | Stage-1 2.54B `W=6` CN-BDF LoRA + AdaLN + calibrated `bridge.coef`, `v_data`, `v_bridge` | `load_world_adapters` |
| `thermal_vae_lora.*` | `52` | `1,115,920` | Shared `Wan2.2-VAE` rank-4 causal thermal `Conv3d` encoder LoRA | `load_thermal_vae_lora` |
| `reliability_temporal.*` | `95` | `245,878` | 8-member calibrated temporal `GPUReliabilityNet` ensemble + quadratic ridge projector (video / Track D) | `load_temporal_reliability` (`strict=True`) |
| `energy_still.*` | `31` | `106,874` | Still-image 6-mechanism `SpatialSingleFrameEnergyV4` gate + `_variance` (stills / Tracks A–C) | `load_still_energy_v4` (`strict=True`) |
| `readout.*` | `701` | `9,515,461` | Sole unified VIS-IR two-stage EMA cascade (`9.484M`) + signed band readout (`0.031M`) across Tracks A–D & perception | `load_readout_weights` (`strict=True`) |
| `crosstask.*` | `253` | `4,942,768` | Appendix Track E cross-task readouts (MFF Lytro/MFFW, MEF MEFB/SICE, Medical CT/PET/SPECT-MRI) | `load_crosstask_readouts` (`strict=True`) |

### Upstream Frozen Base Backbone (Auto-Downloaded by `scripts/download_weights.sh`)

| Component | Unmerged Params | Active Inference Params | Upstream Source |
|---|---:|---:|---|
| `Wan2.2-TI2V` 20-Block Prefix (`0..19`) | `2,518,260,736` | `2,521,846,656` (LoRA folded) | Official `Wan-AI/Wan2.2-TI2V-5B` (`bf16`, Apache-2.0) |
| Shared Frozen `Wan2.2-VAE` (48-ch) | `705,804,588` | `705,804,588` | Official `Wan-AI/Wan2.2-TI2V-5B` + `thermal_vae_lora.*` |

- **Primary Unified VIS-IR System**: The five VIS-IR namespaces (`world.*`, `thermal_vae_lora.*`, `reliability_temporal.*`, `energy_still.*`, `readout.*`) form the **single frozen checkpoint** that produces all results across **Tracks A, B, C, D** and **downstream FMB / M3FD / VT-MOT perception**.
- **Track E Cross-Task Readouts**: The `crosstask.*` namespace bundles the exact locked MFF, MEF, and Medical heads evaluated in the Track E appendix tables.
- **Cryptographic Provenance**: Both `omnispec_world_v1.safetensors.index.json` and shard 1 embed `paper="arXiv:2612.24587"`, `license="Apache-2.0"`, and the full 64-character SHA-256 digest of every original locked training artifact.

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
