# Model Card: OmniSpec-World

## 1. Model Summary

- **Model Name**: `OmniSpec-World` (*World Models for Visual Fusion: Persistent Scene Estimation under Sensor Degradation*)
- **Paper**: [arXiv:2612.24587](https://arxiv.org/abs/2612.24587) ([PDF](https://arxiv.org/pdf/2612.24587))
- **Project Page**: [https://ixilai.github.io/OmniSpec-World/](https://ixilai.github.io/OmniSpec-World/)
- **Developers**: Xilai Li and Lei Zhu, The Hong Kong University of Science and Technology (Guangzhou)
- **License**: Apache-2.0 (aligned with upstream `Wan-AI/Wan2.2-TI2V-5B` Apache-2.0 license)
- **Release Strategy**: **Scheme B (Clean Proprietary Adapter & Readout Release)** — distributes ~130 MB of `OmniSpec-World` adapters, reliability estimator, and two-stage EMA readout weights alongside automated loading of the official `Wan-AI/Wan2.2-TI2V-5B` base model without redistributing multi-gigabyte third-party weights inside Git history.

## 2. Parameter Breakdown & Checkpoint Inventory

| Component | Unmerged Params | Active Inference Params | Role & Release Artifact |
|---|---:|---:|---|
| `Wan2.2-TI2V` 20-Block Prefix (`0..19`) | `2,518,260,736` | `2,521,846,656` (LoRA folded) | Official upstream `Wan-AI/Wan2.2-TI2V-5B` (`bf16`) |
| Stage-1 Rank-16 LoRA + CN-BDF AdaLN | `22,591,360` (`19.01M` LoRA + `3.59M` AdaLN) | Folded into `2.522B` DiT | `omnispec_world_w6_cnbdf_lora_3200.safetensors` |
| Shared Frozen `Wan2.2-VAE` (48-ch) | `705,804,588` | `705,804,588` | Official upstream `Wan2.2-VAE` + rank-4 thermal `Conv3d` LoRA |
| `GPUReliabilityNet` + Ridge Projector | `15,180` | `15,180` | `omnispec_reliability_v3_calibrated.safetensors` |
| Stage-2 Restoration Cascade + Band Readout | `9,515,461` (`9.484M` A1/A2 + `0.031M` Band) | `9,515,461` | `omnispec_world_readout_ema_2400.safetensors` |

- **Primary Unified VIS-IR Checkpoint**: One frozen `OmniSpec-World` checkpoint (`omnispec_world_w6_cnbdf_lora_3200` + `omnispec_world_readout_ema_2400`) produces all results across **Tracks A, B, C, D** and **downstream FMB / M3FD / VT-MOT perception**.
- **Track E Cross-Task Readouts**: Uses the same shared frozen 2.54B world encoder paired with lightweight task-conditioned readout heads (`omnispec_readout_{mff,mef,mif}.safetensors`).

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
