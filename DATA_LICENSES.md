# Dataset Provenance, Split Isolation, and Licensing (`DATA_LICENSES.md`)

`OmniSpec-World` **does not redistribute third-party raw images, videos, or restricted annotations**. Users should obtain each benchmark directly from its official release under the original authors' license terms and use `benchmark/splits_manifest.json` + `benchmark/outage_generator.py` to reproduce all training, calibration, and evaluation splits bit-identically.

## Summary of Datasets Covered

| Dataset | Modality / Task | Official Split Used in Paper | Redistribution Policy & Source |
|---|---|---|---|
| **MSRS** | VIS-IR Clean Stills | `1,083` Train / `361` Test | Official release (Tang et al., *Information Fusion* 2022); academic research terms |
| **LLVIP** | VIS-IR Night Stills | `12,025` Train / `500` Test | Official release (Jia et al., *ICCVW* 2021); academic research terms |
| **M3FD** | VIS-IR Stills & Detection | `3,550` Train / `650` Test (`200x4` degraded YOLOX) | Official archive split (Liu et al., *CVPR* 2022); academic research terms |
| **RoadScene** | VIS-IR Driving Stills | `221` Held-Out Test | Official release (Xu et al., *AAAI* 2020); zero training exposure |
| **TNO** | VIS-IR Tactical Stills | `226` Held-Out Test | Official TNO Image Fusion Dataset; zero training exposure |
| **FMB** | VIS-IR Semantic Seg. | `280 x 5` Degraded Test | Official release (Liu et al., *CVPR* 2023); frozen Cityscapes SegFormer-B0 |
| **AWMM-100K** | All-Weather VIS-IR | `Scene_A/Train` (pHash-audited); `1,721` unseen + `132` compound Test | Official release (`https://ixilai.github.io/AWMM-100K/`); `5,170` alias rows quarantined |
| **HDO** | Field VIS-IR Stills & Video | `252` Stills + `21` Held-Out Videos | Official aligned field release; `5,498` alias rows quarantined |
| **M3SVD** | VIS-IR Video | `102` Train / `54` Dev / `6` Test (`56` quarantined) | Official release (Tang et al., 2026); date-isolated split |
| **VT-MOT** | VIS-IR Video & Tracking | `80` Train / `118` Test (`82,660` frames; `9` quarantined) | Official release (Zhu et al., 2024); CRC-verified full sequences |
| **RefRT** | VIS-IR Video | `43` Train / `31` Test (`48,815` frames; `6` quarantined) | Official release (Yu et al., 2026); alias pair `2boys`/`couple` excluded |
| **Lytro & MFFW** | Multi-Focus (Track E) | `20` Lytro + `13` MFFW Held-Out Test | Official releases; zero-shot evaluation from synthetic natural RGB readout training |
| **MEFB** | Multi-Exposure (Track E) | `100` Held-Out Test | Official MEFB benchmark (Zhang, *Information Fusion* 2021); zero-shot evaluation |
| **Harvard Brain** | CT/PET/SPECT-MRI (Track E) | Official Train / `72` Test (`24` per task) | Harvard Whole Brain Atlas academic benchmark; deduplicated train/test split |

## Synthetic Benchmarks (`OmniDeg-Bench` & `TempWorld-Bench`)

- **`OmniDeg-Bench` (Track C, 216 conditions)**: Generated deterministically from `24` held-out clean test pairs (`12` LLVIP + `12` M3FD) across `9` physical corruptions via `omnispec_world/degradations/corruptions.py`.
- **`TempWorld-Bench` (Track D)**: Generated deterministically via `benchmark/outage_generator.py` over held-out M3SVD, HDO, RefRT, and VT-MOT test clips without double-counting in the `176`-sequence Held-Out Total (`Table 5`).
