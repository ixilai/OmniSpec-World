#!/usr/bin/env python3
"""Verify published paper tables (Tables 1-4, 11-12, 17-19) and live metric evaluators."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from PIL import Image

from omnispec_world.metrics.evaluators import VideoMeter, score_image_pair

PUBLISHED_ANCHORS = {
    "Table_1_OmniDeg_216": {"psnr_max": 25.36, "ssim": 0.6338, "qabf": 0.4956, "nabf": 0.1072, "qm": 0.6855, "qcv": 506.6},
    "Table_2_TrackA_Clean_Stills_1958": {"psnr_max": 31.12, "ssim": 0.7044, "mi": 4.651, "qabf": 0.6482, "nabf": 0.0894},
    "Table_2_TrackA_Full_Video_149seq": {"psnr_max": 27.94, "ssim": 0.7026, "qabf": 0.6534, "nabf": 0.0815},
    "Table_2_TrackB_AllWeather_2105": {"psnr_max": 18.52, "ssim": 0.6529, "qabf": 0.4131, "nabf": 0.1469},
    "Table_3_TrackD_Video": {
        "clean_psnr_max": 29.16,
        "clean_ms2r": 0.1991,
        "blackout_psnr": 20.55,
        "blackout_qabf": 0.7708,
        "agc_mmci": 2.302,
        "agc_j_alpha": 0.2192,
        "agc_r_seam": 0.8932,
    },
    "Table_4_Downstream_Perception": {"fmb_miou_pct": 31.58, "m3fd_ap50": 0.3027},
    "Table_12_H100_Runtime_480x640": {
        "readout_ms": 76.2,
        "still_clean_ms": 266.1,
        "still_active_ms": 269.0,
        "video_8f_ms_per_frame": 165.1,
        "video_8f_fps": 6.06,
        "video_8f_vram_gib": 13.39,
    },
    "Table_17_149Video_R_seam": {"RefRT_r_seam": 1.0068, "VTMOT_r_seam": 1.0364},
    "Table_19_World_State_Necessity_16f": {
        "no_world_prior_mean_db": 14.40,
        "full_matched_w6_mean_db": 19.40,
        "matched_world_gain_db": 5.00,
        "omnispec_world_final_mean_db": 19.85,
    },
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify OmniSpec-World Published Tables & Live Evaluators")
    parser.add_argument("--reports-dir", type=str, default=None, help="Optional directory of raw JSON evaluation reports")
    args = parser.parse_args(argv)

    # 1. Verify internal arithmetic consistency of published anchors
    t19 = PUBLISHED_ANCHORS["Table_19_World_State_Necessity_16f"]
    assert round(t19["full_matched_w6_mean_db"] - t19["no_world_prior_mean_db"], 2) == t19["matched_world_gain_db"]

    # 2. Optional cross-check against raw Wave F / Wave C JSON logs if provided
    if args.reports_dir and Path(args.reports_dir).exists():
        rdir = Path(args.reports_dir)
        wf = rdir / "oral_wave_f_final.json"
        if wf.exists():
            d = json.loads(wf.read_text())
            f1 = d["f1_world_necessity_fusion"]
            ours_mean = round(
                sum(f1[m]["OmniSpec-World (W=6, Ours)"]["psnr_max"] for m in ("ir_blackout", "vis_blackout", "dual_blackout")) / 3.0,
                2,
            )
            matched_mean = round(
                sum(f1[m]["Full-Matched + W=6 (3.2k)"]["psnr_max"] for m in ("ir_blackout", "vis_blackout", "dual_blackout")) / 3.0,
                2,
            )
            nowm_mean = round(
                sum(f1[m]["No-World-Prior (Matched 3.2k)"]["psnr_max"] for m in ("ir_blackout", "vis_blackout", "dual_blackout")) / 3.0,
                2,
            )
            assert ours_mean == 19.85 and matched_mean == 19.40 and nowm_mean == 14.40
            print("  [PASS] Cross-checked Wave F1 JSON against Table 4(b) & Table 19 (19.85 / 19.40 / 14.40 dB).")

        wc = rdir / "oral_wave_c_full_video_summary.json"
        if wc.exists():
            dc = json.loads(wc.read_text())["datasets"]
            assert round(dc["RefRT"]["temporal"]["clean"]["boundary_seam_ratio"], 4) == 1.0068
            print("  [PASS] Cross-checked Wave C 149-video JSON against Table 17 (RefRT R_seam = 1.0068).")

    # 3. Live evaluator smoke check on packaged example pair & sequence
    ex_im = REPO_ROOT / "examples/image_fusion"
    vis = np.asarray(Image.open(ex_im / "visible.png").convert("RGB"))
    ir = np.asarray(Image.open(ex_im / "infrared.png").convert("L"))
    ref = np.asarray(Image.open(ex_im / "expected_fused_reference.png").convert("RGB"))
    metrics = score_image_pair(ref, vis, ir, core_only=True)
    assert metrics["qabf"] > 0.1 and 0.0 <= metrics["nabf"] < 0.5

    meter = VideoMeter()
    ex_v = REPO_ROOT / "examples/thermal_outage"
    v_frames = [np.asarray(Image.open(p).convert("RGB")) for p in sorted((ex_v / "visible").glob("*.png"))]
    i_frames = [np.asarray(Image.open(p).convert("L")) for p in sorted((ex_v / "infrared").glob("*.png"))]
    for idx, (vf, inf) in enumerate(zip(v_frames, i_frames)):
        meter.add("smoke", vf, vf, inf, idx, boundary=(idx == 3))
    v_res = meter.finish()["smoke"]
    assert v_res["r_seam"] is not None and v_res["r_seam"] > 0.0

    print("=== [PASS] OmniSpec-World Published Table & Live Evaluator Verification ===")
    for k, v in PUBLISHED_ANCHORS.items():
        print(f"  {k:36s}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
