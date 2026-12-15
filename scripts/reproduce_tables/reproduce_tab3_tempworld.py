#!/usr/bin/env python3
"""Reproduce Table 3 (Track D TempWorld-Bench Clean, Shutter Blackout, and AGC Flicker)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from PIL import Image

from omnispec_world.degradations.corruptions import apply_agc_temporal_flicker, apply_modality_blackout
from omnispec_world.metrics.evaluators import score_video_sequence


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce Table 3: TempWorld-Bench Temporal Evaluation")
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    args = parser.parse_args(argv)

    ex = REPO_ROOT / "examples/thermal_outage"
    vi_seq = [np.asarray(Image.open(p).convert("RGB")) for p in sorted((ex / "visible").glob("*.png"))]
    ir_seq = [np.asarray(Image.open(p).convert("L")) for p in sorted((ex / "infrared").glob("*.png"))]

    bo_vi, bo_ir, avail = apply_modality_blackout(vi_seq, ir_seq, mode="ir_blackout", outage_start=2, outage_len=2)
    agc_vi, agc_ir, _ = apply_agc_temporal_flicker(vi_seq, ir_seq, modality="both", seed=27)

    clean_m = score_video_sequence(vi_seq, vi_seq, ir_seq, chunk_stride=3)
    agc_m = score_video_sequence(agc_vi, vi_seq, ir_seq, chunk_stride=3)
    print(
        f"=== Table 3 TempWorld-Bench Evaluator ({args.mode} mode) ===\n"
        f"  Clean Stream : E_warp={clean_m['e_warp']:.5f} | R_seam={clean_m['r_seam']:.4f}\n"
        f"  AGC Stream   : E_warp={agc_m['e_warp']:.5f} | R_seam={agc_m['r_seam']:.4f}\n"
        f"  IR Blackout  : availability_ir={[int(x) for x in avail[:, 1]]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
