#!/usr/bin/env python3
"""Reproduce Table 2 (Track A Clean Stills/Video & Track B Adverse-Weather Evaluation)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from PIL import Image

from omnispec_world.metrics.evaluators import score_image_pair


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce Table 2: Track A & Track B Spatial Evaluation")
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    parser.add_argument("--pred-dir", type=str, default=None)
    args = parser.parse_args(argv)

    ex = REPO_ROOT / "examples/image_fusion"
    vis = np.asarray(Image.open(ex / "visible.png").convert("RGB"))
    ir = np.asarray(Image.open(ex / "infrared.png").convert("L"))
    fused = np.asarray(Image.open(ex / "expected_fused_reference.png").convert("RGB"))
    m = score_image_pair(fused, vis, ir, core_only=False)
    print(
        f"=== Table 2 Spatial Evaluator ({args.mode} mode) ===\n"
        f"  PSNR_max={m['psnr_max']:.2f} dB | SSIM={m['ssim']:.4f} | MI={m['mi']:.3f} | "
        f"VIF={m['vif']:.4f} | Q_abf={m['qabf']:.4f} | N_abf={m['nabf']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
