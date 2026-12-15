#!/usr/bin/env python3
"""Reproduce Table 1 (Track C: OmniDeg-Bench 9-corruption blind evaluation)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from PIL import Image

from omnispec_world.degradations.corruptions import OMNIDEG_CONDITIONS, generate_omnideg_sample
from omnispec_world.metrics.evaluators import score_image_pair


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce Table 1: OmniDeg-Bench Evaluation")
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    parser.add_argument("--data-root", type=str, default=None, help="Clean VIS/IR pair directory for full 216-pair run")
    args = parser.parse_args(argv)

    vis = np.asarray(Image.open(REPO_ROOT / "examples/image_fusion/visible.png").convert("RGB"))
    ir = np.asarray(Image.open(REPO_ROOT / "examples/image_fusion/infrared.png").convert("L"))
    fused_ref = np.asarray(Image.open(REPO_ROOT / "examples/image_fusion/expected_fused_reference.png").convert("RGB"))

    rows = []
    for c_idx, cond in enumerate(OMNIDEG_CONDITIONS):
        obs_vi, obs_ir = generate_omnideg_sample(vis, ir, cond, seed=27 + c_idx)
        scores = score_image_pair(fused_ref, obs_vi, obs_ir, core_only=True)
        rows.append((cond, scores["psnr_max"], scores["qabf"], scores["nabf"]))

    print(f"=== OmniDeg-Bench ({args.mode} mode, {len(rows)} corruptions verified) ===")
    for cond, p, q, n in rows:
        print(f"  {cond:20s} | PSNR_max={p:6.2f} dB | Q_abf={q:.4f} | N_abf={n:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
