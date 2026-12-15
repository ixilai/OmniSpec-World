#!/usr/bin/env python3
"""Deterministic TempWorld-Bench outage and AGC flicker mask/sequence generator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from PIL import Image

from omnispec_world.degradations.corruptions import (
    apply_agc_temporal_flicker,
    apply_modality_blackout,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate TempWorld-Bench Sensor Outage or AGC Flicker Sequences")
    parser.add_argument("--input-dir", type=str, required=True, help="Directory with vis_*.png and ir_*.png")
    parser.add_argument("--output-dir", type=str, required=True, help="Destination directory")
    parser.add_argument(
        "--protocol",
        type=str,
        default="ir_blackout",
        choices=["ir_blackout", "vis_blackout", "dual_blackout", "agc_flicker"],
    )
    parser.add_argument("--outage-start", type=int, default=9)
    parser.add_argument("--outage-len", type=int, default=16)
    parser.add_argument("--seed", type=int, default=27)
    args = parser.parse_args(argv)

    in_dir = Path(args.input_dir)
    vis_files = sorted(in_dir.glob("vis_*"))
    ir_files = sorted(in_dir.glob("ir_*"))
    if not vis_files or len(vis_files) != len(ir_files):
        raise FileNotFoundError(f"Expected matched vis_* and ir_* frames in {in_dir}")

    vi_seq = [np.asarray(Image.open(p).convert("RGB")) for p in vis_files]
    ir_seq = [np.asarray(Image.open(p).convert("L")) for p in ir_files]

    if args.protocol == "agc_flicker":
        obs_vi, obs_ir, gains = apply_agc_temporal_flicker(vi_seq, ir_seq, modality="both", seed=args.seed)
        avail = np.ones((len(vi_seq), 2), dtype=np.float32)
        extra = {"agc_gains": gains.tolist()}
    else:
        obs_vi, obs_ir, avail = apply_modality_blackout(
            vi_seq,
            ir_seq,
            mode=args.protocol,
            outage_start=args.outage_start,
            outage_len=args.outage_len,
            seed=args.seed,
        )
        extra = {"outage_start": args.outage_start, "outage_len": args.outage_len}

    out_dir = Path(args.output_dir)
    (out_dir / "visible").mkdir(parents=True, exist_ok=True)
    (out_dir / "infrared").mkdir(parents=True, exist_ok=True)
    for t, (v, i) in enumerate(zip(obs_vi, obs_ir)):
        Image.fromarray(v).save(out_dir / "visible" / f"frame_{t:04d}.png")
        Image.fromarray(i).save(out_dir / "infrared" / f"frame_{t:04d}.png")

    manifest = {
        "protocol": args.protocol,
        "seed": args.seed,
        "num_frames": len(vi_seq),
        "availability_vis_ir": avail.tolist(),
        **extra,
    }
    (out_dir / "protocol_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[TempWorld-Bench] Generated {len(vi_seq)} frames ({args.protocol}) -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
