"""Sensor blackout and AGC flicker demonstration CLI comparing W=1 vs W=6 causal memory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch

from omnispec_world.checkpoint import load_readout_weights
from omnispec_world.degradations.corruptions import apply_agc_temporal_flicker, apply_modality_blackout
from omnispec_world.streaming.causal_runner import CausalStreamingRunner
from omnispec_world.streaming.full_world import FullWorldPipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OmniSpec-World Sensor Blackout & AGC Flicker Demo")
    parser.add_argument("--sequence-dir", type=str, required=True, help="Directory with vis_*.png/jpg and ir_*.png/jpg")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory for side-by-side W=1 vs W=6 panels")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional path to unified OmniSpec-World checkpoint dir (e.g. checkpoints/omnispec_world)",
    )
    parser.add_argument(
        "--wan-dir",
        type=str,
        default=None,
        help="Optional path to official Wan2.2-TI2V-5B directory to run full 2.54B W=1 vs W=6 world rollouts",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="ir_blackout",
        choices=["ir_blackout", "vis_blackout", "dual_blackout", "agc_flicker"],
        help="Synthetic sensor fault protocol",
    )
    parser.add_argument("--outage-start", type=int, default=2, help="Start frame index of blackout")
    parser.add_argument("--outage-len", type=int, default=4, help="Duration of blackout in frames")
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    seq_dir = Path(args.sequence_dir)
    vis_files = sorted(seq_dir.glob("vis_*"))
    ir_files = sorted(seq_dir.glob("ir_*"))
    if not vis_files or len(vis_files) != len(ir_files):
        raise FileNotFoundError(f"Expected equal counts of vis_* and ir_* frames in {seq_dir}")

    vi_seq = [np.asarray(Image.open(p).convert("RGB")) for p in vis_files]
    ir_seq = [np.asarray(Image.open(p).convert("L")) for p in ir_files]

    if args.mode == "agc_flicker":
        obs_vi, obs_ir, _ = apply_agc_temporal_flicker(vi_seq, ir_seq, modality="both", seed=args.seed)
        avail_np = np.ones((len(vi_seq), 2), dtype=np.float32)
    else:
        obs_vi, obs_ir, avail_np = apply_modality_blackout(
            vi_seq, ir_seq, mode=args.mode, outage_start=args.outage_start, outage_len=args.outage_len, seed=args.seed
        )

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    vis_t = torch.stack([torch.from_numpy(v.astype(np.float32) / 255.0).permute(2, 0, 1) for v in obs_vi], dim=1).unsqueeze(0).to(device)
    ir_t = torch.stack([torch.from_numpy(i.astype(np.float32) / 255.0)[None] for i in obs_ir], dim=1).unsqueeze(0).to(device)
    av_t = torch.from_numpy(avail_np.T)[None, :, None, :, None, None].to(device)

    if args.checkpoint is not None and args.wan_dir is not None:
        pipe = FullWorldPipeline.from_pretrained(args.checkpoint, args.wan_dir, device=device, window=1, chunk_size=8)
        out_w1 = pipe.infer_video(vis_t, ir_t, available=av_t, seed=args.seed)
        pipe.world_dit.window = 6
        out_w6 = pipe.infer_video(vis_t, ir_t, available=av_t, seed=args.seed)
        engine = "full_world_2p54b"
    else:
        runner_w1 = CausalStreamingRunner.build_compact_test_pipeline(window=1, chunk_size=8).to(device)
        runner_w6 = CausalStreamingRunner.build_compact_test_pipeline(window=6, chunk_size=8).to(device)
        runner_w6.load_state_dict(runner_w1.state_dict())
        if args.checkpoint is not None:
            ro, _ = load_readout_weights(args.checkpoint, device=device)
            runner_w1.readout = ro
            runner_w6.readout = ro
            engine = "compact_world_with_real_readout"
        else:
            engine = "compact_smoke"
        out_w1 = runner_w1.infer_video(vis_t, ir_t, available=av_t, seed=args.seed)
        out_w6 = runner_w6.infer_video(vis_t, ir_t, available=av_t, seed=args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for t in range(len(vi_seq)):
        f1 = np.uint8(np.rint(out_w1["fused_rgb"][0, :, t].permute(1, 2, 0).cpu().numpy().clip(0.0, 1.0) * 255.0))
        f6 = np.uint8(np.rint(out_w6["fused_rgb"][0, :, t].permute(1, 2, 0).cpu().numpy().clip(0.0, 1.0) * 255.0))
        ir_rgb = np.repeat(obs_ir[t][..., None], 3, axis=2)
        gt_ir_rgb = np.repeat(ir_seq[t][..., None], 3, axis=2)
        strip = np.concatenate([obs_vi[t], ir_rgb, f1, f6, gt_ir_rgb], axis=1)
        Image.fromarray(strip).save(out_dir / f"panel_t{t:03d}.png")

    summary = {
        "mode": args.mode,
        "engine": engine,
        "frames": len(vi_seq),
        "outage_start": args.outage_start,
        "outage_len": args.outage_len,
        "note": "Predicted/imagined structures during sensor blackouts are visual scene estimates rather than calibrated radiometric temperature measurements.",
        "columns": ["Observed_VIS", "Observed_IR", "Fused_W1", "Fused_W6", "GroundTruth_IR"],
    }
    (out_dir / "outage_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[OmniSpec-World ({engine})] Saved {len(vi_seq)} side-by-side outage panels -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
