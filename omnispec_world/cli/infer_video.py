"""8-frame causal chunk streaming VIS-IR video fusion CLI."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch

from omnispec_world.streaming.causal_runner import CausalStreamingRunner
from omnispec_world.streaming.full_world import FullWorldPipeline, IsolatedReadoutPipeline


def _load_frame_sequence(vis_dir: Path, ir_dir: Path, device: torch.device):
    exts = {".png", ".jpg", ".jpeg"}
    vis_files = [p for p in sorted(vis_dir.iterdir()) if p.suffix.lower() in exts]
    ir_map = {p.stem: p for p in sorted(ir_dir.iterdir()) if p.suffix.lower() in exts}
    matched = [(vp, ir_map[vp.stem]) for vp in vis_files if vp.stem in ir_map]
    if not matched:
        raise FileNotFoundError(f"No matched frame stems found in {vis_dir} and {ir_dir}")

    vis_list, ir_list, stems = [], [], []
    hw = None
    for vp, ip in matched:
        v_im = Image.open(vp).convert("RGB")
        i_im = Image.open(ip).convert("L")
        if hw is None:
            hw = (v_im.height, v_im.width)
        if (i_im.height, i_im.width) != hw:
            i_im = i_im.resize((hw[1], hw[0]), Image.Resampling.BILINEAR)
        vis_list.append(torch.from_numpy(np.asarray(v_im, dtype=np.float32) / 255.0).permute(2, 0, 1))
        ir_list.append(torch.from_numpy(np.asarray(i_im, dtype=np.float32) / 255.0)[None, :, :])
        stems.append(vp.stem)
    vis_seq = torch.stack(vis_list, dim=1).unsqueeze(0).to(device)
    ir_seq = torch.stack(ir_list, dim=1).unsqueeze(0).to(device)
    return vis_seq, ir_seq, stems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OmniSpec-World 8-Frame Causal Streaming Video Fusion")
    parser.add_argument("--visible-dir", type=str, required=True, help="Directory of visible RGB frames")
    parser.add_argument("--infrared-dir", type=str, required=True, help="Directory of registered thermal IR frames")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for fused frames")
    parser.add_argument("--chunk-size", type=int, default=8, help="Causal temporal chunk size (default: 8)")
    parser.add_argument("--window", type=int, default=6, help="Rolling clean-endpoint KV memory window W (default: 6)")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to unified OmniSpec-World checkpoint dir (e.g. checkpoints/omnispec_world) or index/safetensors file",
    )
    parser.add_argument(
        "--wan-dir",
        type=str,
        default=None,
        help="Optional path to official Wan2.2-TI2V-5B directory to enable full 2.54B W=6 causal video world model",
    )
    parser.add_argument("--phase-vis", type=float, default=0.0, help="VIS phase in [0, 1] for isolated readout mode")
    parser.add_argument("--phase-ir", type=float, default=0.0, help="IR phase in [0, 1] for isolated readout mode")
    parser.add_argument("--exposure-beta", type=float, default=0.0, help="Optional night-as-day exposure lift in [0, 1]")
    parser.add_argument("--particles", type=int, default=8, help="K Welford posterior trajectories (default: 8)")
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--compact-test", action="store_true", help="Use compact architecture mode for CPU smoke tests")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    vis_seq, ir_seq, stems = _load_frame_sequence(Path(args.visible_dir), Path(args.infrared_dir), device)

    if args.compact_test or args.checkpoint is None:
        if args.checkpoint is None and not args.compact_test:
            print("[OmniSpec-World] Warning: no --checkpoint supplied; running compact architecture smoke mode.")
        runner = CausalStreamingRunner.build_compact_test_pipeline(
            window=args.window, chunk_size=args.chunk_size
        ).to(device)
        out = runner.infer_video(vis_seq, ir_seq, exposure_beta=args.exposure_beta, seed=args.seed)
        mode = "compact"
    elif args.wan_dir is not None:
        pipe = FullWorldPipeline.from_pretrained(
            checkpoint_path=args.checkpoint,
            wan_dir=args.wan_dir,
            device=device,
            window=args.window,
            chunk_size=args.chunk_size,
            particles=args.particles,
        )
        override = (args.phase_vis, args.phase_ir) if (args.phase_vis > 0.0 or args.phase_ir > 0.0) else None
        out = pipe.infer_video(
            vis_seq, ir_seq, phase_override=override, exposure_beta=args.exposure_beta, seed=args.seed
        )
        mode = "full_world"
    else:
        pipe = IsolatedReadoutPipeline.from_checkpoint(args.checkpoint, device=device)
        out = pipe.infer_video(
            vis_seq, ir_seq, phase_vis=args.phase_vis, phase_ir=args.phase_ir, exposure_beta=args.exposure_beta
        )
        mode = "isolated_readout"

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fused = out["fused_rgb"].squeeze(0)  # [3, T, H, W]
    for t_idx, stem in enumerate(stems):
        arr = np.uint8(np.rint(fused[:, t_idx].permute(1, 2, 0).detach().cpu().numpy().clip(0.0, 1.0) * 255.0))
        Image.fromarray(arr).save(out_dir / f"{stem}_fused.png")
    print(
        f"[OmniSpec-World ({mode})] Streamed {len(stems)} frames in {args.chunk_size}-frame causal chunks "
        f"(rolling KV window W={args.window}) -> {out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
