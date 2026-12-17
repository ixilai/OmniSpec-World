"""8-frame causal chunk streaming VIS-IR video fusion CLI."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch

from omnispec_world.checkpoint import load_readout_weights
from omnispec_world.streaming.causal_runner import CausalStreamingRunner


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
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to released readout safetensors checkpoint")
    parser.add_argument("--compact-test", action="store_true", help="Use compact architecture mode for CPU smoke tests")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    runner = CausalStreamingRunner.build_compact_test_pipeline(
        window=args.window, chunk_size=args.chunk_size
    ).to(device)
    if args.checkpoint is not None and not args.compact_test:
        readout, _ = load_readout_weights(args.checkpoint, device=device)
        runner.readout = readout
    vis_seq, ir_seq, stems = _load_frame_sequence(Path(args.visible_dir), Path(args.infrared_dir), device)
    out = runner.infer_video(vis_seq, ir_seq)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fused = out["fused_rgb"].squeeze(0)  # [3, T, H, W]
    for t_idx, stem in enumerate(stems):
        arr = np.uint8(np.rint(fused[:, t_idx].permute(1, 2, 0).detach().cpu().numpy().clip(0.0, 1.0) * 255.0))
        Image.fromarray(arr).save(out_dir / f"{stem}_fused.png")
    print(
        f"[OmniSpec-World] Streamed {len(stems)} frames in {args.chunk_size}-frame causal chunks "
        f"(rolling KV window W={args.window}) -> {out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
