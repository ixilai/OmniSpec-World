"""Single-pair and batch directory native-resolution VIS-IR image fusion CLI."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import yaml

from omnispec_world.models.readout import OmniSpecWorldReadout
from omnispec_world.streaming.causal_runner import CausalStreamingRunner


def _load_rgb_tensor(path: Path, device: torch.device) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def _load_ir_tensor(path: Path, target_hw: tuple[int, int], device: torch.device) -> torch.Tensor:
    im = Image.open(path).convert("L")
    if (im.height, im.width) != target_hw:
        raise ValueError(
            f"Registered VIS/IR inputs must share identical spatial dimensions; got VIS={target_hw}, IR={(im.height, im.width)}"
        )
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None, None, :, :].to(device)


def _save_rgb_tensor(t: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.uint8(np.rint(t.squeeze(0).permute(1, 2, 0).detach().cpu().numpy().clip(0.0, 1.0) * 255.0))
    Image.fromarray(arr).save(path)


def _build_runner(args) -> tuple[CausalStreamingRunner, torch.device]:
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.compact_test or args.checkpoint is None:
        runner = CausalStreamingRunner.build_compact_test_pipeline(window=6, chunk_size=8).to(device)
        if args.checkpoint is not None and Path(args.checkpoint).exists():
            state = torch.load(args.checkpoint, map_location=device)
            runner.readout.load_state_dict(state, strict=False)
        return runner, device

    ckpt = torch.load(args.checkpoint, map_location=device)
    readout = OmniSpecWorldReadout().to(device).eval()
    readout.load_state_dict(ckpt["readout"] if "readout" in ckpt else ckpt, strict=False)
    runner = CausalStreamingRunner.build_compact_test_pipeline(window=6, chunk_size=8).to(device)
    runner.readout = readout
    return runner, device


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OmniSpec-World Native-Resolution VIS-IR Image Fusion")
    parser.add_argument("--visible", type=str, required=True, help="Visible RGB image file or directory")
    parser.add_argument("--infrared", type=str, required=True, help="Registered thermal IR image file or directory")
    parser.add_argument("--output", type=str, required=True, help="Output file or directory")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML inference config")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to OmniSpec-World readout checkpoint")
    parser.add_argument("--exposure-beta", type=float, default=0.0, help="Optional night-as-day exposure lift in [0, 1]")
    parser.add_argument("--save-intermediates", action="store_true", help="Also save restored VIS/IR and phase map")
    parser.add_argument("--compact-test", action="store_true", help="Run compact CPU-friendly architecture smoke mode")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, cpu, or mps")
    args = parser.parse_args(argv)

    if args.config and Path(args.config).exists():
        cfg = yaml.safe_load(Path(args.config).read_text()) or {}
        if args.exposure_beta == 0.0 and "exposure_beta" in cfg:
            args.exposure_beta = float(cfg["exposure_beta"])

    runner, device = _build_runner(args)
    vis_p, ir_p, out_p = Path(args.visible), Path(args.infrared), Path(args.output)

    pairs: list[tuple[Path, Path, Path]] = []
    if vis_p.is_dir() and ir_p.is_dir():
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        ir_by_stem = {p.stem: p for p in sorted(ir_p.iterdir()) if p.suffix.lower() in exts}
        for vp in sorted(vis_p.iterdir()):
            if vp.suffix.lower() in exts and vp.stem in ir_by_stem:
                pairs.append((vp, ir_by_stem[vp.stem], out_p / f"{vp.stem}.png"))
    else:
        dst = out_p / f"{vis_p.stem}_fused.png" if (out_p.suffix == "" or out_p.is_dir()) else out_p
        pairs.append((vis_p, ir_p, dst))

    if not pairs:
        raise FileNotFoundError(f"No matched registered VIS/IR pairs found under {vis_p} and {ir_p}")

    for vp, ip, dst in pairs:
        rgb = _load_rgb_tensor(vp, device)
        ir = _load_ir_tensor(ip, (rgb.shape[-2], rgb.shape[-1]), device)
        res = runner.infer_still(rgb, ir, exposure_beta=args.exposure_beta)
        _save_rgb_tensor(res["fused_rgb"], dst)
        if args.save_intermediates:
            _save_rgb_tensor(res["restored_rgb"], dst.with_name(f"{dst.stem}_restored_vis.png"))
            _save_rgb_tensor(res["restored_ir"].repeat(1, 3, 1, 1), dst.with_name(f"{dst.stem}_restored_ir.png"))
    print(f"[OmniSpec-World] Processed {len(pairs)} registered image pair(s) -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
