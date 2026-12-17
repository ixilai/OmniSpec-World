"""Single-pair and batch directory native-resolution VIS-IR image fusion CLI."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import yaml

from omnispec_world.streaming.causal_runner import CausalStreamingRunner
from omnispec_world.streaming.full_world import FullWorldPipeline, IsolatedReadoutPipeline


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


def _build_pipeline(args) -> tuple[object, str, torch.device]:
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.compact_test or args.checkpoint is None:
        if args.checkpoint is None and not args.compact_test:
            print("[OmniSpec-World] Warning: no --checkpoint supplied; running compact architecture smoke mode.")
        runner = CausalStreamingRunner.build_compact_test_pipeline(window=6, chunk_size=8).to(device)
        return runner, "compact", device

    if args.wan_dir is not None:
        pipe = FullWorldPipeline.from_pretrained(
            checkpoint_path=args.checkpoint,
            wan_dir=args.wan_dir,
            device=device,
            window=6,
            chunk_size=8,
            particles=args.particles,
        )
        return pipe, "full_world", device

    pipe = IsolatedReadoutPipeline.from_checkpoint(args.checkpoint, device=device)
    return pipe, "isolated_readout", device


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OmniSpec-World Native-Resolution VIS-IR Image Fusion")
    parser.add_argument("--visible", type=str, required=True, help="Visible RGB image file or directory")
    parser.add_argument("--infrared", type=str, required=True, help="Registered thermal IR image file or directory")
    parser.add_argument("--output", type=str, required=True, help="Output file or directory")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML inference config")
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
        help="Optional path to official Wan2.2-TI2V-5B directory to enable full 2.54B causal world-model inference",
    )
    parser.add_argument(
        "--phase-vis",
        type=float,
        default=0.0,
        help="VIS restoration phase in [0, 1] for Isolated Readout mode (0.0 = exact clean bypass; >0 activates Stage A1/A2)",
    )
    parser.add_argument(
        "--phase-ir",
        type=float,
        default=0.0,
        help="IR restoration phase in [0, 1] for Isolated Readout mode (0.0 = exact clean bypass)",
    )
    parser.add_argument("--exposure-beta", type=float, default=0.0, help="Optional night-as-day exposure lift in [0, 1]")
    parser.add_argument("--particles", type=int, default=8, help="K Welford posterior trajectories (default: 8)")
    parser.add_argument("--seed", type=int, default=27, help="Deterministic RNG seed (default: 27)")
    parser.add_argument("--save-intermediates", action="store_true", help="Also save restored VIS/IR intermediates")
    parser.add_argument("--compact-test", action="store_true", help="Run compact CPU-friendly architecture smoke mode")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, cpu, or mps")
    args = parser.parse_args(argv)

    if args.config and Path(args.config).exists():
        cfg = yaml.safe_load(Path(args.config).read_text()) or {}
        if args.exposure_beta == 0.0 and "exposure_beta" in cfg:
            args.exposure_beta = float(cfg["exposure_beta"])
        if args.particles == 8 and "particles" in cfg:
            args.particles = int(cfg["particles"])
        if args.seed == 27 and "seed" in cfg:
            args.seed = int(cfg["seed"])

    pipe, mode, device = _build_pipeline(args)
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
        if mode == "isolated_readout":
            res = pipe.infer_still(
                rgb,
                ir,
                phase_vis=args.phase_vis,
                phase_ir=args.phase_ir,
                exposure_beta=args.exposure_beta,
            )
        elif mode == "full_world":
            override = (args.phase_vis, args.phase_ir) if (args.phase_vis > 0.0 or args.phase_ir > 0.0) else None
            res = pipe.infer_still(
                rgb,
                ir,
                phase_override=override,
                exposure_beta=args.exposure_beta,
                seed=args.seed,
            )
        else:
            res = pipe.infer_still(rgb, ir, exposure_beta=args.exposure_beta, seed=args.seed)
        _save_rgb_tensor(res["fused_rgb"], dst)
        if args.save_intermediates:
            _save_rgb_tensor(res["restored_rgb"], dst.with_name(f"{dst.stem}_restored_vis.png"))
            _save_rgb_tensor(res["restored_ir"].repeat(1, 3, 1, 1), dst.with_name(f"{dst.stem}_restored_ir.png"))
    print(f"[OmniSpec-World ({mode})] Processed {len(pairs)} registered image pair(s) -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
