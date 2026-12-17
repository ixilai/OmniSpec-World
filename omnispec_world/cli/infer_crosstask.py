"""Track E Cross-Task Fusion CLI (Multi-Focus MFF, Multi-Exposure MEF, Medical CT/PET/SPECT-MRI)."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch

from omnispec_world.checkpoint import load_crosstask_readouts


def _load_image_tensor(path: Path, device: torch.device) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def _save_rgb(tensor: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.uint8(np.rint(tensor.squeeze(0).permute(1, 2, 0).detach().cpu().numpy().clip(0.0, 1.0) * 255.0))
    Image.fromarray(arr).save(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="OmniSpec-World Track E Cross-Task Fusion (MFF / MEF / Medical MIF)"
    )
    parser.add_argument("--task", type=str, required=True, choices=["mff", "mef", "mif"], help="Cross-task head")
    parser.add_argument("--img-a", type=str, required=True, help="Source image A (or MRI for mif) file or directory")
    parser.add_argument("--img-b", type=str, required=True, help="Source image B (or CT/PET/SPECT for mif) file or directory")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to unified OmniSpec-World checkpoint dir (e.g. checkpoints/omnispec_world) or index/safetensors file",
    )
    parser.add_argument("--output", type=str, required=True, help="Output fused PNG file or directory")
    parser.add_argument(
        "--color-func",
        action="store_true",
        help="Preserve functional YCbCr chromaticity (enable for PET-MRI and SPECT-MRI; omit for grayscale CT-MRI)",
    )
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, _ = load_crosstask_readouts(args.checkpoint, device=device)

    pa, pb, pout = Path(args.img_a), Path(args.img_b), Path(args.output)
    pairs: list[tuple[Path, Path, Path]] = []
    if pa.is_dir() and pb.is_dir():
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        b_map = {p.stem: p for p in sorted(pb.iterdir()) if p.suffix.lower() in exts}
        for fa in sorted(pa.iterdir()):
            if fa.suffix.lower() in exts and fa.stem in b_map:
                pairs.append((fa, b_map[fa.stem], pout / f"{fa.stem}.png"))
    else:
        dst = pout / f"{pa.stem}_{args.task}.png" if (pout.suffix == "" or pout.is_dir()) else pout
        pairs.append((pa, pb, dst))

    if not pairs:
        raise FileNotFoundError(f"No matched image pairs found under {pa} and {pb}")

    with torch.inference_mode():
        for fa, fb, dst in pairs:
            img_a = _load_image_tensor(fa, device)
            img_b = _load_image_tensor(fb, device)
            if img_a.shape[-2:] != img_b.shape[-2:]:
                raise ValueError(f"Input spatial mismatch for {fa.name}: A={tuple(img_a.shape[-2:])}, B={tuple(img_b.shape[-2:])}")
            out = model(args.task, img_a, img_b, is_color_func=args.color_func)
            _save_rgb(out["fused"], dst)
    print(f"[OmniSpec-World Track E] Fused {len(pairs)} pair(s) ({args.task.upper()}) -> {pout}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
