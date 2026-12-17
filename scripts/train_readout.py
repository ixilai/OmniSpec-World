#!/usr/bin/env python3
"""Stage-2 Training Script: Modality-Asymmetric Zero-Phase Cascade & Signed Band Readout (EMA).

Reproduces the Stage-2 readout optimization specified in ``configs/readout_omnispec.yaml``:
  - Dual-LR AdamW (``lr_restoration=2.5e-5`` for Stage A1/A2, ``lr_readout=2.2e-4`` for Stage B
    ``fuse_head`` + ``petrovic_head`` / ``petrovic_gain``) with 150-step linear warmup + cosine decay.
  - EMA shadow model (``0.992 -> 0.998``) exported directly to safe ``.safetensors`` format.
  - Exact Stage-A restoration anchor + Stage-B Petrovic vector-orientation, 2-scale dominant
    band-pass transfer, and zero-overshoot loss preventing synthetic edge halos (``N_abf``).

Examples:
  # Fast CPU smoke training & safetensors export (2 steps):
  python scripts/train_readout.py --compact-smoke --steps 2 --output-dir outputs/smoke_readout

  # Train on registered VIS/IR directories with on-the-fly OmniDeg physical corruptions:
  python scripts/train_readout.py \
      --config configs/readout_omnispec.yaml \
      --visible-dir data/train/visible \
      --infrared-dir data/train/infrared \
      --init-checkpoint checkpoints/omnispec_world \
      --output-dir outputs/stage2_readout
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import math
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
import yaml
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from omnispec_world.checkpoint import load_readout_weights
from omnispec_world.degradations.corruptions import OMNIDEG_CONDITIONS, generate_omnideg_sample
from omnispec_world.models.readout import (
    OmniSpecWorldReadout,
    box_filter,
    build_readout_context,
    build_readout_features,
    gaussian_blur_5x5,
    rgb_to_y,
)


def _sobel_xy_mag(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    kx = y.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
    ky = y.new_tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]]).view(1, 1, 3, 3)
    mode = "reflect" if min(y.shape[-2:]) > 1 else "replicate"
    yp = F.pad(y, (1, 1, 1, 1), mode=mode)
    gx = F.conv2d(yp, kx)
    gy = F.conv2d(yp, ky)
    return gx, gy, torch.sqrt(gx * gx + gy * gy + 1e-8)


def _diff_ssim(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    mu_x = box_filter(x, 3)
    mu_y = box_filter(y, 3)
    vx = (box_filter(x * x, 3) - mu_x.square()).clamp_min(0.0)
    vy = (box_filter(y * y, 3) - mu_y.square()).clamp_min(0.0)
    cov = box_filter(x * y, 3) - mu_x * mu_y
    num = (2.0 * mu_x * mu_y + 1e-4) * (2.0 * cov + 9e-4)
    den = (mu_x.square() + mu_y.square() + 1e-4) * (vx + vy + 9e-4)
    return (num / den).mean()


def compute_stage_b_losses(
    fused_y: torch.Tensor,
    tgt_y: torch.Tensor,
    tgt_ir: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact Petrovic vector-orientation + 2-scale band-pass + zero-overshoot Stage-B loss."""
    gxf, gyf, gf = _sobel_xy_mag(fused_y)
    gxv, gyv, gv = _sobel_xy_mag(tgt_y)
    gxi, gyi, gi = _sobel_xy_mag(tgt_ir)

    w_v = torch.sigmoid(14.0 * (gv - gi) / (gv + gi + 1e-4))
    gx_dom = w_v * gxv + (1.0 - w_v) * gxi
    gy_dom = w_v * gyv + (1.0 - w_v) * gyi
    g_dom = torch.maximum(gv, gi)

    l_vec = (gxf - gx_dom).abs().mean() + (gyf - gy_dom).abs().mean()
    l_mag = (gf - g_dom).abs().mean()
    l_over = F.relu(gf - g_dom - 0.005).mean()

    b1_f, b1_v, b1_i = gaussian_blur_5x5(fused_y), gaussian_blur_5x5(tgt_y), gaussian_blur_5x5(tgt_ir)
    b2_f = gaussian_blur_5x5(gaussian_blur_5x5(b1_f))
    b2_v = gaussian_blur_5x5(gaussian_blur_5x5(b1_v))
    b2_i = gaussian_blur_5x5(gaussian_blur_5x5(b1_i))
    hp1_f, hp1_v, hp1_i = fused_y - b1_f, tgt_y - b1_v, tgt_ir - b1_i
    hp2_f, hp2_v, hp2_i = b1_f - b2_f, b1_v - b2_v, b1_i - b2_i

    sv = (box_filter(tgt_y * tgt_y, 3) - box_filter(tgt_y, 3).square()).clamp_min(1e-8).sqrt()
    si = (box_filter(tgt_ir * tgt_ir, 3) - box_filter(tgt_ir, 3).square()).clamp_min(1e-8).sqrt()
    w2_v = torch.sigmoid(10.0 * (sv - si) / (sv + si + 1e-4))
    hp1_dom = w_v * hp1_v + (1.0 - w_v) * hp1_i
    hp2_dom = w2_v * hp2_v + (1.0 - w2_v) * hp2_i
    l_band = 1.2 * (hp1_f - hp1_dom).abs().mean() + 0.9 * (hp2_f - hp2_dom).abs().mean()

    target_max = torch.maximum(tgt_y, tgt_ir)
    loss_b = (
        1.65 * F.l1_loss(fused_y, target_max)
        + 5.50 * F.mse_loss(fused_y, target_max)
        + 0.90 * (1.0 - _diff_ssim(fused_y, target_max))
        + 0.45 * (1.0 - 0.5 * (_diff_ssim(fused_y, tgt_y) + _diff_ssim(fused_y, tgt_ir)))
        + 3.20 * l_vec
        + 2.40 * l_mag
        + 4.50 * l_band
        + 3.80 * l_over
    )
    return loss_b, {
        "l_vec": float(l_vec.detach()),
        "l_band": float(l_band.detach()),
        "l_over": float(l_over.detach()),
    }


def _load_pairs(vis_dir: Path, ir_dir: Path) -> list[tuple[Path, Path]]:
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    ir_map = {p.stem: p for p in sorted(ir_dir.iterdir()) if p.suffix.lower() in exts}
    return [(vp, ir_map[vp.stem]) for vp in sorted(vis_dir.iterdir()) if vp.suffix.lower() in exts and vp.stem in ir_map]


def _make_training_batch(
    pairs: list[tuple[Path, Path]],
    batch_size: int,
    crop: int,
    rng: np.random.Generator,
    device: torch.device,
):
    obs_vi_l, obs_ir_l, tgt_vi_l, tgt_ir_l, ph_l = [], [], [], [], []
    for _ in range(batch_size):
        if pairs:
            vp, ip = pairs[int(rng.integers(0, len(pairs)))]
            v_u8 = np.asarray(Image.open(vp).convert("RGB"))
            i_u8 = np.asarray(Image.open(ip).convert("L"))
            h, w = v_u8.shape[:2]
            if h >= crop and w >= crop:
                y0 = int(rng.integers(0, h - crop + 1))
                x0 = int(rng.integers(0, w - crop + 1))
                v_u8 = v_u8[y0 : y0 + crop, x0 : x0 + crop]
                i_u8 = i_u8[y0 : y0 + crop, x0 : x0 + crop]
            else:
                v_u8 = np.asarray(Image.fromarray(v_u8).resize((crop, crop)))
                i_u8 = np.asarray(Image.fromarray(i_u8).resize((crop, crop)))
        else:
            v_u8 = rng.integers(0, 256, size=(crop, crop, 3), dtype=np.uint8)
            i_u8 = rng.integers(0, 256, size=(crop, crop), dtype=np.uint8)

        if rng.random() < 0.70:
            cond = str(OMNIDEG_CONDITIONS[int(rng.integers(0, len(OMNIDEG_CONDITIONS)))])
            dv_u8, di_u8 = generate_omnideg_sample(v_u8, i_u8, cond, seed=int(rng.integers(0, 2**31 - 1)))
            ph = np.zeros((2, crop, crop), dtype=np.float32)
            if cond in ("vis_noise", "vis_ir_noise", "extreme_low_light", "overexposure_glare", "sandstorm", "lens_raindrop"):
                ph[0] = 0.75
            if cond in ("ir_noise", "ir_stripe", "ir_low_contrast", "vis_ir_noise"):
                ph[1] = 0.75
        else:
            dv_u8, di_u8 = v_u8, i_u8
            ph = np.zeros((2, crop, crop), dtype=np.float32)

        obs_vi_l.append(torch.from_numpy(dv_u8.astype(np.float32) / 255.0).permute(2, 0, 1))
        obs_ir_l.append(torch.from_numpy(di_u8.astype(np.float32) / 255.0)[None])
        tgt_vi_l.append(torch.from_numpy(v_u8.astype(np.float32) / 255.0).permute(2, 0, 1))
        tgt_ir_l.append(torch.from_numpy(i_u8.astype(np.float32) / 255.0)[None])
        ph_l.append(torch.from_numpy(ph))

    return (
        torch.stack(obs_vi_l).to(device),
        torch.stack(obs_ir_l).to(device),
        torch.stack(tgt_vi_l).to(device),
        torch.stack(tgt_ir_l).to(device),
        torch.stack(ph_l).to(device),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage-2 OmniSpec-World Readout EMA Trainer")
    parser.add_argument("--config", type=str, default="configs/readout_omnispec.yaml")
    parser.add_argument("--visible-dir", type=str, default=None, help="Directory of clean training RGB images")
    parser.add_argument("--infrared-dir", type=str, default=None, help="Directory of clean training LWIR images")
    parser.add_argument("--init-checkpoint", type=str, default=None, help="Optional warm-start checkpoint")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for EMA readout weights")
    parser.add_argument("--steps", type=int, default=None, help="Override total training updates")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--crop", type=int, default=256)
    parser.add_argument("--seed", type=int, default=202605)
    parser.add_argument("--compact-smoke", action="store_true", help="Run compact CPU smoke training (2 steps)")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text()) if Path(args.config).exists() else {}
    opt_cfg = cfg.get("optimization", {})

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    if args.compact_smoke:
        model = OmniSpecWorldReadout(widths=(16, 32, 48, 64), depths=(1, 1, 1, 1)).to(device)
        total_steps = args.steps or 2
        batch_size = args.batch_size or 2
        crop = min(args.crop, 64)
        pairs: list[tuple[Path, Path]] = []
    else:
        if args.init_checkpoint is not None:
            model, _ = load_readout_weights(args.init_checkpoint, device=device)
        else:
            model = OmniSpecWorldReadout().to(device)
        total_steps = args.steps or int(opt_cfg.get("updates", 2400))
        batch_size = args.batch_size or int(opt_cfg.get("batch_size", 32))
        crop = args.crop
        if not args.visible_dir or not args.infrared_dir:
            raise ValueError("Provide --visible-dir and --infrared-dir, or use --compact-smoke for CPU testing.")
        pairs = _load_pairs(Path(args.visible_dir), Path(args.infrared_dir))
        if not pairs:
            raise FileNotFoundError(f"No matched pairs found in {args.visible_dir} and {args.infrared_dir}")

    ema = deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    stage_a_params, stage_b_params = [], []
    for n, p in model.named_parameters():
        if n.startswith(("fuse_head.", "petrovic_")):
            stage_b_params.append(p)
        else:
            stage_a_params.append(p)

    lr_a = float(opt_cfg.get("lr_restoration", 2.5e-5))
    lr_b = float(opt_cfg.get("lr_readout", 2.2e-4))
    wd = float(opt_cfg.get("weight_decay", 1e-4))
    warmup = int(opt_cfg.get("warmup_steps", 150))
    ema_lo, ema_hi = opt_cfg.get("ema_decay", [0.992, 0.998])

    opt = torch.optim.AdamW(
        [
            {"params": stage_a_params, "lr": lr_a, "weight_decay": wd},
            {"params": stage_b_params, "lr": lr_b, "weight_decay": wd},
        ]
    )

    def lr_lambda(s: int) -> float:
        if s < warmup:
            return 0.15 + 0.85 * float(s + 1) / max(1, warmup)
        prog = min(1.0, (s - warmup) / max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    model.train()

    for step in range(1, total_steps + 1):
        obs_vi, obs_ir, tgt_vi, tgt_ir, phase = _make_training_batch(pairs, batch_size, crop, rng, device)
        tgt_y = rgb_to_y(tgt_vi)
        # Approximate clean-prior world guidance with lightly smoothed target during standalone readout training
        world_vi = gaussian_blur_5x5(tgt_vi)
        world_ir = gaussian_blur_5x5(tgt_ir)
        feats = build_readout_features(obs_vi, obs_ir, world_vi, world_ir, phase)
        ctx = build_readout_context(obs_vi, obs_ir, world_vi, phase)

        opt.zero_grad(set_to_none=True)
        fused_y, _, _, r1_rgb, r1_ir, r2_rgb, r2_ir = model(feats, ctx)

        loss_a = (
            0.75 * (F.l1_loss(r1_rgb, tgt_vi) + 1.8 * F.l1_loss(r1_ir, tgt_ir))
            + (F.l1_loss(r2_rgb, tgt_vi) + 3.8 * F.l1_loss(r2_ir, tgt_ir))
        )
        loss_b, stats = compute_stage_b_losses(fused_y, tgt_y, tgt_ir)
        loss = loss_a + loss_b
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        decay = float(ema_lo) + (float(ema_hi) - float(ema_lo)) * min(1.0, step / max(1, total_steps))
        with torch.no_grad():
            for ep, mp in zip(ema.parameters(), model.parameters()):
                ep.mul_(decay).add_(mp, alpha=1.0 - decay)

        if step == 1 or step == total_steps or step % 50 == 0:
            print(
                f"[Stage-2 Readout EMA] step={step}/{total_steps} loss={float(loss):.4f} "
                f"(A={float(loss_a):.4f}, B={float(loss_b):.4f}, band={stats['l_band']:.4f}, over={stats['l_over']:.4f})"
            )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"readout_ema_step_{total_steps:06d}.safetensors"
    save_file(
        {k: v.detach().cpu().contiguous().clone() for k, v in ema.state_dict().items()},
        str(out_file),
        metadata={
            "model": "OmniSpec-World Stage-2 Unified VIS-IR EMA Readout",
            "paper": "arXiv:2612.24587",
            "license": "Apache-2.0",
            "steps": str(total_steps),
        },
    )
    print(f"[Stage-2 Readout EMA] Saved EMA checkpoint -> {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
