#!/usr/bin/env python3
"""Stage-1 Training Script: 3D Block-Causal World DiT Rank-16 LoRA + CN-BDF Adaptation.

Reproduces the Stage-1 world-model training loop specified in ``configs/world_2p54b_w6.yaml``:
  - Adapts blocks ``0..19`` of frozen ``Wan2.2-TI2V-5B`` with rank-16 ``q,k,v,o``/FFN LoRA +
    CN-BDF AdaLN conditioning (``22,591,360`` trainable parameters; ``2.541B`` unmerged).
  - Trains with random multi-frame modality blackout masks (``a_t^m in {0, 1}``), per-block
    corruption energies ``delta_t^m``, and rolling ``W=6`` clean-endpoint KV feedback.
  - Saves trainable adapter + calibrated bridge/variance weights cleanly in ``.safetensors`` format.

Examples:
  # Fast CPU architecture & training-loop smoke test (2 steps):
  python scripts/train_world_lora.py --compact-smoke --steps 2 --output-dir outputs/smoke_world

  # Full Stage-1 adaptation from Wan2.2-TI2V-5B over pre-cached latent sequences (.pt):
  python scripts/train_world_lora.py \
      --config configs/world_2p54b_w6.yaml \
      --wan-dir checkpoints/Wan2.2-TI2V-5B \
      --latent-dir data/cached_latents \
      --output-dir outputs/stage1_world_w6
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import yaml
import torch
from torch.nn import functional as F
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from omnispec_world.models.world_dit import CausalWorldDiT


def _trainable_state_dict(model: CausalWorldDiT) -> dict[str, torch.Tensor]:
    """Extract only trainable Stage-1 parameters plus calibrated bridge/variance buffers."""
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    buffers = {"bridge.coef", "v_data", "v_bridge"}
    return {
        k: v.detach().cpu().contiguous().clone()
        for k, v in model.state_dict().items()
        if k in trainable or k in buffers
    }


def _sample_batch(
    latent_files: list[Path],
    batch_size: int,
    channels: int,
    seq_len: int,
    hw: tuple[int, int],
    device: torch.device,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if latent_files:
        idx = torch.randint(0, len(latent_files), (batch_size,), generator=gen).tolist()
        raws, truths, deltas, egos = [], [], [], []
        for i in idx:
            st = torch.load(latent_files[i], map_location="cpu", weights_only=True)
            t = min(seq_len, st["raw"].shape[2])
            raws.append(st["raw"][:, :, :t].float())
            truths.append(st["truth"][:, :, :t].float())
            deltas.append(st["delta"][:, :, :t].float())
            egos.append(st["ego"][:t].float())
        z_obs = torch.stack(raws, dim=0).to(device)
        z_clean = torch.stack(truths, dim=0).to(device)
        delta = torch.stack(deltas, dim=0).to(device)
        ego = torch.stack(egos, dim=0).to(device)
    else:
        h, w = hw
        z_clean = torch.randn((batch_size, 2, channels, seq_len, h, w), device=device, generator=gen) * 0.5
        delta = torch.rand((batch_size, 2, 1, seq_len, 1, 1), device=device, generator=gen) * 0.6
        # Clean dead-zone samples on half the batch
        clean_mask = torch.rand((batch_size, 2, 1, seq_len, 1, 1), device=device, generator=gen) < 0.35
        delta = torch.where(clean_mask, torch.zeros_like(delta), delta)
        z_obs = z_clean + delta.sqrt() * torch.randn(z_clean.shape, device=device, generator=gen) * 0.2
        ego = torch.randn((batch_size, seq_len, 4), device=device, generator=gen) * 0.05

    # Stochastic CN-BDF diffusion schedule + modality blackout dropout after warmup frame t=0
    b, _, _, t_len, _, _ = z_clean.shape
    schedule = torch.rand((b, 2, 1, t_len, 1, 1), device=device, generator=gen).pow(1.5) * 0.9
    available = torch.ones((b, 2, 1, t_len, 1, 1), device=device)
    if t_len > 1:
        drop = torch.rand((b, 2, 1, t_len - 1, 1, 1), device=device, generator=gen) < 0.25
        available[:, :, :, 1:] = (~drop).float()
    return z_obs, z_clean, delta, schedule, available, ego


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage-1 OmniSpec-World 3D Causal LoRA + CN-BDF Trainer")
    parser.add_argument("--config", type=str, default="configs/world_2p54b_w6.yaml")
    parser.add_argument("--wan-dir", type=str, default=None, help="Path to official Wan2.2-TI2V-5B directory")
    parser.add_argument("--latent-dir", type=str, default=None, help="Directory of pre-cached .pt latent sequences")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for trained adapters")
    parser.add_argument("--steps", type=int, default=None, help="Override total training steps")
    parser.add_argument("--batch-size", type=int, default=4, help="Micro-batch size per step")
    parser.add_argument("--seq-len", type=int, default=4, help="Causal latent sequence length T")
    parser.add_argument("--lr", type=float, default=7.5e-5, help="AdamW learning rate (paper default: 7.5e-5)")
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--compact-smoke", action="store_true", help="Run compact CPU smoke training on synthetic latents")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text()) if Path(args.config).exists() else {}
    bb = cfg.get("backbone", {})
    lora_cfg = cfg.get("lora_adaptation", {})

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)

    if args.compact_smoke:
        model = CausalWorldDiT(
            dim=64,
            ffn_dim=128,
            heads=4,
            depth=2,
            window=int(bb.get("rolling_kv_window", 6)),
            latent_channels=16,
            lora_rank=4,
            attach_lora=True,
        ).to(device)
        for name, param in model.named_parameters():
            if name.startswith("patch_embedding.") or ".base." in name or ".norm_q." in name or ".norm_k." in name or name.endswith(".modulation"):
                param.requires_grad_(False)
        total_steps = args.steps or 2
        hw = (8, 8)
    else:
        if args.wan_dir is None:
            raise ValueError("Provide --wan-dir (path to Wan2.2-TI2V-5B) or pass --compact-smoke for CPU testing.")
        model = CausalWorldDiT.from_wan22_pretrained(
            args.wan_dir,
            depth=int(bb.get("prefix_blocks", 20)),
            window=int(bb.get("rolling_kv_window", 6)),
            lora_rank=int(lora_cfg.get("rank", 16)),
        ).to(device)
        total_steps = args.steps or int(lora_cfg.get("updates", 3200))
        hw = (24, 32)

    latent_files = sorted(Path(args.latent_dir).glob("*.pt")) if args.latent_dir else []
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)

    model.train()
    last_loss = 0.0
    for step in range(1, total_steps + 1):
        z_obs, z_clean, delta, schedule, available, ego = _sample_batch(
            latent_files, args.batch_size, model.latent_channels, args.seq_len, hw, device, gen
        )
        noise = torch.randn(z_obs.shape, device=device, dtype=z_obs.dtype, generator=gen)
        opt.zero_grad(set_to_none=True)
        est, _ = model(z_obs, delta, schedule, available, noise, ego, arm="cnbdf")
        # Clean-endpoint world-state estimation loss + temporal consistency term
        loss_rec = F.mse_loss(est, z_clean)
        loss_diff = F.l1_loss(est.diff(dim=3), z_clean.diff(dim=3)) if est.shape[3] > 1 else est.new_zeros(())
        loss = loss_rec + 0.15 * loss_diff
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        last_loss = float(loss.detach().cpu())
        if step == 1 or step == total_steps or step % 50 == 0:
            print(f"[Stage-1 World LoRA] step={step}/{total_steps} loss={last_loss:.5f} (rec={float(loss_rec):.5f})")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"world_lora_step_{total_steps:06d}.safetensors"
    save_file(
        _trainable_state_dict(model),
        str(out_file),
        metadata={
            "model": "OmniSpec-World Stage-1 CN-BDF LoRA Adapter",
            "paper": "arXiv:2612.24587",
            "license": "Apache-2.0",
            "step": str(total_steps),
            "window": str(model.window),
        },
    )
    print(f"[Stage-1 World LoRA] Saved trainable checkpoint -> {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
