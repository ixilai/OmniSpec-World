"""Shared 48-channel Wan2.2-VAE codec with rank-4 causal Conv3d thermal LoRA adaptation."""

from __future__ import annotations

from contextlib import contextmanager
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize


class LowRankConvWeight(nn.Module):
    """Rank-4 low-rank Conv3d weight parametrization for LWIR thermal encoder adaptation."""

    def __init__(self, weight: torch.Tensor, rank: int = 4):
        super().__init__()
        self.enabled = True
        self.down = nn.Parameter(weight.new_empty(rank, weight[0].numel()))
        self.up = nn.Parameter(weight.new_zeros(weight.shape[0], rank))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return weight
        return weight + (self.up @ self.down).reshape_as(weight)


@contextmanager
def native_visible_weights(codec: nn.Module):
    """Temporarily disable thermal LoRA adapters so RGB uses exact frozen native Wan2.2-VAE weights."""
    adapters = [
        (m, m.enabled)
        for m in codec.modules()
        if isinstance(m, LowRankConvWeight)
    ]
    try:
        for m, _ in adapters:
            m.enabled = False
        yield
    finally:
        for m, prev in adapters:
            m.enabled = prev


class CausalThermalEncoder(nn.Module):
    """Causal 3D convolutional encoder using left-only temporal padding (2, 0) so future frames never leak."""

    def __init__(self, latent_channels: int = 48):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.Conv3d(1, 32, 3, stride=(1, 2, 2)),
                nn.Conv3d(32, 64, 3, stride=(1, 2, 2)),
                nn.Conv3d(64, 96, 3, stride=(1, 2, 2)),
                nn.Conv3d(96, latent_channels, 3, stride=(1, 1, 1)),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 1, T, H, W]; pad=(W_left, W_right, H_top, H_bot, T_past=2, T_future=0)
        for i, layer in enumerate(self.layers):
            x = layer(F.pad(x, (1, 1, 1, 1, 2, 0)))
            if i < len(self.layers) - 1:
                x = F.silu(x)
        return x


class SharedMultispectralCodec(nn.Module):
    """Shared frozen Wan2.2-VAE interface for RGB and LWIR streams.

    - Visible RGB in [0, 1] maps to [-1, 1] and encodes with native frozen VAE weights.
    - Single-channel LWIR in [0, 1] maps to [-1, 1], replicates to 3 channels under rank-4
      causal Conv3d LoRA adaptation, and normalizes with calibrated (mean, inverse_std) statistics
      before sharing the frozen Wan2.2-VAE decoder.
    """

    def __init__(
        self,
        vae: nn.Module,
        latent_mean: torch.Tensor,
        latent_inv_std: torch.Tensor,
        lora_rank: int = 4,
    ):
        super().__init__()
        self.vae = vae.requires_grad_(False).eval()
        self.register_buffer("mean", latent_mean.float())
        self.register_buffer("inverse_std", latent_inv_std.float())
        conv3d_layers = [m for m in self.vae.encoder.modules() if isinstance(m, nn.Conv3d)]
        for layer in conv3d_layers:
            parametrize.register_parametrization(
                layer, "weight", LowRankConvWeight(layer.weight, rank=lora_rank)
            )

    def encode_visible(self, rgb_01: torch.Tensor) -> torch.Tensor:
        """Encode visible RGB [B, 3, T, H, W] in [0, 1] using untouched native Wan2.2-VAE weights."""
        with native_visible_weights(self):
            return self.vae.encode(rgb_01 * 2.0 - 1.0, [self.mean, self.inverse_std])

    def encode_thermal(self, ir_01: torch.Tensor) -> torch.Tensor:
        """Encode single-channel LWIR [B, 1, T, H, W] in [0, 1] via rank-4 LoRA-adapted encoder."""
        replicated = (ir_01 * 2.0 - 1.0).expand(-1, 3, -1, -1, -1).contiguous()
        return self.vae.encode(replicated, [self.mean, self.inverse_std])

    def decode_visible(self, z_vis: torch.Tensor) -> torch.Tensor:
        decoded = self.vae.decode(z_vis, [self.mean, self.inverse_std])
        return ((decoded + 1.0) * 0.5).clamp(0.0, 1.0)

    def decode_thermal(self, z_ir: torch.Tensor) -> torch.Tensor:
        decoded = self.vae.decode(z_ir, [self.mean, self.inverse_std])
        return ((decoded.mean(dim=1, keepdim=True) + 1.0) * 0.5).clamp(0.0, 1.0)
