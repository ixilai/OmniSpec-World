"""Continuous Noise-Bridged Diffusion Forcing (CN-BDF) closed-form law, adapters, and bridge."""

from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


def cnbdf_surrogate_risk(x: torch.Tensor, delta: torch.Tensor, variance: torch.Tensor) -> torch.Tensor:
    """Closed-form local Gaussian surrogate risk R(x) (Appendix Eq. 9)."""
    v = variance.float().clamp_min(1e-8)
    d = delta.float().clamp_min(0.0)
    x = x.float().clamp(0.0, 1.0)
    denom = v + (1.0 - v) * x
    return (v * v * d * (1.0 - x).square()) / (denom * denom) + (x * v) / denom


def cnbdf_phase_fraction(delta: torch.Tensor, variance: torch.Tensor) -> torch.Tensor:
    """Exact minimizer phi = max(2*delta - v, 0) / (1 + max(2*delta - v, 0)).

    Satisfies the analytical zero-phase dead zone: whenever 2 * delta <= v, phi == 0.
    """
    excess = (2.0 * delta.float() - variance.float()).clamp_min(0.0)
    return excess / (1.0 + excess)


def cnbdf_noise_level(
    phase: torch.Tensor,
    available: torch.Tensor,
    k0: torch.Tensor | float = 0.0,
) -> torch.Tensor:
    """Effective variance-preserving diffusion noise fraction k_t^m.

    k_t^m = 1 - a_t^m * (1 - k0) * (1 - phi_t^m).
    Clean sensor (a=1, phi=0) -> k0 (0 at inference); blackout (a=0) -> 1.0 (pure imagination).
    """
    av = available.float()
    if isinstance(k0, (int, float)):
        base = torch.full_like(phase.float(), float(k0))
    else:
        base = k0.float().expand_as(phase)
    k = 1.0 - (1.0 - base) * (1.0 - phase.float())
    return torch.where(av > 0.5, k, torch.ones_like(k))


def vp_precondition(k: torch.Tensor, variance: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Variance-preserving skip and network output preconditioning evaluated in FP32."""
    kf = k.float()
    vf = variance.float().clamp_min(1e-8)
    den = (1.0 - kf) * vf + kf
    skip = (1.0 - kf) * vf / den
    out = (kf * vf / (den + 1e-6)).sqrt()
    return skip, torch.where(kf == 1.0, vf.sqrt(), out)


class RankAdapter(nn.Module):
    """Rank-r LoRA projection wrapper supporting zero-overhead inference weight folding."""

    def __init__(self, base: nn.Linear, rank: int = 16):
        super().__init__()
        self.base = base
        self.rank = rank
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.up(self.down(x))

    @torch.no_grad()
    def merge_into_base(self) -> nn.Linear:
        """Fold LoRA (up @ down) directly into base linear weights for zero-overhead inference."""
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        delta_w = (self.up.weight.float() @ self.down.weight.float()).to(self.base.weight.dtype)
        merged.weight.copy_(self.base.weight + delta_w)
        if self.base.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


class CrossModalBridge(nn.Module):
    """Cell-wise ridge-calibrated linear bridge between 48-channel VIS and IR latents."""

    def __init__(self, coef: torch.Tensor | None = None, channels: int = 48):
        super().__init__()
        if coef is None:
            eye = torch.eye(channels, dtype=torch.float32)
            zeros = torch.zeros(1, channels, dtype=torch.float32)
            block = torch.cat([eye, zeros], dim=0)
            coef = torch.stack([block, block], dim=0)
        self.register_buffer("coef", coef.float())

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: [B, 2, C, H, W]
        return torch.stack(
            [
                F.conv2d(
                    z[:, 1 - m].float(),
                    self.coef[m, :-1].T.contiguous()[:, :, None, None],
                    self.coef[m, -1],
                )
                for m in range(2)
            ],
            dim=1,
        )

    @staticmethod
    def fit(clean_latents: list[torch.Tensor], ridge: float = 1e-3) -> torch.Tensor:
        """Fit cross-modal latent bridge weights on paired clean Stage-1 latents."""
        c = clean_latents[0].shape[2]
        xx = torch.zeros(2, c + 1, c + 1, dtype=torch.float64)
        xy = torch.zeros(2, c + 1, c, dtype=torch.float64)
        for z in clean_latents:
            pair = z.movedim(1, -1).reshape(2, -1, c).double()
            for m in range(2):
                inp = F.pad(pair[1 - m], (0, 1), value=1.0)
                xx[m] += inp.T @ inp
                xy[m] += inp.T @ pair[m]
        reg = ridge * xx[:, -1:, -1:] * torch.eye(c + 1, dtype=torch.float64)
        return torch.linalg.solve(xx + reg, xy).float()
