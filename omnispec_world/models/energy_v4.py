"""Decoupled 6-Mechanism Still-Image Blind Degradation Energy Gate (SpatialSingleFrameEnergyV4).

Matches the exact released ``omnispec_energy_v4_still.safetensors`` checkpoint (30 tensors +
calibrated 2-modality ``_variance`` bridge baseline):
  - Predicts spatial degradation logits, positive excess energy, frame-level energy logits,
    and a 6-mechanism physical posterior ``[atmos, particle, vis_noise, ir_noise_stripe,
    illum_dark_glare, temporal]``.
  - Enforces a strict Zero-Phase Deadzone: when dual tile+image thresholds are not exceeded
    on clean scenes, ``delta == 0``, ``phase == 0``, and ``mech_probs == 0`` identically.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from omnispec_world.models.cnbdf import cnbdf_phase_fraction
from omnispec_world.models.readout import NUM_MECH


class SpatialSingleFrameEnergyV4(nn.Module):
    """Spatial single-frame blind degradation energy gate with 6-mechanism decoupling."""

    def __init__(self, channels: int = 156, num_mech: int = NUM_MECH):
        super().__init__()
        self.channels = int(channels)
        self.num_mech = int(num_mech)
        self.register_buffer("center", torch.zeros(1, channels, 1, 1))
        self.register_buffer("scale", torch.ones(1, channels, 1, 1))
        self.register_buffer("threshold", torch.zeros(2))
        self.register_buffer("image_threshold", torch.zeros(2))

        self.patch = nn.Sequential(
            nn.Conv2d(channels, 48, 1),
            nn.GroupNorm(6, 48),
            nn.SiLU(),
            nn.Conv2d(48, 48, 3, padding=1),
            nn.GroupNorm(6, 48),
            nn.SiLU(),
        )
        self.region = nn.Sequential(
            nn.Conv2d(96, 48, 3, padding=2, dilation=2),
            nn.GroupNorm(6, 48),
            nn.SiLU(),
            nn.Conv2d(48, 48, 3, padding=1),
            nn.SiLU(),
        )
        self.image = nn.Sequential(
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 18),
        )
        self.output = nn.Sequential(
            nn.Conv2d(64, 48, 1),
            nn.SiLU(),
            nn.Conv2d(48, 4, 1),
        )
        self.mech_head = nn.Sequential(
            nn.Linear(96, 48),
            nn.SiLU(),
            nn.Linear(48, num_mech),
        )
        nn.init.normal_(self.mech_head[-1].weight, std=0.02)
        nn.init.zeros_(self.mech_head[-1].bias)

    def forward_with_mech(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.patch(((x - self.center) / self.scale).clamp(-10.0, 10.0))
        context = F.avg_pool2d(h, 7, 1, 3, count_include_pad=False)
        h = h + self.region(torch.cat((h, context), dim=1))
        pooled = torch.cat((h.mean((-1, -2)), h.amax((-1, -2))), dim=1)
        g = self.image(pooled)
        v = self.output(
            torch.cat((h, g[:, 2:, None, None].expand(-1, -1, *h.shape[-2:])), dim=1)
        )
        mech_logits = self.mech_head(pooled)
        return v[:, :2], F.softplus(v[:, 2:]), g[:, :2], mech_logits

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, excess, image, _ = self.forward_with_mech(x)
        return logits, excess, image

    def delta(self, x: torch.Tensor, v_bridge: torch.Tensor) -> torch.Tensor:
        logits, excess, image, _ = self.forward_with_mech(x)
        active = (logits > self.threshold[None, :, None, None]) & (
            image > self.image_threshold[None, :]
        )[:, :, None, None]
        b = v_bridge.reshape(1, 2, 1, 1) + excess
        return active * torch.where(
            active.all(1, keepdim=True), (2.0 * b + b.flip(1)) / 3.0, b / 2.0
        )

    def phase(self, x: torch.Tensor, v_bridge: torch.Tensor) -> torch.Tensor:
        d = self.delta(x, v_bridge)
        return cnbdf_phase_fraction(d, v_bridge.reshape(1, 2, 1, 1) + d.flip(1))

    def predict_all(
        self, x: torch.Tensor, v_bridge: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(delta [B,2,H',W'], phase [B,2,H',W'], mech_probs [B,6])``.

        Strictly zeros ``mech_probs`` on inactive clean frames to preserve Zero-Phase Bypass.
        """
        logits, excess, image, mech_logits = self.forward_with_mech(x)
        active = (logits > self.threshold[None, :, None, None]) & (
            image > self.image_threshold[None, :]
        )[:, :, None, None]
        b = v_bridge.reshape(1, 2, 1, 1) + excess
        d = active * torch.where(
            active.all(1, keepdim=True), (2.0 * b + b.flip(1)) / 3.0, b / 2.0
        )
        ph = cnbdf_phase_fraction(d, v_bridge.reshape(1, 2, 1, 1) + d.flip(1))
        active_img = active.flatten(1).any(dim=1, keepdim=True).float()
        mech_probs = torch.sigmoid(mech_logits) * active_img
        return d, ph, mech_probs
