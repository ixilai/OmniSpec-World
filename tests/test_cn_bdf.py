"""Automated tests for the closed-form CN-BDF rational phase law, dead-zone, and LoRA folding."""

from __future__ import annotations

import torch
from torch import nn

from omnispec_world.models.cnbdf import (
    RankAdapter,
    cnbdf_noise_level,
    cnbdf_phase_fraction,
    cnbdf_surrogate_risk,
)


def test_cnbdf_dead_zone_and_monotonicity():
    v = torch.tensor([0.20, 0.20, 0.20, 0.20])
    # 2 * delta <= v for first two entries -> exact zero phase
    delta = torch.tensor([0.00, 0.10, 0.25, 0.80])
    phi = cnbdf_phase_fraction(delta, v)
    assert phi[0].item() == 0.0
    assert phi[1].item() == 0.0
    assert 0.0 < phi[2].item() < phi[3].item() < 1.0


def test_cnbdf_minimizes_surrogate_risk():
    grid = torch.linspace(0.0, 1.0, 2001)
    for delta_val, v_val in [(0.04, 0.20), (0.35, 0.15), (1.20, 0.10)]:
        d = torch.tensor(delta_val)
        v = torch.tensor(v_val)
        phi_star = cnbdf_phase_fraction(d, v)
        risk_at_star = cnbdf_surrogate_risk(phi_star, d, v)
        risk_grid_min = cnbdf_surrogate_risk(grid, d, v).min()
        assert float((risk_at_star - risk_grid_min).abs().item()) < 1e-5
        assert float(risk_at_star.item()) <= float(v.item()) + 1e-6


def test_cnbdf_availability_and_blackout_limits():
    phase = torch.tensor([0.0, 0.4, 0.0])
    avail = torch.tensor([1.0, 1.0, 0.0])
    k = cnbdf_noise_level(phase, avail, k0=0.0)
    assert k[0].item() == 0.0         # Clean sensor + k0=0 -> exact zero diffusion noise
    assert abs(k[1].item() - 0.4) < 1e-6
    assert k[2].item() == 1.0         # Missing/blackout sensor (a=0) -> pure latent imagination k=1


def test_rank_adapter_lora_merge_equivalence():
    torch.manual_seed(27)
    base = nn.Linear(32, 24)
    adapter = RankAdapter(base, rank=8)
    nn.init.normal_(adapter.up.weight, std=0.05)
    x = torch.randn(4, 32)
    with torch.no_grad():
        y_unmerged = adapter(x)
        merged = adapter.merge_into_base()
        y_merged = merged(x)
    assert float((y_unmerged - y_merged).abs().max().item()) < 1e-5
