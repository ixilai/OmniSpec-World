"""Automated tests for pointwise signed band envelope clamping and gamut-safe RGB reconstruction."""

from __future__ import annotations

import torch

from omnispec_world.models.readout import (
    OmniSpecWorldReadout,
    build_readout_context,
    build_readout_features,
    rgb_to_y,
)


def test_signed_band_pointwise_envelope_and_gain_bounds():
    torch.manual_seed(27)
    model = OmniSpecWorldReadout(widths=(16, 32, 48, 64), depths=(1, 1, 1, 1)).eval()
    obs_rgb = torch.rand(2, 3, 48, 64)
    obs_ir = torch.rand(2, 1, 48, 64)
    world_rgb = torch.rand(2, 3, 24, 32)
    world_ir = torch.rand(2, 1, 24, 32)
    phase = torch.full((2, 2, 24, 32), 0.35)

    feats = build_readout_features(obs_rgb, obs_ir, world_rgb, world_ir, phase)
    ctx = build_readout_context(obs_rgb, obs_ir, world_rgb, phase)
    with torch.no_grad():
        h2, _, _, _, r2_rgb, r2_ir = model.restore_cascade(feats, ctx)
        bands = model.compute_bounded_bands(h2, r2_rgb, r2_ir, feats)

    # 1. Pointwise band amplitude strictly bounded by source envelope C_j = max_m |B_j r2^m| + 1e-4
    assert float((bands["hp1_tgt"].abs() - bands["cap1"]).max().item()) <= 1e-7
    assert float((bands["hp2_tgt"].abs() - bands["cap2"]).max().item()) <= 1e-7

    # 2. Spatial injection gains strictly bounded in (0, 1.15)
    for g_key in ("gain1", "gain2"):
        g = bands[g_key]
        assert float(g.min().item()) > 0.0
        assert float(g.max().item()) < 1.15

    # 3. Gamut-safe RGB chrominance transfer keeps [0, 1] bounds and exact luminance Y
    fused_y = bands["fused_y"]
    fused_rgb = bands["fused_rgb"]
    assert float(fused_rgb.min().item()) >= 0.0
    assert float(fused_rgb.max().item()) <= 1.0
    assert float((rgb_to_y(fused_rgb) - fused_y).abs().max().item()) < 1e-5
