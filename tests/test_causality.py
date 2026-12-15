"""Automated strict temporal causality verification (zero future frame leakage)."""

from __future__ import annotations

import torch

from omnispec_world.models.vae_codec import CausalThermalEncoder
from omnispec_world.streaming.causal_runner import CausalStreamingRunner


def test_causal_thermal_encoder_zero_future_leakage():
    torch.manual_seed(27)
    enc = CausalThermalEncoder(latent_channels=16).eval()
    x_a = torch.rand(1, 1, 10, 32, 32)
    x_b = x_a.clone()
    # Arbitrarily corrupt future frames t > 4
    x_b[:, :, 5:] = 1.0 - x_b[:, :, 5:] * 0.1 + 0.77

    with torch.no_grad():
        z_a = enc(x_a)
        z_b = enc(x_b)

    future_leak_max = float((z_a[:, :, :5] - z_b[:, :, :5]).abs().max().item())
    assert future_leak_max == 0.0, f"Detected future leakage in CausalThermalEncoder: {future_leak_max}"


def test_streaming_runner_strict_temporal_causality():
    """Perturbing future frames x_{>t} must have 0.0 effect on world state, restoration, and fused frame y_t."""
    torch.manual_seed(27)
    runner = CausalStreamingRunner.build_compact_test_pipeline(window=6, chunk_size=8)

    vis_a = torch.rand(1, 3, 11, 32, 32)
    ir_a = torch.rand(1, 1, 11, 32, 32)
    vis_b = vis_a.clone()
    ir_b = ir_a.clone()

    # Arbitrarily modify all future frames t > 5 (including across the 8-frame chunk boundary at t=8)
    t_pivot = 5
    vis_b[:, :, t_pivot + 1 :] = torch.zeros_like(vis_b[:, :, t_pivot + 1 :])
    ir_b[:, :, t_pivot + 1 :] = torch.ones_like(ir_b[:, :, t_pivot + 1 :])

    out_a = runner.infer_video(vis_a, ir_a, seed=27)
    out_b = runner.infer_video(vis_b, ir_b, seed=27)

    for key in ("world_rgb", "world_ir", "restored_rgb", "restored_ir", "fused_y", "fused_rgb"):
        diff = float((out_a[key][:, :, : t_pivot + 1] - out_b[key][:, :, : t_pivot + 1]).abs().max().item())
        assert diff == 0.0, f"Future frame perturbation leaked into {key} at t <= {t_pivot}: max_diff={diff}"
