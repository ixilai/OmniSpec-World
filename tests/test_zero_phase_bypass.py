"""Automated SHA-256 bit-exact clean restoration bypass and modality-asymmetric zero-bleed tests."""

from __future__ import annotations

import hashlib
import numpy as np
import torch

from omnispec_world.models.readout import (
    OmniSpecWorldReadout,
    build_readout_context,
    build_readout_features,
)


def _sha256_tensor(t: torch.Tensor) -> str:
    arr = np.ascontiguousarray(t.detach().cpu().numpy())
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _sha256_u8(t: torch.Tensor) -> str:
    u8 = np.uint8(np.rint(np.clip(t.detach().cpu().numpy(), 0.0, 1.0) * 255.0))
    return hashlib.sha256(np.ascontiguousarray(u8).tobytes()).hexdigest()


def test_joint_clean_zero_phase_sha256_bit_exact():
    """When phi_vi == 0, phi_ir == 0, and beta <= 0.05, r2_rgb and r2_ir must equal obs bit-for-bit."""
    torch.manual_seed(53)
    model = OmniSpecWorldReadout(widths=(16, 32, 48, 64), depths=(1, 1, 1, 1)).eval()
    obs_rgb = torch.rand(2, 3, 40, 48)
    obs_ir = torch.rand(2, 1, 40, 48)
    world_rgb = torch.rand(2, 3, 20, 24)
    world_ir = torch.rand(2, 1, 20, 24)
    zero_phase = torch.zeros(2, 2, 20, 24)

    feats = build_readout_features(obs_rgb, obs_ir, world_rgb, world_ir, zero_phase)
    ctx = build_readout_context(obs_rgb, obs_ir, world_rgb, zero_phase, exposure_beta=0.0)
    with torch.no_grad():
        _, _, _, _, r2_rgb, r2_ir = model.restore_cascade(feats, ctx)

    assert float((r2_rgb - obs_rgb).abs().max().item()) == 0.0
    assert float((r2_ir - obs_ir).abs().max().item()) == 0.0
    assert _sha256_tensor(r2_rgb) == _sha256_tensor(obs_rgb)
    assert _sha256_tensor(r2_ir) == _sha256_tensor(obs_ir)
    assert _sha256_u8(r2_rgb) == _sha256_u8(obs_rgb)
    assert _sha256_u8(r2_ir) == _sha256_u8(obs_ir)


def test_modality_asymmetric_zero_bleed():
    """Corrupting VIS alone must keep clean companion IR bit-exact, and vice versa."""
    torch.manual_seed(83)
    model = OmniSpecWorldReadout(widths=(16, 32, 48, 64), depths=(1, 1, 1, 1)).eval()
    obs_rgb = torch.rand(1, 3, 32, 32)
    obs_ir = torch.rand(1, 1, 32, 32)
    world_rgb = torch.rand(1, 3, 16, 16)
    world_ir = torch.rand(1, 1, 16, 16)

    # Case 1: Severe VIS corruption (phi_vi = 0.85), clean IR (phi_ir = 0.0)
    phase_vis_deg = torch.zeros(1, 2, 16, 16)
    phase_vis_deg[:, 0] = 0.85
    feats1 = build_readout_features(obs_rgb, obs_ir, world_rgb, world_ir, phase_vis_deg)
    ctx1 = build_readout_context(obs_rgb, obs_ir, world_rgb, phase_vis_deg, exposure_beta=0.0)
    with torch.no_grad():
        _, _, _, _, _, r2_ir = model.restore_cascade(feats1, ctx1)
    assert float((r2_ir - obs_ir).abs().max().item()) == 0.0
    assert _sha256_tensor(r2_ir) == _sha256_tensor(obs_ir)

    # Case 2: Clean VIS (phi_vi = 0.0, beta = 0.0), severe IR corruption (phi_ir = 0.90)
    phase_ir_deg = torch.zeros(1, 2, 16, 16)
    phase_ir_deg[:, 1] = 0.90
    feats2 = build_readout_features(obs_rgb, obs_ir, world_rgb, world_ir, phase_ir_deg)
    ctx2 = build_readout_context(obs_rgb, obs_ir, world_rgb, phase_ir_deg, exposure_beta=0.0)
    with torch.no_grad():
        _, _, _, _, r2_rgb, _ = model.restore_cascade(feats2, ctx2)
    assert float((r2_rgb - obs_rgb).abs().max().item()) == 0.0
    assert _sha256_tensor(r2_rgb) == _sha256_tensor(obs_rgb)
