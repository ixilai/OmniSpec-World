"""Unit tests for safetensors checkpoint loaders, EnergyV4, Temporal Ensemble, and Track E."""

from __future__ import annotations

from pathlib import Path
import torch
from safetensors.torch import save_file

from omnispec_world.checkpoint import (
    load_crosstask_readouts,
    load_readout_weights,
    load_still_energy_v4,
    load_temporal_reliability,
    load_world_adapters,
)
from omnispec_world.models.crosstask import OmniSpecCrossTask
from omnispec_world.models.energy_v4 import SpatialSingleFrameEnergyV4
from omnispec_world.models.readout import OmniSpecWorldReadout
from omnispec_world.models.reliability import CalibratedTemporalReliabilityEnsemble
from omnispec_world.models.world_dit import CausalWorldDiT


def test_still_energy_v4_roundtrip_and_deadzone(tmp_path: Path):
    model = SpatialSingleFrameEnergyV4(channels=156, num_mech=6).eval()
    model.threshold.fill_(10.0)
    model.image_threshold.fill_(10.0)
    sd = {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}
    sd["_variance"] = torch.tensor([0.12, 0.18])
    p = tmp_path / "energy_v4.safetensors"
    save_file(sd, str(p), metadata={"paper": "arXiv:2612.24587"})

    loaded, v_bridge, meta = load_still_energy_v4(p)
    assert meta["paper"] == "arXiv:2612.24587"
    assert torch.allclose(v_bridge, torch.tensor([0.12, 0.18]))
    x = torch.zeros(1, 156, 8, 8)
    with torch.inference_mode():
        delta, phase, mech = loaded.predict_all(x, v_bridge)
    assert delta.shape == (1, 2, 8, 8)
    assert phase.shape == (1, 2, 8, 8)
    assert mech.shape == (1, 6)
    assert float(delta.abs().max()) == 0.0
    assert float(phase.abs().max()) == 0.0
    assert float(mech.abs().max()) == 0.0


def test_temporal_reliability_ensemble_roundtrip(tmp_path: Path):
    ens = CalibratedTemporalReliabilityEnsemble(num_members=8, physical_dim=213, in_features=277, ridge_dim=15).eval()
    sd = {k: v.detach().cpu().contiguous().clone() for k, v in ens.state_dict().items()}
    assert len(sd) == 95
    p = tmp_path / "reliability_v3.safetensors"
    save_file(sd, str(p), metadata={"num_members": "8"})

    loaded, _ = load_temporal_reliability(p)
    out = loaded(torch.zeros(2, 213), torch.zeros(2, 8, 32, 32))
    assert out["state_logits"].shape == (2, 3)
    assert out["sensor_logits"].shape == (2, 2)
    d = loaded.ridge(torch.zeros(2, 15))
    assert d.shape == (2, 2) and float(d.min()) >= 0.0


def test_crosstask_track_e_roundtrip_and_forward(tmp_path: Path):
    model = OmniSpecCrossTask().eval()
    sd = {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}
    assert len(sd) == 253
    p = tmp_path / "crosstask.safetensors"
    save_file(sd, str(p), metadata={"paper": "arXiv:2612.24587"})

    loaded, _ = load_crosstask_readouts(p)
    a = torch.rand(1, 3, 64, 64)
    b = torch.rand(1, 3, 64, 64)
    for task, color in (("mff", False), ("mef", False), ("mif", True), ("mif", False)):
        res = loaded(task, a, b, is_color_func=color)
        assert res["fused"].shape == (1, 3, 64, 64)
        assert torch.isfinite(res["fused"]).all()


def test_world_adapter_loader_strict_keys(tmp_path: Path):
    dit = CausalWorldDiT(dim=32, ffn_dim=64, heads=4, depth=2, window=6, latent_channels=8, lora_rank=4)
    adapter_keys = {
        k: v.detach().cpu().contiguous().clone()
        for k, v in dit.state_dict().items()
        if not (
            k.startswith("patch_embedding.")
            or ".base." in k
            or ".norm_q." in k
            or ".norm_k." in k
            or k.endswith(".modulation")
        )
    }
    p = tmp_path / "world_adapters.safetensors"
    save_file(adapter_keys, str(p), metadata={"step": "3200"})
    meta = load_world_adapters(dit, p)
    assert meta["step"] == "3200"


def test_readout_loader_strict_keys(tmp_path: Path):
    readout = OmniSpecWorldReadout().eval()
    sd = {k: v.detach().cpu().contiguous().clone() for k, v in readout.state_dict().items()}
    assert len(sd) == 701
    p = tmp_path / "readout.safetensors"
    save_file(sd, str(p), metadata={"steps": "2400"})
    loaded, meta = load_readout_weights(p)
    assert meta["steps"] == "2400"
    assert sum(param.numel() for param in loaded.parameters()) == 9_515_461
