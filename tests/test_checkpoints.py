"""Unit tests for unified single-file and sharded safetensors checkpoint loading."""

from __future__ import annotations

import json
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


def _make_bundle():
    dit = CausalWorldDiT(dim=32, ffn_dim=64, heads=4, depth=2, window=6, latent_channels=8, lora_rank=4)
    ens = CalibratedTemporalReliabilityEnsemble(num_members=8, physical_dim=213, in_features=277, ridge_dim=15).eval()
    ev4 = SpatialSingleFrameEnergyV4(channels=156, num_mech=6).eval()
    ev4.threshold.fill_(10.0)
    ev4.image_threshold.fill_(10.0)
    readout = OmniSpecWorldReadout().eval()
    crosstask = OmniSpecCrossTask().eval()

    bundle: dict[str, torch.Tensor] = {}
    for k, v in dit.state_dict().items():
        if not (
            k.startswith("patch_embedding.")
            or ".base." in k
            or ".norm_q." in k
            or ".norm_k." in k
            or k.endswith(".modulation")
        ):
            bundle[f"world.{k}"] = v.detach().cpu().contiguous().clone()
    for k, v in ens.state_dict().items():
        bundle[f"reliability_temporal.{k}"] = v.detach().cpu().contiguous().clone()
    for k, v in ev4.state_dict().items():
        bundle[f"energy_still.{k}"] = v.detach().cpu().contiguous().clone()
    bundle["energy_still._variance"] = torch.tensor([0.12, 0.18])
    for k, v in readout.state_dict().items():
        bundle[f"readout.{k}"] = v.detach().cpu().contiguous().clone()
    for k, v in crosstask.state_dict().items():
        bundle[f"crosstask.{k}"] = v.detach().cpu().contiguous().clone()
    return dit, bundle


def _assert_all_loaders(dit: CausalWorldDiT, target: Path) -> None:
    meta = load_world_adapters(dit, target)
    assert meta["paper"] == "arXiv:2612.24587"

    ens_l, _ = load_temporal_reliability(target)
    with torch.inference_mode():
        out = ens_l(torch.zeros(2, 213), torch.zeros(2, 8, 32, 32))
        assert out["state_logits"].shape == (2, 3)
        assert float(ens_l.ridge(torch.zeros(2, 15)).min()) >= 0.0

    ev4_l, vb, _ = load_still_energy_v4(target)
    assert torch.allclose(vb, torch.tensor([0.12, 0.18]))
    with torch.inference_mode():
        d, ph, mp = ev4_l.predict_all(torch.zeros(1, 156, 8, 8), vb)
        assert float(d.abs().max()) == 0.0
        assert float(ph.abs().max()) == 0.0
        assert float(mp.abs().max()) == 0.0

    ro_l, _ = load_readout_weights(target)
    assert sum(p.numel() for p in ro_l.parameters()) == 9_515_461

    ct_l, _ = load_crosstask_readouts(target)
    assert sum(p.numel() for p in ct_l.parameters()) == 4_942_768
    a, b = torch.rand(1, 3, 64, 64), torch.rand(1, 3, 64, 64)
    with torch.inference_mode():
        for task, color in (("mff", False), ("mef", False), ("mif", True), ("mif", False)):
            res = ct_l(task, a, b, is_color_func=color)
            assert res["fused"].shape == (1, 3, 64, 64)
            assert torch.isfinite(res["fused"]).all()


def test_unified_single_and_sharded_bundle_roundtrip(tmp_path: Path):
    dit, bundle = _make_bundle()

    # 1. Single-file unified safetensors
    single_path = tmp_path / "omnispec_world_v1.safetensors"
    save_file(
        bundle,
        str(single_path),
        metadata={"paper": "arXiv:2612.24587", "reliability_temporal__num_members": "8"},
    )
    _assert_all_loaders(dit, single_path)

    # 2. Sharded safetensors + index.json (directory & explicit index loading)
    sharded_dir = tmp_path / "sharded"
    sharded_dir.mkdir()
    keys = sorted(bundle.keys())
    mid = len(keys) // 2
    s1 = {k: bundle[k] for k in keys[:mid]}
    s2 = {k: bundle[k] for k in keys[mid:]}
    f1 = "omnispec_world_v1-00001-of-00002.safetensors"
    f2 = "omnispec_world_v1-00002-of-00002.safetensors"
    save_file(s1, str(sharded_dir / f1))
    save_file(s2, str(sharded_dir / f2))
    idx_path = sharded_dir / "omnispec_world_v1.safetensors.index.json"
    idx_path.write_text(
        json.dumps(
            {
                "metadata": {"paper": "arXiv:2612.24587", "provenance": {"reliability_temporal__num_members": "8"}},
                "weight_map": {**{k: f1 for k in s1}, **{k: f2 for k in s2}},
            }
        )
    )
    _assert_all_loaders(dit, sharded_dir)
    _assert_all_loaders(dit, idx_path)
