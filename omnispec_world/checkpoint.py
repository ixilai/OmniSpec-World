"""Verified checkpoint loading utilities for OmniSpec-World release artifacts (v1.0.0).

Supports the unified sharded checkpoint ``omnispec_world_v1.safetensors.index.json`` (or its
containing directory, e.g. ``checkpoints/omnispec_world``), a single unsharded
``omnispec_world_v1.safetensors`` file, and standalone component ``.safetensors`` / ``.pt``
files. Every loader reads only the required namespace tensors via ``safetensors.safe_open``
and enforces strict key-for-key and shape-for-shape parity against ``arXiv:2612.24587``.
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from omnispec_world.models.crosstask import OmniSpecCrossTask
from omnispec_world.models.energy_v4 import SpatialSingleFrameEnergyV4
from omnispec_world.models.readout import OmniSpecWorldReadout
from omnispec_world.models.reliability import CalibratedTemporalReliabilityEnsemble
from omnispec_world.models.vae_codec import SharedMultispectralCodec
from omnispec_world.models.world_dit import CausalWorldDiT

DEFAULT_INDEX_NAME = "omnispec_world_v1.safetensors.index.json"
DEFAULT_SINGLE_NAME = "omnispec_world_v1.safetensors"


def _resolve_checkpoint_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_dir():
        idx = p / DEFAULT_INDEX_NAME
        if idx.exists():
            return idx
        single = p / DEFAULT_SINGLE_NAME
        if single.exists():
            return single
        candidates = sorted(p.glob("*.safetensors.index.json"))
        if candidates:
            return candidates[0]
        raise FileNotFoundError(
            f"No {DEFAULT_INDEX_NAME} or {DEFAULT_SINGLE_NAME} found in directory: {p}"
        )
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {p}")
    return p


def _load_sharded_safetensors(
    index_path: Path,
    device: str,
    namespace: str | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    payload = json.loads(index_path.read_text())
    weight_map: dict[str, str] = payload["weight_map"]
    raw_meta = payload.get("metadata", {})
    meta: dict[str, str] = {}
    for k, v in raw_meta.items():
        if isinstance(v, dict):
            for sk, sv in v.items():
                meta[str(sk)] = str(sv)
        elif isinstance(v, list):
            meta[str(k)] = ",".join(str(x) for x in v)
        else:
            meta[str(k)] = str(v)

    prefix = f"{namespace}." if namespace else None
    if prefix is not None:
        selected = [k for k in weight_map if k.startswith(prefix)]
        if not selected:
            selected = list(weight_map.keys())
            strip_prefix = False
        else:
            strip_prefix = True
    else:
        selected = list(weight_map.keys())
        strip_prefix = False

    by_shard: dict[str, list[str]] = defaultdict(list)
    for k in selected:
        by_shard[weight_map[k]].append(k)

    state: dict[str, torch.Tensor] = {}
    base_dir = index_path.parent
    for shard_name, keys in by_shard.items():
        shard_path = base_dir / shard_name
        if not shard_path.exists():
            raise FileNotFoundError(f"Missing shard referenced by {index_path.name}: {shard_path}")
        with safe_open(str(shard_path), framework="pt", device=device) as f:
            for k in keys:
                out_k = k[len(prefix) :] if (strip_prefix and prefix is not None) else k
                state[out_k] = f.get_tensor(k)
    return state, meta


def load_state_dict_file(
    path: str | Path,
    device: str | torch.device = "cpu",
    namespace: str | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Load tensors plus string metadata from a sharded index, directory, ``.safetensors``, or ``.pt``."""
    p = _resolve_checkpoint_path(path)
    dev = str(device)

    if p.name.endswith(".safetensors.index.json") or p.suffix.lower() == ".json":
        return _load_sharded_safetensors(p, dev, namespace=namespace)

    prefix = f"{namespace}." if namespace else None
    if p.suffix.lower() == ".safetensors":
        with safe_open(str(p), framework="pt", device=dev) as f:
            meta = dict(f.metadata() or {})
            all_keys = list(f.keys())
            if prefix is not None:
                matched = [k for k in all_keys if k.startswith(prefix)]
                if matched:
                    state = {k[len(prefix) :]: f.get_tensor(k) for k in matched}
                    return state, meta
            state = {k: f.get_tensor(k) for k in all_keys}
            return state, meta

    raw: Any = torch.load(p, map_location=device, weights_only=False)
    if isinstance(raw, dict):
        if namespace and namespace in raw and isinstance(raw[namespace], dict):
            sub = raw[namespace]
            if all(torch.is_tensor(v) for v in sub.values()):
                return sub, {}
        for key in ("model", "readout", "weights", "state_dict"):
            if key in raw and isinstance(raw[key], dict) and all(torch.is_tensor(v) for v in raw[key].values()):
                meta = {k: str(v) for k, v in raw.items() if k != key and not isinstance(v, (dict, torch.Tensor))}
                return raw[key], meta
        if all(torch.is_tensor(v) for v in raw.values()):
            if prefix is not None and any(k.startswith(prefix) for k in raw):
                return {k[len(prefix) :]: v for k, v in raw.items() if k.startswith(prefix)}, {}
            return raw, {}
    raise ValueError(f"Unsupported checkpoint payload structure in {p}")


def load_world_adapters(
    world_dit: CausalWorldDiT,
    path: str | Path,
    device: str | torch.device = "cpu",
) -> dict[str, str]:
    """Load the ``world.*`` Stage-1 W=6 CN-BDF LoRA + AdaLN + bridge/variance tensors (256 tensors)."""
    state, meta = load_state_dict_file(path, device=device, namespace="world")
    own = world_dit.state_dict()
    unexpected = [k for k in state if k not in own]
    if unexpected:
        raise ValueError(f"Unexpected world adapter keys in {path}: {unexpected[:8]}")
    shape_bad = [
        (k, tuple(state[k].shape), tuple(own[k].shape))
        for k in state
        if tuple(state[k].shape) != tuple(own[k].shape)
    ]
    if shape_bad:
        raise ValueError(f"World adapter shape mismatch in {path}: {shape_bad[:5]}")

    missing, extra = world_dit.load_state_dict(state, strict=False)
    non_base_missing = [
        k
        for k in missing
        if not (
            k.startswith("patch_embedding.")
            or ".base." in k
            or ".norm_q." in k
            or ".norm_k." in k
            or k.endswith(".modulation")
        )
    ]
    if non_base_missing or extra:
        raise ValueError(
            f"Incomplete world adapter load from {path}: missing={non_base_missing[:8]}, unexpected={extra[:8]}"
        )
    return meta


def load_thermal_vae_lora(
    codec: SharedMultispectralCodec,
    path: str | Path,
    device: str | torch.device = "cpu",
) -> dict[str, str]:
    """Load the ``thermal_vae_lora.*`` rank-4 causal Conv3d LoRA tensors (52 tensors)."""
    state, meta = load_state_dict_file(path, device=device, namespace="thermal_vae_lora")
    own = codec.state_dict()
    unexpected = [k for k in state if k not in own]
    if unexpected:
        raise ValueError(f"Unexpected thermal VAE LoRA keys in {path}: {unexpected[:8]}")
    expected_lora = [k for k in own if ".parametrizations.weight.0." in k]
    missing_lora = [k for k in expected_lora if k not in state]
    if missing_lora:
        raise ValueError(f"Missing thermal VAE LoRA keys in {path}: {missing_lora[:8]}")
    codec.load_state_dict(state, strict=False)
    return meta


def load_temporal_reliability(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[CalibratedTemporalReliabilityEnsemble, dict[str, str]]:
    """Load the ``reliability_temporal.*`` 8-member ensemble + ridge projector (95 tensors, ``strict=True``)."""
    state, meta = load_state_dict_file(path, device=device, namespace="reliability_temporal")
    num_members = int(meta.get("reliability_temporal__num_members", meta.get("num_members", 8)))
    physical_dim = int(state["input_mean"].shape[0])
    in_features = int(state["ensemble.0.classifier.0.weight"].shape[1])
    ridge_dim = int(state["ridge.mean"].shape[0])
    model = CalibratedTemporalReliabilityEnsemble(
        num_members=num_members,
        physical_dim=physical_dim,
        in_features=in_features,
        ridge_dim=ridge_dim,
    ).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, meta


def load_still_energy_v4(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[SpatialSingleFrameEnergyV4, torch.Tensor, dict[str, str]]:
    """Load the ``energy_still.*`` SpatialSingleFrameEnergyV4 gate (30 tensors + ``_variance``, ``strict=True``)."""
    state, meta = load_state_dict_file(path, device=device, namespace="energy_still")
    state = dict(state)
    v_bridge = state.pop("_variance", torch.tensor([0.15, 0.15], device=device))
    channels = int(state["center"].shape[1])
    num_mech = int(state["mech_head.2.weight"].shape[0])
    model = SpatialSingleFrameEnergyV4(channels=channels, num_mech=num_mech).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, v_bridge.to(device), meta


def load_readout_weights(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[OmniSpecWorldReadout, dict[str, str]]:
    """Load the ``readout.*`` unified VIS-IR two-stage EMA readout (701 tensors, 9.52M, ``strict=True``)."""
    state, meta = load_state_dict_file(path, device=device, namespace="readout")
    model = OmniSpecWorldReadout().to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, meta


def load_crosstask_readouts(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[OmniSpecCrossTask, dict[str, str]]:
    """Load the ``crosstask.*`` Track E MFF/MEF/Medical readouts (253 tensors, 4.94M, ``strict=True``)."""
    state, meta = load_state_dict_file(path, device=device, namespace="crosstask")
    model = OmniSpecCrossTask().to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, meta
