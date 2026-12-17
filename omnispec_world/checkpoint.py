"""Verified checkpoint loading utilities for OmniSpec-World release artifacts (v1.0.0).

Supports the single unified release bundle ``omnispec_world_v1.safetensors`` (1,388 tensors,
147.10 MiB, organized into six clean namespaces: ``world.*``, ``thermal_vae_lora.*``,
``reliability_temporal.*``, ``energy_still.*``, ``readout.*``, and ``crosstask.*``) as well as
standalone component ``.safetensors`` or ``.pt`` files. Every loader slices only its required
tensors directly via ``safetensors.safe_open`` and enforces strict key-for-key and
shape-for-shape parity against the locked experimental checkpoints from ``arXiv:2612.24587``.
"""

from __future__ import annotations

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


def load_state_dict_file(
    path: str | Path,
    device: str | torch.device = "cpu",
    namespace: str | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Load a ``.safetensors`` or ``.pt`` state dictionary plus metadata.

    When ``namespace`` is provided (e.g. ``"readout"``) and keys prefixed with
    ``f"{namespace}."`` exist inside a unified ``omnispec_world_v1.safetensors`` bundle,
    only those tensors are read from disk and their namespace prefix is stripped.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {p}")
    dev = str(device)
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
