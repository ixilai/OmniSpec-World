"""OmniSpec-World: World Models for Visual Fusion — Persistent Scene Estimation under Sensor Degradation."""

from __future__ import annotations

__version__ = "1.0.0"

_LAZY_EXPORTS = {
    "CrossModalBridge": ("omnispec_world.models.cnbdf", "CrossModalBridge"),
    "RankAdapter": ("omnispec_world.models.cnbdf", "RankAdapter"),
    "cnbdf_noise_level": ("omnispec_world.models.cnbdf", "cnbdf_noise_level"),
    "cnbdf_phase_fraction": ("omnispec_world.models.cnbdf", "cnbdf_phase_fraction"),
    "cnbdf_surrogate_risk": ("omnispec_world.models.cnbdf", "cnbdf_surrogate_risk"),
    "vp_precondition": ("omnispec_world.models.cnbdf", "vp_precondition"),
    "OmniSpecWorldReadout": ("omnispec_world.models.readout", "OmniSpecWorldReadout"),
    "build_readout_context": ("omnispec_world.models.readout", "build_readout_context"),
    "build_readout_features": ("omnispec_world.models.readout", "build_readout_features"),
    "colorize_luminance": ("omnispec_world.models.readout", "colorize_luminance"),
    "rgb_to_y": ("omnispec_world.models.readout", "rgb_to_y"),
    "GPUReliabilityNet": ("omnispec_world.models.reliability", "GPUReliabilityNet"),
    "RidgeEnergyProjector": ("omnispec_world.models.reliability", "RidgeEnergyProjector"),
    "CausalThermalEncoder": ("omnispec_world.models.vae_codec", "CausalThermalEncoder"),
    "LowRankConvWeight": ("omnispec_world.models.vae_codec", "LowRankConvWeight"),
    "SharedMultispectralCodec": ("omnispec_world.models.vae_codec", "SharedMultispectralCodec"),
    "CausalWorldDiT": ("omnispec_world.models.world_dit", "CausalWorldDiT"),
}

__all__ = ["__version__", *_LAZY_EXPORTS.keys()]


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        import importlib

        mod_name, attr = _LAZY_EXPORTS[name]
        return getattr(importlib.import_module(mod_name), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
