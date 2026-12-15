"""Deterministic OmniDeg-Bench and TempWorld-Bench degradation and outage generators."""

from omnispec_world.degradations.corruptions import (
    MECH_NAMES,
    OMNIDEG_CONDITIONS,
    apply_agc_temporal_flicker,
    apply_extreme_low_light,
    apply_ir_low_contrast,
    apply_ir_random_noise,
    apply_ir_stripe_noise,
    apply_lens_raindrops,
    apply_modality_blackout,
    apply_overexposure_glare,
    apply_sandstorm,
    apply_vis_random_noise,
    generate_omnideg_sample,
)

__all__ = [
    "MECH_NAMES",
    "OMNIDEG_CONDITIONS",
    "apply_agc_temporal_flicker",
    "apply_extreme_low_light",
    "apply_ir_low_contrast",
    "apply_ir_random_noise",
    "apply_ir_stripe_noise",
    "apply_lens_raindrops",
    "apply_modality_blackout",
    "apply_overexposure_glare",
    "apply_sandstorm",
    "apply_vis_random_noise",
    "generate_omnideg_sample",
]
