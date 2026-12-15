"""Deterministic physical degradation and sensor outage generators for OmniDeg-Bench & TempWorld-Bench."""

from __future__ import annotations

import cv2
import numpy as np

MECH_NAMES = ("atmos", "particle", "vis_noise", "ir_noise", "illum", "temporal")
OMNIDEG_CONDITIONS = (
    "vis_noise",
    "ir_noise",
    "ir_stripe",
    "ir_low_contrast",
    "vis_ir_noise",
    "extreme_low_light",
    "overexposure_glare",
    "sandstorm",
    "lens_raindrop",
)


def _to_f01(u8: np.ndarray) -> np.ndarray:
    return u8.astype(np.float32) / 255.0


def _to_u8(f01: np.ndarray) -> np.ndarray:
    return np.uint8(np.rint(np.clip(f01, 0.0, 1.0) * 255.0))


def apply_vis_random_noise(vi_u8: np.ndarray, rng: np.random.Generator, sigma_range=(14.0, 52.0)) -> np.ndarray:
    x = _to_f01(vi_u8)
    sigma_read = float(rng.uniform(*sigma_range)) / 255.0
    shot_scale = float(rng.uniform(0.015, 0.065))
    std_map = np.sqrt(np.clip(x, 0.0, 1.0) * (shot_scale ** 2) + (sigma_read ** 2))
    noise = rng.normal(0.0, 1.0, size=x.shape).astype(np.float32) * std_map
    if rng.random() < 0.35:
        noise = 0.65 * noise + 0.35 * cv2.GaussianBlur(noise, (3, 3), sigmaX=0.65)
    return _to_u8(x + noise)


def apply_ir_random_noise(ir_u8: np.ndarray, rng: np.random.Generator, sigma_range=(14.0, 44.0)) -> np.ndarray:
    x = _to_f01(ir_u8)
    sigma = float(rng.uniform(*sigma_range)) / 255.0
    if rng.random() < 0.45:
        lam = float(rng.uniform(18.0, 48.0))
        q = rng.poisson(np.clip(x, 0.0, 1.0) * lam).astype(np.float32) / lam
        out = q + rng.normal(0.0, sigma * 0.55, size=x.shape).astype(np.float32)
    else:
        out = x + rng.normal(0.0, sigma, size=x.shape).astype(np.float32)
    return _to_u8(out)


def apply_ir_stripe_noise(ir_u8: np.ndarray, rng: np.random.Generator, amp_range=(16.0, 38.0)) -> np.ndarray:
    x = _to_f01(ir_u8)
    h, w = x.shape[:2]
    amp = float(rng.uniform(*amp_range)) / 255.0
    col_off = rng.normal(0.0, amp, size=(1, w)).astype(np.float32)
    col_gain = 1.0 + rng.normal(0.0, amp * 0.55, size=(1, w)).astype(np.float32)
    if x.ndim == 3:
        col_off = col_off[..., None]
        col_gain = col_gain[..., None]
    out = x * col_gain + col_off
    return _to_u8(out)


def apply_ir_low_contrast(ir_u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = _to_f01(ir_u8)
    mean_v = float(x.mean())
    scale = float(rng.uniform(0.24, 0.52))
    shift = float(rng.uniform(-0.08, 0.14))
    out = (x - mean_v) * scale + np.clip(mean_v + shift, 0.10, 0.72)
    return _to_u8(out)


def apply_extreme_low_light(vi_u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = _to_f01(vi_u8)
    gamma = float(rng.uniform(1.85, 3.40))
    gain = float(rng.uniform(0.09, 0.26))
    dark = np.power(np.clip(x, 1e-5, 1.0), gamma) * gain
    dark = dark + rng.normal(0.0, float(rng.uniform(4.0, 15.0)) / 255.0, size=dark.shape).astype(np.float32)
    return _to_u8(dark)


def apply_overexposure_glare(vi_u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = _to_f01(vi_u8)
    h, w = x.shape[:2]
    out = x * float(rng.uniform(1.08, 1.32))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = float(rng.uniform(0.22, 0.78)) * w, float(rng.uniform(0.22, 0.78)) * h
    rad = float(rng.uniform(0.16, 0.32)) * min(h, w)
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    core = np.exp(-0.5 * (dist / max(rad * 0.38, 1.0)) ** 2)
    halo = 1.0 / (1.0 + (dist / max(rad * 0.72, 1.0)) ** 2.1)
    glare = np.clip((0.75 * core + 0.55 * halo) * float(rng.uniform(1.2, 1.85)), 0.0, 1.5)[..., None]
    return _to_u8(out + glare)


def apply_sandstorm(vi_u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = _to_f01(vi_u8)
    h, w = x.shape[:2]
    depth = np.linspace(float(rng.uniform(0.85, 1.2)), float(rng.uniform(0.4, 0.75)), h, dtype=np.float32)[:, None]
    beta_rgb = np.array([0.8, 1.15, 1.9], dtype=np.float32)[None, None, :]
    t_rgb = np.clip(np.exp(-depth[..., None] * beta_rgb), 0.1, 0.85)
    air = np.array([0.84, 0.64, 0.34], dtype=np.float32)[None, None, :]
    return _to_u8(x * t_rgb + air * (1.0 - t_rgb))


def apply_lens_raindrops(vi_u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = _to_f01(vi_u8)
    h, w = x.shape[:2]
    blur = cv2.GaussianBlur(x, (0, 0), sigmaX=max(5.0, min(h, w) * 0.022))
    out = x.copy()
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for _ in range(int(rng.integers(14, 28))):
        cx, cy = float(rng.uniform(0.08, 0.92)) * w, float(rng.uniform(0.08, 0.92)) * h
        rx = float(rng.uniform(0.025, 0.062)) * min(h, w)
        ry = rx * float(rng.uniform(0.9, 1.3))
        x0, x1 = max(0, int(cx - rx * 1.3)), min(w, int(cx + rx * 1.3) + 1)
        y0, y1 = max(0, int(cy - ry * 1.3)), min(h, int(cy + ry * 1.3) + 1)
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        dx = (xx[y0:y1, x0:x1] - cx) / max(rx, 1.0)
        dy = (yy[y0:y1, x0:x1] - cy) / max(ry, 1.0)
        r2 = dx * dx + dy * dy
        alpha = np.clip((1.0 - r2) * 2.2, 0.0, 1.0)[..., None]
        patch = blur[y0:y1, x0:x1]
        refract = 0.68 * patch[::-1, ::-1, :] + 0.32 * patch
        out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1.0 - 0.88 * alpha) + refract * (0.88 * alpha)
    return _to_u8(out)


def generate_omnideg_sample(
    clean_vi_u8: np.ndarray,
    clean_ir_u8: np.ndarray,
    condition: str,
    seed: int = 27,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically apply one of the 9 OmniDeg-Bench corruptions to a clean VIS/IR pair."""
    rng = np.random.default_rng(seed)
    vi, ir = clean_vi_u8.copy(), clean_ir_u8.copy()
    if condition == "vis_noise":
        vi = apply_vis_random_noise(vi, rng)
    elif condition == "ir_noise":
        ir = apply_ir_random_noise(ir, rng)
    elif condition == "ir_stripe":
        ir = apply_ir_stripe_noise(ir, rng)
    elif condition == "ir_low_contrast":
        ir = apply_ir_low_contrast(ir, rng)
    elif condition == "vis_ir_noise":
        vi = apply_vis_random_noise(vi, rng, sigma_range=(16.0, 44.0))
        ir = apply_ir_stripe_noise(ir, rng, amp_range=(14.0, 32.0))
    elif condition == "extreme_low_light":
        vi = apply_extreme_low_light(vi, rng)
    elif condition == "overexposure_glare":
        vi = apply_overexposure_glare(vi, rng)
    elif condition == "sandstorm":
        vi = apply_sandstorm(vi, rng)
    elif condition == "lens_raindrop":
        vi = apply_lens_raindrops(vi, rng)
    else:
        raise ValueError(f"Unknown OmniDeg condition: {condition}")
    return vi, ir


def apply_modality_blackout(
    vi_seq: list[np.ndarray],
    ir_seq: list[np.ndarray],
    mode: str = "ir_blackout",
    outage_start: int = 9,
    outage_len: int = 16,
    seed: int = 27,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Generate deterministic TempWorld-Bench sensor blackouts over [outage_start, outage_start + outage_len).

    Supported modes:
      - 'ir_blackout':   thermal sensor drops out (a_t^ir = 0, a_t^vi = 1)
      - 'vis_blackout':  visible camera drops out (a_t^vi = 0, a_t^ir = 1)
      - 'dual_blackout': both cameras drop out simultaneously (a_t^vi = 0, a_t^ir = 0)

    Note: Synthetic flat-shutter / dark-frame dropout models transient camera blackout events;
    world-model reconstructions during blackouts are visual scene estimates rather than radiometric measurements.
    """
    if mode not in ("ir_blackout", "vis_blackout", "dual_blackout"):
        raise ValueError(f"Unsupported blackout mode: {mode}")
    rng = np.random.default_rng(seed)
    total_t = len(vi_seq)
    obs_vi = [v.copy() for v in vi_seq]
    obs_ir = [i.copy() for i in ir_seq]
    # availability [T, 2] -> col 0 = VIS, col 1 = IR
    availability = np.ones((total_t, 2), dtype=np.float32)
    plate_ir = float(rng.uniform(0.02, 0.12))
    for t in range(max(0, outage_start), min(total_t, outage_start + outage_len)):
        if mode in ("vis_blackout", "dual_blackout"):
            availability[t, 0] = 0.0
            obs_vi[t] = _to_u8(rng.normal(0.01, 0.004, size=obs_vi[t].shape).astype(np.float32))
        if mode in ("ir_blackout", "dual_blackout"):
            availability[t, 1] = 0.0
            obs_ir[t] = _to_u8(
                np.full_like(obs_ir[t], plate_ir, dtype=np.float32)
                + rng.normal(0.0, 0.006, size=obs_ir[t].shape).astype(np.float32)
            )
    return obs_vi, obs_ir, availability


def apply_agc_temporal_flicker(
    vi_seq: list[np.ndarray],
    ir_seq: list[np.ndarray],
    modality: str = "both",
    seed: int = 27,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Simulate frame-to-frame Auto-Gain-Control (AGC) exposure pumping across video frames."""
    if modality not in ("vis", "ir", "both"):
        raise ValueError(f"Unsupported AGC modality: {modality}")
    rng = np.random.default_rng(seed)
    total_t = len(vi_seq)
    obs_vi = [v.copy() for v in vi_seq]
    obs_ir = [i.copy() for i in ir_seq]
    gains = np.ones((total_t, 2), dtype=np.float32)
    for t in range(1, total_t):
        if modality in ("vis", "both"):
            gv = float(rng.uniform(0.58, 1.48))
            bv = float(rng.uniform(-0.08, 0.10))
            gains[t, 0] = gv
            obs_vi[t] = _to_u8(_to_f01(obs_vi[t]) * gv + bv)
        if modality in ("ir", "both"):
            gi = float(rng.uniform(0.52, 1.55))
            bi = float(rng.uniform(-0.14, 0.16))
            gains[t, 1] = gi
            obs_ir[t] = _to_u8(_to_f01(obs_ir[t]) * gi + bi)
    return obs_vi, obs_ir, gains
