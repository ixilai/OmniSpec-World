"""Causal 96-D sensor reliability estimator (GPUReliabilityNet) and ridge energy projector."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def phase_motion(previous: torch.Tensor, current: torch.Tensor, outer: bool = False) -> torch.Tensor:
    """Hann-windowed 2D FFT phase correlation returning (dx, dy, log_scale, peak_response)."""
    a, b = previous.float(), current.float()
    h, w = a.shape[-2:]
    hann = (
        torch.hann_window(h, periodic=False, device=a.device)[:, None]
        * torch.hann_window(w, periodic=False, device=a.device)
    )
    if outer:
        ys = torch.arange(h, device=a.device)
        xs = torch.arange(w, device=a.device)
        ring = ((ys < h // 3) | (ys >= h - h // 3))[:, None] | (
            (xs < w // 3) | (xs >= w - w // 3)
        )[None, :]
        hann = hann.sqrt() * ring

    def spectrum(x: torch.Tensor) -> torch.Tensor:
        mean = (
            (x * hann).sum((-2, -1), keepdim=True) / hann.sum().clamp_min(1e-6)
            if outer
            else x.mean((-2, -1), keepdim=True)
        )
        return torch.fft.rfft2((x - mean) * hann)

    cross = spectrum(b) * spectrum(a).conj()
    corr = torch.fft.irfft2(cross / cross.abs().clamp_min(1e-6), s=(h, w))
    flat = corr.flatten(-2)
    peak = flat.argmax(-1)
    y, x = peak // w, peak % w

    def at(i: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
        return flat.gather(-1, ((i % h) * w + j % w)[..., None]).squeeze(-1)

    center = at(y, x)

    def offset(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return ((right - left) * 0.5 / (2.0 * center - left - right).clamp_min(1e-6)).clamp(-0.5, 0.5)

    dx = torch.where(x > w // 2, x - w, x) + offset(at(y, x - 1), at(y, x + 1))
    dy = torch.where(y > h // 2, y - h, y) + offset(at(y - 1, x), at(y + 1, x))
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=a.device),
        torch.linspace(-1.0, 1.0, w, device=a.device),
        indexing="ij",
    )

    def radius(im: torch.Tensor) -> torch.Tensor:
        weight = (im - F.avg_pool2d(im, 3, 1, 1, count_include_pad=False)).abs() * hann
        weight = weight / weight.sum((-1, -2), keepdim=True).clamp_min(1e-6)
        vx = (weight * xx.square()).sum((-1, -2)) - (weight * xx).sum((-1, -2)).square()
        vy = (weight * yy.square()).sum((-1, -2)) - (weight * yy).sum((-1, -2)).square()
        return (vx + vy).clamp_min(1e-4)

    scale = (0.5 * (radius(b).log() - radius(a).log())).clamp(-0.35, 0.35)
    return torch.stack((dx, dy, scale, center.clamp(0.0, 1.0)), dim=-1)


def compensate(previous: torch.Tensor, motion: torch.Tensor) -> torch.Tensor:
    """Rigid translation + isotropic scale warp using border-padded grid sampling."""
    b, c, h, w = previous.shape
    y, x = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=previous.device),
        torch.linspace(-1.0, 1.0, w, device=previous.device),
        indexing="ij",
    )
    scale = (-motion[:, :, 2, None, None]).exp()
    gx = (x - 2.0 * motion[:, :, 0, None, None] / max(w - 1, 1)) * scale
    gy = (y - 2.0 * motion[:, :, 1, None, None] / max(h - 1, 1)) * scale
    grid = torch.stack((gx, gy), -1).reshape(b * c, h, w, 2)
    return F.grid_sample(
        previous.reshape(b * c, 1, h, w),
        grid,
        align_corners=True,
        padding_mode="border",
    ).reshape_as(previous)


class RidgeEnergyProjector(nn.Module):
    """Calibrated ridge regression (lambda=12) on quadratic basis [1, z, |z|, z^2] -> delta_t^m >= 0."""

    def __init__(self, weights: torch.Tensor | None = None, lam: float = 12.0):
        super().__init__()
        self.lam = float(lam)
        if weights is None:
            weights = torch.tensor(
                [[0.0, 0.18, 0.12, 0.05], [0.0, 0.18, 0.12, 0.05]], dtype=torch.float32
            )
        self.register_buffer("weights", weights.float())

    @staticmethod
    def basis(z: torch.Tensor) -> torch.Tensor:
        zf = z.float()
        return torch.stack([torch.ones_like(zf), zf, zf.abs(), zf.square()], dim=-1)

    def forward(self, logits_2d: torch.Tensor) -> torch.Tensor:
        # logits_2d: [B, 2] -> returns [B, 2, 1, 1, 1] non-negative corruption energy
        phi = self.basis(logits_2d)  # [B, 2, 4]
        energy = (phi * self.weights[None, :, :]).sum(dim=-1).clamp_min(0.0)
        return energy[:, :, None, None, None]

    @classmethod
    def fit(cls, logits: torch.Tensor, target_mse: torch.Tensor, lam: float = 12.0) -> "RidgeEnergyProjector":
        """Fit ridge energy weights on Stage-1 calibration latents with lambda=12."""
        phi = cls.basis(logits).double()  # [N, 2, 4]
        y = target_mse.double()           # [N, 2]
        w_out = []
        eye = torch.eye(4, dtype=torch.float64, device=logits.device)
        eye[0, 0] = 0.0
        for m in range(2):
            xm = phi[:, m, :]
            ym = y[:, m : m + 1]
            w = torch.linalg.solve(xm.T @ xm + lam * eye, xm.T @ ym).squeeze(-1)
            w_out.append(w.float())
        return cls(torch.stack(w_out, dim=0), lam=lam)


class GPUReliabilityNet(nn.Module):
    """Causal 96-feature reliability estimator (zero future frames).

    Combines Hann-windowed 2D FFT phase correlation, a two-layer 8->16->16 SiLU spatial
    innovation stem, and seven spatial quantiles [0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99]
    projected into a 96-D LayerNorm+SiLU representation predicting per-modality corruption
    logits and six physical mechanism probabilities.
    """

    def __init__(self, in_features: int = 193, num_mechanisms: int = 6):
        super().__init__()
        self.innovation = nn.Sequential(
            nn.Conv2d(8, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.SiLU(),
        )
        self.register_buffer(
            "quantiles", torch.tensor([0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99])
        )
        self.backbone_96d = nn.Sequential(
            nn.Linear(in_features, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
        )
        self.state_head = nn.Linear(96, 3)            # [clean_joint, deg_vis, deg_ir]
        self.mech_head = nn.Linear(96, num_mechanisms) # 6-D mechanism logits

    def extract_causal_statistics(self, clip: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute strictly causal statistics from prefix clip [B, T_prefix, 2, H, W]."""
        b, t, _, h, w = clip.shape
        small = F.interpolate(
            clip.flatten(0, 1).float(),
            size=(min(h, 96), min(w, 96)),
            mode="bilinear",
            align_corners=False,
        ).reshape(b, t, 2, min(h, 96), min(w, 96))
        cur = small[:, -1]
        history = small[:, :-1] if t > 1 else small
        prev = history.median(1).values
        n = history.size(1)
        a = history.flatten(0, 1)
        target = cur[:, None].expand(-1, n, -1, -1, -1).reshape_as(a)
        motion = phase_motion(a, target, outer=True)
        confidence = motion[..., 3:4].clamp_min(0.005)
        common = (motion * confidence).sum(1) / confidence.sum(1)
        aligned = compensate(a, common[:, None].expand(-1, 2, -1)).reshape_as(history)
        predicted = aligned.median(1).values
        diff = cur - predicted
        scale = cur.new_tensor([w / cur.size(-1), h / cur.size(-2), 1.0, 1.0])
        ego = common.reshape(b, n, 4)[:, -1] * scale
        fields = torch.cat([cur, predicted, diff, diff.abs()], dim=1)

        feats = []
        height, width = cur.shape[-2:]
        cy = slice(height // 3, height - height // 3)
        cx = slice(width // 3, width - width // 3)
        ring = torch.ones((height, width), device=cur.device, dtype=torch.bool)
        ring[cy, cx] = False

        def descr(v: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
            vf, uf = v.flatten(2), u.flatten(2)
            qa = torch.quantile(vf, self.quantiles, dim=-1).permute(1, 2, 0)
            qb = torch.quantile(uf, self.quantiles, dim=-1).permute(1, 2, 0)
            delta = vf - uf
            vals = torch.stack(
                [
                    vf.mean(-1),
                    vf.std(-1, correction=0),
                    uf.std(-1, correction=0),
                    vf.std(-1, correction=0) / (uf.std(-1, correction=0) + 0.012),
                    delta.mean(-1),
                    delta.abs().mean(-1),
                    (vf > 0.98).float().mean(-1) - (uf > 0.98).float().mean(-1),
                    (vf < 0.02).float().mean(-1) - (uf < 0.02).float().mean(-1),
                ],
                dim=-1,
            )
            return torch.cat([qa - qb, vals], dim=-1)

        for cur0, prev0 in (
            (cur, prev),
            (cur[:, :, cy, cx], prev[:, :, cy, cx]),
            (cur[:, :, ring], predicted[:, :, ring]),
        ):
            d = descr(cur0, prev0)
            feats.extend((d.flatten(1), (d[:, 0] - d[:, 1])))

        loc = diff[..., cy, cx].abs().mean((-1, -2))
        bg = diff[:, :, ring].abs().median(-1).values
        feats.extend(
            [
                loc,
                bg,
                loc / (0.01 + bg),
                (diff.abs() / (0.025 + aligned.std(1, unbiased=False))).mean((-1, -2)),
                common.reshape(b, n, 4).mean(1) / common.new_tensor([width, height, 1.0, 1.0]),
            ]
        )
        raw_vec = torch.cat(feats, dim=1)
        return raw_vec, F.adaptive_avg_pool2d(fields, (32, 32)), ego

    def forward(self, clip: torch.Tensor) -> dict[str, torch.Tensor]:
        """Causal forward pass over prefix clip [B, T_prefix, 2, H, W] (no future frames)."""
        physical, fields, ego = self.extract_causal_statistics(clip)
        views = []
        for z in (fields, F.avg_pool2d(fields, 2)):
            h = self.innovation(z)
            views.extend([h.mean((-2, -1)), h.amax((-2, -1))])
        cat = torch.cat([physical.clamp(-12.0, 12.0), *views], dim=1)
        # Pad or slice deterministically if custom in_features differs
        expected = self.backbone_96d[0].in_features
        if cat.shape[1] < expected:
            cat = F.pad(cat, (0, expected - cat.shape[1]))
        elif cat.shape[1] > expected:
            cat = cat[:, :expected]
        feat_96d = self.backbone_96d(cat)
        state_logits = self.state_head(feat_96d)
        mech_probs = torch.sigmoid(self.mech_head(feat_96d))
        sensor_logits = state_logits[:, 1:3] - state_logits[:, 0:1]
        return {
            "features_96d": feat_96d,
            "state_logits": state_logits,
            "sensor_logits": sensor_logits,
            "mechanism_probs": mech_probs,
            "ego_motion": ego,
        }


class TemporalReliabilityMember(nn.Module):
    """Single member of the calibrated 8-member temporal reliability ensemble."""

    def __init__(self, in_features: int = 277):
        super().__init__()
        self.innovation = nn.Sequential(
            nn.Conv2d(8, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.SiLU(),
        )
        self.register_buffer(
            "quantiles", torch.tensor([0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99])
        )
        self.classifier = nn.Sequential(
            nn.Linear(in_features, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, 3),
        )

    def forward(self, physical_norm: torch.Tensor, fields: torch.Tensor) -> torch.Tensor:
        views = []
        for z in (fields, F.avg_pool2d(fields, 2)):
            h = self.innovation(z)
            views.extend([h.mean((-2, -1)), h.amax((-2, -1))])
        cat = torch.cat([physical_norm, *views], dim=1)
        return self.classifier(cat)


class CalibratedRidgeProjector(nn.Module):
    """Calibrated quadratic ridge projector mapping 15-D normalized reliability summary -> delta >= 0."""

    def __init__(self, feature_dim: int = 15):
        super().__init__()
        self.register_buffer("mean", torch.zeros(feature_dim))
        self.register_buffer("scale", torch.ones(feature_dim))
        self.register_buffer("coef", torch.zeros(1 + 3 * feature_dim, 2))

    def forward(self, x15: torch.Tensor) -> torch.Tensor:
        z = ((x15.float() - self.mean) / self.scale.clamp_min(1e-6)).clamp(-10.0, 10.0)
        ones = torch.ones((z.shape[0], 1), device=z.device, dtype=z.dtype)
        basis = torch.cat([ones, z, z.abs(), z.square()], dim=1)
        return (basis @ self.coef).clamp_min(0.0)


class CalibratedTemporalReliabilityEnsemble(nn.Module):
    """Released 8-member calibrated temporal reliability ensemble + ridge projector (95 tensors).

    Matches ``omnispec_reliability_v3_temporal.safetensors`` (245,878 params) with ``strict=True``.
    """

    def __init__(
        self,
        num_members: int = 8,
        physical_dim: int = 213,
        in_features: int = 277,
        ridge_dim: int = 15,
    ):
        super().__init__()
        self.ensemble = nn.ModuleList(
            TemporalReliabilityMember(in_features=in_features) for _ in range(num_members)
        )
        self.register_buffer("input_mean", torch.zeros(physical_dim))
        self.register_buffer("input_scale", torch.ones(physical_dim))
        self.register_buffer("temperature", torch.tensor(1.0))
        self.register_buffer("threshold", torch.tensor(0.0))
        self.ridge = CalibratedRidgeProjector(feature_dim=ridge_dim)

    def forward(self, physical_213: torch.Tensor, fields_8ch: torch.Tensor) -> dict[str, torch.Tensor]:
        normed = ((physical_213.float() - self.input_mean) / self.input_scale.clamp_min(1e-6)).clamp(-12.0, 12.0)
        member_logits = torch.stack([m(normed, fields_8ch.float()) for m in self.ensemble], dim=0)
        mean_logits = member_logits.mean(dim=0) / self.temperature.clamp_min(1e-4)
        probs = torch.softmax(mean_logits, dim=-1)
        sensor_logits = mean_logits[:, 1:3] - mean_logits[:, 0:1]
        return {
            "state_logits": mean_logits,
            "state_probs": probs,
            "sensor_logits": sensor_logits,
            "member_logits": member_logits,
            "active_mask": (probs[:, 1:3] > self.threshold),
        }
