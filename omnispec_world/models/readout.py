"""Modality-asymmetric zero-phase 2-stage cascade and signed 2-scale band-bounded readout."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

READOUT_FEAT_CH = 20  # 16 RGB/IR/World/Phase features + 4 spatial physics cues
READOUT_CTX_DIM = 34  # 25 5-ch stats + 2 peak phases + 6 mechanism scores + 1 exposure scalar beta
NUM_MECH = 6


def rgb_to_y(rgb: torch.Tensor) -> torch.Tensor:
    w = rgb.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]
    return (rgb * w).sum(dim=1, keepdim=True)


def reflect16(x: torch.Tensor) -> torch.Tensor:
    """Reflect-pad spatial dimensions up to the next multiple of 16."""
    h, w = x.shape[-2:]

    def indices(n: int) -> torch.Tensor:
        i = torch.arange((n + 15) // 16 * 16, device=x.device)
        if n == 1:
            return torch.zeros_like(i)
        i = i % (2 * (n - 1))
        return torch.minimum(i, 2 * (n - 1) - i)

    return x.index_select(-2, indices(h)).index_select(-1, indices(w))


def colorize_luminance(
    y: torch.Tensor,
    observed_rgb: torch.Tensor,
    world_rgb: torch.Tensor,
    visible_trust: torch.Tensor,
) -> torch.Tensor:
    """Gamut-safe YCbCr chrominance transfer preserving fused luminance y exactly."""
    world_up = F.interpolate(world_rgb.float(), size=y.shape[-2:], mode="bilinear", align_corners=False)
    rgb = torch.lerp(world_up, observed_rgb.float(), visible_trust.float())
    luma = rgb_to_y(rgb)
    chroma = rgb - luma
    positive = chroma.amax(dim=1, keepdim=True).clamp_min(1e-7)
    negative = (-chroma.amin(dim=1, keepdim=True)).clamp_min(1e-7)
    scale = torch.minimum((1.0 - y) / positive, y / negative).clamp(0.0, 1.0)
    return (y + scale * chroma).clamp(0.0, 1.0)


@torch.no_grad()
def compute_spatial_physics_cues(obs_rgb: torch.Tensor, obs_ir: torch.Tensor) -> torch.Tensor:
    """Extract 4 pixel-aligned physical cue maps [B, 4, H, W]: [vis_noise, ir_noise, ir_stripe, illum_ext]."""
    obs_rgb = obs_rgb.float().clamp(0.0, 1.0)
    obs_ir = obs_ir.float().clamp(0.0, 1.0)
    y = rgb_to_y(obs_rgb)

    def _avg(t: torch.Tensor, k: int) -> torch.Tensor:
        mode = "reflect" if min(t.shape[-2:]) > k // 2 else "replicate"
        return F.avg_pool2d(F.pad(t, (k // 2,) * 4, mode=mode), k, 1)

    v_hf = (y - _avg(y, 3)).abs()
    v_mf = (_avg(y, 3) - _avg(y, 9)).abs()
    vis_noise = _avg((v_hf / (v_mf + 0.015) - 0.55).clamp(0.0, 2.5) / 2.5, 7)

    i_hf = (obs_ir - _avg(obs_ir, 3)).abs()
    i_mf = (_avg(obs_ir, 3) - _avg(obs_ir, 9)).abs()
    ir_noise = _avg((i_hf / (i_mf + 0.015) - 0.55).clamp(0.0, 2.5) / 2.5, 7)

    ir_dx = F.pad(obs_ir.diff(dim=-1).abs(), (0, 1, 0, 0), mode="replicate")
    ir_dy = F.pad(obs_ir.diff(dim=-2).abs(), (0, 0, 0, 1), mode="replicate")
    pad_mode = "reflect" if (obs_ir.shape[-2] > 7 and obs_ir.shape[-1] > 1) else "replicate"
    dx_v = F.avg_pool2d(F.pad(ir_dx, (1, 1, 7, 7), mode=pad_mode), (15, 3), 1)
    dy_v = F.avg_pool2d(F.pad(ir_dy, (1, 1, 7, 7), mode=pad_mode), (15, 3), 1)
    ir_stripe = (((dx_v - dy_v).abs() / (dx_v + dy_v + 0.008)) * (dx_v / 0.025).clamp(0.0, 1.0)).clamp(0.0, 1.0)

    dark_px = ((0.08 - y) / 0.08).clamp(0.0, 1.0)
    glare_px = ((obs_rgb.amax(dim=1, keepdim=True) - 0.90) / 0.10).clamp(0.0, 1.0)
    illum_ext = _avg(torch.maximum(dark_px, glare_px), 9).clamp(0.0, 1.0)
    return torch.cat((vis_noise, ir_noise, ir_stripe, illum_ext), dim=1)


def build_readout_features(
    observed_rgb: torch.Tensor,
    observed_ir: torch.Tensor,
    world_rgb: torch.Tensor,
    world_ir: torch.Tensor,
    phase: torch.Tensor,
) -> torch.Tensor:
    """Construct 20-channel native-resolution Stage-A1 input tensor [B, 20, H, W]."""
    size = observed_rgb.shape[-2:]
    w_rgb = F.interpolate(world_rgb.float(), size=size, mode="bilinear", align_corners=False).clamp(0.0, 1.0)
    w_ir = F.interpolate(world_ir.float(), size=size, mode="bilinear", align_corners=False).clamp(0.0, 1.0)
    ph = F.interpolate(phase.float(), size=size, mode="bilinear", align_corners=False).clamp(0.0, 1.0)
    o_rgb = observed_rgb.float().clamp(0.0, 1.0)
    o_ir = observed_ir.float().clamp(0.0, 1.0)
    o_y = rgb_to_y(o_rgb)
    w_y = rgb_to_y(w_rgb)
    base16 = torch.cat(
        (o_rgb, o_y, o_ir, w_rgb, w_y, w_ir, w_rgb - o_rgb, w_ir - o_ir, ph),
        dim=1,
    )
    cues4 = compute_spatial_physics_cues(o_rgb, o_ir)
    return torch.cat((base16, cues4), dim=1)


@torch.no_grad()
def build_readout_context(
    observed_rgb: torch.Tensor,
    observed_ir: torch.Tensor,
    world_rgb_or_y: torch.Tensor,
    phase: torch.Tensor,
    mech_probs: torch.Tensor | None = None,
    exposure_beta: torch.Tensor | float = 0.0,
) -> torch.Tensor:
    """Construct 34-D FiLM context vector [B, 34]:
      [0:25]  5-channel (R, G, B, IR, world_Y) mean, std, q10, q50, q90
      [25:27] peak spatial phase (phi_max^vi, phi_max^ir)
      [27:33] 6-D mechanism posterior
      [33]    exposure control scalar beta (active when > 0.05)
    """
    size = observed_rgb.shape[-2:]
    w_in = F.interpolate(world_rgb_or_y.float(), size=size, mode="bilinear", align_corners=False).clamp(0.0, 1.0)
    world_y = rgb_to_y(w_in) if w_in.shape[1] == 3 else w_in[:, :1]
    frame = torch.cat((observed_rgb.float(), observed_ir.float(), world_y), dim=1).flatten(2)
    quantiles = []
    for q in (0.1, 0.5, 0.9):
        idx = (frame.shape[-1] - 1) * q
        lo = int(idx)
        val = frame.kthvalue(lo + 1, dim=-1).values
        if lo != idx:
            val = val.lerp(frame.kthvalue(lo + 2, dim=-1).values, idx - lo)
        quantiles.append(val)
    stats25 = torch.stack((frame.mean(-1), frame.std(-1, correction=0), *quantiles), dim=-1).flatten(1)
    pmax2 = phase.float().amax(dim=(-2, -1))
    b = stats25.shape[0]
    if mech_probs is None:
        mech6 = stats25.new_zeros((b, NUM_MECH))
    else:
        mech6 = mech_probs.to(device=stats25.device, dtype=stats25.dtype).reshape(b, NUM_MECH).clamp(0.0, 1.0)
    if isinstance(exposure_beta, (int, float)):
        beta1 = stats25.new_full((b, 1), float(exposure_beta)).clamp(0.0, 1.0)
    else:
        beta1 = exposure_beta.to(device=stats25.device, dtype=stats25.dtype).reshape(b, 1).clamp(0.0, 1.0)
    return torch.cat((stats25, pmax2, mech6, beta1), dim=1)


def gaussian_blur_5x5(x: torch.Tensor) -> torch.Tensor:
    """Separable reflect-padded 5x5 binomial Gaussian filter (1, 4, 6, 4, 1) / 16."""
    k1 = x.new_tensor([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
    k2 = (k1[:, None] * k1[None, :]).view(1, 1, 5, 5).repeat(x.shape[1], 1, 1, 1)
    mode = "reflect" if min(x.shape[-2:]) > 2 else "replicate"
    return F.conv2d(F.pad(x, (2, 2, 2, 2), mode=mode), k2, groups=x.shape[1])


def box_filter(x: torch.Tensor, radius: int = 3) -> torch.Tensor:
    k = 2 * radius + 1
    mode = "reflect" if min(x.shape[-2:]) > radius else "replicate"
    return F.avg_pool2d(F.pad(x, (radius, radius, radius, radius), mode=mode), k, 1)


def sobel_magnitude(y: torch.Tensor) -> torch.Tensor:
    kx = y.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
    ky = y.new_tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]]).view(1, 1, 3, 3)
    mode = "reflect" if min(y.shape[-2:]) > 1 else "replicate"
    yp = F.pad(y, (1, 1, 1, 1), mode=mode)
    gx = F.conv2d(yp, kx)
    gy = F.conv2d(yp, ky)
    return torch.sqrt(gx * gx + gy * gy + 1e-8)


class FastResNAFBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels)
        self.dw = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.pw1 = nn.Conv2d(channels, 2 * channels, 1)
        self.ca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels, 1), nn.Sigmoid())
        self.pw2 = nn.Conv2d(channels, channels, 1)
        self.norm2 = nn.GroupNorm(8, channels)
        self.ffn = nn.Sequential(nn.Conv2d(channels, 2 * channels, 1), nn.SiLU(), nn.Conv2d(2 * channels, channels, 1))
        self.scale1 = nn.Parameter(torch.full((1, channels, 1, 1), 0.25))
        self.scale2 = nn.Parameter(torch.full((1, channels, 1, 1), 0.25))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.pw1(self.dw(self.norm1(x))).chunk(2, dim=1)
        gate = a * F.silu(b)
        x = x + self.scale1 * self.pw2(gate * self.ca(gate))
        return x + self.scale2 * self.ffn(self.norm2(x))


class BoundedFiLMUNet(nn.Module):
    """4-scale NAF-UNet with bounded tanh FiLM conditioning."""

    def __init__(self, in_ch: int, widths=(48, 96, 192, 256), depths=(2, 2, 3, 4), ctx_dim: int = READOUT_CTX_DIM):
        super().__init__()
        self.widths = widths
        self.film_widths = (*reversed(widths[1:]), widths[0])
        self.entry = nn.Conv2d(in_ch, widths[0], 3, padding=1)
        self.enc = nn.ModuleList(
            nn.Sequential(*(FastResNAFBlock(w) for _ in range(n)))
            for w, n in zip(widths, depths)
        )
        self.down = nn.ModuleList(nn.Conv2d(a, b, 2, stride=2) for a, b in zip(widths, widths[1:]))
        self.up = nn.ModuleList(
            nn.Sequential(nn.Conv2d(b, 4 * a, 1), nn.PixelShuffle(2))
            for a, b in zip(widths, widths[1:])
        )
        self.dec = nn.ModuleList(
            nn.Sequential(FastResNAFBlock(w), FastResNAFBlock(w)) for w in widths[:-1]
        )
        self.scene = nn.Sequential(
            nn.Linear(ctx_dim, 96),
            nn.SiLU(),
            nn.Linear(96, 2 * sum(self.film_widths)),
        )
        nn.init.zeros_(self.scene[-1].weight)
        nn.init.zeros_(self.scene[-1].bias)

    @staticmethod
    def _film(x: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
        scale, shift = coeff.to(x.dtype).chunk(2, dim=1)
        scale = 0.5 * scale.tanh()
        shift = 0.5 * shift.tanh()
        return x * (1.0 + scale[..., None, None]) + shift[..., None, None]

    def forward(self, x_in: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        cond = self.scene(context.float()).split(tuple(2 * w for w in self.film_widths), dim=1)
        h, w = x_in.shape[-2:]
        x = self.entry(reflect16(x_in))
        skips = []
        for enc, down in zip(self.enc, self.down):
            x = enc(x)
            skips.append(x)
            x = down(x)
        x = self.enc[-1](self._film(x, cond[0]))
        for k, affine in zip((2, 1, 0), cond[1:]):
            x = self._film(self.dec[k](self.up[k](x) + skips[k]), affine)
        return x[..., :h, :w]


class OmniSpecWorldReadout(nn.Module):
    """Unified OmniSpec-World Native-Resolution Restoration Cascade and Signed Band Readout (9.52M params).

    - Modality-Asymmetric Zero-Phase Bypass:
        active_vi = (phi_max^vi > 0) | (beta > 0.05)
        active_ir = (phi_max^ir > 0)
      Inactive streams bypass Stage A1 & A2 bit-identically (r2^m == obs^m with 0.0 max diff).
    - Signed Two-Scale Band-Bounded Readout:
      Decomposes restored luminances via B1 = I - G and B2 = G - G^3, routes dominant signed bands
      via temperature-scaled Sobel (tau1=12) and 7x7 std (tau2=9) contrasts, and clamps injected
      bands strictly within pointwise source envelopes C_j = max_m |B_j r2^m| + 1e-4.
    """

    def __init__(self, widths=(48, 96, 192, 256), depths=(2, 2, 3, 4)):
        super().__init__()
        w0 = widths[0]
        self.unet1 = BoundedFiLMUNet(READOUT_FEAT_CH, widths=widths, depths=depths, ctx_dim=READOUT_CTX_DIM)
        self.head1 = nn.Conv2d(w0, 6, 3, padding=1)
        nn.init.normal_(self.head1.weight, std=0.02)
        nn.init.zeros_(self.head1.bias)

        self.h1_proj = nn.Conv2d(w0, 16, 1)
        self.unet2 = BoundedFiLMUNet(37, widths=widths, depths=depths, ctx_dim=READOUT_CTX_DIM)
        self.head2 = nn.Conv2d(w0, 6, 3, padding=1)
        nn.init.normal_(self.head2.weight, std=0.02)
        nn.init.zeros_(self.head2.bias)

        self.fuse_head = nn.Sequential(
            nn.Conv2d(w0 + 7, w0, 3, padding=1),
            nn.SiLU(),
            FastResNAFBlock(w0),
            FastResNAFBlock(w0),
            nn.Conv2d(w0, 3, 3, padding=1),
        )
        nn.init.normal_(self.fuse_head[-1].weight, std=0.02)
        with torch.no_grad():
            self.fuse_head[-1].bias.copy_(torch.tensor([1.35, 0.0, 0.0]))

        # Keep attribute names compatible with trained OmniSpec-World readout checkpoints
        self.petrovic_head = nn.Sequential(
            nn.Conv2d(w0 + 9, 32, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 4, 3, padding=1),
        )
        nn.init.zeros_(self.petrovic_head[-1].weight)
        nn.init.zeros_(self.petrovic_head[-1].bias)
        self.petrovic_gain = nn.Parameter(torch.tensor([-2.0, -2.0]))

    def restore_cascade(self, features: torch.Tensor, context: torch.Tensor):
        obs_rgb = features[:, 0:3].float()
        obs_ir = features[:, 4:5].float()
        world_rgb = features[:, 5:8].float()
        world_ir = features[:, 9:10].float()
        phase = features[:, 14:16].float()
        cues = features[:, 16:20].float()

        beta = context[:, 33:34, None, None].float()
        active_vi = (context[:, 25:26, None, None] > 0.0) | (beta > 0.05)
        active_ir = context[:, 26:27, None, None] > 0.0

        h1 = self.unet1(features, context)
        o1 = self.head1(h1).float()
        rej1_vi, rej1_ir = o1[:, 0:1], o1[:, 1:2]
        d1_rgb, d1_ir = o1[:, 2:5], o1[:, 5:6]
        c1_rgb = (0.5 * (obs_rgb + world_rgb) + 1.15 * d1_rgb.tanh()).clamp(0.0, 1.0)
        c1_ir = (obs_ir + 1.15 * d1_ir.tanh()).clamp(0.0, 1.0)
        t1_vi = torch.where(active_vi, (-rej1_vi).sigmoid(), 1.0)
        t1_ir = torch.where(active_ir, (-rej1_ir).sigmoid(), 1.0)
        r1_rgb = torch.where(active_vi, c1_rgb.lerp(obs_rgb, t1_vi), obs_rgb)
        r1_ir = torch.where(active_ir, c1_ir.lerp(obs_ir, t1_ir), obs_ir)

        r1_y = rgb_to_y(r1_rgb)
        in2 = torch.cat(
            (r1_rgb, r1_y, r1_ir, obs_rgb, world_rgb, world_ir, r1_rgb - obs_rgb, phase, self.h1_proj(h1).float(), cues),
            dim=1,
        )
        h2 = self.unet2(in2, context)
        o2 = self.head2(h2).float()
        rej2_vi, rej2_ir = o2[:, 0:1], o2[:, 1:2]
        d2_rgb, d2_ir = o2[:, 2:5], o2[:, 5:6]
        c2_rgb = (r1_rgb + 1.15 * d2_rgb.tanh()).clamp(0.0, 1.0)
        c2_ir = (r1_ir + 1.15 * d2_ir.tanh()).clamp(0.0, 1.0)
        t2_vi = torch.where(active_vi, (-rej2_vi).sigmoid(), 1.0)
        t2_ir = torch.where(active_ir, (-rej2_ir).sigmoid(), 1.0)
        # Note: inactive streams return obs_rgb / obs_ir directly without re-clamping rounding drift
        r2_rgb = torch.where(active_vi, c2_rgb.lerp(r1_rgb, t2_vi).clamp(0.0, 1.0), obs_rgb)
        r2_ir = torch.where(active_ir, c2_ir.lerp(r1_ir, t2_ir).clamp(0.0, 1.0), obs_ir)
        trust = torch.cat((t1_vi * t2_vi, t1_ir * t2_ir), dim=1)
        return h2, trust, r1_rgb, r1_ir, r2_rgb, r2_ir

    def compute_bounded_bands(
        self, h2: torch.Tensor, r2_rgb: torch.Tensor, r2_ir: torch.Tensor, features: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Compute base luminance, signed two-scale band targets, and pointwise source envelopes."""
        r_y = rgb_to_y(r2_rgb)
        phase = features[:, 14:16].float()
        fuse_in = torch.cat((h2, r2_rgb, r_y, r2_ir, phase), dim=1)
        alpha_max, mix, detail = self.fuse_head(fuse_in).float().split(1, dim=1)
        base = torch.lerp(torch.lerp(r2_ir, r_y, mix.sigmoid()), torch.maximum(r_y, r2_ir), alpha_max.sigmoid())
        d = detail.tanh()
        mode = "reflect" if min(d.shape[-2:]) > 2 else "replicate"
        high = d - F.avg_pool2d(F.pad(d, (2, 2, 2, 2), mode=mode), 5, 1)
        y_base = (base + 0.22 * high).clamp(0.0, 1.0)

        gv, gi = sobel_magnitude(r_y), sobel_magnitude(r2_ir)
        sv = (box_filter(r_y * r_y, 3) - box_filter(r_y, 3).square()).clamp_min(1e-8).sqrt()
        si = (box_filter(r2_ir * r2_ir, 3) - box_filter(r2_ir, 3).square()).clamp_min(1e-8).sqrt()
        p_in = torch.cat((h2, r_y, r2_ir, y_base, gv, gi, sv, si, phase), dim=1)
        w_dom1, w_dom2, g1_raw, g2_raw = self.petrovic_head(p_in).float().split(1, dim=1)

        b1_v, b1_i, b1_b = gaussian_blur_5x5(r_y), gaussian_blur_5x5(r2_ir), gaussian_blur_5x5(y_base)
        b2_v = gaussian_blur_5x5(gaussian_blur_5x5(b1_v))
        b2_i = gaussian_blur_5x5(gaussian_blur_5x5(b1_i))
        b2_b = gaussian_blur_5x5(gaussian_blur_5x5(b1_b))
        hp1_v, hp1_i, hp1_b = r_y - b1_v, r2_ir - b1_i, y_base - b1_b
        hp2_v, hp2_i, hp2_b = b1_v - b2_v, b1_i - b2_i, b1_b - b2_b

        dom1_v = torch.sigmoid(12.0 * (gv - gi) / (gv + gi + 1e-4) + w_dom1)
        dom2_v = torch.sigmoid(9.0 * (sv - si) / (sv + si + 1e-4) + w_dom2)
        hp1_dom = dom1_v * hp1_v + (1.0 - dom1_v) * hp1_i
        hp2_dom = dom2_v * hp2_v + (1.0 - dom2_v) * hp2_i

        g1 = 1.15 * torch.sigmoid(self.petrovic_gain[0] + g1_raw)
        g2 = 1.15 * torch.sigmoid(self.petrovic_gain[1] + g2_raw)

        cap1 = torch.maximum(hp1_v.abs(), hp1_i.abs()) + 1e-4
        cap2 = torch.maximum(hp2_v.abs(), hp2_i.abs()) + 1e-4
        hp1_tgt = (hp1_b + g1 * (hp1_dom - hp1_b)).clamp(-cap1, cap1)
        hp2_tgt = (hp2_b + g2 * (hp2_dom - hp2_b)).clamp(-cap2, cap2)
        hp_delta = (hp1_tgt - hp1_b) + (hp2_tgt - hp2_b)

        fused_y = (y_base + hp_delta).clamp(0.0, 1.0)
        fused_rgb = colorize_luminance(fused_y, r2_rgb, features[:, 5:8].float(), torch.ones_like(fused_y))
        return {
            "y_base": y_base,
            "hp1_tgt": hp1_tgt,
            "hp2_tgt": hp2_tgt,
            "cap1": cap1,
            "cap2": cap2,
            "gain1": g1,
            "gain2": g2,
            "fused_y": fused_y,
            "fused_rgb": fused_rgb,
        }

    def forward(self, features: torch.Tensor, context: torch.Tensor):
        h2, trust, r1_rgb, r1_ir, r2_rgb, r2_ir = self.restore_cascade(features, context)
        bands = self.compute_bounded_bands(h2, r2_rgb, r2_ir, features)
        return bands["fused_y"], bands["fused_rgb"], trust, r1_rgb, r1_ir, r2_rgb, r2_ir
