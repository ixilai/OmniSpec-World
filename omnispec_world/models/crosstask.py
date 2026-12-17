"""Track E Cross-Task Fusion Readouts (Multi-Focus MFF, Multi-Exposure MEF, Medical MIF).

Extends the CN-BDF phase-transition law and optional frozen 2.54B world-model prior to
symmetric dual-RGB (MFF, MEF) and structural-functional medical (CT/PET/SPECT-MRI) fusion.
Matches the ``crosstask.*`` namespace inside ``omnispec_world_v1`` (253 tensors, 4,942,768 params)
key-for-key (``strict=True``).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


# ---------------------------------------------------------------------------
# Differentiable Physics & Edge-Guided Primitives
# ---------------------------------------------------------------------------
def rgb_to_y(rgb: torch.Tensor) -> torch.Tensor:
    return (0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]).clamp(0.0, 1.0)


def rgb_to_ycbcr(rgb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    y = (0.299 * r + 0.587 * g + 0.114 * b).clamp(0.0, 1.0)
    cb = (-0.168736 * r - 0.331264 * g + 0.5 * b + 0.5).clamp(0.0, 1.0)
    cr = (0.5 * r - 0.418688 * g - 0.081312 * b + 0.5).clamp(0.0, 1.0)
    return y, cb, cr


def ycbcr_to_rgb(y: torch.Tensor, cb: torch.Tensor, cr: torch.Tensor) -> torch.Tensor:
    cb_s = cb - 0.5
    cr_s = cr - 0.5
    r = y + 1.402 * cr_s
    g = y - 0.344136 * cb_s - 0.714136 * cr_s
    b = y + 1.772 * cb_s
    return torch.cat([r, g, b], dim=1).clamp(0.0, 1.0)


def ycbcr_to_rgb_gamut_safe(y: torch.Tensor, cb: torch.Tensor, cr: torch.Tensor) -> torch.Tensor:
    """Exact BT.601 luminance-preserving sRGB gamut projection (zero luminance drift)."""
    cb_s = cb - 0.5
    cr_s = cr - 0.5
    dr = 1.402 * cr_s
    dg = -0.344136 * cb_s - 0.714136 * cr_s
    db = 1.772 * cb_s
    d = torch.cat([dr, dg, db], dim=1)
    s_hi = torch.where(d > 1e-6, (1.0 - y) / d.clamp_min(1e-6), torch.ones_like(d))
    s_lo = torch.where(d < -1e-6, y / (-d).clamp_min(1e-6), torch.ones_like(d))
    s = torch.minimum(s_hi, s_lo).amin(dim=1, keepdim=True).clamp(0.0, 1.0)
    return (y + s * d).clamp(0.0, 1.0)


def box_filter(x: torch.Tensor, radius: int) -> torch.Tensor:
    k = 2 * radius + 1
    if min(x.shape[-2:]) <= radius:
        return F.avg_pool2d(F.pad(x, (radius, radius, radius, radius), mode="replicate"), k, 1)
    return F.avg_pool2d(F.pad(x, (radius, radius, radius, radius), mode="reflect"), k, 1)


def guided_filter(guide: torch.Tensor, src: torch.Tensor, radius: int = 4, eps: float = 1e-3) -> torch.Tensor:
    """Differentiable single-channel edge-preserving guided filter."""
    mean_i = box_filter(guide, radius)
    mean_p = box_filter(src, radius)
    mean_ip = box_filter(guide * src, radius)
    cov_ip = mean_ip - mean_i * mean_p
    mean_ii = box_filter(guide * guide, radius)
    var_i = (mean_ii - mean_i * mean_i).clamp_min(0.0)
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    return box_filter(a, radius) * guide + box_filter(b, radius)


def fast_guided_filter(
    i_lr: torch.Tensor, p_lr: torch.Tensor, i_hr: torch.Tensor, radius: int = 2, eps: float = 2e-2
) -> torch.Tensor:
    """Scale-invariant differentiable Fast Guided Filter for edge-aligned upsampling."""
    mean_i = box_filter(i_lr, radius)
    mean_p = box_filter(p_lr, radius)
    cov_ip = box_filter(i_lr * p_lr, radius) - mean_i * mean_p
    var_i = (box_filter(i_lr * i_lr, radius) - mean_i * mean_i).clamp_min(0.0)
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    mean_a = F.interpolate(box_filter(a, radius), size=i_hr.shape[-2:], mode="bilinear", align_corners=False)
    mean_b = F.interpolate(box_filter(b, radius), size=i_hr.shape[-2:], mode="bilinear", align_corners=False)
    return mean_a * i_hr + mean_b


def sobel_grad(y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    kx = y.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
    ky = y.new_tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]]).view(1, 1, 3, 3)
    mode = "reflect" if min(y.shape[-2:]) > 1 else "replicate"
    yp = F.pad(y, (1, 1, 1, 1), mode=mode)
    gx = F.conv2d(yp, kx)
    gy = F.conv2d(yp, ky)
    mag = torch.sqrt(gx * gx + gy * gy + 1e-8)
    return gx, gy, mag


def compute_multiscale_focus_cues(ya: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
    """Multi-scale optical focus-physics evidence tensor [B, 14, H, W] across r in {2, 5, 11, 21}."""

    def _sml(y: torch.Tensor) -> torch.Tensor:
        mode = "reflect" if min(y.shape[-2:]) > 1 else "replicate"
        yp = F.pad(y, (1, 1, 1, 1), mode=mode)
        lx = (2.0 * yp[:, :, 1:-1, 1:-1] - yp[:, :, 1:-1, :-2] - yp[:, :, 1:-1, 2:]).abs()
        ly = (2.0 * yp[:, :, 1:-1, 1:-1] - yp[:, :, :-2, 1:-1] - yp[:, :, 2:, 1:-1]).abs()
        return lx + ly

    _, _, ga = sobel_grad(ya)
    _, _, gb = sobel_grad(yb)
    sa = _sml(ya)
    sb = _sml(yb)

    cues = [ga, gb, sa, sb]
    eps = 1e-4
    for r in (2, 5, 11, 21):
        ea = box_filter(ga * ga, r)
        eb = box_filter(gb * gb, r)
        ten_diff = (ea - eb) / (ea + eb + eps)
        ma = box_filter(sa, r)
        mb = box_filter(sb, r)
        sml_diff = (ma - mb) / (ma + mb + eps)
        cues.extend([ten_diff, sml_diff])

    va = (box_filter(ya * ya, 7) - box_filter(ya, 7) ** 2).clamp_min(0.0)
    vb = (box_filter(yb * yb, 7) - box_filter(yb, 7) ** 2).clamp_min(0.0)
    var_diff = (va - vb) / (va + vb + eps)
    cues.extend([var_diff, (ya - yb).abs()])
    return torch.cat(cues, dim=1)


def gaussian_blur_5(x: torch.Tensor) -> torch.Tensor:
    k1 = x.new_tensor([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
    k2 = (k1[:, None] * k1[None, :]).view(1, 1, 5, 5).repeat(x.shape[1], 1, 1, 1)
    mode = "reflect" if min(x.shape[-2:]) > 2 else "replicate"
    return F.conv2d(F.pad(x, (2, 2, 2, 2), mode=mode), k2, groups=x.shape[1])


def laplacian_pyramid(x: torch.Tensor, levels: int = 4) -> Tuple[list[torch.Tensor], torch.Tensor]:
    details = []
    cur = x
    for _ in range(levels):
        blur = gaussian_blur_5(cur)
        down = F.interpolate(
            blur, scale_factor=0.5, mode="bilinear", align_corners=False, recompute_scale_factor=False
        )
        if min(down.shape[-2:]) < 8:
            break
        up = F.interpolate(down, size=cur.shape[-2:], mode="bilinear", align_corners=False)
        details.append(cur - up)
        cur = down
    return details, cur


def reconstruct_pyramid(details: list[torch.Tensor], base: torch.Tensor) -> torch.Tensor:
    cur = base
    for d in reversed(details):
        cur = F.interpolate(cur, size=d.shape[-2:], mode="bilinear", align_corners=False) + d
    return cur


# ---------------------------------------------------------------------------
# Multi-Scale Residual Phase UNet
# ---------------------------------------------------------------------------
class ResConvBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1),
            nn.GroupNorm(min(8, c), c),
            nn.SiLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1),
            nn.GroupNorm(min(8, c), c),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class CompactPhaseUNet(nn.Module):
    """4-scale residual UNet with dilated global bottleneck context for CN-BDF phase fields."""

    def __init__(self, in_ch: int, out_ch: int, base_ch: int = 32):
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 3, base_ch * 4
        self.enc1 = nn.Sequential(nn.Conv2d(in_ch, c1, 3, padding=1), nn.SiLU(inplace=True), ResConvBlock(c1))
        self.enc2 = nn.Sequential(nn.Conv2d(c1, c2, 3, stride=2, padding=1), nn.SiLU(inplace=True), ResConvBlock(c2))
        self.enc3 = nn.Sequential(nn.Conv2d(c2, c3, 3, stride=2, padding=1), nn.SiLU(inplace=True), ResConvBlock(c3))
        self.enc4 = nn.Sequential(nn.Conv2d(c3, c4, 3, stride=2, padding=1), nn.SiLU(inplace=True), ResConvBlock(c4))
        self.bot_d1 = nn.Sequential(nn.Conv2d(c4, c4, 3, padding=2, dilation=2), nn.GroupNorm(8, c4), nn.SiLU(inplace=True))
        self.bot_d2 = nn.Sequential(nn.Conv2d(c4, c4, 3, padding=4, dilation=4), nn.GroupNorm(8, c4), nn.SiLU(inplace=True))
        self.bot_g = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c4, c4, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c4, c4, 1),
            nn.Sigmoid(),
        )
        self.dec3 = nn.Sequential(nn.Conv2d(c4 + c3, c3, 3, padding=1), nn.SiLU(inplace=True), ResConvBlock(c3))
        self.dec2 = nn.Sequential(nn.Conv2d(c3 + c2, c2, 3, padding=1), nn.SiLU(inplace=True), ResConvBlock(c2))
        self.dec1 = nn.Sequential(nn.Conv2d(c2 + c1, c1, 3, padding=1), nn.SiLU(inplace=True), ResConvBlock(c1))
        self.head = nn.Conv2d(c1, out_ch, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        b = e4 + self.bot_d2(self.bot_d1(e4))
        b = b * (0.5 + self.bot_g(b))
        u3 = F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([u3, e3], dim=1))
        u2 = F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        return self.head(d1)


# ---------------------------------------------------------------------------
# Branch E1: Multi-Focus Fusion (MFF)
# ---------------------------------------------------------------------------
class MFFPhaseHead(nn.Module):
    """Zero-hallucination CN-BDF Focus-Phase Fusion head for symmetric dual-RGB pairs."""

    def __init__(self, base_ch: int = 32, world_prior_ch: int = 2):
        super().__init__()
        self.world_prior_ch = world_prior_ch
        self.unet = CompactPhaseUNet(9 + 14 + world_prior_ch, 2, base_ch=base_ch)
        self.sharp_temp = nn.Parameter(torch.tensor(4.0))

    def _predict_raw(
        self,
        img_a: torch.Tensor,
        img_b: torch.Tensor,
        world_prior: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, _, h, w = img_a.shape
        ya = rgb_to_y(img_a)
        yb = rgb_to_y(img_b)
        cues = compute_multiscale_focus_cues(ya, yb)
        if world_prior is None:
            wp = img_a.new_zeros((b, self.world_prior_ch, h, w))
        else:
            wp = F.interpolate(world_prior, size=(h, w), mode="bilinear", align_corners=False)
        x = torch.cat([img_a, img_b, (img_a - img_b).abs(), cues, wp], dim=1)
        out = self.unet(x)
        logit = out[:, 0:1]
        temp = self.sharp_temp.clamp(1.0, 12.0)
        m_raw = torch.sigmoid(logit * temp)
        return m_raw, logit, ya, yb

    @staticmethod
    def _clean_depth_plane(mask_b: torch.Tensor, min_area_frac: float = 0.02) -> torch.Tensor:
        """Remove isolated 8-connected speckle islands/holes smaller than ``min_area_frac``."""
        arr = (mask_b.detach().cpu().numpy() >= 0.5).astype(np.uint8)
        out = np.empty_like(arr, dtype=np.float32)
        try:
            import cv2  # type: ignore

            use_cv2 = True
        except ImportError:
            from scipy import ndimage

            use_cv2 = False
            struct8 = np.ones((3, 3), dtype=np.int32)

        for bi in range(arr.shape[0]):
            m = arr[bi, 0].copy()
            min_area = int(m.shape[0] * m.shape[1] * min_area_frac)
            for val in (1, 0):
                src = (m == val).astype(np.uint8)
                if use_cv2:
                    n, lab, stats, _ = cv2.connectedComponentsWithStats(src, connectivity=8)
                    for i in range(1, n):
                        if stats[i, cv2.CC_STAT_AREA] < min_area:
                            m[lab == i] = 1 - val
                else:
                    lab, n = ndimage.label(src, structure=struct8)
                    if n > 0:
                        counts = np.bincount(lab.ravel())
                        small = np.where((np.arange(len(counts)) > 0) & (counts < min_area))[0]
                        if small.size > 0:
                            m[np.isin(lab, small)] = 1 - val
            out[bi, 0] = m.astype(np.float32)
        return torch.from_numpy(out).to(device=mask_b.device, dtype=mask_b.dtype)

    def forward(
        self,
        img_a: torch.Tensor,
        img_b: torch.Tensor,
        world_prior: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        m_raw, logit, ya, yb = self._predict_raw(img_a, img_b, world_prior=world_prior)
        if not self.training:
            m_ba, _, _, _ = self._predict_raw(img_b, img_a, world_prior=world_prior)
            m_sym = 0.5 * (m_raw + (1.0 - m_ba))
            _, _, ga = sobel_grad(ya)
            _, _, gb = sobel_grad(yb)
            ev = box_filter(torch.maximum(ga, gb), 3)
            diff_ev = box_filter((ga - gb).abs(), 3)
            conf = (F.relu(diff_ev - 0.008) * 18.0 + F.relu(ev - 0.025) * 3.0).clamp(0.0, 1.0)
            h, w = m_sym.shape[-2:]
            m_maj = (
                (conf * m_sym).sum(dim=(-2, -1), keepdim=True)
                / (conf.sum(dim=(-2, -1), keepdim=True) + 1e-6)
            ).clamp(0.0, 1.0)
            n_s = F.interpolate(conf * m_sym, (48, 48), mode="bilinear", align_corners=False)
            d_s = F.interpolate(conf, (48, 48), mode="bilinear", align_corners=False)
            for _ in range(10):
                n_s = box_filter(n_s, 3)
                d_s = box_filter(d_s, 3)
            m_glob_hr = F.interpolate((n_s / (d_s + 1e-6)).clamp(0.0, 1.0), (h, w), mode="bilinear", align_corners=False)
            m_bg = 0.30 * m_glob_hr + 0.70 * m_maj
            m_fused = conf * m_sym + (1.0 - conf) * m_bg
            m_clean = self._clean_depth_plane(m_fused, min_area_frac=0.004)
            guide = m_clean * ya + (1.0 - m_clean) * yb
            m_guided = guided_filter(guide, m_clean, radius=6, eps=1e-3).clamp(0.0, 1.0)
            m_final = (m_guided >= 0.5).float()
        else:
            guide = m_raw.detach() * ya + (1.0 - m_raw.detach()) * yb
            m_guided = guided_filter(guide, m_raw, radius=4, eps=2e-3).clamp(0.0, 1.0)
            m_final = torch.sigmoid((m_guided - 0.5) * 18.0)

        fused = (m_final * img_a + (1.0 - m_final) * img_b).clamp(0.0, 1.0)
        return dict(fused=fused, mask=m_final, mask_raw=m_raw, logit=logit)


# ---------------------------------------------------------------------------
# Branch E2: Multi-Exposure Fusion (MEF)
# ---------------------------------------------------------------------------
class MEFPhasePyramidHead(nn.Module):
    """Scale-invariant guided exposure-phase + top-2 fine-detail restoration head."""

    def __init__(self, base_ch: int = 32, levels: int = 2, world_prior_ch: int = 2, canon_short: int = 160):
        super().__init__()
        self.levels = levels
        self.world_prior_ch = world_prior_ch
        self.canon_short = canon_short
        self.unet = CompactPhaseUNet(12 + world_prior_ch, 2 + 2 * levels, base_ch=base_ch)
        with torch.no_grad():
            self.unet.head.bias.zero_()

    @staticmethod
    def _mef_cues(img_a: torch.Tensor, img_b: torch.Tensor, ya: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
        we_a = torch.exp(-((ya - 0.5) ** 2) / (2.0 * 0.2 * 0.2))
        we_b = torch.exp(-((yb - 0.5) ** 2) / (2.0 * 0.2 * 0.2))
        st_a = (box_filter(ya * ya, 5) - box_filter(ya, 5) ** 2).clamp_min(1e-8).sqrt()
        st_b = (box_filter(yb * yb, 5) - box_filter(yb, 5) ** 2).clamp_min(1e-8).sqrt()
        _, _, ga = sobel_grad(ya)
        _, _, gb = sobel_grad(yb)
        sat_a = img_a.std(dim=1, keepdim=True, unbiased=False)
        sat_b = img_b.std(dim=1, keepdim=True, unbiased=False)
        ma = ya.mean(dim=(-2, -1), keepdim=True).expand_as(ya)
        mb = yb.mean(dim=(-2, -1), keepdim=True).expand_as(yb)
        return torch.cat([ya, yb, we_a, we_b, st_a, st_b, ga, gb, sat_a, sat_b, ma, mb], dim=1)

    def forward(
        self,
        img_a: torch.Tensor,
        img_b: torch.Tensor,
        world_prior: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        b, _, h, w = img_a.shape
        ya, cba, cra = rgb_to_ycbcr(img_a)
        yb, cbb, crb = rgb_to_ycbcr(img_b)

        swap = ya.mean(dim=(-2, -1), keepdim=True) > yb.mean(dim=(-2, -1), keepdim=True)
        y0 = torch.where(swap, yb, ya)
        y1 = torch.where(swap, ya, yb)
        a_ord = torch.where(swap, img_b, img_a)
        b_ord = torch.where(swap, img_a, img_b)

        scale = float(self.canon_short) / float(min(h, w))
        lh = max(32, int(round(h * scale / 8.0)) * 8)
        lw = max(32, int(round(w * scale / 8.0)) * 8)
        if max(lh, lw) > 320:
            s2 = 320.0 / max(lh, lw)
            lh = max(32, int(round(lh * s2 / 8.0)) * 8)
            lw = max(32, int(round(lw * s2 / 8.0)) * 8)

        a_lr = F.interpolate(a_ord, size=(lh, lw), mode="bilinear", align_corners=False)
        b_lr = F.interpolate(b_ord, size=(lh, lw), mode="bilinear", align_corners=False)
        y0_lr = F.interpolate(y0, size=(lh, lw), mode="bilinear", align_corners=False)
        y1_lr = F.interpolate(y1, size=(lh, lw), mode="bilinear", align_corners=False)

        cues_lr = self._mef_cues(a_lr, b_lr, y0_lr, y1_lr)
        if world_prior is None:
            wp_lr = img_a.new_zeros((b, self.world_prior_ch, lh, lw))
        else:
            wp_lr = F.interpolate(world_prior, size=(lh, lw), mode="bilinear", align_corners=False)

        raw_lr = self.unet(torch.cat([cues_lr, wp_lr], dim=1))
        exp_logit_lr = raw_lr[:, 0:1]
        tone_delta_lr = 0.10 * torch.tanh(raw_lr[:, 1:2])
        det_gates_lr = torch.sigmoid(raw_lr[:, 2 : 2 + self.levels])
        det_sel_lr = raw_lr[:, 2 + self.levels : 2 + 2 * self.levels]

        lg0 = torch.exp(-((y0_lr.mean(dim=(-2, -1), keepdim=True) - 0.5) ** 2) / 0.08)
        lg1 = torch.exp(-((y1_lr.mean(dim=(-2, -1), keepdim=True) - 0.5) ** 2) / 0.08)
        mu0_lr = box_filter(y0_lr, 4)
        mu1_lr = box_filter(y1_lr, 4)
        we0 = lg0 * torch.exp(-((mu0_lr - 0.5) ** 2) / 0.08)
        we1 = lg1 * torch.exp(-((mu1_lr - 0.5) ** 2) / 0.08)
        w_prior_lr = (we0 / (we0 + we1 + 1e-6)).clamp(0.03, 0.97)
        prior_logit_lr = torch.log(w_prior_lr / (1.0 - w_prior_lr))

        w_lr = torch.sigmoid(prior_logit_lr + 1.5 * exp_logit_lr)
        w0_hr = fast_guided_filter(y0_lr, w_lr, y0, radius=2, eps=1e-2).clamp_min(1e-4)
        w1_hr = fast_guided_filter(y1_lr, 1.0 - w_lr, y1, radius=2, eps=1e-2).clamp_min(1e-4)
        w_exp = w0_hr / (w0_hr + w1_hr)
        tone_hr = F.interpolate(box_filter(tone_delta_lr, 4), size=(h, w), mode="bilinear", align_corners=False)

        y_guided = (w_exp * y0 + (1.0 - w_exp) * y1 + tone_hr).clamp(0.0, 1.0)
        det0, _ = laplacian_pyramid(y0, levels=self.levels)
        det1, _ = laplacian_pyramid(y1, levels=self.levels)
        detg, baseg = laplacian_pyramid(y_guided, levels=self.levels)

        det_f = []
        for s, (d0, d1, dg) in enumerate(zip(det0, det1, detg)):
            sh, sw = d0.shape[-2:]
            e0 = box_filter(d0 * d0, 4)
            e1 = box_filter(d1 * d1, 4)
            ws = torch.sigmoid(
                5.0 * (e0 - e1) / (e0 + e1 + 1e-6)
                + F.interpolate(det_sel_lr[:, s : s + 1], size=(sh, sw), mode="bilinear", align_corners=False)
            )
            d_dom = ws * d0 + (1.0 - ws) * d1
            gs = F.interpolate(det_gates_lr[:, s : s + 1], size=(sh, sw), mode="bilinear", align_corners=False)
            df_s = dg + gs * (d_dom - dg)
            cap = torch.maximum(d0.abs(), d1.abs()) + 1e-5
            det_f.append(df_s.clamp(-cap, cap))

        yf = reconstruct_pyramid(det_f, baseg).clamp(0.0, 1.0)
        eps = 1e-6
        wb = ((cba - 0.5).abs() + eps) / ((cba - 0.5).abs() + (cbb - 0.5).abs() + 2.0 * eps)
        wr = ((cra - 0.5).abs() + eps) / ((cra - 0.5).abs() + (crb - 0.5).abs() + 2.0 * eps)
        cbf = wb * cba + (1.0 - wb) * cbb
        crf = wr * cra + (1.0 - wr) * crb
        fused_rgb = ycbcr_to_rgb(yf, cbf, crf)
        return dict(fused=fused_rgb, fused_y=yf, base_w=w_exp)


# ---------------------------------------------------------------------------
# Branch E3: Medical Image Fusion (CT/PET/SPECT-MRI)
# ---------------------------------------------------------------------------
class MIFComplementarityHead(nn.Module):
    """Zero-hallucination anatomical-functional medical CN-BDF fusion head."""

    def __init__(self, base_ch: int = 32, levels: int = 2, world_prior_ch: int = 2):
        super().__init__()
        self.levels = levels
        self.world_prior_ch = world_prior_ch
        self.unet = CompactPhaseUNet(13 + world_prior_ch, 7, base_ch=base_ch)
        with torch.no_grad():
            self.unet.head.bias.copy_(torch.tensor([0.8, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0]))

    def forward(
        self,
        mri_y: torch.Tensor,
        oth_rgb: torch.Tensor,
        is_color_func: bool = False,
        world_prior: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        b, _, h, w = mri_y.shape
        if oth_rgb.shape[1] == 3:
            yo, cbo, cro = rgb_to_ycbcr(oth_rgb)
        else:
            yo = oth_rgb
            cbo = cro = None

        y_max = torch.maximum(mri_y, yo)
        _, _, gm = sobel_grad(mri_y)
        _, _, go = sobel_grad(yo)
        sm = (box_filter(mri_y * mri_y, 3) - box_filter(mri_y, 3) ** 2).clamp_min(1e-8).sqrt()
        so = (box_filter(yo * yo, 3) - box_filter(yo, 3) ** 2).clamp_min(1e-8).sqrt()
        act_o = (yo > 0.04).float()
        mm = mri_y.mean(dim=(-2, -1), keepdim=True).expand_as(mri_y)
        sdm = mri_y.std(dim=(-2, -1), keepdim=True, unbiased=False).expand_as(mri_y)
        mo = yo.mean(dim=(-2, -1), keepdim=True).expand_as(mri_y)
        sdo = yo.std(dim=(-2, -1), keepdim=True, unbiased=False).expand_as(mri_y)

        if world_prior is None:
            wp = mri_y.new_zeros((b, self.world_prior_ch, h, w))
        else:
            wp = F.interpolate(world_prior, size=(h, w), mode="bilinear", align_corners=False)

        inp = torch.cat([mri_y, yo, (mri_y - yo).abs(), y_max, gm, go, sm, so, act_o, mm, sdm, mo, sdo, wp], dim=1)
        out = self.unet(inp)
        alpha_raw, wmix_raw, whp1m_raw, whp1o_raw, whp2m_raw, whp2o_raw, dres_raw = out.split(1, dim=1)

        alpha = torch.sigmoid(alpha_raw)
        w_mix = torch.sigmoid(wmix_raw)
        base = torch.lerp(torch.lerp(yo, mri_y, w_mix), y_max, alpha)

        sal_boost = 0.09 * torch.tanh(dres_raw) * ((yo > 0.03) | (mri_y > 0.03)).float() * (1.0 - 0.50 * base)
        b1_m, b1_o, b1_b = gaussian_blur_5(mri_y), gaussian_blur_5(yo), gaussian_blur_5(base)
        b2_m = gaussian_blur_5(gaussian_blur_5(b1_m))
        b2_o = gaussian_blur_5(gaussian_blur_5(b1_o))
        b2_b = gaussian_blur_5(gaussian_blur_5(b1_b))
        hp1_m, hp1_o, hp1_b = mri_y - b1_m, yo - b1_o, base - b1_b
        hp2_m, hp2_o, hp2_b = b1_m - b2_m, b1_o - b2_o, b1_b - b2_b

        dom1_m = torch.sigmoid(14.0 * (gm - go) / (gm + go + 1e-4) + whp1m_raw)
        dom2_m = torch.sigmoid(10.0 * (sm - so) / (sm + so + 1e-4) + whp2m_raw)
        g1 = 0.60 + 1.05 * torch.sigmoid(whp1o_raw)
        g2 = 0.50 + 1.15 * torch.sigmoid(whp2o_raw)
        hp1_dom = dom1_m * hp1_m + (1.0 - dom1_m) * hp1_o
        hp2_dom = dom2_m * hp2_m + (1.0 - dom2_m) * hp2_o
        hp_delta = (g1 * hp1_dom - hp1_b) + (g2 * hp2_dom - hp2_b)

        fused_y = (base + sal_boost + hp_delta).clamp(0.0, 1.0)
        brain_gate = ((y_max - 0.005) / 0.020).clamp(0.0, 1.0)
        fused_y = (fused_y * brain_gate).clamp(0.0, 1.0)
        if is_color_func and cbo is not None and cro is not None:
            fused_rgb = ycbcr_to_rgb_gamut_safe(fused_y, cbo, cro)
        else:
            fused_rgb = fused_y.repeat(1, 3, 1, 1)
        return dict(fused=fused_rgb, fused_y=fused_y, alpha=alpha, w=w_mix)


# ---------------------------------------------------------------------------
# Unified Track E Cross-Task Container
# ---------------------------------------------------------------------------
class OmniSpecCrossTask(nn.Module):
    """Unified Track-E Cross-Task Readouts (MFF + MEF + Medical CT/PET/SPECT-MRI)."""

    def __init__(self, base_ch: int = 32, world_prior_ch: int = 2):
        super().__init__()
        self.mff = MFFPhaseHead(base_ch=base_ch, world_prior_ch=world_prior_ch)
        self.mef = MEFPhasePyramidHead(base_ch=base_ch, levels=2, world_prior_ch=world_prior_ch)
        self.mif = MIFComplementarityHead(base_ch=base_ch, levels=2, world_prior_ch=world_prior_ch)

    def forward(
        self,
        task: str,
        img_a: torch.Tensor,
        img_b: torch.Tensor,
        world_prior: Optional[torch.Tensor] = None,
        is_color_func: bool = False,
    ) -> Dict[str, torch.Tensor]:
        t = task.lower()
        h, w = img_a.shape[-2:]
        ph = (8 - h % 8) % 8
        pw = (8 - w % 8) % 8
        if ph or pw:
            mode = "reflect" if (h > ph and w > pw) else "replicate"
            a_in = F.pad(img_a, (0, pw, 0, ph), mode=mode)
            b_in = F.pad(img_b, (0, pw, 0, ph), mode=mode)
        else:
            a_in, b_in = img_a, img_b

        if t == "mff":
            out = self.mff(a_in, b_in, world_prior=world_prior)
        elif t == "mef":
            out = self.mef(a_in, b_in, world_prior=world_prior)
        elif t == "mif":
            mri_y = rgb_to_y(a_in) if a_in.shape[1] == 3 else a_in
            out = self.mif(mri_y, b_in, is_color_func=is_color_func, world_prior=world_prior)
        else:
            raise ValueError(f"Unsupported Track E task: {task}")

        if ph or pw:
            out = {
                k: (v[..., :h, :w] if isinstance(v, torch.Tensor) and v.ndim == 4 and v.shape[-2] >= h and v.shape[-1] >= w else v)
                for k, v in out.items()
            }
        return out


OmniSpecV5CrossTask = OmniSpecCrossTask
