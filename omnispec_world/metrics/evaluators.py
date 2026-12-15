"""Unified spatial fusion, temporal video consistency (E_warp, R_seam), and reliability calibration metrics."""

from __future__ import annotations

from collections import defaultdict
import cv2
import numpy as np

IMAGE_FIELDS = (
    "psnr_max",
    "psnr",
    "psnr_vi",
    "psnr_ir",
    "ssim",
    "ssim_vi",
    "ssim_ir",
    "ssim_max",
    "ms_ssim",
    "ms_ssim_max",
    "source_structure",
    "vif",
    "mi",
    "fmi",
    "scd",
    "qabf",
    "nabf",
    "en",
    "sf",
    "ag",
    "sd",
)


def _to_float01(x: np.ndarray) -> np.ndarray:
    image = np.asarray(x)
    a = image.astype(np.float64)
    if np.issubdtype(image.dtype, np.integer):
        a /= 255.0
    if a.ndim == 3 and a.shape[-1] == 3:
        a = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    elif a.ndim == 3 and a.shape[-1] == 1:
        a = a[..., 0]
    return np.clip(a, 0.0, 1.0)


def psnr01(a: np.ndarray, b: np.ndarray) -> float:
    return float(-10.0 * np.log10(max(1e-12, float(np.mean((a - b) ** 2)))))


def ssim01(a: np.ndarray, b: np.ndarray) -> float:
    if min(a.shape) < 13:
        return 0.0

    def g(z: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(z, (11, 11), 1.5)[5:-5, 5:-5]

    ma, mb = g(a), g(b)
    va = np.maximum(0.0, g(a * a) - ma * ma)
    vb = np.maximum(0.0, g(b * b) - mb * mb)
    cov = g(a * b) - ma * mb
    return float(
        np.mean(
            ((2.0 * ma * mb + 0.0001) * (2.0 * cov + 0.0009))
            / ((ma * ma + mb * mb + 0.0001) * (va + vb + 0.0009))
        )
    )


def ms_ssim01(a: np.ndarray, b: np.ndarray) -> float:
    weights = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)
    mcs, used_w = [], []
    xa, xb = a.copy(), b.copy()
    for i, w in enumerate(weights):
        if min(xa.shape) < 13:
            break
        ma = cv2.GaussianBlur(xa, (11, 11), 1.5)[5:-5, 5:-5]
        mb = cv2.GaussianBlur(xb, (11, 11), 1.5)[5:-5, 5:-5]
        va = np.maximum(0.0, cv2.GaussianBlur(xa * xa, (11, 11), 1.5)[5:-5, 5:-5] - ma * ma)
        vb = np.maximum(0.0, cv2.GaussianBlur(xb * xb, (11, 11), 1.5)[5:-5, 5:-5] - mb * mb)
        cov = cv2.GaussianBlur(xa * xb, (11, 11), 1.5)[5:-5, 5:-5] - ma * mb
        cs = np.clip((2.0 * cov + 0.0009) / (va + vb + 0.0009), 1e-6, 1.0)
        lum = np.clip((2.0 * ma * mb + 0.0001) / (ma * ma + mb * mb + 0.0001), 1e-6, 1.0)
        mcs.append((float(np.mean(lum)), float(np.mean(cs))))
        used_w.append(w)
        if i < len(weights) - 1:
            xa = cv2.resize(xa, (max(1, xa.shape[1] // 2), max(1, xa.shape[0] // 2)), interpolation=cv2.INTER_AREA)
            xb = cv2.resize(xb, (max(1, xb.shape[1] // 2), max(1, xb.shape[0] // 2)), interpolation=cv2.INTER_AREA)
    if not mcs:
        return ssim01(a, b)
    w_arr = np.asarray(used_w, dtype=np.float64)
    w_arr /= w_arr.sum()
    prod = 1.0
    for j, (_, cs_v) in enumerate(mcs[:-1]):
        prod *= cs_v ** w_arr[j]
    lum_last, cs_last = mcs[-1]
    prod *= (lum_last * cs_last) ** w_arr[-1]
    return float(prod)


def vif01(ref: np.ndarray, pred: np.ndarray) -> float:
    a, b = ref * 255.0, pred * 255.0
    num = den = 0.0
    for scale in range(1, 5):
        size = 2 ** (5 - scale) + 1
        if min(a.shape) <= size + 2:
            break

        def smooth(z: np.ndarray) -> np.ndarray:
            return cv2.GaussianBlur(z, (size, size), size / 5.0)

        if scale > 1:
            a, b = smooth(a)[::2, ::2], smooth(b)[::2, ::2]
        if min(a.shape) <= size + 2:
            break
        ma, mb = smooth(a), smooth(b)
        va = np.maximum(0.0, smooth(a * a) - ma * ma)
        vb = np.maximum(0.0, smooth(b * b) - mb * mb)
        cov = smooth(a * b) - ma * mb
        g = np.maximum(0.0, cov / np.maximum(va, 1e-10))
        res = np.maximum(0.0, vb - g * cov)
        border = size // 2
        crop = np.s_[border:-border, border:-border]
        num += float(np.log1p(g * g * va / (res + 2.0))[crop].sum())
        den += float(np.log1p(va / 2.0)[crop].sum())
    return float(num / max(den, 1e-12))


def mutual_info01(a: np.ndarray, b: np.ndarray, bins: int = 256) -> float:
    aa = np.minimum((a * bins).astype(np.int32), bins - 1)
    bb = np.minimum((b * bins).astype(np.int32), bins - 1)
    h = np.bincount((aa * bins + bb).ravel(), minlength=bins * bins).reshape(bins, bins)
    s = h.sum()
    if s <= 0:
        return 0.0
    p = h / s
    prod = p.sum(1, keepdims=True) * p.sum(0, keepdims=True)
    nz = (p > 0) & (prod > 0)
    return float((p[nz] * np.log2(p[nz] / prod[nz])).sum())


def qabf_and_nabf(vi: np.ndarray, ir: np.ndarray, fused: np.ndarray) -> tuple[float, float]:
    """Petrovic-Xydeas edge transfer Q_abf (higher is better) and artifact ratio N_abf (lower is better)."""
    def grad(z: np.ndarray):
        dx = cv2.Sobel(z, cv2.CV_64F, 1, 0, ksize=3)
        dy = cv2.Sobel(z, cv2.CV_64F, 0, 1, ksize=3)
        return np.hypot(dx, dy), np.mod(np.arctan2(dy, dx), np.pi)

    ga, aa = grad(vi)
    gb, ab = grad(ir)
    gf, af = grad(fused)

    def pair_q(gs: np.ndarray, asrc: np.ndarray):
        diff = np.abs(asrc - af)
        ori = 1.0 - 2.0 * np.minimum(diff, np.pi - diff) / np.pi
        ratio = np.minimum(gs, gf) / np.maximum(np.maximum(gs, gf), 1e-12)
        qg = 0.9994 / (1.0 + np.exp(-15.0 * (ratio - 0.5)))
        qa = 0.9879 / (1.0 + np.exp(-22.0 * (ori - 0.8)))
        return qg * qa

    qa_f, qb_f = pair_q(ga, aa), pair_q(gb, ab)
    den = float((ga + gb).sum())
    qabf = float((ga * qa_f + gb * qb_f).sum() / den) if den else 0.0
    excess = np.maximum(gf - np.maximum(ga, gb) - 1e-6, 0.0)
    introduced = excess > 0
    denominator = float((ga + gb + excess).sum())
    nabf = float((introduced * ((1.0 - qa_f) * ga + (1.0 - qb_f) * gb) + excess).sum() / denominator) if denominator else 0.0
    return qabf, nabf


def source_structure(vi: np.ndarray, ir: np.ndarray, fused: np.ndarray) -> float:
    k = min(11, *fused.shape)
    k -= 1 - k % 2

    def blur(x: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(x, (k, k), 1.5)

    mf = blur(fused)
    vf = np.maximum(0.0, blur(fused * fused) - mf * mf)
    total = np.zeros_like(fused)
    weights = np.zeros_like(fused)
    for source in (vi, ir):
        ms = blur(source)
        vs = np.maximum(0.0, blur(source * source) - ms * ms)
        cov = blur(source * fused) - ms * mf
        sim = ((2.0 * ms * mf + 0.0001) / (ms * ms + mf * mf + 0.0001)) * ((2.0 * cov + 0.0009) / (vs + vf + 0.0009))
        w = np.sqrt(vs) + 1e-6
        total += w * sim
        weights += w
    return float((total / weights).mean())


def scd01(vi: np.ndarray, ir: np.ndarray, fused: np.ndarray) -> float:
    def corr(x: np.ndarray, y: np.ndarray) -> float:
        xm, ym = x - x.mean(), y - y.mean()
        d = np.sqrt(float((xm * xm).sum() * (ym * ym).sum()))
        return float((xm * ym).sum() / max(d, 1e-12))

    return corr(fused - ir, vi) + corr(fused - vi, ir)


def fmi_edge01(vi: np.ndarray, ir: np.ndarray, fused: np.ndarray) -> float:
    def norm_edge(z: np.ndarray) -> np.ndarray:
        g = np.hypot(cv2.Sobel(z, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(z, cv2.CV_64F, 0, 1, ksize=3))
        return np.clip(g / np.sqrt(32.0), 0.0, 1.0)

    ev, ei, ef = norm_edge(vi), norm_edge(ir), norm_edge(fused)
    return 0.5 * (mutual_info01(ev, ef, bins=64) + mutual_info01(ei, ef, bins=64))


def entropy_sf_ag_sd(fused: np.ndarray) -> dict[str, float]:
    u8 = np.uint8(np.clip(np.round(fused * 255.0), 0, 255))
    hist = np.bincount(u8.ravel(), minlength=256).astype(np.float64)
    p = hist[hist > 0] / max(1.0, float(hist.sum()))
    en = float(-(p * np.log2(p)).sum())
    f255 = fused * 255.0
    sf = float(np.sqrt(np.mean(np.diff(f255, axis=1) ** 2) + np.mean(np.diff(f255, axis=0) ** 2)))
    dx, dy = np.diff(f255, axis=1)[:-1, :], np.diff(f255, axis=0)[:, :-1]
    ag = float(np.mean(np.sqrt((dx * dx + dy * dy) / 2.0)))
    sd = float(np.std(f255))
    return {"en": en, "sf": sf, "ag": ag, "sd": sd}


def score_image_pair(fused: np.ndarray, clean_vi: np.ndarray, clean_ir: np.ndarray, *, core_only: bool = False) -> dict[str, float]:
    """Compute all 21 native spatial image fusion metrics against clean VIS and IR references."""
    f, v, i = _to_float01(fused), _to_float01(clean_vi), _to_float01(clean_ir)
    if f.shape != v.shape or f.shape != i.shape:
        raise ValueError(f"Mismatched spatial shapes: fused={f.shape}, vi={v.shape}, ir={i.shape}")
    m_sal = np.maximum(v, i)
    psnr_vi, psnr_ir = psnr01(v, f), psnr01(i, f)
    ssim_vi, ssim_ir = ssim01(v, f), ssim01(i, f)
    qabf, nabf = qabf_and_nabf(v, i, f)
    core = {
        "psnr_max": psnr01(m_sal, f),
        "psnr": (psnr_vi + psnr_ir) / 2.0,
        "psnr_vi": psnr_vi,
        "psnr_ir": psnr_ir,
        "ssim_max": ssim01(m_sal, f),
        "ssim_vi": ssim_vi,
        "ssim_ir": ssim_ir,
        "ssim": (ssim_vi + ssim_ir) / 2.0,
        "qabf": qabf,
        "nabf": nabf,
    }
    if core_only:
        return core
    return {
        **core,
        "source_structure": source_structure(v, i, f),
        "ms_ssim": (ms_ssim01(v, f) + ms_ssim01(i, f)) / 2.0,
        "ms_ssim_max": ms_ssim01(m_sal, f),
        "vif": (vif01(v, f) + vif01(i, f)) / 2.0,
        "mi": mutual_info01(v, f) + mutual_info01(i, f),
        "fmi": fmi_edge01(v, i, f),
        "scd": scd01(v, i, f),
        **entropy_sf_ag_sd(f),
    }


def flow_coordinates(previous: np.ndarray, current: np.ndarray):
    def b8(x: np.ndarray) -> np.ndarray:
        return (255.0 * x).round().astype(np.uint8)

    flow = cv2.calcOpticalFlowFarneback(b8(current), b8(previous), None, 0.5, 3, 15, 3, 5, 1.2, 0)
    yy, xx = np.indices(previous.shape, dtype=np.float32)
    x, y = xx + flow[..., 0], yy + flow[..., 1]
    ok = (x >= 0) & (x <= xx.shape[1] - 1) & (y >= 0) & (y <= yy.shape[0] - 1)
    return x, y, ok


class VideoMeter:
    """Streaming video consistency meter computing E_warp and chunk-boundary jump ratio R_seam.

    Definition of R_seam (`boundary_seam_ratio`):
      R_seam = mean(|y_t - y_{t-1}| over chunk-seam transitions) / mean(|y_t - y_{t-1}| over intra-chunk transitions).
      - R_seam > 1: chunk boundaries amplify frame-to-frame jumps;
      - R_seam ~ 1: chunk boundaries match normal intra-chunk motion on continuous video;
      - R_seam <= 1: zero chunk-boundary spike amplification under step-jump AGC gain flicker.
    """

    def __init__(self):
        self.previous = {}
        self.totals = defaultdict(lambda: defaultdict(float))
        self.flow = {}

    def add(self, name: str, fused: np.ndarray, visible: np.ndarray, infrared: np.ndarray, index: int, boundary: bool = False):
        f, v, i = (_to_float01(x) for x in (fused, visible, infrared))
        gt = np.maximum(v, i)
        old = self.previous.get(name)
        if old is not None:
            previous_f, previous_gt, previous_v = old
            if index not in self.flow:
                self.flow[index] = flow_coordinates(previous_v, v)
            x, y, valid = self.flow[index]
            warp = cv2.remap(previous_f.astype(np.float32), x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            sums = self.totals[name]
            if valid.any():
                sums["warp"] += float(np.abs(f[valid] - warp[valid]).mean())
                sums["warp_n"] += 1
            delta = f - previous_f
            sums["motion"] += float(np.abs(delta - (gt - previous_gt)).mean())
            sums["transitions"] += 1
            tag = "seam" if boundary else "inside"
            sums[tag] += float(np.abs(delta).mean())
            sums[tag + "_n"] += 1
        self.previous[name] = (f, gt, v)

    def finish(self) -> dict[str, dict]:
        out = {}
        for name, s in self.totals.items():
            r_seam = (
                (s["seam"] / s["seam_n"]) / (s["inside"] / s["inside_n"])
                if s["seam_n"] and s["inside_n"] and s["inside"]
                else None
            )
            out[name] = {
                "transitions": int(s["transitions"]),
                "seam_transitions": int(s["seam_n"]),
                "e_warp": s["warp"] / s["warp_n"] if s["warp_n"] else None,
                "motion_diff_mae": s["motion"] / s["transitions"] if s["transitions"] else None,
                "boundary_seam_ratio": r_seam,
                "r_seam": r_seam,
            }
        return out


def score_video_sequence(fused_seq, clean_vi_seq, clean_ir_seq, chunk_stride: int = 8) -> dict:
    meter = VideoMeter()
    for j, pred in enumerate(fused_seq):
        meter.flow.clear()
        meter.add(
            "sequence",
            pred,
            clean_vi_seq[j],
            clean_ir_seq[j],
            j,
            boundary=(j >= chunk_stride + 1 and (j - 1) % chunk_stride == 0),
        )
    return meter.finish().get("sequence", {})


def compute_calibration_metrics(scores: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    """Compute binary reliability detection AUROC, Brier score, and Expected Calibration Error (ECE)."""
    s = np.clip(np.asarray(scores, dtype=np.float64).ravel(), 0.0, 1.0)
    y = (np.asarray(labels, dtype=np.float64).ravel() > 0.5).astype(np.float64)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) > 0 and len(neg) > 0:
        diff = pos[:, None] - neg[None, :]
        auroc = float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / (len(pos) * len(neg)))
    else:
        auroc = 0.5
    brier = float(np.mean((s - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b_idx in range(n_bins):
        mask = (s >= edges[b_idx]) & (s <= edges[b_idx + 1] if b_idx == n_bins - 1 else s < edges[b_idx + 1])
        if mask.any():
            ece += float(mask.mean()) * abs(float(s[mask].mean() - y[mask].mean()))
    return {"auroc": auroc, "brier": brier, "ece": float(ece)}
