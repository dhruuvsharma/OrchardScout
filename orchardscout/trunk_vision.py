"""Trunk diameter (and a refined centre) from the image silhouette.

The trunk's diameter is what gives a tree its size class (:mod:`orchardscout.trees`), and
depth alone measures it badly: the network smooths the silhouette into a ramp several
pixels wide. The image has the silhouette at pixel precision: bark against grass, sky or
leaves is a strong horizontal intensity step. For each trunk detected in depth:

1. Project the trunk axis into the image at several heights between 0.35 and 1.25 m (above
   grass and most bushes, below the canopy and low branches).
2. In each image row, the trunk is the run of pixels around the axis whose depth agrees with
   the axis depth (the network finds the trunk, roughly). The search window is clipped to
   the image; a run that reaches the window's end is cut off or merged with something at
   the same depth, and the row is skipped.
3. Each end of the run is moved to the strongest intensity edge within a few pixels, with a
   sub-pixel parabola fit: these are the silhouette edges.
4. The two edge rays, taken to the map frame, give the angle the trunk subtends,
   a = 2 asin(r / rho). With rho = rho_s + r, where rho_s is the range of the front surface
   from depth: r = rho_s s / (1 - s), s = sin(a / 2). The diameter therefore inherits
   depth's relative error (about 5 % with network depth, 2 % with perfect depth, at
   2-5 m in ``scripts/eval_trunks.py``), not its pixel blur.

Rows must agree (widths within 15 % of their median) and at least four must succeed;
otherwise the detection gets no diameter. The bisector of the edge rays also gives a refined
centre, but measured against ground truth it is no better than the depth cluster's: the
cluster's bearing is already within a few millimetres across the viewing ray, and the
error is almost all range. The mapper therefore keeps the cluster centre and uses the
diameter only; the position gain comes from fusing views (``mapping.detection_info``).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import geometry as geo


@dataclass
class TrunkVisionConfig:
    max_range: float = 4.5  # m, horizontal range to the axis
    z_band: tuple[float, float] = (0.35, 1.25)  # m above the ground plane
    n_rows: int = 9
    min_rows: int = 4
    border_px: int = 4
    depth_tol: float = 0.15  # relative depth difference still counted as the same trunk
    edge_search_px: int = 4
    min_edge_grad: float = 5.0  # intensity step (grey levels per pixel) at a silhouette
    max_width_spread: float = 0.15  # relative MAD of the per-row widths
    max_shift: float = 0.35  # m, largest move of the centre from the depth cluster


@dataclass
class TrunkMeasurement:
    xy: np.ndarray  # (M, 2) centres, map frame (refined where measured)
    diameter: np.ndarray  # (M,) m, NaN where not measured
    refined: np.ndarray  # (M,) bool


def _edge(profile_grad: np.ndarray, guess: float, search: int) -> tuple[float, float]:
    """Sub-pixel position and strength of the strongest |gradient| near ``guess``."""
    n = len(profile_grad)
    i0, i1 = max(int(round(guess)) - search, 1), min(int(round(guess)) + search + 1, n - 1)
    if i1 <= i0:
        return float("nan"), 0.0
    g = np.abs(profile_grad[i0:i1])
    k = int(np.argmax(g))
    i = i0 + k
    a, b, c = abs(profile_grad[i - 1]), abs(profile_grad[i]), abs(profile_grad[min(i + 1, n - 1)])
    den = a - 2 * b + c
    off = 0.5 * (a - c) / den if den < -1e-9 else 0.0
    return i + float(np.clip(off, -0.5, 0.5)), float(b)


def measure_trunks(
    gray: np.ndarray,
    depth: np.ndarray,
    K: np.ndarray,
    T_M_cam: np.ndarray,
    dets: np.ndarray,
    cfg: TrunkVisionConfig | None = None,
    stats: dict | None = None,
) -> TrunkMeasurement:
    """Refine trunk detections ``dets`` (M, 2, map frame) with the image; see module doc.

    ``stats``, if given, counts why detections were not refined (diagnostics)."""

    def reject(why: str) -> None:
        if stats is not None:
            stats[why] = stats.get(why, 0) + 1

    c = cfg or TrunkVisionConfig()
    m = len(dets)
    xy = dets.copy()
    diam = np.full(m, np.nan)
    refined = np.zeros(m, bool)
    cam_xy = T_M_cam[:2, 3]
    if m == 0:
        return TrunkMeasurement(xy, diam, refined)
    h, w = gray.shape
    T_cam_M = geo.invert_T(T_M_cam)
    R_M_cam = T_M_cam[:3, :3]
    g = cv2.GaussianBlur(gray.astype(np.float32), (1, 5), 0)  # smooth along the trunk only
    grad = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 4.0  # grey levels per pixel
    fx = K[0, 0]
    zs = np.linspace(*c.z_band, c.n_rows)

    def ray_dir(u: float, v: float) -> np.ndarray:
        r = R_M_cam @ np.array([(u - K[0, 2]) / fx, (v - K[1, 2]) / K[1, 1], 1.0])
        r2 = r[:2] / max(np.linalg.norm(r[:2]), 1e-9)
        return r2

    for k in range(m):
        rho0 = float(np.linalg.norm(dets[k] - cam_xy))
        if rho0 > c.max_range or rho0 < 0.4:
            reject("range")
            continue
        P = np.column_stack([np.repeat(dets[k][None], len(zs), 0), zs])
        Pc = geo.transform_points(T_cam_M, P)
        ok = Pc[:, 2] > 0.3
        if ok.sum() < c.min_rows:
            reject("behind")
            continue
        uv = geo.project(Pc[ok], K)
        half_guess = fx * 0.2 / rho0  # a 0.4 m trunk at most
        win = int(np.clip(2.5 * half_guess, 10, 120))
        rows = []
        for (u, v) in uv:
            vi, ui = int(round(v)), int(round(u))
            if not (c.border_px <= vi < h - c.border_px):
                continue
            # search window, clipped to the image (a trunk near the side is still usable
            # as long as it is not cut off by the image edge)
            a, b = max(ui - win, c.border_px), min(ui + win + 1, w - c.border_px)
            ci = ui - a  # axis column inside the window
            if not (2 <= ci < b - a - 2):
                continue
            dp = depth[vi, a:b]
            centre = dp[ci - 2: ci + 3]
            centre = centre[np.isfinite(centre)]
            if len(centre) < 3:
                continue
            d_ax = float(np.median(centre))
            same = np.isfinite(dp) & (np.abs(dp - d_ax) < c.depth_tol * d_ax)
            if not same[ci]:
                continue
            lo = ci
            while lo > 0 and same[lo - 1]:
                lo -= 1
            hi = ci
            while hi < len(same) - 1 and same[hi + 1]:
                hi += 1
            if lo == 0 or hi == len(same) - 1:
                continue  # cut off, merged with something at the same depth, or not a trunk
            gp = grad[vi, a:b]
            el, sl = _edge(gp, lo - 0.5, c.edge_search_px)
            er, sr = _edge(gp, hi + 0.5, c.edge_search_px)
            if not (np.isfinite(el) and np.isfinite(er)) or min(sl, sr) < c.min_edge_grad:
                continue
            if er - el < 2.0:
                continue
            uc = 0.5 * (el + er) + a
            rows.append((a + el, a + er, uc, vi, d_ax))
        if len(rows) < c.min_rows:
            reject("few_rows")
            continue
        rows = np.asarray(rows)
        width = rows[:, 1] - rows[:, 0]
        med = float(np.median(width))
        if np.median(np.abs(width - med)) > c.max_width_spread * med:
            reject("width_spread")
            continue
        keep = np.abs(width - med) <= 2 * c.max_width_spread * med + 1.0
        rows = rows[keep]
        # bearing: mean of the per-row bisector directions; subtended angle per row
        dirs, halves, rho_s = [], [], []
        for ul, ur, uc, vi, d_ax in rows:
            dl, dr = ray_dir(ul, vi), ray_dir(ur, vi)
            bis = dl + dr
            dirs.append(bis / np.linalg.norm(bis))
            halves.append(0.5 * np.arccos(np.clip(dl @ dr, -1.0, 1.0)))
            # front-surface range along the centre ray, from depth
            rc = R_M_cam @ np.array([(uc - K[0, 2]) / fx, (vi - K[1, 2]) / K[1, 1], 1.0])
            rho_s.append(d_ax * np.linalg.norm(rc[:2]))
        dmean = np.mean(dirs, axis=0)
        dmean /= np.linalg.norm(dmean)
        s = float(np.sin(np.median(halves)))
        rs = float(np.median(rho_s))
        r = rs * s / max(1.0 - s, 1e-6)
        new = cam_xy + (rs + r) * dmean
        if np.linalg.norm(new - dets[k]) > c.max_shift:
            reject("shift")
            continue
        if stats is not None:
            stats["ok"] = stats.get("ok", 0) + 1
        xy[k] = new
        diam[k] = 2.0 * r
        refined[k] = True
    return TrunkMeasurement(xy, diam, refined)


def greenness(rgb: np.ndarray, K: np.ndarray, T_M_cam: np.ndarray, dets: np.ndarray,
              z_band: tuple[float, float] = (0.4, 1.1), n: int = 5, half: int = 2) -> np.ndarray:
    """Median normalised excess green, (2G - R - B) / (R + G + B), of small patches on the
    axis of each detection (M,), sampled at ``n`` heights; NaN where not visible.

    Bark is grey to brown (about 0); leaves, bushes and grass are green (0.4-0.8). The
    mapper rejects green clusters as trunks: they are bushes or leaf clusters."""
    m = len(dets)
    out = np.full(m, np.nan)
    if m == 0:
        return out
    h, w = rgb.shape[:2]
    T_cam_M = geo.invert_T(T_M_cam)
    zs = np.linspace(*z_band, n)
    img = rgb.astype(np.float32)
    s = img.sum(-1) + 1e-3
    exg = (2 * img[..., 1] - img[..., 0] - img[..., 2]) / s
    for k in range(m):
        P = np.column_stack([np.repeat(dets[k][None], n, 0), zs])
        Pc = geo.transform_points(T_cam_M, P)
        Pc = Pc[Pc[:, 2] > 0.3]
        if not len(Pc):
            continue
        vals = []
        for u, v in geo.project(Pc, K):
            ui, vi = int(round(u)), int(round(v))
            if half <= ui < w - half and half <= vi < h - half:
                vals.append(exg[vi - half:vi + half + 1, ui - half:ui + half + 1].ravel())
        if vals:
            out[k] = float(np.median(np.concatenate(vals)))
    return out
