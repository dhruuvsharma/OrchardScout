"""Image filters: more information per video frame than depth alone.

Every filter is plain image processing or geometry (no extra network), so it runs on any
camera and needs no training data. :class:`FrameAnalyzer` runs them per frame and returns
a :class:`FrameInfo`:

* **quality**: sharpness (variance of the Laplacian), exposure (mean, clipped dark and
  bright shares) and a 0-1 frame weight; blurred or badly exposed frames can be skipped.
* **contrast-limited equalisation** (CLAHE) of the grey image, for feature tracking under
  harsh sun and deep shade.
* **vegetation indices** from RGB: excess green ExG = 2g - r - b, excess red
  ExR = 1.4r - g, ExGR = ExG - ExR (Meyer and Neto 2008), with a vegetation mask
  (ExGR > 0). Bark, soil, stone and metal are not green; leaves and grass are.
* **surface normals** from the metric depth (cross product of neighbouring 3-D points,
  smoothed), and the angle to the up direction: ground-like, vertical (trunks, posts,
  walls) or neither (foliage).
* **height above the ground** of every pixel, from depth, pose and the flight height.
* **vertical edges**: long, near-vertical image gradients (trunk and post outlines).
* **optical flow** (DIS, OpenCV) to the previous frame, its divergence (looming: things
  coming closer expand) and **motion-parallax depth**: with the odometry's camera motion
  between two frames, each flow vector is triangulated into a depth that does not come
  from the network. It is reliable only where the parallax angle is large enough.
* a **semantic labeller** that combines them into the classes of
  :data:`orchardscout.scene.SEM_CLASSES`: sky (sky mask), ground (low, ground-like),
  trunk (vertical, not green, 0.15-2.6 m: up into the crown), branch (not green, not
  vertical, above the canopy base), foliage (green, above the canopy base), undergrowth
  (green, low), rock (low, not green, not flat), structure (the rest: not green, not
  trunk-like).

The rules are deliberately simple and their thresholds are stated in
:class:`FilterConfig`; ``scripts/eval_filters.py`` measures them against the simulator's
per-pixel truth. All filters run at half the camera resolution (``work_scale``) and the
labels are scaled back up.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import scene as sc


@dataclass
class FilterConfig:
    clahe_clip: float = 2.0
    clahe_grid: int = 8
    min_sharpness: float = 25.0  # variance of the Laplacian below this: blurred
    normal_step: int = 4  # px between the points used for normals
    normal_smooth: int = 5  # box filter on the normals
    ground_cos: float = 0.85  # |n . up| above this: ground-like
    vertical_cos: float = 0.35  # |n . up| below this: vertical surface
    ground_band: float = 0.25  # m: pixels lower than this above the ground are ground
    trunk_band: tuple[float, float] = (0.15, 2.6)  # m above the ground
    canopy_base: float = 1.45  # m; above this vegetation is canopy
    veg_thresh: float = 0.0  # ExGR above this: vegetation
    flow: bool = True
    flow_preset: int = cv2.DISOPTICAL_FLOW_PRESET_FAST
    min_parallax_deg: float = 1.0  # motion-parallax depth needs at least this angle
    max_flow_depth: float = 12.0
    work_scale: float = 0.5  # filters run on a downscaled frame


@dataclass
class FrameInfo:
    quality: dict
    gray_eq: np.ndarray
    exg: np.ndarray
    exgr: np.ndarray
    vegetation: np.ndarray  # bool
    normals: np.ndarray | None  # (H, W, 3) camera frame, NaN where unknown
    up_cos: np.ndarray | None  # |n . up|
    height: np.ndarray | None  # m above the ground (map frame z), NaN where unknown
    vertical_edges: np.ndarray  # float 0-1
    flow: np.ndarray | None = None  # (H, W, 2) to the previous frame
    divergence: np.ndarray | None = None
    parallax_depth: np.ndarray | None = None  # m, NaN where unreliable
    parallax_angle: np.ndarray | None = None  # deg
    labels: np.ndarray | None = None  # semantic class per pixel
    extras: dict = field(default_factory=dict)


def image_quality(gray: np.ndarray, min_sharpness: float = 25.0) -> dict:
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    sharp = float(lap.var())
    mean = float(gray.mean()) / 255.0
    dark = float(np.mean(gray < 8))
    bright = float(np.mean(gray > 247))
    w = np.clip(sharp / (2 * min_sharpness), 0.0, 1.0) * (1.0 - min(1.0, 2 * (dark + bright)))
    return {"sharpness": round(sharp, 1), "mean": round(mean, 3), "dark": round(dark, 4),
            "bright": round(bright, 4), "weight": round(float(w), 3),
            "usable": bool(sharp >= min_sharpness and dark + bright < 0.4)}


def vegetation_indices(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ExG and ExGR on chromatic coordinates (r + g + b = 1)."""
    x = rgb.astype(np.float32)
    s = x.sum(axis=2) + 1e-6
    r, g, b = x[..., 0] / s, x[..., 1] / s, x[..., 2] / s
    exg = 2.0 * g - r - b
    exr = 1.4 * r - g
    return exg, exg - exr


def depth_normals(depth: np.ndarray, K: np.ndarray, step: int = 4, smooth: int = 5
                  ) -> np.ndarray:
    """Camera-frame unit normals (H, W, 3) from planar depth; NaN where depth is missing."""
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    z = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan).astype(np.float32)
    x = (u - np.float32(K[0, 2])) * z / np.float32(K[0, 0])
    y = (v - np.float32(K[1, 2])) * z / np.float32(K[1, 1])
    du = [np.full((h, w), np.nan, np.float32) for _ in range(3)]
    dv = [np.full((h, w), np.nan, np.float32) for _ in range(3)]
    for c, a in enumerate((x, y, z)):
        du[c][:, :-step] = a[:, step:] - a[:, :-step]
        dv[c][:-step] = a[step:] - a[:-step]
    n = np.stack([du[1] * dv[2] - du[2] * dv[1], du[2] * dv[0] - du[0] * dv[2],
                  du[0] * dv[1] - du[1] * dv[0]], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + np.float32(1e-9)
    flip = n[..., 2] > 0
    n[flip] *= -1.0  # face the camera
    if smooth > 1:
        ok = np.isfinite(n).all(axis=-1).astype(np.float32)
        nz = np.nan_to_num(n)
        num = cv2.boxFilter(nz, -1, (smooth, smooth), normalize=False)
        den = cv2.boxFilter(ok, -1, (smooth, smooth), normalize=False)[..., None]
        n = num / np.maximum(den, 1e-6)
        n /= np.linalg.norm(n, axis=-1, keepdims=True) + np.float32(1e-9)
        n[den[..., 0] < 1] = np.nan
    return n


def vertical_edges(gray: np.ndarray) -> np.ndarray:
    """Strength (0-1) of long, near-vertical intensity edges."""
    g = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    vert = np.maximum(np.abs(gx) - 1.5 * np.abs(gy), 0.0)
    vert = cv2.blur(vert, (1, 15))  # long along the column
    return np.clip(vert / (np.percentile(vert, 99) + 1e-6), 0.0, 1.0)


def parallax_depth(flow: np.ndarray, K: np.ndarray, T_prev_cur: np.ndarray,
                   min_parallax_deg: float = 1.0, max_depth: float = 12.0
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Depth of each current pixel from its flow to the previous frame and the relative
    pose (current camera in the previous camera's frame). Midpoint triangulation;
    returns (depth, parallax angle in degrees), depth NaN where unreliable."""
    h, w = flow.shape[:2]
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    fx, fy = np.float32(K[0, 0]), np.float32(K[1, 1])
    cx, cy = np.float32(K[0, 2]), np.float32(K[1, 2])
    up, vp = u + flow[..., 0], v + flow[..., 1]
    d1 = ((u - cx) / fx, (v - cy) / fy, np.ones_like(u))  # current rays (z = 1)
    b = ((up - cx) / fx, (vp - cy) / fy, np.ones_like(u))  # previous rays
    R = T_prev_cur[:3, :3].astype(np.float32)
    t = T_prev_cur[:3, 3].astype(np.float32)
    a = tuple(R[i, 0] * d1[0] + R[i, 1] * d1[1] + R[i, 2] * d1[2] for i in range(3))
    aa = a[0] * a[0] + a[1] * a[1] + a[2] * a[2]
    bb = b[0] * b[0] + b[1] * b[1] + b[2] * b[2]
    ab = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    ta = a[0] * t[0] + a[1] * t[1] + a[2] * t[2]
    tb = b[0] * t[0] + b[1] * t[1] + b[2] * t[2]
    den = aa * bb - ab * ab
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (ab * tb - bb * ta) / den  # d1 has z = 1: this is the planar depth
        ang = np.degrees(np.arccos(np.clip(ab / np.sqrt(aa * bb), -1.0, 1.0)))
    ok = ((ang >= min_parallax_deg) & (z > 0.2) & (z < max_depth) & (up >= 0) & (up < w)
          & (vp >= 0) & (vp < h) & (np.abs(den) > 1e-12))
    return np.where(ok, z, np.nan).astype(np.float32), ang.astype(np.float32)


class FrameAnalyzer:
    """Runs the filters on consecutive frames (keeps the previous frame for the flow)."""

    def __init__(self, K: np.ndarray, config: FilterConfig | None = None) -> None:
        self.K = K
        self.cfg = config or FilterConfig()
        self._clahe = cv2.createCLAHE(clipLimit=self.cfg.clahe_clip,
                                      tileGridSize=(self.cfg.clahe_grid, self.cfg.clahe_grid))
        self._dis = cv2.DISOpticalFlow_create(self.cfg.flow_preset) if self.cfg.flow else None
        self._prev: tuple[np.ndarray, np.ndarray] | None = None  # gray, T_M_cam

    def __call__(self, rgb: np.ndarray, gray: np.ndarray, depth: np.ndarray,
                 sky: np.ndarray, T_M_cam: np.ndarray | None, altitude: float = 1.0
                 ) -> FrameInfo:
        """Filters on a downscaled copy of the frame; ``labels`` come back at full size."""
        cfg = self.cfg
        H, W = gray.shape
        k = cfg.work_scale
        w, h = int(round(W * k)), int(round(H * k))
        K = self.K.copy()
        K[:2] *= k
        if k != 1.0:
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
            gray = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
            depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
            sky = cv2.resize(sky.astype(np.uint8), (w, h),
                             interpolation=cv2.INTER_NEAREST).astype(bool)
        q = image_quality(gray, cfg.min_sharpness * k * k)
        geq = self._clahe.apply(gray)
        exg, exgr = vegetation_indices(rgb)
        veg = (exgr > cfg.veg_thresh) & ~sky
        normals = up_cos = height = None
        if T_M_cam is not None:
            normals = depth_normals(depth, K, max(1, int(cfg.normal_step * k)),
                                    cfg.normal_smooth)
            up_cam = T_M_cam[2, :3].astype(np.float32)  # map z axis in camera coordinates
            up_cos = np.abs(normals @ up_cam)
            v, u = np.mgrid[0:h, 0:w].astype(np.float32)
            z = np.where(np.isfinite(depth), depth, np.nan).astype(np.float32)
            height = (up_cam[0] * (u - K[0, 2]) * z / K[0, 0]
                      + up_cam[1] * (v - K[1, 2]) * z / K[1, 1] + up_cam[2] * z
                      + np.float32(T_M_cam[2, 3]))
        info = FrameInfo(quality=q, gray_eq=geq, exg=exg, exgr=exgr, vegetation=veg,
                         normals=normals, up_cos=up_cos, height=height,
                         vertical_edges=vertical_edges(gray))
        prev_ok = self._prev is not None and self._prev[0].shape == gray.shape
        if self._dis is not None and prev_ok:
            g0, T0 = self._prev
            flow = self._dis.calc(gray, g0, None)  # current -> previous
            info.flow = flow
            fx = cv2.Sobel(flow[..., 0], cv2.CV_32F, 1, 0, ksize=3) / 8.0
            fy = cv2.Sobel(flow[..., 1], cv2.CV_32F, 0, 1, ksize=3) / 8.0
            info.divergence = -(fx + fy)  # > 0: expanding (approaching)
            if T0 is not None and T_M_cam is not None:
                T_prev_cur = np.linalg.inv(T0) @ T_M_cam
                pd, ang = parallax_depth(flow, K, T_prev_cur, cfg.min_parallax_deg,
                                         cfg.max_flow_depth)
                pd[sky] = np.nan
                info.parallax_depth, info.parallax_angle = pd, ang
        self._prev = (gray, None if T_M_cam is None else T_M_cam.copy())
        lab = self.label(info, sky, depth)
        info.labels = lab if k == 1.0 else cv2.resize(
            lab.astype(np.int16), (W, H), interpolation=cv2.INTER_NEAREST).astype(np.int64)
        info.extras["work_scale"] = k
        return info

    def label(self, info: FrameInfo, sky: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """Rule-based semantic classes (see the module docstring)."""
        cfg = self.cfg
        h, w = sky.shape
        lab = np.full((h, w), -1, np.int64)
        lab[sky] = sc.SKY
        if info.height is None:
            return lab
        z = info.height
        known = np.isfinite(z) & ~sky
        veg = info.vegetation
        upc = np.nan_to_num(info.up_cos, nan=0.5)
        groundish = known & (z < cfg.ground_band) & ((upc > 0.6) | (z < 0.1))
        # green and raised and not flat: a plant on the ground, not the grass itself
        lab[groundish & ~(veg & (z > 0.2) & (upc < 0.6))] = sc.GROUND
        rest = known & (lab < 0)
        vertical = upc < cfg.vertical_cos
        lo, hi = cfg.trunk_band
        trunkish = rest & ~veg & vertical & (z > lo) & (z < hi)
        lab[trunkish] = sc.TRUNK
        rest = known & (lab < 0)
        lab[rest & veg & (z >= cfg.canopy_base)] = sc.FOLIAGE
        lab[rest & veg & (z < cfg.canopy_base)] = sc.UNDERGROWTH
        rest = known & (lab < 0)
        lab[rest & (z >= cfg.canopy_base)] = sc.BRANCH  # non-green wood up in the canopy
        rest = known & (lab < 0)
        lab[rest & (z < 0.7) & ~vertical] = sc.ROCK
        rest = known & (lab < 0)
        lab[rest] = sc.STRUCTURE
        return lab


__all__ = ["FilterConfig", "FrameInfo", "FrameAnalyzer", "image_quality",
           "vegetation_indices", "depth_normals", "vertical_edges", "parallax_depth"]
