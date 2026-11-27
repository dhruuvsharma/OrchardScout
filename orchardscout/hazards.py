"""Hazards at flight height that are not trunks: bushes, low branches, leaf clusters.

Trunk detection only accepts compact vertical columns of points, so anything else in the
drone's way would be invisible to the planner. Raw depth points cannot simply be marked as
obstacles either: over open grass the network bends the ground upwards a few metres out
("rising ground"), and the whole field would fill with false obstacles. This module keeps a
separate, height-aware evidence grid in the map frame:

* Band: only space the drone sweeps matters, 0.55-1.45 m above the ground plane (flight
  height 1.0 m, drone radius 0.18 m, plus 0.27 m margin). Lower things (grass tufts, low
  weeds) and the canopy above are ignored.
* Range: only points within 4 m horizontally, where depth is accurate and rising ground is
  still well below the band.
* Hit: a cell gets positive evidence when at least ``min_cell_points`` depth points fall in
  it inside the band (points near this frame's trunk detections are left to the trunk map).
* Clear: every pixel ray crosses the band for part of its length; the cells it passes
  through, at band height, before reaching what it sees, get negative evidence. A ray that
  hits the ground beyond a branch passes *under* the branch, below the band's top, so it
  only clears the cells where its own height is inside the band. Sky rays clear up to the
  range limit.
* A cell is a hazard while its log-odds is above ``hazard_thresh`` (about two frames of
  hits); flying pixels and one-frame noise fade as soon as the area is seen clear again.

The grid shares the occupancy grid's geometry (``OccupancyGrid.to_cell``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from . import geometry as geo


@dataclass
class HazardConfig:
    band: tuple[float, float] = (0.55, 1.45)  # m above the ground plane
    max_range: float = 4.0  # m, horizontal
    min_range: float = 0.3  # m: the camera's own surroundings are not observed
    stride: int = 4  # pixel subsampling
    min_cell_points: int = 3
    trunk_exclude: float = 0.35  # m around trunk detections of the same frame
    clear_step: float = 0.15  # m, horizontal sampling of ray segments inside the band
    clear_stop: float = 0.25  # m short of the ray's end (its end may be the hazard itself)
    l_hit: float = 0.9
    l_clear: float = -0.35
    l_min: float = -2.0
    l_max: float = 4.0
    hazard_thresh: float = 1.5


class HazardGrid:
    def __init__(self, grid, config: HazardConfig | None = None) -> None:
        """``grid``: the occupancy grid whose cell geometry is shared."""
        self.cfg = config or HazardConfig()
        self.grid = grid
        self.logodds = np.zeros((grid.n, grid.n), np.float32)
        self._lo = np.array([grid.n, grid.n])  # bounding box of touched cells
        self._hi = np.array([-1, -1])
        self.last_hits = np.zeros((0, 2))

    def update(self, depth: np.ndarray, sky: np.ndarray, K: np.ndarray, T_M_cam: np.ndarray,
               trunks_xy: np.ndarray | None = None) -> None:
        """Integrate one frame: metric planar ``depth`` (inf / NaN where unknown), ``sky``
        mask, camera pose in the map frame and this frame's trunk detections.

        Everything a frame touches lies within ``max_range`` of the camera, so cells are
        marked in a small local window (no sorting of the many ray samples)."""
        c, g = self.cfg, self.grid
        h, w = depth.shape
        half = int(np.ceil((c.max_range + 0.5) / g.cfg.resolution))
        base = g.to_cell(T_M_cam[:2, 3]) - half  # window origin (cell indices)
        size = 2 * half + 1

        def local(pts: np.ndarray) -> np.ndarray:
            ij = g.to_cell(pts) - base
            ok = (ij >= 0).all(1) & (ij < size).all(1)
            return ij[ok]
        s = c.stride
        v, u = np.mgrid[0:h:s, 0:w:s]
        d = depth[::s, ::s]
        sk = sky[::s, ::s]
        rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1],
                         np.ones(u.shape)], -1).reshape(-1, 3)
        d = d.reshape(-1).astype(np.float64)
        sk = sk.reshape(-1)
        known = np.isfinite(d) & (d > 0) & ~sk
        use = known | sk
        rays, d, sk = rays[use], d[use], sk[use]
        R, o = T_M_cam[:3, :3], T_M_cam[:3, 3]
        dirs = rays @ R.T  # map-frame ray directions with unit planar depth
        # ---- hits: endpoints inside the band and within range
        hit_win = np.zeros((size, size), bool)
        self.last_hits = np.zeros((0, 2))
        P = o + dirs * np.where(sk, 0.0, d)[:, None]
        hr = np.linalg.norm(P[:, :2] - o[:2], axis=1)
        hit = (~sk & (P[:, 2] > c.band[0]) & (P[:, 2] < c.band[1]) & (hr <= c.max_range)
               & (hr >= c.min_range))
        if hit.any() and trunks_xy is not None and len(trunks_xy):
            near, _ = cKDTree(trunks_xy).query(P[hit, :2])
            idx = np.nonzero(hit)[0]
            hit[idx[near < c.trunk_exclude]] = False
        if hit.any():
            ij = local(P[hit, :2])
            cnt = np.bincount(ij[:, 0] * size + ij[:, 1], minlength=size * size)
            hit_win = (cnt >= c.min_cell_points).reshape(size, size)
            if hit_win.any():
                self.last_hits = g.to_world(np.argwhere(hit_win) + base)
        # ---- clear: ray segments inside the band, short of the ray's end
        dxy = np.linalg.norm(dirs[:, :2], axis=1)
        dz = dirs[:, 2]
        t_end = np.where(sk, np.inf, d - c.clear_stop / np.maximum(dxy, 1e-6))
        t_end = np.minimum(t_end, c.max_range / np.maximum(dxy, 1e-6))
        with np.errstate(divide="ignore", invalid="ignore"):
            ta = (c.band[0] - o[2]) / dz
            tb = (c.band[1] - o[2]) / dz
        t0 = np.where(np.abs(dz) < 1e-9, 0.0, np.minimum(ta, tb))
        t1 = np.where(np.abs(dz) < 1e-9, np.inf, np.maximum(ta, tb))
        t0 = np.maximum(t0, c.min_range / np.maximum(dxy, 1e-6))
        t1 = np.minimum(t1, t_end)
        ok = t1 > t0
        clear_win = np.zeros((size, size), bool)
        if ok.any():
            t0, t1, dd = t0[ok], t1[ok], dirs[ok]
            n = np.ceil((t1 - t0) * dxy[ok] / c.clear_step).astype(np.int64) + 1
            n = np.minimum(n, 60)
            idx = np.repeat(np.arange(len(n)), n)
            k = np.arange(len(idx)) - np.repeat(np.cumsum(n) - n, n)
            frac = k / np.maximum(np.repeat(n, n) - 1, 1)
            t = t0[idx] + frac * (t1 - t0)[idx]
            ij = local(o[:2] + dd[idx, :2] * t[:, None])
            clear_win[ij[:, 0], ij[:, 1]] = True
            clear_win &= ~hit_win
        # write the window back into the grid (cells outside the map are dropped)
        i0, j0 = np.maximum(base, 0)
        i1, j1 = np.minimum(base + size, g.n)
        if i1 <= i0 or j1 <= j0:
            return
        sl = (slice(i0 - base[0], i1 - base[0]), slice(j0 - base[1], j1 - base[1]))
        sub = self.logodds[i0:i1, j0:j1]
        sub[clear_win[sl]] += c.l_clear
        sub[hit_win[sl]] += c.l_hit
        np.clip(sub, c.l_min, c.l_max, out=sub)
        if clear_win.any() or hit_win.any():
            self._lo = np.minimum(self._lo, [i0, j0])
            self._hi = np.maximum(self._hi, [i1 - 1, j1 - 1])

    def hazards(self) -> np.ndarray:
        """Centres (K, 2) of the cells currently believed to hold a hazard (map frame)."""
        if (self._hi < 0).any():
            return np.zeros((0, 2))
        (i0, j0), (i1, j1) = self._lo, self._hi + 1
        sub = self.logodds[i0:i1, j0:j1]
        ij = np.argwhere(sub >= self.cfg.hazard_thresh) + [i0, j0]
        return self.grid.to_world(ij) if len(ij) else np.zeros((0, 2))


def band_points(depth: np.ndarray, K: np.ndarray, T_M_cam: np.ndarray, band, max_range,
                stride: int = 3) -> np.ndarray:
    """Map-frame points of a depth map inside a height band and range (diagnostics)."""
    P, _ = geo.backproject(depth, K, stride=stride)
    Pm = geo.transform_points(T_M_cam, P)
    r = np.linalg.norm(Pm[:, :2] - T_M_cam[:2, 3], axis=1)
    return Pm[(Pm[:, 2] > band[0]) & (Pm[:, 2] < band[1]) & (r <= max_range)]
