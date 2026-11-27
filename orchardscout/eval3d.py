"""Ground truth and scores for the 3-D voxel map (simulation only; evaluation only).

Frames. The agent's map is terrain-following: its z is height above the ground under it
(the odometry holds the camera at the flight height above the ground plane it sees).
Ground truth is put in the same convention: world x, y and height above the terrain,
z - H(x, y). The map's x, y are aligned to the world with the open-loop start alignment
(first pose only, :func:`orchardscout.metrics.start_alignment_2d`).

Scores (the usual ones for 3-D reconstruction, e.g. Tanks and Temples):

* **precision@d**: share of the map's occupied voxels within d of a true surface (any true
  surface, seen or not, so nothing correct is penalised);
* **recall@d** (completeness): share of the true surface voxels that the camera saw (from
  ground-truth depth along the true trajectory, with the mapper's range limit) that have
  an occupied map voxel within d;
* **F-score** = harmonic mean; precision and recall also per semantic class.

Only the farm world has full ground truth (its render meshes are sampled).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from . import scene as sc
from .scene import sample_surface


def to_agl(points_w: np.ndarray, layout) -> np.ndarray:
    """World points -> (x, y, height above the terrain)."""
    out = np.array(points_w, dtype=np.float64, copy=True)
    out[:, 2] -= layout.ground.height(out[:, 0], out[:, 1])
    return out


def gt_object_surfaces(layout, spacing: float = 0.04, pad: float = 20.0,
                       seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Points on every object surface of a farm layout (not the ground), in AGL coordinates,
    with their semantic class. The ground is the plane z = 0 in these coordinates."""
    if layout.world != "farm":
        raise ValueError("3-D ground truth needs the farm world")
    rng = np.random.default_rng(seed)
    xmin, ymin, xmax, ymax = layout.bbox()
    pts, cls = [], []
    for part in layout.scene.parts:
        if part.cls == sc.GROUND:
            continue
        v = part.verts
        if (v[:, 0].max() < xmin - pad or v[:, 0].min() > xmax + pad
                or v[:, 1].max() < ymin - pad or v[:, 1].min() > ymax + pad):
            continue
        p = sample_surface(v, part.faces, spacing, rng)
        pts.append(p)
        cls.append(np.full(len(p), part.cls, np.int64))
    p = np.vstack(pts) if pts else np.zeros((0, 3))
    return to_agl(p, layout), np.concatenate(cls) if cls else np.zeros(0, np.int64)


class ObservedGT:
    """Accumulates the true surface voxels seen by the camera along the true trajectory."""

    def __init__(self, layout, K: np.ndarray, voxel: float = 0.1, max_range: float = 7.0,
                 stride: int = 2) -> None:
        self.layout = layout
        self.K = K
        self.voxel = voxel
        self.max_range = max_range
        self.stride = stride
        self._keys: list[np.ndarray] = []
        self._cls: list[np.ndarray] = []

    def add(self, depth_gt: np.ndarray, seg: np.ndarray | None, T_W_cam: np.ndarray) -> None:
        s = self.stride
        d = depth_gt[::s, ::s]
        m = np.isfinite(d) & (d > 0.2) & (d < self.max_range)
        if seg is not None:
            m &= seg[::s, ::s] != sc.SKY
        v, u = np.nonzero(m)
        z = d[v, u].astype(np.float64)
        K = self.K
        pc = np.column_stack([(u * s - K[0, 2]) * z / K[0, 0], (v * s - K[1, 2]) * z / K[1, 1],
                              z])
        pw = pc @ T_W_cam[:3, :3].T + T_W_cam[:3, 3]
        pa = to_agl(pw, self.layout)
        vox = np.floor(pa / self.voxel).astype(np.int64)
        cls = (seg[::s, ::s][v, u].astype(np.int64) if seg is not None
               else np.full(len(vox), -1, np.int64))
        key = _pack(vox)
        key, first = np.unique(key, return_index=True)
        self._keys.append(key)
        self._cls.append(cls[first])
        if sum(len(k) for k in self._keys) > 4_000_000:
            self._merge()

    def _merge(self) -> None:
        k = np.concatenate(self._keys)
        c = np.concatenate(self._cls)
        k, first = np.unique(k, return_index=True)
        self._keys, self._cls = [k], [c[first]]

    def voxels(self) -> tuple[np.ndarray, np.ndarray]:
        """Unique observed voxel centres (AGL) and their (first) class."""
        if not self._keys:
            return np.zeros((0, 3)), np.zeros(0, np.int64)
        self._merge()
        return (_unpack(self._keys[0]) + 0.5) * self.voxel, self._cls[0]


_OFF = 1 << 20


def _pack(v: np.ndarray) -> np.ndarray:
    v = v + _OFF
    return (v[:, 0] << 42) | (v[:, 1] << 21) | v[:, 2]


def _unpack(k: np.ndarray) -> np.ndarray:
    m = (1 << 21) - 1
    return np.column_stack([(k >> 42) & m, (k >> 21) & m, k & m]) - _OFF


def score(
    recon_agl: np.ndarray,
    obj_pts: np.ndarray,
    obj_cls: np.ndarray,
    seen_vox: np.ndarray,
    seen_cls: np.ndarray,
    ds: tuple[float, ...] = (0.1, 0.2, 0.3),
) -> dict:
    """Precision / recall / F of map voxel centres (AGL coordinates) against the truth."""
    out: dict = {"n_map_voxels": int(len(recon_agl)), "n_seen_true_voxels": int(len(seen_vox))}
    if not len(recon_agl) or not len(seen_vox):
        return out
    d_gnd = np.abs(recon_agl[:, 2])
    if len(obj_pts):
        d_obj, j = cKDTree(obj_pts).query(recon_agl, distance_upper_bound=2.0)
        near_cls = obj_cls[np.minimum(j, len(obj_cls) - 1)]
    else:
        d_obj, near_cls = np.full(len(recon_agl), np.inf), np.full(len(recon_agl), sc.GROUND)
    d_true = np.minimum(d_obj, d_gnd)
    recon_cls = np.where(d_gnd <= d_obj, sc.GROUND, near_cls)
    rtree = cKDTree(recon_agl)
    d_seen = rtree.query(seen_vox, distance_upper_bound=2.0)[0]
    for d in ds:
        p = float(np.mean(d_true <= d))
        r = float(np.mean(d_seen <= d))
        out[f"precision@{d:g}"] = round(p, 4)
        out[f"recall@{d:g}"] = round(r, 4)
        out[f"f@{d:g}"] = round(2 * p * r / max(p + r, 1e-9), 4)
    d = ds[len(ds) // 2]
    per = {}
    for c, name in enumerate(sc.SEM_CLASSES):
        mr, ms = recon_cls == c, seen_cls == c
        if mr.sum() < 20 and ms.sum() < 20:
            continue
        per[name] = {"map_voxels": int(mr.sum()), "seen_true_voxels": int(ms.sum()),
                     f"precision@{d:g}": round(float(np.mean(d_true[mr] <= d)), 4)
                     if mr.any() else None,
                     f"recall@{d:g}": round(float(np.mean(d_seen[ms] <= d)), 4)
                     if ms.any() else None}
    out["per_class"] = per
    out["median_error_m"] = round(float(np.median(np.minimum(d_true, 2.0))), 4)
    return out


__all__ = ["to_agl", "gt_object_surfaces", "ObservedGT", "score"]
