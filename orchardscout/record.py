"""Flight recorder for the ground station: every panel and number of a flight, frame by frame,
so a dashboard video can be composed afterwards (``scripts/make_update_video.py``).

Layout of a recording directory::

    meta.json            camera, depth model, link, tile names
    states.jsonl         one JSON line per processed frame (pose, timings, link, map, ...)
    cam/00001.jpg        the frame as the ground station received it (after decoding)
    depth/00001.png      metric depth, uint16 millimetres
    filters/00001.jpg    mosaic of the filter images (:data:`TILES`, 4 x 2 tiles)
    map/00001.jpg        the 2-D map panel
    vox/00001.npz        3-D map snapshot (every ``voxel_every`` frames)

Nothing here feeds back into the flight; it only writes files.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .scene import SEM_COLORS
from .voxels import VoxelCloud

TILE = (240, 320)  # (h, w) of one filter tile (landscape cameras; portrait: (320, 180))
TILES = ("classes", "vegetation", "normals", "height", "flow", "edges", "parallax",
         "contrast")
TILE_TITLES = {
    "classes": "classes (rules on the filters)",
    "vegetation": "vegetation index ExG",
    "normals": "surface normals (from depth)",
    "height": "height above ground",
    "flow": "optical flow (DIS)",
    "edges": "vertical edges",
    "parallax": "depth from motion parallax",
    "contrast": "contrast (CLAHE)",
}


def _fit(img: np.ndarray, tile: tuple[int, int] = TILE) -> np.ndarray:
    h, w = tile
    interp = cv2.INTER_NEAREST if img.dtype != np.uint8 or img.ndim == 2 else cv2.INTER_AREA
    return cv2.resize(img, (w, h), interpolation=interp)


def _cmap(x: np.ndarray, lo: float, hi: float, cmap: int, invalid=(30, 30, 30)) -> np.ndarray:
    ok = np.isfinite(x)
    t = np.clip((np.nan_to_num(x, nan=lo) - lo) / max(hi - lo, 1e-6), 0, 1)
    img = cv2.applyColorMap((255 * t).astype(np.uint8), cmap)[..., ::-1].copy()
    img[~ok] = invalid
    return img


def flow_rgb(flow: np.ndarray, max_px: float | None = None) -> np.ndarray:
    """Optical flow as colour: hue = direction, brightness = speed (scaled to the frame's
    98th percentile unless ``max_px`` is given)."""
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    if max_px is None:
        max_px = max(2.0, float(np.percentile(mag, 98)))
    hsv = np.zeros((*flow.shape[:2], 3), np.uint8)
    hsv[..., 0] = (ang * 90 / np.pi).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = (255 * np.clip(mag / max_px, 0, 1)).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def label_rgb(labels: np.ndarray, gray: np.ndarray | None = None, alpha: float = 0.8
              ) -> np.ndarray:
    """Class colours (unlabelled pixels dark), blended over the grey image if given."""
    col = np.full((*labels.shape, 3), 25, np.uint8)
    ok = labels >= 0
    col[ok] = SEM_COLORS[labels[ok]]
    if gray is None:
        return col
    g = cv2.resize(gray, labels.shape[::-1])[..., None].astype(np.float32)
    return (alpha * col + (1 - alpha) * g).astype(np.uint8)


def filter_tiles(info, gray: np.ndarray, tile: tuple[int, int] = TILE
                 ) -> dict[str, np.ndarray]:
    """The filter images of one frame as RGB tiles (``tile`` = (h, w)), by name."""
    blank = np.full((*tile, 3), 30, np.uint8)

    def fit(img):
        return _fit(img, tile)

    t = {"classes": fit(label_rgb(info.labels, gray)) if info.labels is not None else blank,
         "vegetation": fit(_cmap(info.exg, -0.1, 0.6, cv2.COLORMAP_VIRIDIS)),
         "edges": fit(_cmap(info.vertical_edges, 0.0, 1.0, cv2.COLORMAP_BONE)),
         "contrast": fit(np.repeat(info.gray_eq[..., None], 3, axis=2))}
    if info.normals is not None:
        n = info.normals
        img = ((np.nan_to_num(n) * np.array([1, -1, -1]) + 1) * 127.5).astype(np.uint8)
        img[~np.isfinite(n).all(axis=-1)] = 30
        t["normals"] = fit(img)
    if info.height is not None:
        t["height"] = fit(_cmap(info.height, 0.0, 3.0, cv2.COLORMAP_TURBO))
    if info.flow is not None:
        t["flow"] = fit(flow_rgb(info.flow))
    if info.parallax_depth is not None:
        t["parallax"] = fit(_cmap(info.parallax_depth, 0.5, 12.0, cv2.COLORMAP_INFERNO))
    return {k: t.get(k, blank) for k in TILES}


def mosaic(tiles: dict[str, np.ndarray], cols: int = 4) -> np.ndarray:
    rows = [np.concatenate([tiles[k] for k in TILES[i:i + cols]], axis=1)
            for i in range(0, len(TILES), cols)]
    return np.concatenate(rows, axis=0)


def split_mosaic(img: np.ndarray, cols: int = 4, tile: tuple[int, int] = TILE
                 ) -> dict[str, np.ndarray]:
    h, w = tile
    return {k: img[(i // cols) * h:(i // cols + 1) * h, (i % cols) * w:(i % cols + 1) * w]
            for i, k in enumerate(TILES)}


def save_cloud(path: str | Path, cloud: VoxelCloud) -> None:
    """Compact voxel snapshot: integer indices, colour, class."""
    idx = np.round(cloud.centres / cloud.voxel - 0.5).astype(np.int32)
    np.savez_compressed(path, idx=idx, rgb=cloud.rgb.astype(np.uint8),
                        cls=cloud.cls.astype(np.int8), voxel=cloud.voxel)


def load_cloud(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """(centres, rgb, cls, voxel) of a snapshot written by :func:`save_cloud`."""
    z = np.load(path)
    v = float(z["voxel"])
    return (z["idx"] + 0.5) * v, z["rgb"], z["cls"].astype(np.int64), v


class FlightRecorder:
    def __init__(self, out: str | Path, meta: dict, voxel_every: int = 10,
                 jpeg_quality: int = 90, tile: tuple[int, int] = TILE) -> None:
        self.dir = Path(out)
        for sub in ("cam", "depth", "filters", "map", "vox"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        meta = dict(meta, tiles=list(TILES), tile_titles=TILE_TITLES, tile_size=list(tile),
                    voxel_every=voxel_every)
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=1))
        self._states = open(self.dir / "states.jsonl", "w")
        self.voxel_every = voxel_every
        self.tile = tuple(tile)
        self.q = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]

    def _jpg(self, sub: str, n: int, rgb: np.ndarray) -> None:
        cv2.imwrite(str(self.dir / sub / f"{n:05d}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                    self.q)

    def frame(self, n: int, rgb: np.ndarray, depth: np.ndarray, gray: np.ndarray, info,
              map_panel: np.ndarray | None, state: dict) -> None:
        self._jpg("cam", n, rgb)
        mm = np.clip(np.nan_to_num(depth, nan=0.0, posinf=65.535) * 1000.0, 0, 65535
                     ).astype(np.uint16)
        cv2.imwrite(str(self.dir / "depth" / f"{n:05d}.png"), mm)
        if info is not None:
            self._jpg("filters", n, mosaic(filter_tiles(info, gray, self.tile)))
        if map_panel is not None:
            self._jpg("map", n, map_panel)
        self._states.write(json.dumps(state, separators=(",", ":")) + "\n")
        self._states.flush()

    def voxels(self, n: int, cloud: VoxelCloud) -> None:
        save_cloud(self.dir / "vox" / f"{n:05d}.npz", cloud)

    def close(self) -> None:
        self._states.close()


def frame_state(n: int, fr, res, agent, explorer, guard, link, lat_ms: float,
                info=None, filter_ms: float | None = None) -> dict:
    """The numbers shown on the dashboard for one processed frame."""
    T = res.T_M_cam
    e = agent.estimate()
    last = {k: round(1e3 * v[-1], 1) for k, v in agent.timings.items() if v}
    if filter_ms is not None:
        last["filters"] = round(filter_ms, 1)
        if "voxels" in last:
            last["voxels"] = round(max(0.0, last["voxels"] - filter_ms), 1)
    cls = agent.tree_classes()
    s = {"n": n, "seq": fr.seq, "t": round(fr.t, 3), "telem": fr.telemetry,
         "pose": [round(float(T[0, 3]), 3), round(float(T[1, 3]), 3), round(float(T[2, 3]), 3),
                  round(float(np.degrees(np.arctan2(T[1, 2], T[0, 2]))), 1)],
         "scale": round(float(res.frame.scale), 4), "ms": last, "latency_ms": round(lat_ms, 1),
         "link": dict(getattr(link, "stats", {})),
         "trees": int(len(agent.mapper.trunks.confirmed())),
         "tree_classes": [int(np.sum(cls == i)) for i in range(3)] + [int(np.sum(cls < 0))],
         "hazards": int(len(agent.hazards())),
         "gpu_c": None if not np.isfinite(guard.temp) else round(float(guard.temp), 1)}
    reasm = getattr(link, "reasm", None)
    if reasm is not None:
        s["link"] |= {"completed": reasm.completed, "incomplete": reasm.lost}
    if res.vo is not None:
        s["vo"] = {"tracked": int(res.vo.n_tracked), "inliers": int(res.vo.n_inliers),
                   "keyframe": bool(res.vo.new_keyframe), "lost": bool(res.vo.lost)}
    if e is not None:
        s["est"] = {"rows": e.n_rows, "trees": e.n_trees, "length": round(e.length_m, 2),
                    "width": round(e.width_m, 2), "row_spacing": round(e.row_spacing_m, 2),
                    "tree_spacing": round(e.tree_spacing_m, 2)}
    if agent.voxmap is not None:
        s["voxmap"] = {"blocks": agent.voxmap.n, "mb": round(agent.voxmap.memory_mb, 1)}
    if explorer is not None:
        s["explore"] = {"mode": str(explorer.mode), "status": explorer.status}
    if info is not None:
        q = info.quality
        s["quality"] = {"sharpness": q["sharpness"], "usable": q["usable"],
                        "weight": q["weight"], "brightness": q["mean"]}
        s["vegetation_pct"] = round(100 * float(np.mean(info.vegetation)), 1)
        if info.labels is not None:
            lab = info.labels
            s["class_pct"] = [round(100 * float(np.mean(lab == c)), 1)
                              for c in range(len(SEM_COLORS))]
    return s


__all__ = ["TILE", "TILES", "TILE_TITLES", "flow_rgb", "label_rgb", "filter_tiles", "mosaic",
           "split_mosaic", "save_cloud", "load_cloud", "FlightRecorder", "frame_state"]
