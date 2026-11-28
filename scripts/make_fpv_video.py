"""Compose the FPV forest test video (1920x1080): a real FPV clip (not ours, a banking racing
drone in a dense spruce forest) through the ground station with roll levelling.

    python scripts/make_fpv_video.py --record runs/fpv_test/rec2 --prefix runs/fpv_test/fpv2 \
        --video "tests/Test Video/Test Video.mp4" --out runs/fpv_test/fpv_forest_test.mp4

``--record`` is a ``ground_station.py --record`` directory made with ``--link video --level
roll``; ``--prefix`` the ground station's output prefix (``*_estimate.json``,
``*_voxels.npz``, ``*_trajectory.npz``). Sections: the clip and the tilt problem, how the
roll is found and removed, the full run as a dashboard (slow motion), the final 3-D world,
results and limits. There is no ground truth for this clip: nothing here is scored.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from make_update_video import (  # noqa: E402
    ACCENT,
    BAD,
    BG,
    FPS,
    GOOD,
    MUTED,
    PANEL,
    TEAL,
    TEXT,
    H,
    Text,
    W,
    card,
    fade,
    font,
    paste,
)

from orchardscout.export3d import exposed_faces, height_colors, render_view  # noqa: E402
from orchardscout.record import TILE_TITLES, load_cloud, split_mosaic  # noqa: E402
from orchardscout.scene import SEM_CLASSES, SEM_COLORS  # noqa: E402
from orchardscout.viz import colorize_depth  # noqa: E402

GREEN = (90, 230, 120)
HORIZON = (255, 160, 40)


def extract_raw(video: str, out_dir: Path, size: tuple[int, int]) -> None:
    """Every source frame as a JPEG at the working size (for the 'as filmed' panel)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video)
    k = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        f = out_dir / f"{k:05d}.jpg"
        if not f.exists():
            cv2.imwrite(str(f), cv2.resize(bgr, size, interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
        k += 1
    cap.release()


def horizon_points(up: np.ndarray, K: np.ndarray, w: int, h: int):
    """End points of the true horizon (image of the level plane through the camera)."""
    n = np.linalg.inv(K).T @ up  # line n . (x, y, 1) = 0
    pts = []
    for x in (-w, 2 * w):
        if abs(n[1]) > 1e-9:
            pts.append((x, -(n[0] * x + n[2]) / n[1]))
    return pts if len(pts) == 2 else None


def up_vec(roll: float, pitch: float) -> np.ndarray:
    r, p = np.deg2rad(roll), np.deg2rad(pitch)
    return np.array([-np.sin(r) * np.cos(p), -np.cos(r) * np.cos(p), np.sin(p)])


def draw_attitude(img: np.ndarray, s: dict, K: np.ndarray, k: float,
                  extend: bool = False) -> None:
    """Trunk lines used (green) and the estimated horizon (orange) on a raw frame scaled by
    ``k`` from the working size."""
    tel = s.get("telem", {})
    for x1, y1, x2, y2 in tel.get("att_segments", []):
        if extend:  # long thin extension: the lines meet at the vertical vanishing point
            d = np.array([x2 - x1, y2 - y1], float)
            d /= max(np.linalg.norm(d), 1e-6)
            a = np.array([x1, y1]) - 2000 * d
            b = np.array([x2, y2]) + 2000 * d
            cv2.line(img, tuple(np.int32(a * k)), tuple(np.int32(b * k)), (60, 140, 80), 1,
                     cv2.LINE_AA)
        cv2.line(img, (int(x1 * k), int(y1 * k)), (int(x2 * k), int(y2 * k)), GREEN, 2,
                 cv2.LINE_AA)
    if "roll_deg" in tel:
        Kk = K.copy()
        Kk[:2] *= k
        pts = horizon_points(up_vec(tel["roll_deg"], tel["pitch_deg"]), Kk, img.shape[1],
                             img.shape[0])
        if pts:
            p0, p1 = (tuple(np.int32(p)) for p in pts)
            cv2.line(img, p0, p1, HORIZON, 2, cv2.LINE_AA)


class Plot:
    """Roll and pitch over the clip (static background) with a moving cursor."""

    def __init__(self, states: list[dict], size=(640, 210), roll_lim=75, pitch_lim=40):
        self.w, self.h = size
        self.n = len(states)
        self.roll = np.array([s["telem"].get("roll_deg", 0.0) for s in states])
        self.pitch = np.array([s["telem"].get("pitch_deg", 0.0) for s in states])
        self.meas = np.array([s["telem"].get("att_measured", False) for s in states])
        self.t = np.array([s["telem"].get("src_frame", i) for i, s in enumerate(states)]) / 30.0
        self.lims = (roll_lim, pitch_lim)
        bg = np.full((self.h, self.w, 3), PANEL, np.uint8)
        self.y0 = 34
        for r in range(2):
            ya, yb = self._band(r)
            cv2.line(bg, (60, (ya + yb) // 2), (self.w - 10, (ya + yb) // 2), (70, 76, 84), 1)
            cv2.line(bg, (60, ya), (self.w - 10, ya), (44, 50, 57), 1)
            cv2.line(bg, (60, yb), (self.w - 10, yb), (44, 50, 57), 1)
        self._curve(bg, self.roll, 0, ACCENT)
        self._curve(bg, self.pitch, 1, TEAL)
        self.ticks = []
        for sec in range(0, int(self.t[-1]) + 1, 5):
            x = self._x(int(np.argmin(np.abs(self.t - sec))))
            cv2.line(bg, (x, self.h - 30), (x, self.h - 25), MUTED, 1)
            self.ticks.append((x, sec))
        for i in np.flatnonzero(~self.meas):  # no trunk fix: rotation only
            x = self._x(i)
            bg[self.h - 22:self.h - 17, x:x + 2] = BAD
        self.bg = bg

    def _band(self, r: int) -> tuple[int, int]:
        hh = (self.h - self.y0 - 34) // 2
        return self.y0 + r * hh + 4 * r, self.y0 + (r + 1) * hh - 6 + 4 * r

    def _x(self, i: float) -> int:
        return int(60 + (self.w - 70) * i / max(self.n - 1, 1))

    def _y(self, v: float, r: int) -> int:
        ya, yb = self._band(r)
        lim = self.lims[r]
        return int((ya + yb) / 2 - (yb - ya) / 2 * np.clip(v / lim, -1, 1))

    def _curve(self, img, v, r, col):
        pts = np.array([[self._x(i), self._y(x, r)] for i, x in enumerate(v)], np.int32)
        cv2.polylines(img, [pts], False, col, 2, cv2.LINE_AA)

    def render(self, j: int) -> tuple[np.ndarray, list]:
        img = self.bg.copy()
        x = self._x(j)
        cv2.line(img, (x, self.y0 - 4), (x, self.h - 26), (230, 230, 230), 1)
        for r, v in ((0, self.roll[j]), (1, self.pitch[j])):
            cv2.circle(img, (x, self._y(v, r)), 5, (255, 255, 255), -1, cv2.LINE_AA)
        labels = [(8, 18, "camera attitude from the video (no IMU)", 16, TEXT, "b", "lm"),
                  (self.w - 8, 18, "red ticks: no trunk fix (rotation only)", 13, MUTED, "r",
                   "rm")]
        for r, (name, col, lim) in enumerate((("roll", ACCENT, self.lims[0]),
                                              ("pitch", TEAL, self.lims[1]))):
            ya, yb = self._band(r)
            labels += [(8, (ya + yb) // 2 - 8, name, 15, col, "b", "lm"),
                       (8, (ya + yb) // 2 + 10, f"±{lim}°", 12, MUTED, "r", "lm")]
        for x_, sec in self.ticks:
            labels.append((x_, self.h - 10, f"{sec} s", 12, MUTED, "r", "mm"))
        return img, labels


class Dashboard:
    """Dashboard frame ``i`` of the recorded run (slow motion by ``speed``)."""

    TOP = 56
    TH, TW = 560, 315  # portrait tiles (9:16)

    def __init__(self, rec: str, prefix: str, speed: float) -> None:
        self.rec = Path(rec)
        self.meta = json.loads((self.rec / "meta.json").read_text())
        self.states = [json.loads(s) for s in (self.rec / "states.jsonl").read_text()
                       .splitlines() if s.strip()]
        self.K = np.asarray(self.meta["K"], float)
        self.cw, self.ch = self.meta["camera"]["width"], self.meta["camera"]["height"]
        self.tile = tuple(self.meta.get("tile_size", (320, 180)))
        self.speed = speed
        self.snaps = sorted(int(p.stem) for p in (self.rec / "vox").glob("*.npz"))
        final = load_cloud(self.rec / "vox" / f"{self.snaps[-1]:05d}.npz")
        z = final[0][:, 2]
        self.zlo, self.zhi = float(np.percentile(z, 1)), float(np.percentile(z, 99.5))
        self._cloud_key, self._cloud = None, None
        p = np.array([s["pose"][:3] for s in self.states])
        step = np.linalg.norm(np.diff(p, axis=0), axis=1)
        self.dist = np.concatenate([[0.0], np.cumsum(step)])
        src = np.array([s["telem"].get("src_frame", s["seq"]) for s in self.states], float)
        fps = self.meta.get("camera_full", {}).get("fps", 30.0)
        self.t_src = src / fps
        self.plot = Plot(self.states)
        self.model = self.meta.get("model", "?")

    @property
    def n_out(self) -> int:
        return int(len(self.states) / self.speed)

    def speed_at(self, j: int, win: int = 15) -> float:
        a = max(0, j - win)
        dt = self.t_src[j] - self.t_src[a]
        return (self.dist[j] - self.dist[a]) / dt if dt > 0 else 0.0

    def _cloud_for(self, n: int):
        k = max([s for s in self.snaps if s <= n], default=self.snaps[0])
        if k != self._cloud_key:
            c, rgb, cls, v = load_cloud(self.rec / "vox" / f"{k:05d}.npz")
            self._cloud = (c, height_colors(c[:, 2], self.zlo, self.zhi), v,
                           exposed_faces(c, v), len(c))
            self._cloud_key = k
        return self._cloud

    def view3d(self, i: int, j: int, size=(560, 598)) -> np.ndarray:
        s = self.states[j]
        c, col, v, ex, _ = self._cloud_for(s["n"])
        lo = max(0, j - 30)
        centre = np.mean([st["pose"][:3] for st in self.states[lo:j + 1]], axis=0)
        az = np.deg2rad(-150 + 6.0 * i / FPS)
        eye = centre + np.array([6.5 * np.cos(az), 6.5 * np.sin(az), 4.5])
        traj = np.array([st["pose"][:3] for st in self.states[:j + 1]])
        T = np.eye(4)
        yaw = np.deg2rad(s["pose"][3])
        T[:3, 3] = s["pose"][:3]
        T[:3, 2] = [np.cos(yaw), np.sin(yaw), 0.0]
        return render_view(c, col, v, eye, centre + np.array([0, 0, -0.3]), size=size,
                           fov_deg=62, exposed=ex, fog=(6.0, 22.0), trajectory=traj, marker=T,
                           background=(14, 17, 21))

    def frame(self, i: int) -> np.ndarray:
        j = min(len(self.states) - 1, int(i * self.speed))
        s = self.states[j]
        n = s["n"]
        tel = s.get("telem", {})
        img = np.full((H, W, 3), BG, np.uint8)
        img[0:48] = (10, 12, 15)
        y0, th, tw = self.TOP, self.TH, self.TW
        xs = [16, 16 + (tw + 10), 16 + 2 * (tw + 10), 16 + 3 * (tw + 10)]
        # 1. as filmed, with the trunk lines and the horizon
        raw = cv2.imread(str(self.rec / "raw" / f"{tel.get('src_frame', n):05d}.jpg"))
        raw = cv2.resize(raw[..., ::-1], (tw, th), interpolation=cv2.INTER_AREA)
        draw_attitude(raw, s, self.K, tw / self.cw)
        paste(img, raw, xs[0], y0)
        # 2. levelled (what the pipeline sees)
        cam = cv2.imread(str(self.rec / "cam" / f"{n:05d}.jpg"))[..., ::-1]
        paste(img, cam, xs[1], y0, (tw, th))
        # 3. depth
        dmm = cv2.imread(str(self.rec / "depth" / f"{n:05d}.png"), cv2.IMREAD_UNCHANGED)
        d = dmm.astype(np.float32) / 1000.0
        dimg = colorize_depth(np.where(dmm >= 65535, np.inf, d), 12.0)
        dimg[(cam.max(axis=2) < 8)] = (20, 20, 24)
        paste(img, dimg, xs[2], y0, (tw, th))
        # 4. classes, and three more filters below
        filt = cv2.imread(str(self.rec / "filters" / f"{n:05d}.jpg"))
        tiles = split_mosaic(filt[..., ::-1], 4, self.tile) if filt is not None else {}
        if "classes" in tiles:
            paste(img, tiles["classes"], xs[3], y0, (tw, th))
        # 3-D world
        paste(img, self.view3d(i, j), 1314, y0)
        # bottom row: plot + map | filters | numbers
        yb = y0 + th + 10
        pimg, plabels = self.plot.render(j)
        paste(img, pimg, 16, yb)
        mp_ = cv2.imread(str(self.rec / "map" / f"{n:05d}.jpg"))
        my = yb + 220
        if mp_ is not None:
            paste(img, mp_[..., ::-1], 16, my, (H - my - 8, H - my - 8))
        fw, fh = 205, 364
        fx = [666, 666 + fw + 12, 666 + 2 * (fw + 12)]
        names = ["flow", "normals", "height"]
        for x, name in zip(fx, names, strict=True):
            if name in tiles:
                paste(img, tiles[name], x, yb, (fw, fh))
        img[yb:H - 8, 1314:1912] = PANEL
        # darken title strips
        bars = [(xs[k], y0, tw, 26) for k in range(4)] + [(1314, y0, 598, 26)]
        bars += [(x, yb, fw, 22) for x in fx]
        for x, y, w_, h_ in bars:
            region = img[y:y + h_, x:x + w_]
            region[:] = (0.3 * region + 0.7 * np.array(BG)).astype(np.uint8)
        # class legend swatches (numpy part)
        lx, ly = 666, yb + fh + 14
        sw = []
        for c, name in enumerate(SEM_CLASSES):
            sw.append((lx, ly, name))
            cv2.rectangle(img, (lx, ly), (lx + 12, ly + 12),
                          tuple(int(v) for v in SEM_COLORS[c]), -1)
            lx += 30 + int(font(14).getlength(name))
            if c == 3:
                lx, ly = 666, ly + 22
        mx = 16 + H - my - 8 + 14
        with Text(img) as t:
            t(16, 24, "OrchardScout", 24, TEXT, "b", "lm")
            t(178, 24, "ground station on real FPV footage", 20, MUTED, "r", "lm")
            t(960, 24, f"spruce forest, YouTube Shorts clip (not ours)  ·  roll levelled from "
              f"trunk lines  ·  depth: {_model_name(self.model)}", 19, TEXT, "r", "mm")
            t(W - 16, 24, f"t = {self.t_src[j]:4.1f} s of 16.5  ·  {self.speed:.1f}× speed",
              20, ACCENT, "b", "rm")
            heads = ["as filmed: trunk lines used, horizon", "levelled (pipeline input)",
                     "metric depth (+ ground plane)", "classes (rules on the filters)"]
            for x, s_ in zip(xs, heads, strict=True):
                t(x + 7, y0 + 13, s_, 15, TEXT, "r", "lm")
            t(1314 + 7, y0 + 13, f"3-D world, live: {self._cloud[4]:,} cubes of 10 cm; "
              "magenta: path", 15, TEXT, "r", "lm")
            for x, name in zip(fx, names, strict=True):
                t(x + 6, yb + 11, TILE_TITLES[name].split(" (")[0], 14, TEXT, "r", "lm")
            for x, y, name in sw:
                t(x + 17, y + 6, name, 14, TEXT, "r", "lm")
            for args in plabels:
                x, y, s_, size, col, kind, anc = args
                t(16 + x, yb + y, s_, size, col, kind, anc)
            t(mx, my + 14, "2-D map (own frame)", 16, TEXT, "b", "lm")
            for k_, s_ in enumerate(["light: free space seen", "dots: trunks, by measured",
                                     "    size (orange small, red", "    medium); yellow: hazards",
                                     "blue: path, own estimate", "no rows in a forest:",
                                     "    row priors switched off"]):
                t(mx, my + 40 + 22 * k_, s_, 14, MUTED, "r", "lm")
            self._params(t, s, j)
        return img

    def _params(self, t: Text, s, j: int) -> None:
        x1, x2, y0 = 1330, 1628, self.TOP + self.TH + 20
        tel = s.get("telem", {})
        ms = s.get("ms", {})

        def section(x, y, title):
            t(x, y + 16, title, 16, ACCENT, "b", "ls")
            return y + 26

        def row(x, y, k, v, col=TEXT, w=268):
            t(x, y + 16, k, 15, MUTED, "r", "ls")
            t(x + w, y + 16, v, 15, col, "r", "rs")
            return y + 21

        y = section(x1, y0, "ATTITUDE (from the images)")
        y = row(x1, y, "roll / pitch", f"{tel.get('roll_deg', 0):+.1f}° / "
                f"{tel.get('pitch_deg', 0):+.1f}°")
        meas = tel.get("att_measured")
        y = row(x1, y, "trunk lines used", f"{len(tel.get('att_segments', []))} of "
                f"{tel.get('att_lines', 0)}", GOOD if meas else BAD)
        y = row(x1, y, "line support", f"{tel.get('att_support', 0):,} px")
        y = row(x1, y, "frame-to-frame rotation", "tracked" if tel.get("att_rot_ok") else
                "lost", GOOD if tel.get("att_rot_ok") else BAD)
        y = row(x1, y, "levelled roll (check)", f"{tel.get('levelled_roll_deg', 0):+.1f}°")
        y = section(x1, y + 6, "DEPTH + ODOMETRY")
        y = row(x1, y, "depth scale (ground plane)", f"× {s['scale']:.3f}")
        vo = s.get("vo", {})
        y = row(x1, y, "features tracked / inliers",
                f"{vo.get('tracked', 0)} / {vo.get('inliers', 0)}")
        y = row(x1, y, "odometry", "lost" if vo.get("lost") else
                ("new keyframe" if vo.get("keyframe") else "tracking"),
                BAD if vo.get("lost") else TEXT)
        p = s["pose"]
        y = row(x1, y, "height (own estimate)", f"{p[2]:.2f} m")
        y = row(x1, y, "speed / distance", f"{self.speed_at(j):.1f} m/s / {self.dist[j]:.0f} m")

        y = section(x2, y0, "MAP")
        tc = s.get("tree_classes", [0, 0, 0, 0])
        y = row(x2, y, "trees mapped", f"{s['trees']}")
        y = row(x2, y, "  small / medium / large", f"{tc[0]} / {tc[1]} / {tc[2]}")
        y = row(x2, y, "hazard cells", f"{s.get('hazards', 0)}")
        vm = s.get("voxmap", {})
        y = row(x2, y, "3-D blocks / memory", f"{vm.get('blocks', 0):,} / {vm.get('mb', 0)} MB")
        q = s.get("quality", {})
        y = row(x2, y, "sharpness", f"{q.get('sharpness', 0):,.0f}",
                GOOD if q.get("usable") else BAD)
        y = section(x2, y + 6, "COMPUTE PER FRAME (ms)")
        names = {"depth": "depth network", "vo": "odometry", "map": "2-D map",
                 "filters": "filters", "voxels": "3-D map"}
        for k, lab in names.items():
            y = row(x2, y, lab, f"{ms.get(k, 0):.0f}")
        g = s.get("gpu_c")
        y = row(x2, y, "GPU temperature", "-" if g is None else f"{g:.0f} °C",
                GOOD if g is None or g < 66 else BAD)


def _model_name(m: str) -> str:
    return {"da2-small": "Depth Anything V2 Small", "da2-large": "Depth Anything V2 Large",
            "da3-metric-large": "Depth Anything 3 Metric Large"}.get(m, m)


_DASH: Dashboard | None = None


def _init_worker(args) -> None:
    global _DASH
    _DASH = Dashboard(*args)


def _render(i: int) -> bytes:
    return _DASH.frame(i).tobytes()


class Orbit:
    """Frame ``i`` of a camera orbit around the final 3-D world (three colour modes)."""

    def __init__(self, prefix: str, seconds: float) -> None:
        z = np.load(f"{prefix}_voxels.npz")
        c, rgb, cls, v = z["centres"], z["rgb"], z["cls"], float(z["voxel"])
        self.traj = np.load(f"{prefix}_trajectory.npz")["T_M_cam"][:, :3, 3]
        self.c, self.v, self.ex = c, v, exposed_faces(c, v)
        lo, hi = np.percentile(c[:, 2], [1, 99.5])
        self.modes = [("height", height_colors(c[:, 2], lo, hi)),
                      ("camera colour", rgb.astype(np.uint8)),
                      ("class (from the filters)",
                       np.where(cls[:, None] >= 0, SEM_COLORS[np.maximum(cls, 0)], 120)
                       .astype(np.uint8))]
        self.centre = np.r_[np.median(self.traj[:, :2], axis=0), 0.5]
        self.ext = float(np.percentile(np.linalg.norm(c[:, :2] - self.centre[:2], axis=1), 90))
        self.n = int(seconds * FPS)

    def frame(self, i: int) -> np.ndarray:
        u = i / self.n
        name, col = self.modes[min(len(self.modes) - 1, int(u * len(self.modes)))]
        az = np.deg2rad(-90 + 240 * u)
        d = 1.2 * self.ext + 4
        eye = self.centre + np.array([d * np.cos(az), d * np.sin(az), 0.7 * d])
        img = render_view(self.c, col, self.v, eye, self.centre, size=(H, W), fov_deg=50,
                          exposed=self.ex, fog=(d, 2.6 * d), trajectory=self.traj,
                          background=(14, 17, 21))
        for ya, yb in ((0, 125), (H - 75, H)):
            img[ya:yb] = (0.35 * img[ya:yb] + 0.65 * np.array((14, 17, 21))).astype(np.uint8)
        with Text(img) as t:
            t(40, 50, "The 3-D world built from the 16.5 s clip", 40, TEXT, "b", "lm")
            t(40, 100, f"{len(self.c):,} occupied 10 cm voxels; mapped trunks drawn as solid "
              "columns; magenta: the flown path (own estimate)", 22, MUTED, "r", "lm")
            t(W - 40, 50, f"colour: {name}", 30, ACCENT, "b", "rm")
            t(40, H - 40, "scale from an assumed 1 m flight height; no ground truth for this "
              "clip, so it cannot be scored", 22, MUTED, "r", "lm")
        a = min(1.0, (i + 1) / 11, (self.n - i) / 11)
        return img if a >= 1.0 else (img * a).astype(np.uint8)


_ORBIT: Orbit | None = None


def _init_orbit(args) -> None:
    global _ORBIT
    _ORBIT = Orbit(*args)


def _render_orbit(i: int) -> bytes:
    return _ORBIT.frame(i).tobytes()


def tilt_card(rec: Path, states: list[dict], K: np.ndarray, cw: int, seconds: float):
    """How the roll is found and removed, on the most rolled well-measured frame."""
    cand = [s for s in states if s["telem"].get("att_measured")
            and s["telem"].get("att_support", 0) > 900]
    s = max(cand, key=lambda s: abs(s["telem"]["roll_deg"]))
    tel = s["telem"]
    th, tw = 720, 405
    raw = cv2.imread(str(rec / "raw" / f"{tel['src_frame']:05d}.jpg"))[..., ::-1].copy()
    raw = cv2.resize(raw, (tw, th), interpolation=cv2.INTER_AREA)
    draw_attitude(raw, s, K, tw / cw, extend=True)
    lev = cv2.imread(str(rec / "cam" / f"{s['n']:05d}.jpg"))[..., ::-1]
    lev = cv2.resize(lev, (tw, th), interpolation=cv2.INTER_AREA)
    img = np.full((H, W, 3), BG, np.uint8)
    y0 = 250
    paste(img, raw, 120, y0)
    paste(img, lev, 640, y0)
    cv2.arrowedLine(img, (535, y0 + th // 2), (625, y0 + th // 2), ACCENT, 4, cv2.LINE_AA,
                    tipLength=0.3)
    lines = [
        ("Trunks are vertical.", "Their image lines (green, LSD segments) meet at one point:"),
        ("", "the vertical vanishing point = 'up' in the camera frame."),
        ("", "RANSAC over pairs of lines near the predicted up, then least squares."),
        ("Between frames:", "the rotation from tracked corners (essential matrix) carries the"),
        ("", "estimate through blur and views without trunks (a gyro substitute)."),
        ("Filter:", "predict with that rotation, pull towards the trunk measurement"),
        ("", "(gain grows with the measured line length)."),
        ("Levelling:", "rotate the image about its centre by the roll: an exact virtual"),
        ("", "rotation of the camera, valid for any scene. Corners with no"),
        ("", "image are marked invalid for depth, odometry and maps."),
        ("Pitch:", "kept; the per-frame ground plane already handles it."),
    ]
    with Text(img) as t:
        t(120, 100, "Handling the tilt: roll from the trees", 54, TEXT, "b")
        t(120, 172, "the pipeline expects a level camera; an FPV drone banks into every turn",
          26, MUTED)
        t(120, y0 - 14, f"as filmed: roll {tel['roll_deg']:+.0f}°, pitch "
          f"{tel['pitch_deg']:+.0f}°  (t = {tel['src_frame'] / 30:.1f} s)", 20, TEXT, "r", "ls")
        t(640, y0 - 14, "levelled: what the pipeline sees", 20, TEXT, "r", "ls")
        t(120, y0 + th + 34, "green: trunk lines used; thin: their extensions; orange: the "
          "estimated horizon", 19, MUTED, "r", "ls")
        y = y0 + 10
        for head, body in lines:
            if head:
                y += 14
                t(1110, y, head, 24, ACCENT, "b")
                y += 36
            t(1110, y, body, 22, TEXT)
            y += 33
    n = int(seconds * FPS)
    return fade((img for _ in range(n)), n)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--record", default="runs/fpv_test/rec2")
    ap.add_argument("--prefix", default="runs/fpv_test/fpv2")
    ap.add_argument("--video", default="tests/Test Video/Test Video.mp4")
    ap.add_argument("--speed", type=float, default=0.5, help="slow motion of the dashboard")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--crf", type=int, default=23)
    ap.add_argument("--only", default=None, help="dashboard frame index: write one PNG")
    ap.add_argument("--out", default="runs/fpv_test/fpv_forest_test.mp4")
    args = ap.parse_args()

    rec = Path(args.record)
    meta = json.loads((rec / "meta.json").read_text())
    cw, ch = meta["camera"]["width"], meta["camera"]["height"]
    extract_raw(args.video, rec / "raw", (cw, ch))
    dash_args = (args.record, args.prefix, args.speed)
    if args.only is not None:
        _init_worker(dash_args)
        if args.only == "tilt":
            frames = tilt_card(rec, _DASH.states, _DASH.K, cw, 2.0)
            img = [f for k, f in zip(range(20), frames, strict=False)][-1]
        else:
            img = _DASH.frame(int(args.only))
        cv2.imwrite(args.out, img[..., ::-1])
        print("wrote", args.out)
        return

    res = json.loads(Path(f"{args.prefix}_estimate.json").read_text())
    states = [json.loads(s) for s in (rec / "states.jsonl").read_text().splitlines()
              if s.strip()]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    enc = subprocess.Popen([ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo",
                            "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                            "-c:v", "libx264", "-preset", "slow", "-crf", str(args.crf),
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                           stdin=subprocess.PIPE)
    t0 = time.time()

    def put(frames):
        for f in frames:
            enc.stdin.write(np.ascontiguousarray(f).tobytes())

    def put_pool(init, init_args, render, n, label):
        with mp.Pool(args.workers, init, (init_args,)) as pool:
            for k, b in enumerate(pool.imap(render, range(n), chunksize=6)):
                enc.stdin.write(b)
                if k % 300 == 0:
                    print(f"{label} {k}/{n}, {time.time() - t0:.0f} s", flush=True)

    att = res.get("attitude", {})
    put(card("OrchardScout on real FPV footage", [
        ("item", "1", "The clip",
         "16.5 s, 720 × 1280 portrait, 30 frames/s, from YouTube Shorts (not ours): a racing "
         "drone through a dense spruce forest"),
        ("item", "2", "Why it is hard",
         f"the drone banks: roll {att.get('roll_deg', ['?'])[0]}° to "
         f"+{att.get('roll_deg', ['?', '?'])[1]}°; heavy motion blur; unknown camera; "
         "a burned-in caption"),
        ("item", "3", "The tilt fix",
         "roll from the trunk lines (trees are vertical) and frame-to-frame rotation; every "
         "frame is rotated level"),
        ("item", "4", "Then the usual ground station",
         "depth, odometry, image filters, trunk map, 3-D world: the same code as for the "
         "simulated drone"),
    ], 10.0, "a stress test for the camera-only pipeline  ·  November 2026"))
    put(tilt_card(rec, states, np.asarray(meta["K"], float), cw, 14.0))
    put(card("The whole clip through the ground station", [
        "Top: as filmed (trunk lines, horizon) · levelled · depth · classes · 3-D world",
        "Bottom: roll and pitch over the clip · 2-D map · three image filters · every number",
        f"Shown at {args.speed:.1f}× speed (the clip is 16.5 s)",
        ("note", "Assumed, not measured: vertical field of view 70°, flight height 1.0 m "
                 "(the depth scale). There is no ground truth for this clip."),
        ("note", "The caption in the first 1.9 s is masked (filled in and ignored)."),
    ], 7.0))
    dash = Dashboard(*dash_args)
    print(f"intro done, {time.time() - t0:.0f} s; dashboard {dash.n_out} frames", flush=True)
    put_pool(_init_worker, dash_args, _render, dash.n_out, "dashboard")
    put_pool(_init_orbit, (args.prefix, 16.0), _render_orbit, int(16.0 * FPS), "orbit")
    tm = res.get("timing_ms", {})
    tr = res.get("trees", {})
    n_trees = sum(tr.values())
    dist = dash.dist[-1]
    dur = dash.t_src[-1] - dash.t_src[0]
    z = np.load(f"{args.prefix}_trajectory.npz")
    dia = z["diameters"][np.isfinite(z["diameters"])]
    trunks = z["trunks"]
    nn = ([np.sort(np.linalg.norm(trunks - q, axis=1))[1] for q in trunks]
          if len(trunks) > 1 else [float("nan")])
    med_d, med_nn = 100 * float(np.median(dia)), float(np.median(nn))
    put(card("Results on this clip", [
        ("t", [["measure", "this clip"],
               ["frames processed", f"{res['frames_processed']} (every frame of the clip)"],
               ["roll from trunk lines", f"{100 * att.get('trunk_measured_frac', 0):.0f} % of "
                "frames; the rest bridged by frame-to-frame rotation"],
               ["roll range / median |roll|", f"{att.get('roll_deg', [0, 0])[0]:+.0f}° to "
                f"{att.get('roll_deg', [0, 0])[1]:+.0f}°  /  {att.get('abs_roll_median', 0)}°"],
               ["odometry lost", f"{res.get('vo_lost_frames', 0)} of "
                f"{res['frames_processed']} frames"],
               ["path (own estimate)", f"{dist:.0f} m in {dur:.1f} s, "
                f"{dist / max(dur, 1e-6):.1f} m/s at the assumed 1 m height"],
               ["trees mapped", f"{n_trees}  (small {tr.get('small', 0)}, medium "
                f"{tr.get('medium', 0)}, large {tr.get('large', 0)}, unmeasured "
                f"{tr.get('unmeasured', 0)})"],
               ["trunk width / spacing", f"median {med_d:.0f} cm  /  {med_nn:.1f} m to the "
                "nearest mapped tree"],
               ["3-D world", f"{res.get('voxels', {}).get('occupied', 0):,} cubes of 10 cm"],
               ["time per frame", f"depth {tm.get('ms_depth', 0):.0f} ms, odometry "
                f"{tm.get('ms_vo', 0):.0f}, 2-D map {tm.get('ms_map', 0):.0f}, 3-D map "
                f"{tm.get('ms_voxels', 0):.0f} (GPU held at or below "
                f"{res.get('gpu', {}).get('gpu_max_c', 0):.0f} °C)"]], [400, 1000]),
        ("note", "Depth Anything V2 Small, our simulator default, gave an almost flat depth map "
                 "on this footage; V2 Large was used."),
    ], 13.0))
    put(card("What this test shows, and what it cannot", [
        ("h", "Works"),
        "Roll from the trunk lines holds through banks of about 70°, with no IMU",
        "The ground station runs on real, levelled video: depth, odometry, filters, maps",
        ("h", "Limits"),
        "Scale rests on an assumed 1 m flight height and a guessed 70° field of view",
        f"Mapped trunks are {med_d:.0f} cm wide and {med_nn:.1f} m apart: small, so the true "
        "scale is probably larger",
        "The path turns almost fully round in the near-miss (5-7 s), in heavy blur: unverified",
        "No ground truth: map and path can only be judged by eye",
        ("h", "Next"),
        "Our own footage: calibrated camera, logged IMU and height (phone test, then a Tello)",
    ], 13.0))
    put(card("OrchardScout", [
        "Camera-only drone exploration of orchards: simulation, ground station, real video",
        ("note", "github.com/dhruuvsharma/OrchardScout"),
    ], 5.0))
    enc.stdin.close()
    enc.wait()
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB), {time.time() - t0:.0f} s",
          flush=True)


if __name__ == "__main__":
    main()
