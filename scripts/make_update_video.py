"""Compose the update video (1920x1080): the new farm world, the drone <-> ground-station
link, the image filters, the live 3-D world, every number of one recorded flight, and the
development results.

    python scripts/make_update_video.py --record runs/video/rec \
        --flight runs/video/net_farm_small2_lockstep_wifi --out docs/media/orchardscout_update.mp4

``--record`` is a ``ground_station.py --record`` directory (:mod:`orchardscout.record`);
``--flight`` the run prefix written by ``run_networked.py`` (``*_drone.json``,
``*_result.json``, ``*_ground_voxels.npz``, ``*_ground_trajectory.npz``). The simulator's
truth appears only in lines marked "truth (scoring only)". Frames go to ffmpeg (libx264).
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
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orchardscout.export3d import exposed_faces, height_colors, render_view  # noqa: E402
from orchardscout.metrics import start_alignment_2d  # noqa: E402
from orchardscout.record import TILE_TITLES, load_cloud, split_mosaic  # noqa: E402
from orchardscout.scene import SEM_CLASSES, SEM_COLORS  # noqa: E402
from orchardscout.viz import colorize_depth  # noqa: E402

W, H, FPS = 1920, 1080, 30
BG = (17, 21, 26)
PANEL = (27, 32, 38)
TEXT = (236, 238, 240)
MUTED = (150, 160, 170)
ACCENT = (255, 160, 40)
TEAL = (90, 200, 210)
TRUTH = (130, 130, 130)
GOOD, BAD = (120, 210, 120), (240, 110, 100)

_FONTS: dict = {}
_FONT_FILES = {"r": ("segoeui.ttf", "DejaVuSans.ttf"), "b": ("seguisb.ttf", "DejaVuSans-Bold.ttf"),
               "m": ("consola.ttf", "DejaVuSansMono.ttf")}


def font(size: int, kind: str = "r"):
    key = (size, kind)
    if key not in _FONTS:
        for name in _FONT_FILES[kind]:
            for d in ("C:/Windows/Fonts", "/usr/share/fonts/truetype/dejavu"):
                try:
                    _FONTS[key] = ImageFont.truetype(f"{d}/{name}", size)
                    break
                except OSError:
                    continue
            if key in _FONTS:
                break
        else:
            _FONTS[key] = ImageFont.load_default()
    return _FONTS[key]


class Text:
    """PIL text on top of a numpy frame: ``with Text(img) as t: t(x, y, "..")``."""

    def __init__(self, img: np.ndarray) -> None:
        self.img = img
        self.pil = Image.fromarray(img)
        self.d = ImageDraw.Draw(self.pil)

    def __call__(self, x, y, s, size=18, color=TEXT, kind="r", anchor="la"):
        self.d.text((x, y), s, font=font(size, kind), fill=color, anchor=anchor)

    def width(self, s, size=18, kind="r") -> float:
        return self.d.textlength(s, font=font(size, kind))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.img[:] = np.asarray(self.pil)


def paste(dst: np.ndarray, src: np.ndarray, x: int, y: int, size=None) -> None:
    if size is not None:
        src = cv2.resize(src, size, interpolation=cv2.INTER_AREA)
    h, w = src.shape[:2]
    dst[y:y + h, x:x + w] = src


def fade(frames, n_total: int, nf: int = 8):
    """Yield the frames with a fade from and to black over ``nf`` frames (streaming)."""
    for k, f in enumerate(frames):
        a = min(1.0, (k + 1) / (nf + 1), (n_total - k) / (nf + 1))
        yield f if a >= 1.0 else (f * a).astype(np.uint8)


# ------------------------------------------------------------------------------ cards
def card(title: str, lines: list, seconds: float, subtitle: str = "") -> list[np.ndarray]:
    """Title plus lines; a line is a string, ("h", text) for a heading, or ("t", rows) for a
    table (first row = header)."""
    img = np.full((H, W, 3), BG, np.uint8)
    with Text(img) as t:
        t(140, 110, title, 60, TEXT, "b")
        if subtitle:
            t(140, 190, subtitle, 28, MUTED)
        y = 270 if subtitle else 230
        for ln in lines:
            if isinstance(ln, tuple) and ln[0] == "h":
                y += 16
                t(140, y, ln[1], 32, ACCENT, "b")
                y += 54
            elif isinstance(ln, tuple) and ln[0] == "t":
                y = table(t, img, 140, y, ln[1], ln[2] if len(ln) > 2 else None) + 22
            elif isinstance(ln, tuple) and ln[0] == "note":
                t(140, y, ln[1], 25, MUTED)
                y += 42
            elif isinstance(ln, tuple) and ln[0] == "item":
                t(140, y, ln[1], 34, ACCENT, "b")
                t(200, y, ln[2], 34, TEXT, "b")
                t(200, y + 50, ln[3], 26, MUTED)
                y += 125
            else:
                t(160, y + 2, "\u2022", 30, ACCENT)
                t(195, y, ln, 30, TEXT)
                y += 54
    n = int(seconds * FPS)
    return fade((img for _ in range(n)), n)


def table(t: Text, img, x, y, rows, widths=None, size=27) -> int:
    widths = [int(w * size / 23) for w in widths] if widths else [
        max(t.width(str(r[c]), size, "b") for r in rows) + 48 for c in range(len(rows[0]))]
    total = sum(widths)
    for i, r in enumerate(rows):
        if i == 0:
            img[y - 7:y + 42, x - 12:x + total] = PANEL
        elif i % 2 == 0:
            img[y - 7:y + 42, x - 12:x + total] = (22, 26, 31)
        cx = x
        for c, cell in enumerate(r):
            col = ACCENT if i == 0 else TEXT
            if isinstance(cell, tuple):
                cell, col = cell
            t(cx, y, str(cell), size, col, "b" if i == 0 else "r")
            cx += widths[c]
        y += 49
    return y


def system_card(seconds: float, link_line: str) -> list[np.ndarray]:
    img = np.full((H, W, 3), BG, np.uint8)
    boxes = {"drone": (120, 330, 640, 760), "ground": (1100, 250, 1800, 840)}
    for x0, y0, x1, y1 in boxes.values():
        cv2.rectangle(img, (x0, y0), (x1, y1), PANEL, -1)
        cv2.rectangle(img, (x0, y0), (x1, y1), (60, 70, 80), 2)
    cv2.arrowedLine(img, (650, 470), (1090, 470), ACCENT, 5, cv2.LINE_AA, tipLength=0.04)
    cv2.arrowedLine(img, (1090, 640), (650, 640), TEAL, 5, cv2.LINE_AA, tipLength=0.04)
    with Text(img) as t:
        t(120, 110, "Drone and ground station", 54, TEXT, "b")
        t(120, 180, "the drone only films and flies; every model runs on the ground computer",
          26, MUTED)
        t(150, 360, "Drone (simulated, MuJoCo)", 30, TEXT, "b")
        for i, s in enumerate(["one RGB camera, 640 x 480, 10 frames/s",
                               "telemetry: flight height, attitude",
                               "H.264 encoder (like real drones)",
                               "flies the velocity commands it gets",
                               "hovers if commands stop"]):
            t(160, 420 + 46 * i, "\u2022  " + s, 23, TEXT)
        t(870, 420, "video + telemetry", 25, ACCENT, "b", "ma")
        t(870, 490, link_line, 19, MUTED, "r", "ma")
        t(870, 590, "velocity + yaw-rate commands", 25, TEAL, "b", "ma")
        t(870, 660, "stamped with the frame they answer", 19, MUTED, "r", "ma")
        t(1130, 280, "Ground station (RTX 2060 SUPER)", 30, TEXT, "b")
        for i, s in enumerate(["decode, undistort",
                               "metric depth: Depth Anything V2 (+ ground-plane scale)",
                               "image filters -> 8 classes per pixel",
                               "visual odometry (KLT + PnP)",
                               "2-D map: trunks, rows, free space, hazards",
                               "3-D map: 10 cm voxels, coloured by height",
                               "explorer -> next velocity command",
                               "size estimate: rows, spacing, length x width"]):
            t(1150, 340 + 52 * i, "\u2022  " + s, 23, TEXT)
        t(120, 900, "Same ground station takes a Tello (SDK written, not yet tested on hardware) "
          "or a recorded video (phone test next).", 23, MUTED)
        t(120, 940, "Lockstep mode: the simulated drone waits for each command, so slow models "
          "can run; a real-time mode exists too.", 23, MUTED)
    n = int(seconds * FPS)
    return fade((img for _ in range(n)), n)


# ------------------------------------------------------------------------------ world tour
def world_tour(seed: int, size: str, seconds: float):
    """Frames (a generator) of a camera flight around the farm world."""
    n = int(seconds * FPS)
    return fade(_tour(seed, size, n), sum(int(f * n) for f in _TOUR_FRACS), 10)


_TOUR_FRACS = (0.30, 0.25, 0.25, 0.20)


def _tour(seed: int, size: str, n: int):
    import mujoco

    from orchardscout.sim import farm

    lay, sim = farm(seed, size)
    x0, y0, x1, y1 = lay.bbox()
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    zc = sim.ground_height(*c)
    r = sim._renderer(H, W)
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = 0
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    shots = [  # (fraction of time, lookat offset, distance, elevation, azimuth start/end, fog)
        (0.30, (0, 0, 1.0), 38.0, -32.0, (-80.0, -20.0), False),
        (0.25, (0, 0, 1.2), 15.0, -12.0, (10.0, 60.0), True),
        (0.25, (0, 0, 1.0), 6.0, -6.0, (100.0, 150.0), True),
        (0.20, (0, 0, 1.0), 22.0, -55.0, (200.0, 240.0), False),
    ]
    captions = [
        "New farm world: gentle terrain with berms, wheel ruts and a ditch (10 cm terrain grid)",
        "Trees: 3 crown forms (leader, globe, vase), summer / autumn / bare, fruit, low branches",
        "Undergrowth: bushes, weeds, grass tufts, rocks; trellis posts and 3 mm wires, drip lines",
        "Headlands: shed, water tank, bins, tractor, gravel track; stone wall, fences, hedge",
    ]
    for si, (frac, off, dist, el, (a0, a1), fog) in enumerate(shots):
        m = int(frac * n)
        for i in range(m):
            u = i / max(m - 1, 1)
            cam.lookat[:] = [c[0] + off[0], c[1] + off[1], zc + off[2]]
            cam.distance, cam.elevation = dist, el
            cam.azimuth = a0 + (a1 - a0) * (0.5 - 0.5 * np.cos(np.pi * u))
            r.update_scene(sim.data, camera=cam, scene_option=opt)
            r.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = fog
            r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
            img = r.render().copy()
            img[H - 70:] = (0.35 * img[H - 70:] + 0.65 * np.array(BG)).astype(np.uint8)
            with Text(img) as t:
                t(40, H - 35, captions[si], 28, TEXT, "r", "lm")
                t(W - 40, H - 35, f"farm world, {size} orchard #{seed}", 22, MUTED, "r", "rm")
            yield img
    sim.close()


# ------------------------------------------------------------------------------ dashboard
class Dashboard:
    """Renders dashboard frame ``i`` of the recorded flight."""

    def __init__(self, rec: str, flight: str, speed: float, seed: int, size: str) -> None:
        self.rec = Path(rec)
        self.meta = json.loads((self.rec / "meta.json").read_text())
        self.states = [json.loads(s) for s in (self.rec / "states.jsonl").read_text()
                       .splitlines() if s.strip()]
        self.speed, self.seed, self.size = speed, seed, size
        drone = json.loads(Path(f"{flight}_drone.json").read_text())
        self.gt = drone.get("layout_gt", {})
        self.steps = {s["frame"]: s for s in drone["steps"]}
        tr = np.load(f"{flight}_ground_trajectory.npz")
        s0 = int(tr["seq"][0])
        self.R2, self.t2 = start_alignment_2d(tr["T_M_cam"][0],
                                              np.asarray(self.steps[s0]["T_world_cam"]))
        self.snaps = sorted(int(p.stem) for p in (self.rec / "vox").glob("*.npz"))
        final = load_cloud(self.rec / "vox" / f"{self.snaps[-1]:05d}.npz")
        z = final[0][:, 2]
        self.zlo, self.zhi = float(np.percentile(z, 1)), float(np.percentile(z, 99.5))
        self._cloud_key, self._cloud = None, None
        p = np.array([s["pose"][:3] for s in self.states])
        self.dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0),
                                                                    axis=1))])
        self.cam_centre = None

    @property
    def n_out(self) -> int:
        return int(len(self.states) / self.speed)

    def _cloud_for(self, n: int):
        k = max([s for s in self.snaps if s <= n], default=self.snaps[0])
        if k != self._cloud_key:
            c, rgb, cls, v = load_cloud(self.rec / "vox" / f"{k:05d}.npz")
            self._cloud = (c, height_colors(c[:, 2], self.zlo, self.zhi), v,
                           exposed_faces(c, v), len(c))
            self._cloud_key = k
        return self._cloud

    def view3d(self, i: int, j: int, size=(560, 640)) -> np.ndarray:
        s = self.states[j]
        c, col, v, ex, _ = self._cloud_for(s["n"])
        # camera centre: the drone's position averaged over the last 3 s (no spin jitter)
        lo = max(0, j - 30)
        centre = np.mean([st["pose"][:3] for st in self.states[lo:j + 1]], axis=0)
        az = np.deg2rad(-120 + 5.0 * i / FPS)
        eye = centre + np.array([9.0 * np.cos(az), 9.0 * np.sin(az), 6.5])
        traj = np.array([st["pose"][:3] for st in self.states[:j + 1]])
        T = np.eye(4)
        yaw = np.deg2rad(s["pose"][3])
        T[:3, 3] = s["pose"][:3]
        T[:3, 2] = [np.cos(yaw), np.sin(yaw), 0.0]
        return render_view(c, col, v, eye, centre + np.array([0, 0, -0.4]), size=size,
                           fov_deg=62, exposed=ex, fog=(9.0, 30.0), trajectory=traj, marker=T,
                           background=(14, 17, 21))

    def truth_xy(self, s) -> tuple[np.ndarray | None, np.ndarray]:
        st = self.steps.get(s["seq"])
        est = np.asarray(s["pose"][:2]) @ self.R2.T + self.t2
        return (None if st is None else np.asarray(st["T_world_cam"])[:2, 3]), est

    ORDER = ["depth", "classes", "vegetation", "normals", "height", "flow", "edges", "parallax"]

    def frame(self, i: int) -> np.ndarray:
        j = min(len(self.states) - 1, int(i * self.speed))
        s = self.states[j]
        n = s["n"]
        img = np.full((H, W, 3), BG, np.uint8)
        cam = cv2.imread(str(self.rec / "cam" / f"{n:05d}.jpg"))[..., ::-1]
        paste(img, cam, 0, 48, (640, 480))
        mp_ = cv2.imread(str(self.rec / "map" / f"{n:05d}.jpg"))
        img[552:1080, 0:640] = (45, 45, 45)
        if mp_ is not None:
            paste(img, mp_[..., ::-1], 56, 552, (528, 528))
        depth = cv2.imread(str(self.rec / "depth" / f"{n:05d}.png"), cv2.IMREAD_UNCHANGED)
        tiles = {"depth": colorize_depth(depth.astype(np.float32) / 1000.0, 12.0)}
        filt = cv2.imread(str(self.rec / "filters" / f"{n:05d}.jpg"))
        if filt is not None:
            tiles |= split_mosaic(filt[..., ::-1])
        for k, name in enumerate(self.ORDER):
            if name in tiles:
                paste(img, tiles[name], 640 + 320 * (k % 2), 48 + 240 * (k // 2), (320, 240))
        img[1008:1080, 640:1280] = PANEL
        paste(img, self.view3d(i, j), 1280, 48)
        img[608:1080, 1280:1920] = PANEL
        img[0:48] = (10, 12, 15)
        bars = [(0, 48, 640, 26), (0, 528, 640, 24), (1280, 48, 640, 26)]
        bars += [(640 + 320 * (k % 2), 48 + 240 * (k // 2), 320, 22)
                 for k in range(len(self.ORDER))]
        for x, y, w, h in bars:
            region = img[y:y + h, x:x + w]
            region[:] = (0.3 * region + 0.7 * np.array(BG)).astype(np.uint8)
        # legend swatches and the class mix bar (numpy part)
        x, y = 652, 1014
        sw = []
        for c, name in enumerate(SEM_CLASSES):
            sw.append((x, y, name))
            cv2.rectangle(img, (x, y), (x + 13, y + 13), tuple(int(v) for v in SEM_COLORS[c]),
                          -1)
            x += 34 + int(font(15).getlength(name))
            if c == 3:
                x, y = 652, 1038
        cp = s.get("class_pct")
        if cp:
            x0, bw = 1296, 300
            yb = 1046
            acc = 0.0
            tot = max(sum(cp), 1e-6)
            for c in range(len(cp)):
                a, acc = acc, acc + cp[c] / tot
                cv2.rectangle(img, (x0 + int(a * bw), yb), (x0 + int(acc * bw), yb + 14),
                              tuple(int(v) for v in SEM_COLORS[c]), -1)
        with Text(img) as t:
            self._labels(t, s, sw)
            self._params(t, s, j)
        return img

    def _labels(self, t: Text, s, swatches) -> None:
        t(16, 24, "OrchardScout", 24, TEXT, "b", "lm")
        t(178, 24, "ground station, live", 20, MUTED, "r", "lm")
        t(960, 24, f"farm world, {self.size} orchard #{self.seed}  ·  drone → ground "
          "over emulated Wi-Fi  ·  depth: Depth Anything V2 Small", 20, TEXT, "r", "mm")
        t(W - 16, 24, f"t = {s['t']:.1f} s  ·  {3 * self.speed:.0f}× real time", 20,
          ACCENT, "b", "rm")
        t(8, 61, "drone camera as received (H.264 over UDP): the only input", 16, TEXT, "r",
          "lm")
        t(8, 540, "2-D map, the drone's own (no truth): trunks by size, path, plan, rows", 15,
          TEXT, "r", "lm")
        titles = {"depth": "metric depth (DA2 + ground plane)"} | TILE_TITLES
        for k, name in enumerate(self.ORDER):
            t(640 + 320 * (k % 2) + 7, 48 + 240 * (k // 2) + 11, titles[name], 14, TEXT, "r",
              "lm")
        for x, y, name in swatches:
            t(x + 19, y + 7, name, 15, TEXT, "r", "lm")
        t(652, 1074, "classes: rules on the filters (no learned model)", 13, MUTED, "r", "ls")
        t(1288, 61, f"3-D world, live: {self._cloud[4]:,} cubes of 10 cm, coloured by height;"
          " magenta: path", 16, TEXT, "r", "lm")

    def _params(self, t: Text, s, j: int) -> None:
        x1, x2, y0 = 1296, 1616, 622
        ms = s.get("ms", {})
        tel = s.get("telem", {})
        lk = s.get("link", {})
        st = self.steps.get(s["seq"], {})
        recent = [self.states[k].get("telem", {}).get("bytes", 0)
                  for k in range(max(0, j - 9), j + 1)]
        kbps = 8 * 10 * np.mean(recent) / 1000 if recent else 0.0

        def section(x, y, title):
            t(x, y + 16, title, 17, ACCENT, "b", "ls")
            return y + 27

        def row(x, y, k, v, col=TEXT, w=296):
            t(x, y + 16, k, 16, MUTED, "r", "ls")
            t(x + w, y + 16, v, 16, col, "r", "rs")
            return y + 22

        y = section(x1, y0, "LINK  (drone → ground)")
        y = row(x1, y, "frame / size", f"{s['seq']}  /  {tel.get('bytes', 0) / 1000:.1f} kB")
        y = row(x1, y, "video bit rate (last 1 s)", f"{kbps:,.0f} kbit/s")
        y = row(x1, y, "datagrams dropped (Wi-Fi)", f"{st.get('dropped', 0):,}")
        y = row(x1, y, "frames resent", f"{st.get('resends', 0):,}")
        y = row(x1, y, "key frames requested", f"{lk.get('keyframe_requests', 0)}")
        y = row(x1, y, "frame → command", f"{s['latency_ms']:.0f} ms")
        y = section(x1, y + 6, "DEPTH + ODOMETRY")
        y = row(x1, y, "flight height (telemetry)", f"{tel.get('agl', 0):.2f} m")
        y = row(x1, y, "depth scale (ground plane)", f"× {s['scale']:.3f}")
        vo = s.get("vo", {})
        y = row(x1, y, "features tracked / inliers",
                f"{vo.get('tracked', 0)}  /  {vo.get('inliers', 0)}")
        p = s["pose"]
        y = row(x1, y, "position (own map)", f"{p[0]:.1f}, {p[1]:.1f} m")
        y = row(x1, y, "heading / distance", f"{p[3]:.0f}°  /  {self.dist[j]:.0f} m")
        gt, est = self.truth_xy(s)
        if gt is not None:
            y = row(x1, y, "position error (truth)", f"{np.linalg.norm(est - gt):.2f} m", TRUTH)
        y = section(x1, y + 6, "IMAGE FILTERS")
        q = s.get("quality", {})
        y = row(x1, y, "sharpness / usable",
                f"{q.get('sharpness', 0):,.0f}  /  {'yes' if q.get('usable') else 'no'}")
        y = row(x1, y, "vegetation pixels", f"{s.get('vegetation_pct', 0):.0f} %")
        t(x1, y + 16, "class mix of this frame", 16, MUTED, "r", "ls")

        y = section(x2, y0, "MAPS + ESTIMATE")
        tc = s.get("tree_classes", [0, 0, 0, 0])
        y = row(x2, y, "trees mapped", f"{s['trees']}")
        y = row(x2, y, "  small / medium / large", f"{tc[0]} / {tc[1]} / {tc[2]}")
        y = row(x2, y, "hazard cells", f"{s.get('hazards', 0)}")
        e = s.get("est")
        y = row(x2, y, "rows", f"{e['rows']}" if e else "-")
        y = row(x2, y, "length × width",
                f"{e['length']:.1f} × {e['width']:.1f} m" if e else "-")
        y = row(x2, y, "row / tree spacing",
                f"{e['row_spacing']:.2f} / {e['tree_spacing']:.2f} m" if e else "-")
        vm = s.get("voxmap", {})
        y = row(x2, y, "3-D blocks / memory", f"{vm.get('blocks', 0):,} / {vm.get('mb', 0)} MB")
        if self.gt:
            y = row(x2, y, "truth", f"{self.gt.get('n_rows')} rows, "
                    f"{self.gt.get('length_m', 0):.1f} × {self.gt.get('width_m', 0):.1f} m",
                    TRUTH)
        y = section(x2, y + 6, "EXPLORER")
        ex = s.get("explore", {})
        y = row(x2, y, "mode", ex.get("mode", "-"))
        cmd = s.get("cmd", [0, 0, 0])
        y = row(x2, y, "vx, vy (m/s), yaw (rad/s)", f"{cmd[0]:.2f}, {cmd[1]:.2f}, {cmd[2]:.2f}")
        y = section(x2, y + 6, "COMPUTE PER FRAME (ms)")
        names = {"depth": "depth network", "vo": "odometry", "map": "2-D map",
                 "filters": "filters", "voxels": "3-D map"}
        for k, lab in names.items():
            y = row(x2, y, lab, f"{ms.get(k, 0):.0f}")
        g = s.get("gpu_c")
        y = row(x2, y, "GPU temperature", "-" if g is None else f"{g:.0f} °C",
                GOOD if g is None or g < 66 else BAD)


_DASH: Dashboard | None = None


def _init_worker(args) -> None:
    global _DASH
    _DASH = Dashboard(*args)


def _render(i: int) -> bytes:
    return _DASH.frame(i).tobytes()


# ------------------------------------------------------------------------------ final orbit
class Orbit:
    """Frame ``i`` of a camera orbit around the final 3-D world (three colour modes)."""

    def __init__(self, flight: str, seconds: float) -> None:
        z = np.load(f"{flight}_ground_voxels.npz")
        c, rgb, cls, v = z["centres"], z["rgb"], z["cls"], float(z["voxel"])
        self.traj = np.load(f"{flight}_ground_trajectory.npz")["T_M_cam"][:, :3, 3]
        self.c, self.v, self.ex = c, v, exposed_faces(c, v)
        self.modes = [("height", height_colors(c[:, 2])),
                      ("camera colour", rgb.astype(np.uint8)),
                      ("class (from the filters)",
                       np.where(cls[:, None] >= 0, SEM_COLORS[np.maximum(cls, 0)], 120)
                       .astype(np.uint8))]
        self.centre = np.r_[np.median(c[:, :2], axis=0), 0.5]
        self.ext = float(np.percentile(np.linalg.norm(c[:, :2] - self.centre[:2], axis=1), 95))
        self.n = int(seconds * FPS)

    def frame(self, i: int) -> np.ndarray:
        u = i / self.n
        name, col = self.modes[min(len(self.modes) - 1, int(u * len(self.modes)))]
        az = np.deg2rad(-90 + 240 * u)
        d = 1.25 * self.ext + 6
        eye = self.centre + np.array([d * np.cos(az), d * np.sin(az), 0.75 * d])
        img = render_view(self.c, col, self.v, eye, self.centre, size=(H, W), fov_deg=50,
                          exposed=self.ex, fog=(d, 2.6 * d), trajectory=self.traj,
                          background=(14, 17, 21))
        with Text(img) as t:
            t(40, 50, "The 3-D world after the flight", 40, TEXT, "b", "lm")
            t(40, 100, f"{len(self.c):,} occupied 10 cm voxels; mapped trunks drawn as solid "
              "columns; magenta: the flown path (own estimate)", 22, MUTED, "r", "lm")
            t(W - 40, 50, f"colour: {name}", 30, ACCENT, "b", "rm")
            t(40, H - 40, "exported as an interactive web viewer, GLB (Blender, any glTF "
              "viewer) and PLY (MeshLab, CloudCompare)", 22, MUTED, "r", "lm")
        a = min(1.0, (i + 1) / 11, (self.n - i) / 11)
        return img if a >= 1.0 else (img * a).astype(np.uint8)


_ORBIT: Orbit | None = None


def _init_orbit(args) -> None:
    global _ORBIT
    _ORBIT = Orbit(*args)


def _render_orbit(i: int) -> bytes:
    return _ORBIT.frame(i).tobytes()


# ------------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--record", default="runs/video/rec")
    ap.add_argument("--flight", default="runs/video/net_farm_small2_lockstep_wifi")
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--size", default="small")
    ap.add_argument("--flight-seconds", type=float, default=110.0,
                    help="length of the dashboard part")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--crf", type=int, default=24)
    ap.add_argument("--only", default=None, help="dashboard frame index: write one PNG")
    ap.add_argument("--out", default="docs/media/orchardscout_update.mp4")
    args = ap.parse_args()

    res = json.loads(Path(f"{args.flight}_result.json").read_text())
    n_states = sum(1 for _ in open(Path(args.record) / "states.jsonl"))
    speed = max(0.25, n_states / (args.flight_seconds * FPS))
    dash_args = (args.record, args.flight, speed, args.seed, args.size)
    if args.only is not None:
        _init_worker(dash_args)
        img = _DASH.frame(int(args.only))
        cv2.imwrite(args.out, img[..., ::-1])
        print("wrote", args.out)
        return

    sz = res.get("size", {})
    drone = json.loads(Path(f"{args.flight}_drone.json").read_text())
    m3 = res.get("map3d", {})

    def pct(v):
        return f"{v:+.1f} %"

    rows_ok = sz.get("n_rows_est") == sz.get("n_rows_true")
    this = (f"#{args.seed} over Wi-Fi (this video)", "emulated Wi-Fi",
            (f"{sz.get('n_rows_est')}/{sz.get('n_rows_true')}", GOOD if rows_ok else BAD),
            pct(sz.get("length_m_err_pct", float("nan"))),
            pct(sz.get("width_m_err_pct", float("nan"))), f"{len(res['contact_events'])}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    enc = subprocess.Popen([ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo",
                            "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                            "-c:v", "libx264", "-preset", "slow", "-crf", str(args.crf),
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                           stdin=subprocess.PIPE)
    total = [0]

    def put(frames):
        for f in frames:
            enc.stdin.write(np.ascontiguousarray(f).tobytes())
            total[0] += 1

    def put_pool(init, init_args, render, n, label):
        with mp.Pool(args.workers, init, (init_args,)) as pool:
            for k, b in enumerate(pool.imap(render, range(n), chunksize=6)):
                enc.stdin.write(b)
                if k % 300 == 0:
                    print(f"{label} {k}/{n}, {time.time() - t0:.0f} s", flush=True)
        total[0] += n

    t0 = time.time()
    put(card("OrchardScout: what is new", [
        ("item", "1", "Drone \u2194 ground station",
         "the drone streams H.264 video over UDP; the ground computer runs every model and "
         "sends the flight commands back"),
        ("item", "2", "More image filters",
         "vegetation index, surface normals, height above ground, vertical edges, optical "
         "flow, motion parallax \u2192 8 classes per pixel"),
        ("item", "3", "A 3-D world",
         "10 cm cubes coloured by height, built live from the video; web viewer, GLB and PLY"),
        ("item", "4", "A more detailed farm world",
         "gentle terrain, tree forms and seasons, undergrowth, trellis wires, buildings, "
         "walls and fences"),
    ], 9.0, "camera-only drone exploration of an orchard of unknown size  \u00b7  simulation"
            "  \u00b7  November 2026"))
    put(world_tour(args.seed, args.size, 20.0))
    link_line = "UDP, 1.2 Mbit/s; Wi-Fi emulated: 30 \u00b1 10 ms, 1 % loss"
    put(system_card(9.0, link_line))
    put(card("One full flight, recorded at the ground station", [
        f"Farm world, {args.size} orchard #{args.seed}; emulated Wi-Fi between drone and "
        "ground",
        "Left: what arrives (camera) and the drone's own 2-D map",
        "Middle: depth and the image filters, every frame",
        "Right: the 3-D world as it is built, and every number of the pipeline",
        ("note", "Everything is computed from the received video and the known 1 m flight "
                 "height. Grey lines marked 'truth' are for scoring only."),
    ], 6.0))
    print(f"intro done ({total[0]} frames, {time.time() - t0:.0f} s); dashboard: "
          f"{n_states} states at {speed:.2f} per frame", flush=True)
    put_pool(_init_worker, dash_args, _render, int(n_states / speed), "dashboard")
    put_pool(_init_orbit, (args.flight, 20.0), _render_orbit, int(20.0 * FPS), "orbit")
    put(card("Results: 3-D map", [
        ("note", "Fixed scripted route through farm small #2 (2 alleys); share of true surfaces "
                 "within 0.2 m, and of mapped cubes near a true surface"),
        ("t", [["depth source", "precision", "recall", "F (0.2 m)", "depth time"],
               ["perfect depth (upper bound)", "0.92", "0.82", "0.86", "-"],
               ["Depth Anything V2 Small", "0.77", "0.75", "0.76", "37 ms"],
               ["Depth Anything V2 Large", "0.84", "0.79", "0.81", "123 ms"],
               ["Depth Anything 3 Metric Large", "not used: 6.7 % depth error vs 4.3 %", "",
                "", ""]], [520, 190, 170, 190, 200]),
        ("note", f"This flight, own odometry over Wi-Fi: F {m3.get('f@0.2', float('nan')):.2f} "
                 "at 0.2 m (the map is built in the drone's drifting frame)"),
        ("h", "Image filters (camera only) vs the simulator's per-pixel truth"),
        ("t", [["class", "sky", "ground", "foliage", "trunk", "undergrowth", "branch",
                "structure"],
               ["IoU", "0.85", "0.83", "0.91", "0.45", "0.22", "0.17", "0.15"]],
         [200, 150, 150, 150, 150, 190, 150, 170]),
        ("note", "pixel accuracy 0.87; all filters 35 ms per frame; depth from motion parallax "
                 "10.3 % error vs 4.0 % for the network (kept as a separate cue)"),
    ], 13.0))
    lost = drone.get("frames_lost_link", 0)
    put(card("Results: flights in the farm world", [
        ("note", "Small orchards, Depth Anything V2 Small unless noted; development runs"),
        ("t", [["flight", "link", "rows est/true", "length", "width", "contacts"],
               ["#0 in one process", "-", "6/6", "+27.7 %", "+5.3 %", "0"],
               ["#2 in one process", "-", "6/6", "+7.3 %", "+2.7 %", "1"],
               ["#0 drone + ground over UDP", "loss-free", "6/6", "+16.4 %", "+8.7 %", "3"],
               ["#2 drone + ground over UDP", "loss-free", "6/6", "+15.6 %", "+2.6 %", "13"],
               ["#1 drone + ground", "emulated Wi-Fi", ("6/5", BAD), "+20.6 %", "+2.6 %", "0"],
               list(this),
               ["#0 over UDP, DA2 Large", "loss-free", ("8/6", BAD), ("+61 %", BAD),
                ("+52 %", BAD), ("20", BAD)]],
         [520, 260, 230, 160, 160, 150]),
        ("note", f"This flight: {drone.get('frames_sent', 0):,} frames sent, {lost} lost a "
                 f"datagram and were resent ({drone.get('resends', 0):,} resends); "
                 f"{drone.get('distance_m', 0):.0f} m flown"),
        ("note", "Medium orchard over Wi-Fi: stopped after 86 frames by a test-harness bug "
                 "(GPU-temperature pause counted as link silence); fixed, to re-run"),
    ], 13.0))
    put(card("Limits and next steps", [
        ("h", "Weak points (measured)"),
        "Odometry drifts 2-3 % of distance in the farm world: row lengths 7-28 % too long",
        "Trellis posts are mapped as trees; 3 mm wires are invisible to the camera",
        "Rule-based classes: trunks about half right (IoU 0.45), branches and structures poor",
        "About 0.2 s per frame on this PC (RTX 2060 SUPER): flights run in lockstep",
        "The DA2 Large flight failed (one run, not analysed yet)",
        ("h", "Next"),
        "Real phone video through the same ground station (calibration script ready)",
        "Then a small drone (Tello class) on the same link; loop closure against drift",
        "Learned segmentation for trunks, posts and wires",
    ], 11.0))
    put(card("OrchardScout", ["Code, results and notes: README (section \"3-D map, image "
                              "filters and the drone link\")"], 4.0,
             "simulation results; nothing here has flown on real hardware yet"))
    enc.stdin.close()
    enc.wait()
    print(f"{total[0] / FPS:.0f} s video -> {out} ({out.stat().st_size / 1e6:.1f} MB), "
          f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
