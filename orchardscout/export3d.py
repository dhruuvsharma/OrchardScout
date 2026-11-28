"""Export the 3-D voxel map: an interactive HTML viewer, PLY and GLB files of the cubes.

* :func:`save_viewer`: one self-contained HTML page (three.js from a CDN) that shows every
  occupied voxel as a cube, coloured by height (default), by the camera's colour, or by
  semantic class, with the drone's trajectory; orbit with the mouse or touch.
* :func:`cube_mesh`: the voxels as a closed surface of cube faces; faces between two
  occupied voxels are dropped, so the mesh stays small.
* :func:`save_ply_mesh`, :func:`save_glb`: that mesh with per-vertex colours, for
  MeshLab / CloudCompare / Blender (PLY) or any glTF viewer (GLB).
* :func:`save_ply_points`: voxel centres as a coloured point cloud.
"""

from __future__ import annotations

import base64
import json
import struct
from pathlib import Path

import numpy as np

from .scene import SEM_CLASSES, SEM_COLORS
from .voxels import VoxelCloud

_DIRS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])


def height_colors(z: np.ndarray, lo: float | None = None, hi: float | None = None
                  ) -> np.ndarray:
    """Turbo-like colour ramp over height (uint8 RGB)."""
    lo = float(np.percentile(z, 1)) if lo is None else lo
    hi = float(np.percentile(z, 99.5)) if hi is None else hi
    t = np.clip((z - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    stops = np.array([[48, 18, 59], [70, 107, 227], [41, 187, 236], [49, 242, 153],
                      [163, 253, 61], [237, 208, 58], [251, 128, 34], [210, 48, 5],
                      [122, 4, 3]], float)
    pos = t * (len(stops) - 1)
    i = np.minimum(pos.astype(int), len(stops) - 2)
    w = (pos - i)[:, None]
    return (stops[i] * (1 - w) + stops[i + 1] * w).astype(np.uint8)


def cube_mesh(centres: np.ndarray, voxel: float, colors: np.ndarray
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cube faces of the voxels that border empty space: vertices (V, 3), triangles (F, 3),
    vertex colours (V, 3) uint8."""
    idx = np.round(centres / voxel - 0.5).astype(np.int64)
    off = idx.min(0)
    q = idx - off + 1
    dims = q.max(0) + 2
    key = (q[:, 0] * dims[1] + q[:, 1]) * dims[2] + q[:, 2]
    sk = np.sort(key)
    verts, faces, cols = [], [], []
    n = 0
    for d in _DIRS:
        nk = ((q[:, 0] + d[0]) * dims[1] + (q[:, 1] + d[1])) * dims[2] + (q[:, 2] + d[2])
        pos = np.searchsorted(sk, nk)
        exposed = sk[np.minimum(pos, len(sk) - 1)] != nk
        c = centres[exposed]
        if not len(c):
            continue
        ax = int(np.nonzero(d)[0][0])
        o = [a for a in range(3) if a != ax]
        corners = np.zeros((4, 3))
        corners[:, ax] = 0.5 * d[ax]
        corners[:, o[0]] = [-0.5, 0.5, 0.5, -0.5]
        corners[:, o[1]] = [-0.5, -0.5, 0.5, 0.5]
        if np.cross(corners[1] - corners[0], corners[2] - corners[0]) @ d < 0:
            corners = corners[::-1]
        v = (c[:, None, :] + corners[None] * voxel).reshape(-1, 3)
        base = n + 4 * np.arange(len(c))[:, None]
        f = np.concatenate([base + [0, 1, 2], base + [0, 2, 3]], axis=0)
        verts.append(v)
        faces.append(f)
        cols.append(np.repeat(colors[exposed], 4, axis=0))
        n += len(v)
    if not verts:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros((0, 3), np.uint8)
    return np.vstack(verts), np.vstack(faces), np.vstack(cols)


def save_ply_points(path: str | Path, points: np.ndarray, colors: np.ndarray) -> None:
    pts = np.asarray(points, np.float32)
    col = np.asarray(colors, np.uint8)
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(pts)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    rec = np.empty(len(pts), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
    rec["p"], rec["c"] = pts, col
    with open(path, "wb") as fh:
        fh.write(header.encode())
        fh.write(rec.tobytes())


def save_ply_mesh(path: str | Path, verts: np.ndarray, faces: np.ndarray,
                  colors: np.ndarray) -> None:
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(verts)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\n"
              f"element face {len(faces)}\nproperty list uchar int vertex_indices\n"
              "end_header\n")
    rec = np.empty(len(verts), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
    rec["p"], rec["c"] = verts.astype(np.float32), colors.astype(np.uint8)
    frec = np.empty(len(faces), dtype=[("n", "u1"), ("i", "<i4", 3)])
    frec["n"], frec["i"] = 3, faces.astype(np.int32)
    with open(path, "wb") as fh:
        fh.write(header.encode())
        fh.write(rec.tobytes())
        fh.write(frec.tobytes())


def save_glb(path: str | Path, verts: np.ndarray, faces: np.ndarray,
             colors: np.ndarray) -> None:
    """glTF 2.0 binary with vertex colours; converts z-up to glTF's y-up."""
    v = np.column_stack([verts[:, 0], verts[:, 2], -verts[:, 1]]).astype(np.float32)
    c = colors.astype(np.uint8)
    c4 = np.column_stack([c, np.full(len(c), 255, np.uint8)])
    i = faces.astype(np.uint32).ravel()
    blobs = [v.tobytes(), c4.tobytes(), i.tobytes()]
    offs, buf = [], b""
    for bb in blobs:
        offs.append(len(buf))
        buf += bb + b"\0" * ((4 - len(bb) % 4) % 4)
    gltf = {
        "asset": {"version": "2.0", "generator": "OrchardScout"},
        "scenes": [{"nodes": [0]}], "scene": 0, "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "COLOR_0": 1},
                                    "indices": 2, "material": 0}]}],
        "materials": [{"pbrMetallicRoughness": {"metallicFactor": 0.0,
                                                "roughnessFactor": 1.0}}],
        "buffers": [{"byteLength": len(buf)}],
        "bufferViews": [{"buffer": 0, "byteOffset": offs[0], "byteLength": len(blobs[0]),
                         "target": 34962},
                        {"buffer": 0, "byteOffset": offs[1], "byteLength": len(blobs[1]),
                         "target": 34962},
                        {"buffer": 0, "byteOffset": offs[2], "byteLength": len(blobs[2]),
                         "target": 34963}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(v), "type": "VEC3",
             "min": v.min(0).tolist(), "max": v.max(0).tolist()},
            {"bufferView": 1, "componentType": 5121, "normalized": True, "count": len(v),
             "type": "VEC4"},
            {"bufferView": 2, "componentType": 5125, "count": len(i), "type": "SCALAR"}],
    }
    js = json.dumps(gltf).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    total = 12 + 8 + len(js) + 8 + len(buf)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        fh.write(struct.pack("<II", len(buf), 0x004E4942) + buf)


def render_png(path: str | Path, centres: np.ndarray, colors: np.ndarray, voxel: float,
               azimuth_deg: float = -50.0, elevation_deg: float = 35.0,
               width: int = 1600, height: int = 1000, trajectory: np.ndarray | None = None,
               background=(17, 21, 26)) -> None:
    """A still image of the voxels as shaded cubes (oblique orthographic view)."""
    import cv2

    az, el = np.deg2rad(azimuth_deg), np.deg2rad(elevation_deg)
    view = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    right = np.array([-np.sin(az), np.cos(az), 0.0])
    up = np.cross(view, right)
    corners = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
    faces = {(0, 0, 1): [1, 3, 7, 5], (0, 0, -1): [0, 4, 6, 2], (1, 0, 0): [4, 5, 7, 6],
             (-1, 0, 0): [0, 2, 3, 1], (0, 1, 0): [2, 6, 7, 3], (0, -1, 0): [0, 1, 5, 4]}
    vis = [(np.array(n), idx) for n, idx in faces.items() if np.dot(n, view) > 0]
    pts = np.column_stack([centres @ right, centres @ up])
    lo, hi = pts.min(0) - voxel, pts.max(0) + voxel
    scale = min((width - 40) / max(hi[0] - lo[0], 1e-6), (height - 40) / max(hi[1] - lo[1],
                                                                               1e-6))
    off = np.array([width, height]) / 2 - scale * (lo + hi) / 2

    def to_px(p):
        q = np.column_stack([p @ right, p @ up]) * scale + off
        q[:, 1] = height - q[:, 1]
        return q

    img = np.full((height, width, 3), background, np.uint8)
    order = np.argsort(centres @ view)  # far to near
    cp = corners * voxel
    light = np.array([0.4, -0.3, 0.86])
    shade = {tuple(n): 0.55 + 0.45 * max(0.0, float(n @ light)) for n, _ in vis}
    for i in order:
        c = centres[i]
        q = to_px(c + cp)
        for n, idx in vis:
            col = (np.asarray(colors[i], float) * shade[tuple(n)]).clip(0, 255)
            cv2.fillConvexPoly(img, np.round(q[idx]).astype(np.int32), col.tolist(),
                               lineType=cv2.LINE_AA)
    if trajectory is not None and len(trajectory) > 1:
        q = np.round(to_px(np.asarray(trajectory, float))).astype(np.int32)
        cv2.polylines(img, [q], False, (245, 61, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def exposed_faces(centres: np.ndarray, voxel: float) -> np.ndarray:
    """(N, 6) bool: which faces of each voxel border empty space (face order: +x -x +y -y
    +z -z)."""
    idx = np.round(centres / voxel - 0.5).astype(np.int64)
    if not len(idx):
        return np.zeros((0, 6), bool)
    q = idx - idx.min(0) + 1
    dims = q.max(0) + 2
    key = (q[:, 0] * dims[1] + q[:, 1]) * dims[2] + q[:, 2]
    sk = np.sort(key)
    out = np.zeros((len(q), 6), bool)
    for j, d in enumerate(_DIRS):
        nk = ((q[:, 0] + d[0]) * dims[1] + (q[:, 1] + d[1])) * dims[2] + (q[:, 2] + d[2])
        pos = np.searchsorted(sk, nk)
        out[:, j] = sk[np.minimum(pos, len(sk) - 1)] != nk
    return out


# corner k of a unit cube is (+-0.5, +-0.5, +-0.5) with bits x = k & 4, y = k & 2, z = k & 1
_CUBE = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
_FACE_CORNERS = np.array([[4, 5, 7, 6], [0, 2, 3, 1], [2, 6, 7, 3], [0, 1, 5, 4],
                          [1, 3, 7, 5], [0, 4, 6, 2]])
_FACE_SHADE = np.array([0.80, 0.62, 0.70, 0.56, 1.0, 0.40])


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Camera rotation (rows: right, down, forward) looking from ``eye`` at ``target``."""
    f = np.asarray(target, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f) + 1e-12
    r = np.cross(f, up)
    if np.linalg.norm(r) < 1e-6:
        r = np.cross(f, (0.0, 1.0, 0.0))
    r /= np.linalg.norm(r)
    return np.stack([r, np.cross(f, r), f])


def render_view(centres: np.ndarray, colors: np.ndarray, voxel: float, eye, target,
                size: tuple[int, int] = (720, 1280), fov_deg: float = 60.0,
                exposed: np.ndarray | None = None, background=(17, 21, 26),
                fog: tuple[float, float] | None = (15.0, 60.0), near: float = 0.4,
                trajectory: np.ndarray | None = None, marker: np.ndarray | None = None,
                image: np.ndarray | None = None) -> np.ndarray:
    """Perspective view of the voxels as shaded cubes (painter's algorithm, far to near).

    ``exposed`` (from :func:`exposed_faces`) skips hidden faces; ``fog`` (near, far, m)
    fades distant cubes into the background; ``marker`` is a 4x4 pose drawn as a small
    drone with its heading; ``trajectory`` an (n, 3) path."""
    import cv2

    h, w = size
    img = np.empty((h, w, 3), np.uint8) if image is None else image
    if image is None:
        img[:] = background
    R = look_at(eye, target)
    eye = np.asarray(eye, float)
    f = 0.5 * h / np.tan(np.deg2rad(fov_deg) / 2)
    c = np.asarray(centres, float)
    if exposed is None:
        exposed = exposed_faces(c, voxel)
    p = (c - eye) @ R.T  # camera coordinates: x right, y down, z forward
    z = p[:, 2]
    lim = (z > near + voxel) & (np.abs(p[:, 0]) < z * (0.5 * w / f) + voxel) & \
          (np.abs(p[:, 1]) < z * (0.5 * h / f) + voxel) & exposed.any(1)
    if fog is not None:
        lim &= z < fog[1] + 5
    ii = np.nonzero(lim)[0]
    if len(ii):
        ii = ii[np.argsort(-z[ii])]
        # a face is visible if it borders empty space and faces the camera
        toward = (eye - c[ii]) / voxel  # in voxel units
        facing = np.column_stack([toward[:, 0] > 0.5, toward[:, 0] < -0.5,
                                  toward[:, 1] > 0.5, toward[:, 1] < -0.5,
                                  toward[:, 2] > 0.5, toward[:, 2] < -0.5])
        vis = exposed[ii] & facing
        corners = p[ii][:, None, :] + (_CUBE * voxel) @ R.T  # (n, 8, 3)
        uv = corners[..., :2] / corners[..., 2:3] * f + np.array([w / 2, h / 2])
        uv = np.round(uv * 16).astype(np.int32)  # 4 fractional bits for cv2's shift
        col = np.asarray(colors, float)[ii]
        t = np.zeros((len(ii), 1))
        if fog is not None:
            t = np.clip((z[ii] - fog[0]) / max(fog[1] - fog[0], 1e-6), 0.0, 0.92)[:, None]
        vi, fi = np.nonzero(vis)  # row-major: keeps the far-to-near order
        fc = col[vi] * _FACE_SHADE[fi][:, None] * (1 - t[vi]) \
            + np.asarray(background, float) * t[vi]
        polys = uv[vi[:, None], _FACE_CORNERS[fi]]
        fcl = np.clip(fc, 0, 255).astype(np.int32).tolist()
        for poly, cc in zip(polys, fcl, strict=True):
            cv2.fillConvexPoly(img, poly, cc, cv2.LINE_AA, 4)

    def proj(pts):
        q = (np.atleast_2d(np.asarray(pts, float)) - eye) @ R.T
        ok = q[:, 2] > near
        return q[:, :2] / np.maximum(q[:, 2:3], 1e-6) * f + np.array([w / 2, h / 2]), ok

    if trajectory is not None and len(trajectory) > 1:
        uvt, ok = proj(trajectory)
        for a in np.split(np.arange(len(uvt)), np.nonzero(~ok)[0]):
            a = a[ok[a]]
            if len(a) > 1:
                cv2.polylines(img, [np.round(uvt[a]).astype(np.int32)], False, (245, 61, 255),
                              2, cv2.LINE_AA)
    if marker is not None:
        T = np.asarray(marker, float)
        o = T[:3, 3]
        fwd = T[:3, 2].copy()
        fwd[2] = 0.0
        fwd /= np.linalg.norm(fwd) + 1e-9
        side = np.array([-fwd[1], fwd[0], 0.0])
        arms = [o + 0.25 * (fwd + side), o + 0.25 * (fwd - side), o - 0.25 * (fwd + side),
                o - 0.25 * (fwd - side)]
        uvm, ok = proj(np.vstack([o, arms, o + 0.9 * fwd]))
        if ok.all():
            q = np.round(uvm).astype(np.int32)
            for a in (1, 2):
                cv2.line(img, tuple(q[a]), tuple(q[a + 2]), (20, 20, 20), 4, cv2.LINE_AA)
                cv2.line(img, tuple(q[a]), tuple(q[a + 2]), (255, 150, 30), 2, cv2.LINE_AA)
            rad = max(3, int(np.linalg.norm(q[1] - q[3]) * 0.18))
            for a in range(1, 5):
                cv2.circle(img, tuple(q[a]), rad, (255, 150, 30), 2, cv2.LINE_AA)
            cv2.arrowedLine(img, tuple(q[0]), tuple(q[5]), (255, 255, 255), 2, cv2.LINE_AA,
                            tipLength=0.3)
    return img


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def viewer_payload(cloud: VoxelCloud, trajectory: np.ndarray | None = None,
                   max_voxels: int = 600_000) -> dict:
    """Compact data for the viewer: integer voxel indices, colours, classes, trajectory."""
    c = cloud.centres
    keep = np.arange(len(c))
    if len(c) > max_voxels:  # keep the most certain voxels
        keep = np.argsort(-cloud.logodds)[:max_voxels]
    c = c[keep]
    idx = np.round(c / cloud.voxel - 0.5).astype(np.int64)
    origin = idx.min(0) if len(idx) else np.zeros(3, np.int64)
    rel = (idx - origin).astype(np.int16)
    tr = np.zeros((0, 3), np.float32) if trajectory is None else np.asarray(trajectory,
                                                                           np.float32)
    return {
        "n": int(len(c)), "voxel": float(cloud.voxel),
        "origin": [int(v) for v in origin],
        "idx": _b64(rel), "rgb": _b64(cloud.rgb[keep].astype(np.uint8)),
        "cls": _b64((cloud.cls[keep] + 1).astype(np.uint8)),
        "traj": _b64(tr[:: max(1, len(tr) // 4000)]),
        "classes": list(SEM_CLASSES), "class_colors": SEM_COLORS.tolist(),
    }


def save_viewer(path: str | Path, cloud: VoxelCloud, trajectory: np.ndarray | None = None,
                title: str = "OrchardScout 3-D map") -> None:
    payload = viewer_payload(cloud, trajectory)
    html = _VIEWER.replace("__TITLE__", title).replace("__DATA__", json.dumps(payload))
    Path(path).write_text(html, encoding="utf-8")


_VIEWER = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root { --bg: #11151a; --panel: rgba(20,26,33,0.86); --text: #e6edf3; --muted: #9aa7b4;
          --accent: #3fb950; --line: #2b3440; }
  html, body { margin: 0; height: 100%; background: var(--bg); color: var(--text);
               font: 14px/1.4 system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
  #view { position: fixed; inset: 0; }
  .panel { position: fixed; left: 12px; top: 12px; max-width: min(360px, calc(100vw - 24px));
           background: var(--panel); border: 1px solid var(--line); border-radius: 10px;
           padding: 10px 12px; backdrop-filter: blur(6px); }
  h1 { font-size: 15px; margin: 0 0 6px; font-weight: 600; }
  .row { display: flex; flex-wrap: wrap; gap: 6px; margin: 6px 0; }
  button { background: #1f2731; color: var(--text); border: 1px solid var(--line);
           border-radius: 6px; padding: 5px 9px; font: inherit; cursor: pointer; }
  button.on { border-color: var(--accent); color: #fff; background: #23352a; }
  .muted { color: var(--muted); font-size: 12px; }
  #legend { height: 10px; border-radius: 3px; margin: 6px 0 2px; }
  .lg { display: flex; justify-content: space-between; font-size: 12px; color: var(--muted); }
  #classes span { display: inline-flex; align-items: center; gap: 4px; margin-right: 8px;
                  font-size: 12px; }
  #classes i { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }
</style></head><body>
<div id="view"></div>
<div class="panel">
  <h1>__TITLE__</h1>
  <div class="muted" id="info"></div>
  <div class="row" id="modes">
    <button data-m="height" class="on">Height</button>
    <button data-m="rgb">Camera colour</button>
    <button data-m="cls">Class</button>
  </div>
  <div class="row">
    <button id="ground" class="on">Ground</button>
    <button id="path" class="on">Flight path</button>
  </div>
  <div id="legendbox"><div id="legend"></div>
    <div class="lg"><span id="lo"></span><span>height above ground</span><span id="hi"></span>
    </div></div>
  <div id="classes" hidden></div>
  <div class="muted">Drag to orbit, right-drag or two fingers to pan, wheel or pinch to zoom.</div>
</div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
<script>
const D = __DATA__;
function dec(b64, T) { const s = atob(b64); const u = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return new T(u.buffer); }
const idx = dec(D.idx, Int16Array), rgb = dec(D.rgb, Uint8Array), cls = dec(D.cls, Uint8Array);
const traj = dec(D.traj, Float32Array);
const N = D.n, V = D.voxel;
const P = new Float32Array(3 * N);
for (let i = 0; i < N; i++) for (let k = 0; k < 3; k++)
  P[3 * i + k] = (idx[3 * i + k] + D.origin[k] + 0.5) * V;
let zs = Array.from({length: N}, (_, i) => P[3 * i + 2]).sort((a, b) => a - b);
const zlo = zs.length ? zs[Math.floor(0.01 * (N - 1))] : 0;
const zhi = zs.length ? zs[Math.floor(0.995 * (N - 1))] : 1;
const stops = [[48,18,59],[70,107,227],[41,187,236],[49,242,153],[163,253,61],[237,208,58],
               [251,128,34],[210,48,5],[122,4,3]];
function turbo(t) { t = Math.min(1, Math.max(0, t)); const p = t * (stops.length - 1);
  const i = Math.min(Math.floor(p), stops.length - 2), w = p - i;
  return stops[i].map((a, k) => (a * (1 - w) + stops[i + 1][k] * w) / 255); }
const W = document.getElementById('view');
const renderer = new THREE.WebGLRenderer({antialias: true});
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
W.appendChild(renderer.domElement);
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x11151a);
const cam = new THREE.PerspectiveCamera(55, 1, 0.05, 2000);
scene.add(new THREE.HemisphereLight(0xffffff, 0x334455, 0.85));
const sun = new THREE.DirectionalLight(0xffffff, 0.55); sun.position.set(30, 60, 20);
scene.add(sun);
// map frame z-up -> three.js y-up: (x, y, z) -> (x, z, -y)
let cx = 0, cy = 0, cz = 0;
for (let i = 0; i < N; i++) { cx += P[3*i]; cy += P[3*i+2]; cz += -P[3*i+1]; }
if (N) { cx /= N; cy /= N; cz /= N; }
const geo = new THREE.BoxGeometry(V * 0.96, V * 0.96, V * 0.96);
const mat = new THREE.MeshLambertMaterial();
const mesh = new THREE.InstancedMesh(geo, mat, Math.max(N, 1));
const m4 = new THREE.Matrix4();
for (let i = 0; i < N; i++) { m4.makeTranslation(P[3*i], P[3*i+2], -P[3*i+1]);
  mesh.setMatrixAt(i, m4); }
scene.add(mesh);
let mode = 'height', showGround = true;
function color(i) {
  if (mode === 'rgb') return [rgb[3*i] / 255, rgb[3*i+1] / 255, rgb[3*i+2] / 255];
  if (mode === 'cls') { const c = cls[i] - 1; if (c < 0) return [0.5, 0.5, 0.5];
    const cc = D.class_colors[c]; return [cc[0] / 255, cc[1] / 255, cc[2] / 255]; }
  return turbo((P[3*i+2] - zlo) / Math.max(zhi - zlo, 1e-6));
}
const col = new THREE.Color();
function paint() {
  let shown = 0;
  for (let i = 0; i < N; i++) {
    const g = P[3*i+2] < 0.15 && (cls[i] === 0 || cls[i] === 2);
    const vis = showGround || !g;
    if (vis) { m4.makeTranslation(P[3*i], P[3*i+2], -P[3*i+1]); shown++; }
    else m4.makeScale(0, 0, 0);
    mesh.setMatrixAt(i, m4);
    const c = color(i); col.setRGB(c[0], c[1], c[2]); mesh.setColorAt(i, col);
  }
  mesh.instanceMatrix.needsUpdate = true;
  if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  document.getElementById('info').textContent =
    `${shown.toLocaleString()} of ${N.toLocaleString()} voxels, ${Math.round(V * 100)} cm cubes`;
}
const tp = [];
for (let i = 0; i < traj.length / 3; i++)
  tp.push(new THREE.Vector3(traj[3*i], traj[3*i+2], -traj[3*i+1]));
const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(tp),
                            new THREE.LineBasicMaterial({color: 0xff3df5}));
scene.add(line);
const ctl = new THREE.OrbitControls(cam, renderer.domElement);
ctl.target.set(cx, cy, cz);
cam.position.set(cx - 14, cy + 16, cz + 22);
ctl.update();
function resize() { const w = window.innerWidth, h = window.innerHeight;
  renderer.setSize(w, h); cam.aspect = w / h; cam.updateProjectionMatrix(); }
window.addEventListener('resize', resize); resize();
document.querySelectorAll('#modes button').forEach(b => b.onclick = () => {
  document.querySelectorAll('#modes button').forEach(x => x.classList.remove('on'));
  b.classList.add('on'); mode = b.dataset.m;
  document.getElementById('legendbox').hidden = mode !== 'height';
  document.getElementById('classes').hidden = mode !== 'cls'; paint(); });
document.getElementById('ground').onclick = e => { showGround = !showGround;
  e.target.classList.toggle('on', showGround); paint(); };
document.getElementById('path').onclick = e => { line.visible = !line.visible;
  e.target.classList.toggle('on', line.visible); };
document.getElementById('legend').style.background =
  'linear-gradient(90deg,' + stops.map(s => `rgb(${s})`).join(',') + ')';
document.getElementById('lo').textContent = zlo.toFixed(1) + ' m';
document.getElementById('hi').textContent = zhi.toFixed(1) + ' m';
document.getElementById('classes').innerHTML = D.classes.map((n, k) =>
  `<span><i style="background:rgb(${D.class_colors[k]})"></i>${n}</span>`).join('');
paint();
(function loop() { requestAnimationFrame(loop); renderer.render(scene, cam); })();
</script></body></html>
"""

__all__ = ["height_colors", "cube_mesh", "save_ply_points", "save_ply_mesh", "save_glb",
           "render_png", "viewer_payload", "save_viewer"]
