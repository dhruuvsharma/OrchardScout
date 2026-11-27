"""Scene objects of the farm world as solids with semantic classes, plus render meshes.

Every object in the farm world (trees, bushes, rocks, walls, fences, buildings, posts and
wires) is described twice, from the same parameters:

* as **solids** for collisions and evaluation: ellipsoids, tapered capsules and oriented
  boxes (:class:`Solids`), each with a semantic class and an object id;
* as **triangle meshes** for rendering (:class:`MeshBuilder`): irregular, with many more
  polygons, one mesh per object part and class, so that a segmentation render gives the
  class of every pixel.

Rendered leaf clusters, bushes and rocks are jittered *inwards* only, so the rendered
surface lies inside its solid: a collision is never missed, and is counted at most ~20 %
of a cluster's radius early. Ground-truth surfaces for 3-D evaluation are sampled from the
meshes themselves (:func:`sample_surface`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

SEM_CLASSES = ("sky", "ground", "trunk", "branch", "foliage", "undergrowth", "structure",
               "rock")
SKY, GROUND, TRUNK, BRANCH, FOLIAGE, UNDERGROWTH, STRUCTURE, ROCK = range(len(SEM_CLASSES))
# display colours (RGB 0-255) for segmentation images and class-coloured 3-D views
SEM_COLORS = np.array([
    (135, 190, 235),  # sky
    (150, 120, 80),   # ground
    (110, 60, 20),    # trunk
    (200, 120, 50),   # branch
    (40, 160, 40),    # foliage
    (150, 210, 60),   # undergrowth
    (120, 120, 200),  # structure
    (130, 130, 130),  # rock
], dtype=np.uint8)


# ----------------------------------------------------------------------------- solids
@dataclass
class Solids:
    """Ellipsoids, tapered capsules and oriented boxes with class and object ids.

    Build with the ``add_*`` methods, then call :meth:`finalize` once.
    """

    ell: np.ndarray = field(default_factory=lambda: np.zeros((0, 6)))  # cx cy cz rx ry rz
    cap: np.ndarray = field(default_factory=lambda: np.zeros((0, 8)))  # p0, p1, r0, r1
    box: np.ndarray = field(default_factory=lambda: np.zeros((0, 15)))  # c, half, R (row-major)
    ell_cls: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    cap_cls: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    box_cls: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    ell_obj: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    cap_obj: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    box_obj: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))

    def __post_init__(self) -> None:
        self._pending: dict[str, list] = {"ell": [], "cap": [], "box": []}
        self._trees: dict[str, cKDTree | None] = {}
        self._ext: dict[str, float] = {}

    # -------------------------------------------------------------- building
    def add_ellipsoid(self, c, r, cls: int, obj: int) -> None:
        self._pending["ell"].append((*c, *r, cls, obj))

    def add_capsule(self, p0, p1, r0: float, r1: float, cls: int, obj: int) -> None:
        self._pending["cap"].append((*p0, *p1, r0, r1, cls, obj))

    def add_box(self, c, half, R: np.ndarray | None, cls: int, obj: int) -> None:
        R = np.eye(3) if R is None else np.asarray(R, float)
        self._pending["box"].append((*c, *half, *R.ravel(), cls, obj))

    def finalize(self) -> Solids:
        for key, n in (("ell", 6), ("cap", 8), ("box", 15)):
            rows = self._pending[key]
            if rows:
                a = np.asarray(rows, dtype=np.float64)
                setattr(self, key, np.vstack([getattr(self, key), a[:, :n]]))
                setattr(self, f"{key}_cls", np.concatenate(
                    [getattr(self, f"{key}_cls"), a[:, n].astype(np.int64)]))
                setattr(self, f"{key}_obj", np.concatenate(
                    [getattr(self, f"{key}_obj"), a[:, n + 1].astype(np.int64)]))
            self._pending[key] = []
        self._index()
        return self

    def _index(self) -> None:
        e, c, b = self.ell, self.cap, self.box
        self._trees["ell"] = cKDTree(e[:, :2]) if len(e) else None
        self._ext["ell"] = float(e[:, 3:5].max()) if len(e) else 0.0
        if len(c):
            mid = 0.5 * (c[:, 0:2] + c[:, 3:5])
            half = 0.5 * np.hypot(c[:, 3] - c[:, 0], c[:, 4] - c[:, 1]) + np.maximum(c[:, 6],
                                                                                    c[:, 7])
            self._trees["cap"] = cKDTree(mid)
            self._ext["cap"] = float(half.max())
        else:
            self._trees["cap"] = None
            self._ext["cap"] = 0.0
        if len(b):
            R = b[:, 6:15].reshape(-1, 3, 3)
            # horizontal half-extent of the box (any orientation)
            ext = np.abs(R[:, :2, :]) @ b[:, 3:6, None]
            self._trees["box"] = cKDTree(b[:, :2])
            self._ext["box"] = float(np.hypot(ext[:, 0, 0], ext[:, 1, 0]).max())
        else:
            self._trees["box"] = None
            self._ext["box"] = 0.0

    def __len__(self) -> int:
        return len(self.ell) + len(self.cap) + len(self.box)

    # ------------------------------------------------------------ collisions
    def hit(self, p: np.ndarray, r: float) -> tuple[int, int] | None:
        """(class, object id) of a solid that a sphere at ``p`` with radius ``r`` touches."""
        p = np.asarray(p, float)
        t = self._trees.get("ell")
        if t is not None:
            for k in t.query_ball_point(p[:2], r + self._ext["ell"]):
                x, y, z, rx, ry, rz = self.ell[k]
                q = (((p[0] - x) / (rx + r)) ** 2 + ((p[1] - y) / (ry + r)) ** 2
                     + ((p[2] - z) / (rz + r)) ** 2)
                if q < 1.0:
                    return int(self.ell_cls[k]), int(self.ell_obj[k])
        t = self._trees.get("cap")
        if t is not None:
            for k in t.query_ball_point(p[:2], r + self._ext["cap"]):
                if _capsule_dist(p, self.cap[k]) < r:
                    return int(self.cap_cls[k]), int(self.cap_obj[k])
        t = self._trees.get("box")
        if t is not None:
            for k in t.query_ball_point(p[:2], r + self._ext["box"]):
                if _box_dist(p, self.box[k]) < r:
                    return int(self.box_cls[k]), int(self.box_obj[k])
        return None

    def clearance(self, p: np.ndarray, r_max: float = 3.0) -> float:
        """Distance from ``p`` to the nearest solid surface, capped at ``r_max`` (approximate
        for ellipsoids: the distance along the scaled radius)."""
        p = np.asarray(p, float)
        best = r_max
        t = self._trees.get("ell")
        if t is not None:
            for k in t.query_ball_point(p[:2], r_max + self._ext["ell"]):
                x, y, z, rx, ry, rz = self.ell[k]
                d = np.array([p[0] - x, p[1] - y, p[2] - z])
                n = np.linalg.norm(d)
                if n < 1e-9:
                    return 0.0
                u = d / n
                rad = 1.0 / np.sqrt((u[0] / rx) ** 2 + (u[1] / ry) ** 2 + (u[2] / rz) ** 2)
                best = min(best, n - rad)
        t = self._trees.get("cap")
        if t is not None:
            for k in t.query_ball_point(p[:2], r_max + self._ext["cap"]):
                best = min(best, _capsule_dist(p, self.cap[k]))
        t = self._trees.get("box")
        if t is not None:
            for k in t.query_ball_point(p[:2], r_max + self._ext["box"]):
                best = min(best, _box_dist(p, self.box[k]))
        return float(max(best, 0.0))

    def in_band(self, z_lo: float, z_hi: float, classes=None) -> np.ndarray:
        """(K, 3) x, y, horizontal radius of solids that reach into the height band
        [z_lo, z_hi] (absolute z), optionally only of the given classes. For evaluation
        of obstacle maps."""
        out = []
        sel = (lambda c: np.ones(len(c), bool)) if classes is None else \
            (lambda c: np.isin(c, list(classes)))
        e = self.ell[sel(self.ell_cls)]
        if len(e):
            m = (e[:, 2] - e[:, 5] < z_hi) & (e[:, 2] + e[:, 5] > z_lo)
            out.append(np.column_stack([e[m, 0], e[m, 1], np.maximum(e[m, 3], e[m, 4])]))
        c = self.cap[sel(self.cap_cls)]
        if len(c):
            zl = np.minimum(c[:, 2], c[:, 5]) - c[:, 6]
            zh = np.maximum(c[:, 2], c[:, 5]) + c[:, 6]
            m = (zl < z_hi) & (zh > z_lo)
            for row in c[m]:  # sample points along the capsule inside the band
                n = max(2, int(np.ceil(np.linalg.norm(row[3:6] - row[0:3]) / 0.2)) + 1)
                ts = np.linspace(0.0, 1.0, n)
                pts = row[0:3] + ts[:, None] * (row[3:6] - row[0:3])
                rr = row[6] + ts * (row[7] - row[6])
                k = (pts[:, 2] + rr > z_lo) & (pts[:, 2] - rr < z_hi)
                out.append(np.column_stack([pts[k, 0], pts[k, 1], rr[k]]))
        b = self.box[sel(self.box_cls)]
        if len(b):
            R = b[:, 6:15].reshape(-1, 3, 3)
            zext = (np.abs(R[:, 2, :]) * b[:, 3:6]).sum(1)
            m = (b[:, 2] - zext < z_hi) & (b[:, 2] + zext > z_lo)
            for row, Rk in zip(b[m], R[m], strict=True):  # sample the footprint
                hx, hy = row[3], row[4]
                nx, ny = max(1, int(hx / 0.25)), max(1, int(hy / 0.25))
                u, v = np.meshgrid(np.linspace(-hx, hx, 2 * nx + 1),
                                   np.linspace(-hy, hy, 2 * ny + 1))
                pts = np.column_stack([u.ravel(), v.ravel(), np.zeros(u.size)]) @ Rk.T
                out.append(np.column_stack([row[0] + pts[:, 0], row[1] + pts[:, 1],
                                            np.full(len(pts), 0.15)]))
        return np.vstack(out) if out else np.zeros((0, 3))


def _capsule_dist(p: np.ndarray, c: np.ndarray) -> float:
    """Distance from ``p`` to the surface of a tapered capsule (negative inside)."""
    a, b = c[0:3], c[3:6]
    ab = b - a
    t = float(np.clip((p - a) @ ab / max(ab @ ab, 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(a + t * ab - p) - (c[6] + t * (c[7] - c[6])))


def _box_dist(p: np.ndarray, b: np.ndarray) -> float:
    """Distance from ``p`` to an oriented box (0 inside)."""
    R = b[6:15].reshape(3, 3)
    q = R.T @ (p - b[0:3])
    d = np.maximum(np.abs(q) - b[3:6], 0.0)
    return float(np.linalg.norm(d))


# ----------------------------------------------------------------------------- meshes
def _icosphere(subdiv: int) -> tuple[np.ndarray, np.ndarray]:
    t = (1.0 + 5 ** 0.5) / 2.0
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t),
         (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
         (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
         (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    verts = [np.array(x, float) / np.linalg.norm(x) for x in v]
    faces = f
    def mid(i: int, j: int, cache: dict[tuple[int, int], int]) -> int:
        key = (min(i, j), max(i, j))
        if key not in cache:
            m = verts[i] + verts[j]
            verts.append(m / np.linalg.norm(m))
            cache[key] = len(verts) - 1
        return cache[key]

    for _ in range(subdiv):
        cache: dict[tuple[int, int], int] = {}
        nf = []
        for a, b, c in faces:
            ab, bc, ca = mid(a, b, cache), mid(b, c, cache), mid(c, a, cache)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = nf
    return np.asarray(verts), np.asarray(faces, dtype=np.int64)


_ICO = {k: _icosphere(k) for k in (1, 2)}


def _perp_frame(t: np.ndarray, prev_n: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors (n, b) perpendicular to tangent t; n is parallel-transported."""
    if prev_n is None:
        a = np.array([0.0, 0.0, 1.0]) if abs(t[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        prev_n = np.cross(t, a)
    n = prev_n - (prev_n @ t) * t
    nn = np.linalg.norm(n)
    if nn < 1e-9:
        a = np.array([1.0, 0.0, 0.0]) if abs(t[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        n = np.cross(t, a)
        nn = np.linalg.norm(n)
    n /= nn
    return n, np.cross(t, n)


class MeshBuilder:
    """Accumulates one triangle mesh (vertices, faces, texture coordinates)."""

    def __init__(self) -> None:
        self.v: list[np.ndarray] = []
        self.f: list[np.ndarray] = []
        self.uv: list[np.ndarray] = []
        self.n = 0

    def __bool__(self) -> bool:
        return self.n > 0

    def add(self, v: np.ndarray, f: np.ndarray, uv: np.ndarray) -> None:
        self.v.append(np.asarray(v, np.float64))
        self.f.append(np.asarray(f, np.int64) + self.n)
        self.uv.append(np.asarray(uv, np.float64))
        self.n += len(v)

    def ellipsoid(self, c, r, rng: np.random.Generator | None = None, jitter: float = 0.0,
                  subdiv: int = 1, uv_scale: float = 1.0) -> None:
        """An ellipsoid (axis-aligned radii ``r``); ``jitter`` > 0 pulls vertices inwards by
        up to that fraction, which makes leaf clusters and rocks lumpy."""
        u, f = _ICO[subdiv]
        s = np.ones(len(u))
        if jitter > 0 and rng is not None:
            s = 1.0 - jitter * rng.random(len(u))
        v = np.asarray(c) + u * s[:, None] * np.asarray(r)
        # spherical texture coordinates in metres (so textures keep their scale)
        lon = np.arctan2(u[:, 1], u[:, 0])
        lat = np.arcsin(np.clip(u[:, 2], -1, 1))
        rm = float(np.mean(r))
        uv = np.column_stack([lon * rm, lat * rm]) * uv_scale
        self.add(v, f, uv)

    def tube(self, pts: np.ndarray, radii: np.ndarray, sides: int = 8, cap_end: bool = True,
             uv_scale: float = 1.0) -> None:
        """A tapered tube along a polyline (trunks, branches, wires, posts)."""
        pts = np.asarray(pts, float)
        radii = np.asarray(radii, float)
        k = len(pts)
        tang = np.gradient(pts, axis=0)
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-12)
        ang = np.linspace(0.0, 2.0 * np.pi, sides + 1)  # duplicate seam for texture wrap
        rings, uvs = [], []
        n = None
        s_len = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        circ = 2.0 * np.pi * float(np.mean(radii))
        for i in range(k):
            n, b = _perp_frame(tang[i], n)
            ring = pts[i] + radii[i] * (np.cos(ang)[:, None] * n + np.sin(ang)[:, None] * b)
            rings.append(ring)
            uvs.append(np.column_stack([ang / (2 * np.pi) * circ, np.full(sides + 1, s_len[i])]))
        v = np.vstack(rings)
        uv = np.vstack(uvs) * uv_scale
        m = sides + 1
        faces = []
        for i in range(k - 1):
            a = i * m + np.arange(sides)
            faces.append(np.column_stack([a, a + 1, a + m + 1]))
            faces.append(np.column_stack([a, a + m + 1, a + m]))
        f = np.vstack(faces) if faces else np.zeros((0, 3), np.int64)
        if cap_end:
            tip = len(v)
            v = np.vstack([v, pts[-1] + tang[-1] * radii[-1] * 0.5])
            uv = np.vstack([uv, [[0.0, s_len[-1] * uv_scale]]])
            a = (k - 1) * m + np.arange(sides)
            f = np.vstack([f, np.column_stack([a, a + 1, np.full(sides, tip)])])
        self.add(v, f, uv)

    def box(self, c, half, R: np.ndarray | None = None, uv_scale: float = 1.0) -> None:
        """An oriented box with per-face texture coordinates in metres."""
        R = np.eye(3) if R is None else np.asarray(R, float)
        h = np.asarray(half, float)
        verts, faces, uvs = [], [], []
        for axis in range(3):
            for sgn in (-1.0, 1.0):
                o = [i for i in range(3) if i != axis]
                corners = []
                for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    q = np.zeros(3)
                    q[axis] = sgn * h[axis]
                    q[o[0]], q[o[1]] = a * h[o[0]], b * h[o[1]]
                    corners.append(q)
                corners = np.asarray(corners)
                base = len(verts) * 4
                normal = np.zeros(3)
                normal[axis] = sgn
                tri = [(0, 1, 2), (0, 2, 3)]
                # orient faces outwards
                e1, e2 = corners[1] - corners[0], corners[2] - corners[0]
                if np.cross(e1, e2) @ normal < 0:
                    tri = [(0, 2, 1), (0, 3, 2)]
                faces += [(base + i, base + j, base + k) for i, j, k in tri]
                verts.append(corners)
                uvs.append(corners[:, o] * uv_scale)
        v = np.asarray(c) + np.vstack(verts) @ R.T
        self.add(v, np.asarray(faces), np.vstack(uvs))

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.n:
            return np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros((0, 2))
        return np.vstack(self.v), np.vstack(self.f), np.vstack(self.uv)


@dataclass
class MeshPart:
    """One render mesh: a semantic class, a material name and a colour tint."""

    name: str
    cls: int
    material: str
    rgba: tuple[float, float, float, float]
    verts: np.ndarray
    faces: np.ndarray
    uv: np.ndarray


def sample_surface(verts: np.ndarray, faces: np.ndarray, spacing: float,
                   rng: np.random.Generator) -> np.ndarray:
    """Points spread over a triangle mesh, about one per ``spacing``**2 of area."""
    if len(faces) == 0:
        return np.zeros((0, 3))
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    lam = area / spacing ** 2
    n = np.floor(lam).astype(np.int64)
    n += rng.random(len(n)) < (lam - n)  # stochastic rounding keeps the density right
    idx = np.repeat(np.arange(len(faces)), n)
    if not len(idx):
        return np.zeros((0, 3))
    r1, r2 = rng.random(len(idx)), rng.random(len(idx))
    s = np.sqrt(r1)
    w0, w1, w2 = 1.0 - s, s * (1.0 - r2), s * r2
    return a[idx] * w0[:, None] + b[idx] * w1[:, None] + c[idx] * w2[:, None]


__all__ = ["SEM_CLASSES", "SEM_COLORS", "SKY", "GROUND", "TRUNK", "BRANCH", "FOLIAGE",
           "UNDERGROWTH", "STRUCTURE", "ROCK", "Solids", "MeshBuilder", "MeshPart",
           "sample_surface"]
