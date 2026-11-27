"""Procedural fruit trees for the farm world: trunk, scaffold branches, leaf clusters, fruit.

A tree is built from a few parameters (:class:`TreeParams`) and a random stream:

* **trunk**: a slightly leaning, bending tube with a root flare at the base, tapering
  upwards; its radius at 0.8 m above the ground is the tree's nominal trunk radius (the
  ground-truth diameter for the size classes);
* **scaffold branches** (3-6) leaving the trunk at the canopy base, each with 2-3
  secondary branches; bare winter trees also get twigs;
* **leaf clusters**: many small, lumpy ellipsoids filling a crown envelope with gaps;
* optional **fruit** and an optional **low branch** drooping into the flight band.

Forms (the crown envelope and branch angles):

* ``leader``: central leader / spindle, conical crown (apple, pear);
* ``globe``: round crown on 3-5 scaffolds (citrus, olive, walnut);
* ``vase``: open centre, 3-4 scaffolds leaning out, hollow middle (peach, cherry, plum).

Seasons: ``summer`` (full green crown), ``autumn`` (thinner, yellow to orange), ``bare``
(winter: branches and twigs only).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FORMS = ("leader", "globe", "vase")
SEASONS = ("summer", "autumn", "bare")
MEASURE_HEIGHT = 0.8  # m above the ground where the nominal trunk radius applies


@dataclass
class TreeParams:
    x: float
    y: float
    ground: float  # ground height at the tree (absolute z)
    trunk_r: float  # m, at MEASURE_HEIGHT
    canopy_base: float  # m above the ground: scaffolds start here; lowest regular foliage
    crown_r: float  # m, horizontal crown radius
    form: str = "globe"
    season: str = "summer"
    crown_h: float | None = None  # m; default from the form
    low_branch: bool = False
    fruit: int = 0
    low_branch_dir: float | None = None  # azimuth (rad) of the low branch


@dataclass
class Tube:
    pts: np.ndarray  # (k, 3)
    radii: np.ndarray  # (k,)


@dataclass
class TreeGeometry:
    trunk: Tube
    branches: list[Tube] = field(default_factory=list)  # scaffolds, secondaries, twigs
    low_branch: Tube | None = None
    blobs: np.ndarray = field(default_factory=lambda: np.zeros((0, 6)))  # crown clusters
    low_blobs: np.ndarray = field(default_factory=lambda: np.zeros((0, 6)))  # on low branch
    fruit: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))  # x y z r
    top: float = 0.0  # absolute z of the crown top
    lowest_foliage: float = 0.0  # absolute z of the lowest regular foliage / branch


def trunk_radius_at(p: TreeParams, h: np.ndarray) -> np.ndarray:
    """Trunk radius at height h above the ground: root flare, then a gentle taper."""
    h = np.asarray(h, float)
    taper = 1.0 - 0.12 * (h - MEASURE_HEIGHT) / max(p.canopy_base, 0.5)
    return p.trunk_r * (1.0 + 0.35 * np.exp(-np.maximum(h, 0.0) / 0.15)) * taper


def _crown_h(p: TreeParams, rng: np.random.Generator) -> float:
    if p.crown_h is not None:
        return p.crown_h
    lo, hi = {"leader": (1.6, 2.3), "globe": (1.3, 1.7), "vase": (1.1, 1.4)}[p.form]
    return p.crown_r * rng.uniform(lo, hi)


def _inside_envelope(p: TreeParams, pts: np.ndarray, zb: float, ch: float) -> np.ndarray:
    """Points (absolute) inside the crown envelope of the form."""
    dx, dy = pts[:, 0] - p.x, pts[:, 1] - p.y
    rh = np.hypot(dx, dy)
    zr = (pts[:, 2] - zb) / ch  # 0 at the canopy base, 1 at the top
    ok = (zr >= 0.0) & (zr <= 1.0)
    if p.form == "leader":
        return ok & (rh <= p.crown_r * np.clip(1.0 - zr, 0.0, 1.0) ** 0.9 + 0.1)
    e = (rh / p.crown_r) ** 2 + ((zr - 0.5) / 0.5) ** 2
    if p.form == "globe":
        return ok & (e <= 1.0)
    # vase: a bowl - outer ellipsoid shell, hollow inner part that widens upwards
    inner = 0.25 + 0.35 * zr
    return ok & (e <= 1.0) & (rh >= inner * p.crown_r)


def build_tree(p: TreeParams, rng: np.random.Generator) -> TreeGeometry:
    if p.form not in FORMS or p.season not in SEASONS:
        raise ValueError(f"unknown form or season: {p.form}, {p.season}")
    g = p.ground
    ch = _crown_h(p, rng)
    zb = g + p.canopy_base  # absolute z of the canopy base
    lean = rng.normal(0.0, 0.03, 2)  # m of horizontal offset per m of height

    # ---- trunk: from below the ground to the canopy base (leader: to near the top)
    top_h = p.canopy_base + (0.85 * ch if p.form == "leader" else 0.25)
    hs = np.concatenate([[-0.15, 0.0, 0.12, 0.3],
                         np.linspace(0.6, top_h, max(3, int(top_h / 0.45)))])
    bend = np.cumsum(rng.normal(0.0, 0.012, (len(hs), 2)), axis=0)
    xy = np.array([p.x, p.y]) + hs[:, None] * lean + bend - bend[3]
    radii = trunk_radius_at(p, hs)
    if p.form == "leader":  # the leader tapers towards the top of the crown
        above = np.clip((hs - p.canopy_base) / (top_h - p.canopy_base + 1e-9), 0.0, 1.0)
        radii = radii * (1.0 - 0.7 * above)
    trunk = Tube(np.column_stack([xy, g + hs]), radii)

    def trunk_point(h: float) -> np.ndarray:
        return np.array([*np.array([np.interp(h, hs, xy[:, 0]), np.interp(h, hs, xy[:, 1])]),
                         g + h])

    # ---- scaffolds and secondary branches
    branches: list[Tube] = []
    tips: list[tuple[np.ndarray, np.ndarray]] = []  # (start, end) of leafy branch parts
    n_sc = int(rng.integers(3, 5)) if p.form == "vase" else int(rng.integers(3, 7))
    az0 = rng.uniform(0.0, 2.0 * np.pi)
    for i in range(n_sc):
        az = az0 + 2.0 * np.pi * i / n_sc + rng.normal(0.0, 0.3)
        if p.form == "leader":
            rel = i / max(n_sc - 1, 1) * 0.65  # scaffolds spread up the leader
            h0 = p.canopy_base + rel * ch
            elev = np.deg2rad(rng.uniform(10.0, 35.0))
            reach = p.crown_r * (1.0 - 0.85 * rel) * rng.uniform(0.8, 1.0)
        else:
            h0 = p.canopy_base + rng.uniform(-0.02, 0.2)
            elev = np.deg2rad(rng.uniform(30.0, 55.0) if p.form == "globe"
                              else rng.uniform(45.0, 65.0))
            reach = p.crown_r * rng.uniform(0.7, 0.95)
        length = reach / np.cos(elev)
        d0 = np.array([np.cos(az) * np.cos(elev), np.sin(az) * np.cos(elev), np.sin(elev)])
        start = trunk_point(h0)
        up_turn = np.deg2rad(rng.uniform(5.0, 20.0)) * (1 if p.form != "leader" else -0.5)
        pts = [start]
        d = d0.copy()
        for _ in range(4):
            d = d + np.array([0.0, 0.0, np.sin(up_turn)]) + rng.normal(0.0, 0.06, 3)
            d /= np.linalg.norm(d)
            pts.append(pts[-1] + d * length / 4.0)
        pts = np.asarray(pts)
        pts[1:, 2] = np.maximum(pts[1:, 2], zb + 0.02)  # branches stay above the base
        r0 = float(trunk_radius_at(p, h0)) * rng.uniform(0.4, 0.55)
        rr = r0 * np.linspace(1.0, 0.3, len(pts))
        branches.append(Tube(pts, rr))
        tips.append((pts[2], pts[-1]))
        for _ in range(int(rng.integers(2, 4))):  # secondary branches
            t = rng.uniform(0.35, 0.8)
            k = t * (len(pts) - 1)
            j = min(int(k), len(pts) - 2)
            s0 = pts[j] + (k - j) * (pts[j + 1] - pts[j])
            rot = rng.choice([-1.0, 1.0]) * np.deg2rad(rng.uniform(25.0, 50.0))
            ca, sa = np.cos(rot), np.sin(rot)
            dd = np.array([ca * d0[0] - sa * d0[1], sa * d0[0] + ca * d0[1],
                           d0[2] + rng.normal(0.1, 0.15)])
            dd /= np.linalg.norm(dd)
            ls = length * rng.uniform(0.35, 0.6)
            sp = np.array([s0, s0 + dd * ls * 0.5, s0 + dd * ls + rng.normal(0.0, 0.03, 3)])
            sp[1:, 2] = np.maximum(sp[1:, 2], zb + 0.02)
            rs = float(np.interp(t, np.linspace(0, 1, len(rr)), rr)) * 0.55
            branches.append(Tube(sp, rs * np.array([1.0, 0.7, 0.35])))
            tips.append((sp[1], sp[2]))
            if p.season == "bare":  # twigs show in winter
                for _ in range(int(rng.integers(2, 4))):
                    tw = sp[1] + rng.uniform(0.0, 1.0) * (sp[2] - sp[1])
                    dt = dd + rng.normal(0.0, 0.5, 3)
                    dt[2] = abs(dt[2]) + 0.2
                    dt /= np.linalg.norm(dt)
                    branches.append(Tube(np.array([tw, tw + dt * rng.uniform(0.15, 0.35)]),
                                         np.array([0.008, 0.004])))

    # ---- leaf clusters filling the crown envelope (none in winter)
    blobs = np.zeros((0, 6))
    fruit = np.zeros((0, 4))
    density = {"summer": 1.0, "autumn": 0.55, "bare": 0.0}[p.season]
    if density > 0:
        rb_mean = np.clip(0.18 * (p.crown_r / 1.2) ** 0.5, 0.12, 0.3)
        if p.form == "leader":
            vol = np.pi / 3.0 * p.crown_r ** 2 * ch
        else:
            vol = 4.0 / 3.0 * np.pi * p.crown_r ** 2 * ch / 2.0
            if p.form == "vase":
                vol *= 0.7
        n = int(density * 0.5 * vol / (4.0 / 3.0 * np.pi * rb_mean ** 3))
        n = int(np.clip(n, 8, 260))
        cand = []
        for s, e in tips:  # clusters along the leafy outer branch parts ...
            for t in rng.uniform(0.0, 1.0, 3):
                cand.append(s + t * (e - s) + rng.normal(0.0, 0.08, 3))
        m = max(0, 4 * n - len(cand))  # ... and spread through the envelope
        box = np.column_stack([rng.uniform(-p.crown_r, p.crown_r, m) + p.x,
                               rng.uniform(-p.crown_r, p.crown_r, m) + p.y,
                               rng.uniform(zb, zb + ch, m)])
        cand = np.vstack([np.asarray(cand).reshape(-1, 3), box])
        cand = cand[_inside_envelope(p, cand, zb, ch)]
        rng.shuffle(cand)
        cand = cand[:n]
        rb = rb_mean * rng.uniform(0.7, 1.3, len(cand))
        rz = rb * rng.uniform(0.65, 0.85, len(cand))
        cand[:, 2] = np.maximum(cand[:, 2], zb + rz - 0.05)  # nothing hangs below the base
        blobs = np.column_stack([cand, rb, rb * rng.uniform(0.85, 1.15, len(cand)), rz])
        if p.fruit > 0 and len(blobs):
            k = rng.integers(0, len(blobs), p.fruit)
            u = rng.normal(0.0, 1.0, (p.fruit, 3))
            u[:, 2] = -np.abs(u[:, 2]) * 0.6  # mostly on the sides and underneath
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            fr = rng.uniform(0.03, 0.045, p.fruit)
            pos = blobs[k, :3] + u * blobs[k, 3:6] * 0.92
            fruit = np.column_stack([pos, fr])

    # ---- low branch: leaves the trunk below the canopy and droops into the flight band
    low, low_blobs = None, np.zeros((0, 6))
    if p.low_branch:
        a = p.low_branch_dir if p.low_branch_dir is not None else rng.uniform(0, 2 * np.pi)
        length = rng.uniform(0.7, 1.6)
        h0 = rng.uniform(1.35, max(p.canopy_base - 0.05, 1.4))
        s0 = trunk_point(h0)
        tip_z = g + rng.uniform(0.85, 1.30)  # (ground under the tip ~ ground at the tree)
        r_at = float(trunk_radius_at(p, h0))
        d = np.array([np.cos(a), np.sin(a)])
        ts = np.linspace(0.0, 1.0, 5)
        xy_l = s0[:2] + (r_at * 0.5 + ts[:, None] * length) * d
        z_l = s0[2] + (tip_z - s0[2]) * ts ** 1.3  # droops more towards the tip
        low = Tube(np.column_stack([xy_l, z_l]), np.linspace(0.035, 0.015, 5) *
                   rng.uniform(0.8, 1.1))
        if p.season != "bare":
            lb = []
            for t in rng.uniform(0.45, 1.0, int(rng.integers(2, 5))):
                c = np.array([np.interp(t, ts, xy_l[:, 0]), np.interp(t, ts, xy_l[:, 1]),
                              np.interp(t, ts, z_l)])
                lr = rng.uniform(0.12, 0.25)
                lb.append([c[0] + rng.normal(0, 0.05), c[1] + rng.normal(0, 0.05),
                           c[2] + rng.uniform(-0.05, 0.1), lr, lr, 0.7 * lr])
            low_blobs = np.asarray(lb)

    tops = [trunk.pts[:, 2].max()] + [b.pts[:, 2].max() for b in branches]
    if len(blobs):
        tops.append(float((blobs[:, 2] + blobs[:, 5]).max()))
    lows = [b.pts[:, 2].min() - b.radii.max() for b in branches]
    if len(blobs):
        lows.append(float((blobs[:, 2] - blobs[:, 5]).min()))
    return TreeGeometry(trunk=trunk, branches=branches, low_branch=low, blobs=blobs,
                        low_blobs=low_blobs, fruit=fruit, top=float(max(tops)),
                        lowest_foliage=float(min(lows)) if lows else zb)


__all__ = ["FORMS", "SEASONS", "MEASURE_HEIGHT", "TreeParams", "Tube", "TreeGeometry",
           "trunk_radius_at", "build_tree"]
