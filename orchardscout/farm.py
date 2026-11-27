"""The farm world: a working orchard with detailed trees, ground cover, clutter and structures.

Built on top of the classic layout of the same seed (same rows, same trunk positions), from
its own random streams, like the realistic world. It adds:

* **ground** (:class:`~orchardscout.terrain.FarmTerrain`): gentle relief sampled every 10 cm,
  row berms, wheel ruts in the alleys, sometimes a drainage ditch; soil strips with ragged
  edges under the rows; a gravel track along one or two headlands;
* **trees** (:mod:`orchardscout.treegen`): trunks with root flare and taper, scaffold and
  secondary branches, crowns of many lumpy leaf clusters with gaps; a crown form per
  planting block (central leader, globe, open vase), a season per orchard (summer, autumn,
  bare winter trees), fruit, and low branches drooping into the flight band; size classes
  (small / medium / large by trunk diameter) mixed as in the realistic world;
* **undergrowth and clutter**: bushes in the tree lines, alleys and headlands, weed clumps,
  grass tufts, rocks, pruning debris;
* **structures**: a boundary on 1-3 sides (dry-stone wall, wooden fence, wire fence or
  hedge), a shed with a water tank, fruit bins, a parked tractor, trellis posts with
  wires on some orchards, drip lines;
* a ring of low hills on the horizon.

:func:`make_farm` draws the per-orchard and per-tree parameters into ``layout.farm`` (plain
JSON). :func:`build_scene` turns them into solids (collisions, evaluation) and render meshes
(:mod:`orchardscout.scene`); it is deterministic, so a saved layout rebuilds the same scene.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .scene import (
    BRANCH,
    FOLIAGE,
    GROUND,
    ROCK,
    STRUCTURE,
    TRUNK,
    UNDERGROWTH,
    MeshBuilder,
    MeshPart,
    Solids,
)
from .terrain import FarmTerrain
from .treegen import FORMS, SEASONS, TreeParams, build_tree

CLASS_RANGES = {  # per size class: trunk radius, crown radius, canopy base (m)
    0: {"trunk_radius": (0.040, 0.0675), "crown_radius": (0.8, 1.1), "canopy_base": (1.60, 1.85)},
    1: {"trunk_radius": (0.0725, 0.1175), "crown_radius": (1.1, 1.5),
        "canopy_base": (1.70, 2.05)},
    2: {"trunk_radius": (0.1225, 0.180), "crown_radius": (1.4, 2.0), "canopy_base": (1.85, 2.3)},
}


@dataclass
class FarmConfig:
    """Ranges and probabilities of the farm world (drawn per orchard)."""

    terrain_relief: tuple[float, float] = (0.05, 0.3)  # m peak to peak, long waves
    terrain_slope_deg: tuple[float, float] = (0.0, 1.5)
    ditch_prob: float = 0.4
    form_weights: tuple[float, float, float] = (0.45, 0.35, 0.2)  # leader, globe, vase
    season_weights: tuple[float, float, float] = (0.6, 0.25, 0.15)  # summer, autumn, bare
    fruit_prob: float = 0.5  # orchards with fruit on the trees (not in winter)
    second_block_prob: float = 0.35
    replant_prob: float = 0.08
    old_tree_prob: float = 0.04
    low_branch_prob: float = 0.10
    bush_in_row_prob: float = 0.10
    bushes_per_100m_alley: tuple[float, float] = (1.0, 4.0)
    bush_at_row_end_prob: float = 0.15
    weeds_per_100m2: float = 1.0
    tufts_per_100m2: float = 3.0
    rocks_per_100m2_headland: float = 0.12
    debris_per_100m2: float = 0.15
    boundary_sides: tuple[int, int] = (1, 3)
    boundary_types: tuple[float, float, float, float] = (0.3, 0.3, 0.2, 0.2)
    # stone wall, wooden fence, wire fence, hedge
    boundary_gap: tuple[float, float] = (6.0, 10.0)  # m from the outer trees
    shed_prob: float = 0.6
    bins_prob: float = 0.5
    tractor_prob: float = 0.3
    trellis_prob: float = 0.2
    drip_prob: float = 0.5
    track_prob: float = 0.6


@dataclass
class FarmScene:
    solids: Solids
    parts: list[MeshPart] = field(default_factory=list)
    lowest_foliage: np.ndarray = field(default_factory=lambda: np.zeros(0))  # per tree, AGL
    tree_top: np.ndarray = field(default_factory=lambda: np.zeros(0))  # per tree, AGL
    objects: list[dict] = field(default_factory=list)  # structures etc., for the record


# ------------------------------------------------------------------- parameters
def make_farm(lay, cfg: FarmConfig | None = None) -> None:
    """Draw terrain, tree classes and per-tree parameters into the layout (in place)."""
    cfg = cfg or FarmConfig()
    rng = np.random.default_rng([lay.seed, 9091])
    xmin, ymin, xmax, ymax = lay.bbox()
    terrain = FarmTerrain.random_farm(rng, (xmin, ymin, xmax, ymax), lay.row_y,
                                      relief=cfg.terrain_relief,
                                      slope_deg=cfg.terrain_slope_deg,
                                      ditch_prob=cfg.ditch_prob)
    lay.terrain = terrain.to_dict()
    lay._terrain = terrain
    xy = lay.trunks[:, :2]
    lay.ground_z = terrain.height(xy[:, 0], xy[:, 1])

    # size classes: a main planting, maybe a second block, replants and old survivors
    main = int(rng.integers(3))
    row_cls = np.full(lay.n_rows, main)
    forms = np.full(lay.n_rows, int(rng.choice(3, p=cfg.form_weights)))
    if lay.n_rows >= 3 and rng.random() < cfg.second_block_prob:
        split = int(rng.integers(1, lay.n_rows))
        row_cls[split:] = (main + int(rng.integers(1, 3))) % 3
        forms[split:] = int(rng.choice(3, p=cfg.form_weights))
    cls = row_cls[lay.row_index].copy()
    u = rng.random(len(cls))
    cls[u < cfg.replant_prob] = 0
    cls[(u >= cfg.replant_prob) & (u < cfg.replant_prob + cfg.old_tree_prob)] = 2
    lay.tree_class = cls.astype(np.int64)
    season = SEASONS[int(rng.choice(3, p=cfg.season_weights))]
    fruit_on = season != "bare" and rng.random() < cfg.fruit_prob

    crown_cap = 0.48 * lay.row_spacing
    n = lay.n_trees
    base = np.zeros(n)
    crown = np.zeros(n)
    low = np.zeros(n, bool)
    low_dir = np.zeros(n)
    fruit = np.zeros(n, np.int64)
    for k in range(n):
        spec = CLASS_RANGES[int(cls[k])]
        lay.trunks[k, 2] = rng.uniform(*spec["trunk_radius"])
        base[k] = rng.uniform(*spec["canopy_base"])
        crown[k] = min(rng.uniform(*spec["crown_radius"]), crown_cap)
        low[k] = rng.random() < cfg.low_branch_prob
        a = np.pi / 2 * rng.choice([-1.0, 1.0]) + rng.normal(0.0, 0.5)  # into an alley
        if rng.random() < 0.2:
            a = rng.choice([0.0, np.pi]) + rng.normal(0.0, 0.3)  # along the row
        low_dir[k] = a
        fruit[k] = int(rng.integers(10, 40)) if fruit_on else 0
        lay.trunks[k, 3] = base[k] + 0.25
    lay.canopies = np.column_stack([np.arange(n), xy, base + 0.75 * crown, crown, crown,
                                    0.75 * crown]).astype(np.float64)
    lay.farm = {
        "season": season,
        "form": [FORMS[f] for f in forms[lay.row_index]],
        "canopy_base": base.round(4).tolist(),
        "crown_r": crown.round(4).tolist(),
        "low_branch": low.tolist(),
        "low_dir": low_dir.round(4).tolist(),
        "fruit": fruit.tolist(),
        "config": asdict(cfg),
    }


# ------------------------------------------------------------------- scene
class _Builder:
    """Collects solids and mesh parts with running object ids."""

    def __init__(self) -> None:
        self.solids = Solids()
        self.parts: list[MeshPart] = []
        self.next_obj = 100000  # tree objects use their tree index
        self.objects: list[dict] = []
        self.footprints: list[tuple[float, float, float]] = []  # x, y, radius

    def obj(self) -> int:
        self.next_obj += 1
        return self.next_obj

    def part(self, name: str, cls: int, material: str, rgba, mb: MeshBuilder) -> None:
        if mb:
            v, f, uv = mb.arrays()
            self.parts.append(MeshPart(name, cls, material, tuple(float(c) for c in rgba),
                                       v, f, uv))

    def free(self, x: float, y: float, r: float) -> bool:
        return all(np.hypot(x - px, y - py) > r + pr for px, py, pr in self.footprints)


def build_scene(lay) -> FarmScene:
    """Solids and render meshes for a farm layout (deterministic from the layout)."""
    f = lay.farm
    cfg = FarmConfig(**{k: tuple(v) if isinstance(v, list) else v
                        for k, v in f["config"].items()})
    H = lay.ground.height
    b = _Builder()
    xy = lay.trunks[:, :2]
    for x, y in xy:
        b.footprints.append((float(x), float(y), 0.4))  # keep clutter off the trunks
    lowest, top = _trees(lay, b)
    _undergrowth(lay, cfg, b, H)
    _structures(lay, cfg, b, H)
    _ground_cover(lay, cfg, b, H)
    _horizon(lay, b)
    b.solids.finalize()
    return FarmScene(b.solids, b.parts, lowest, top, b.objects)


def _trees(lay, b: _Builder) -> tuple[np.ndarray, np.ndarray]:
    f = lay.farm
    season = f["season"]
    leaf_mat = "leaves_autumn" if season == "autumn" else "leaves"
    n = lay.n_trees
    lowest, top = np.zeros(n), np.zeros(n)
    for k in range(n):
        x, y, r, _ = lay.trunks[k]
        g = float(lay.ground_z[k])
        p = TreeParams(x=float(x), y=float(y), ground=g, trunk_r=float(r),
                       canopy_base=f["canopy_base"][k], crown_r=f["crown_r"][k],
                       form=f["form"][k], season=season, low_branch=f["low_branch"][k],
                       fruit=int(f["fruit"][k]), low_branch_dir=f["low_dir"][k])
        rng = np.random.default_rng([lay.seed, 5150, k])
        t = build_tree(p, rng)
        lowest[k] = t.lowest_foliage - g
        top[k] = t.top - g
        # --- solids: trunk and branch segments, leaf clusters
        for tube, cls in [(t.trunk, TRUNK)] + [(bb, BRANCH) for bb in t.branches
                                               if bb.radii[0] > 0.012]:
            for i in range(len(tube.pts) - 1):
                b.solids.add_capsule(tube.pts[i], tube.pts[i + 1], tube.radii[i],
                                     tube.radii[i + 1], cls, k)
        if t.low_branch is not None:
            lb = t.low_branch
            for i in range(len(lb.pts) - 1):
                b.solids.add_capsule(lb.pts[i], lb.pts[i + 1], lb.radii[i], lb.radii[i + 1],
                                     BRANCH, k)
        for e in np.vstack([t.blobs, t.low_blobs]):
            b.solids.add_ellipsoid(e[:3], e[3:6], FOLIAGE, k)
        # --- meshes
        tint = rng.uniform(0.85, 1.0)
        mt = MeshBuilder()
        mt.tube(t.trunk.pts, t.trunk.radii, sides=14, cap_end=False)
        b.part(f"trunk_{k}", TRUNK, "bark", (tint, tint * rng.uniform(0.95, 1), tint *
                                             rng.uniform(0.9, 1), 1), mt)
        mbr = MeshBuilder()
        for bb in t.branches + ([t.low_branch] if t.low_branch is not None else []):
            mbr.tube(bb.pts, bb.radii, sides=7 if bb.radii[0] > 0.012 else 4)
        b.part(f"branch_{k}", BRANCH, "bark", (tint, tint, tint, 1), mbr)
        mf = MeshBuilder()
        for e in np.vstack([t.blobs, t.low_blobs]):
            mf.ellipsoid(e[:3], e[3:6], rng, jitter=0.2, subdiv=1)
        lt = (rng.uniform(0.8, 1.0), rng.uniform(0.85, 1.0), rng.uniform(0.75, 0.95), 1)
        b.part(f"foliage_{k}", FOLIAGE, leaf_mat, lt, mf)
        if len(t.fruit):
            mfr = MeshBuilder()
            for fx, fy, fz, fr in t.fruit:
                mfr.ellipsoid((fx, fy, fz), (fr, fr, fr), subdiv=1)
            col = [(0.75, 0.08, 0.06, 1), (0.85, 0.7, 0.1, 1), (0.45, 0.65, 0.1, 1)][
                (lay.seed + int(lay.row_index[k] // 4)) % 3]
            b.part(f"fruit_{k}", FOLIAGE, "flat", col, mfr)
    return lowest, top


def _chunk_key(x: float, y: float, size: float = 25.0) -> tuple[int, int]:
    return int(np.floor(x / size)), int(np.floor(y / size))


def _undergrowth(lay, cfg: FarmConfig, b: _Builder, H) -> None:
    rng = np.random.default_rng([lay.seed, 6262])
    xmin, ymin, xmax, ymax = lay.bbox()
    xy = lay.trunks[:, :2]
    # ---- bushes in the tree lines, the alleys and the headlands (0.4-1.3 m tall)
    centres = []
    order = np.lexsort((xy[:, 0], lay.row_index))
    for a, c in zip(order[:-1], order[1:], strict=True):
        if lay.row_index[a] != lay.row_index[c] or rng.random() >= cfg.bush_in_row_prob:
            continue
        m = 0.5 * (xy[a] + xy[c]) + rng.normal(0.0, 0.2, 2)
        centres.append((m[0], m[1], rng.uniform(0.25, 0.5), rng.uniform(0.4, 1.2)))
    for i in range(lay.n_rows - 1):
        yc = 0.5 * (lay.row_y[i] + lay.row_y[i + 1])
        nb = rng.poisson(rng.uniform(*cfg.bushes_per_100m_alley) * (xmax - xmin) / 100.0)
        for _ in range(nb):
            off = rng.uniform(-0.5, 0.5) * max(lay.row_spacing - 1.2, 0.5)
            centres.append((rng.uniform(xmin, xmax), yc + off, rng.uniform(0.2, 0.45),
                            rng.uniform(0.5, 1.3)))
    for y_row in lay.row_y:
        for end, sgn in ((xmin, -1.0), (xmax, 1.0)):
            if rng.random() < cfg.bush_at_row_end_prob:
                centres.append((end + sgn * rng.uniform(1.5, 5.0), y_row + rng.normal(0, 0.5),
                                rng.uniform(0.3, 0.6), rng.uniform(0.5, 1.3)))
    for x, y, rb, hb in centres:
        if (np.hypot(xy[:, 0] - x, xy[:, 1] - y) - lay.trunks[:, 2] - rb).min() < 0.1:
            continue
        if not b.free(x, y, rb):
            continue
        b.footprints.append((x, y, rb))
        o = b.obj()
        g = float(H(x, y))
        rz = 0.5 * hb
        mb = MeshBuilder()
        lobes = [((x, y, g + 0.9 * rz), (rb, rb * rng.uniform(0.85, 1.15), rz))]
        for _ in range(int(rng.integers(2, 6))):
            a = rng.uniform(0, 2 * np.pi)
            r2 = rb * rng.uniform(0.45, 0.8)
            rz2 = min(0.9 * r2, rz)
            lobes.append(((x + 0.55 * rb * np.cos(a), y + 0.55 * rb * np.sin(a),
                           g + 0.9 * rz2 + rng.uniform(0, 0.3) * rz), (r2, r2, rz2)))
        for c, r in lobes:
            b.solids.add_ellipsoid(c, r, UNDERGROWTH, o)
            mb.ellipsoid(c, r, rng, jitter=0.25, subdiv=2)
        tint = (rng.uniform(0.55, 0.85), rng.uniform(0.7, 0.95), rng.uniform(0.45, 0.7), 1)
        b.part(f"bush_{o}", UNDERGROWTH, "leaves", tint, mb)
        b.objects.append({"kind": "bush", "x": round(x, 2), "y": round(y, 2),
                          "height": round(hb, 2)})

    # ---- clutter merged into 25 m chunks: weed clumps, tufts, rocks, pruning debris
    area_box = (xmin - 12.0, ymin - 12.0, xmax + 12.0, ymax + 12.0)
    area = (area_box[2] - area_box[0]) * (area_box[3] - area_box[1])
    weeds: dict = {}
    for _ in range(int(rng.poisson(cfg.weeds_per_100m2 * area / 100.0))):
        x, y = rng.uniform(area_box[0], area_box[2]), rng.uniform(area_box[1], area_box[3])
        if not b.free(x, y, 0.3):
            continue
        g = float(H(x, y))
        mb = weeds.setdefault(_chunk_key(x, y), MeshBuilder())
        o = b.obj()
        for _ in range(int(rng.integers(8, 20))):  # leaning blades and stems
            p0 = np.array([x + rng.normal(0, 0.1), y + rng.normal(0, 0.1), g - 0.02])
            h = rng.uniform(0.3, 0.75)
            tilt, az = np.deg2rad(rng.uniform(0.0, 30.0)), rng.uniform(0, 2 * np.pi)
            d = np.array([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), np.cos(tilt)])
            p1 = p0 + 0.55 * h * d
            p2 = p1 + 0.45 * h * (d + np.array([0.15 * np.cos(az), 0.15 * np.sin(az), -0.2]))
            r = rng.uniform(0.008, 0.018)
            mb.tube(np.array([p0, p1, p2]), np.array([r, 0.7 * r, 0.2 * r]), sides=4)
            b.solids.add_capsule(p0, p1, r, 0.7 * r, UNDERGROWTH, o)
            b.solids.add_capsule(p1, p2, 0.7 * r, 0.2 * r, UNDERGROWTH, o)
    for key, mb in weeds.items():
        b.part(f"weeds_{key[0]}_{key[1]}", UNDERGROWTH, "grass", (0.75, 0.85, 0.45, 1), mb)
    tufts: dict = {}
    for _ in range(int(rng.poisson(cfg.tufts_per_100m2 * area / 100.0))):
        x, y = rng.uniform(area_box[0], area_box[2]), rng.uniform(area_box[1], area_box[3])
        r, h = rng.uniform(0.1, 0.25), rng.uniform(0.15, 0.35)
        mb = tufts.setdefault(_chunk_key(x, y), MeshBuilder())
        mb.ellipsoid((x, y, float(H(x, y)) + 0.3 * h), (r, r, 0.5 * h), rng, jitter=0.3)
    for key, mb in tufts.items():
        t = rng.uniform(0.7, 1.0)
        b.part(f"tufts_{key[0]}_{key[1]}", UNDERGROWTH, "grass", (t, t, 0.8 * t, 1), mb)
    rocks: dict = {}
    head = (xmax - xmin + 24.0) * (ymax - ymin + 24.0) - (xmax - xmin) * (ymax - ymin)
    for _ in range(int(rng.poisson(cfg.rocks_per_100m2_headland * head / 100.0))):
        x, y = rng.uniform(area_box[0], area_box[2]), rng.uniform(area_box[1], area_box[3])
        if xmin - 1.5 < x < xmax + 1.5 and ymin - 1.5 < y < ymax + 1.5:
            continue  # rocks were cleared from the planted area
        r = rng.uniform(0.15, 0.5)
        if not b.free(x, y, r):
            continue
        b.footprints.append((x, y, r))
        rz = r * rng.uniform(0.5, 0.8)
        c = (x, y, float(H(x, y)) + 0.25 * rz)
        rr = (r, r * rng.uniform(0.7, 1.0), rz)
        mb = rocks.setdefault(_chunk_key(x, y), MeshBuilder())
        mb.ellipsoid(c, rr, rng, jitter=0.3, subdiv=2)
        b.solids.add_ellipsoid(c, rr, ROCK, b.obj())
    for key, mb in rocks.items():
        b.part(f"rocks_{key[0]}_{key[1]}", ROCK, "stone", (0.9, 0.9, 0.88, 1), mb)
    debris: dict = {}
    for _ in range(int(rng.poisson(cfg.debris_per_100m2 * area / 100.0))):
        x, y = rng.uniform(area_box[0], area_box[2]), rng.uniform(area_box[1], area_box[3])
        a = rng.uniform(0, 2 * np.pi)
        length = rng.uniform(0.4, 1.4)
        d = np.array([np.cos(a), np.sin(a)]) * length
        p0 = np.array([x, y, float(H(x, y)) + 0.03])
        p1 = np.array([x + d[0], y + d[1], float(H(x + d[0], y + d[1])) + 0.02])
        mb = debris.setdefault(_chunk_key(x, y), MeshBuilder())
        mb.tube(np.array([p0, 0.5 * (p0 + p1) + [0, 0, 0.03], p1]),
                np.array([0.03, 0.022, 0.012]) * rng.uniform(0.6, 1.2), sides=5)
    for key, mb in debris.items():
        b.part(f"debris_{key[0]}_{key[1]}", BRANCH, "bark", (0.8, 0.75, 0.7, 1), mb)


def _rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _add_box(b: _Builder, mb: MeshBuilder, c, half, R, cls: int, o: int) -> None:
    b.solids.add_box(c, half, R, cls, o)
    mb.box(c, half, R)


def _structures(lay, cfg: FarmConfig, b: _Builder, H) -> None:
    rng = np.random.default_rng([lay.seed, 7373])
    xmin, ymin, xmax, ymax = lay.bbox()

    # ---- trellis posts and wires along the rows (some orchards)
    if rng.random() < cfg.trellis_prob:
        post_mat = ("wood", (0.75, 0.8, 0.7, 1)) if rng.random() < 0.6 else \
            ("flat", (0.62, 0.62, 0.6, 1))
        spacing = rng.uniform(8.0, 12.0)
        wire_h = (0.6, 1.2, 1.8)
        for i, yr in enumerate(lay.row_y):
            in_row = lay.trunks[lay.row_index == i]
            if not len(in_row):
                continue
            xs_t = np.sort(in_row[:, 0])
            px = list(np.arange(xs_t[0] - 0.8, xs_t[-1] + 0.81, spacing)) + [xs_t[-1] + 0.8]
            posts = []
            for x in px:  # move each post off the nearest trunk, to the middle of a gap
                j = np.searchsorted(xs_t, x)
                if 0 < j < len(xs_t) and min(x - xs_t[j - 1], xs_t[j] - x) < 0.4:
                    x = 0.5 * (xs_t[j - 1] + xs_t[j])
                posts.append((float(x), float(yr)))
            mp, mw = MeshBuilder(), MeshBuilder()
            o = b.obj()
            tops = []
            for x, y in posts:
                g = float(H(x, y))
                r = rng.uniform(0.04, 0.05)
                p0, p1 = np.array([x, y, g - 0.4]), np.array([x, y, g + 2.3])
                mp.tube(np.array([p0, p1]), np.array([r, r]), sides=8)
                b.solids.add_capsule(p0, p1, r, r, STRUCTURE, o)
                tops.append(g)
            for (x0, y0), (x1, y1), g0, g1 in zip(posts[:-1], posts[1:], tops[:-1], tops[1:],
                                                   strict=True):
                for h in wire_h:
                    a, c = np.array([x0, y0, g0 + h]), np.array([x1, y1, g1 + h])
                    mid = 0.5 * (a + c) - [0, 0, 0.01 * np.hypot(x1 - x0, y1 - y0) / 10]
                    mw.tube(np.array([a, mid, c]), np.full(3, 0.0015), sides=4,
                            cap_end=False)
                    b.solids.add_capsule(a, mid, 0.0015, 0.0015, STRUCTURE, o)
                    b.solids.add_capsule(mid, c, 0.0015, 0.0015, STRUCTURE, o)
            b.part(f"posts_{i}", STRUCTURE, post_mat[0], post_mat[1], mp)
            b.part(f"wires_{i}", STRUCTURE, "flat", (0.35, 0.35, 0.36, 1), mw)
        b.objects.append({"kind": "trellis", "post_spacing": round(spacing, 2),
                          "wire_heights": list(wire_h)})

    # ---- drip lines on the berms
    if rng.random() < cfg.drip_prob:
        mb = MeshBuilder()
        for yr in lay.row_y:
            xs = np.arange(xmin - 0.6, xmax + 0.6, 1.0)
            ys = np.full(len(xs), yr + 0.15)
            pts = np.column_stack([xs, ys, H(xs, ys) + 0.02])
            mb.tube(pts, np.full(len(xs), 0.008), sides=5, cap_end=False)
        b.part("drip", STRUCTURE, "flat", (0.06, 0.06, 0.06, 1), mb)

    # ---- a shed with a water tank near one corner
    corners = [(xmin, ymin, -1, -1), (xmax, ymin, 1, -1), (xmin, ymax, -1, 1),
               (xmax, ymax, 1, 1)]
    if rng.random() < cfg.shed_prob:
        ex, ey, sx, sy = corners[int(rng.integers(4))]
        w, d, h = rng.uniform(5.0, 7.0), rng.uniform(3.5, 5.0), rng.uniform(2.4, 3.0)
        x = ex + sx * (rng.uniform(4.0, 7.0) + w / 2)
        y = ey + sy * (rng.uniform(1.0, 4.0) + d / 2)
        if b.free(x, y, 0.5 * np.hypot(w, d)):
            yaw = rng.normal(0.0, 0.05)
            R = _rot_z(yaw)
            g = float(H(x, y))
            o = b.obj()
            mb, mr, md = MeshBuilder(), MeshBuilder(), MeshBuilder()
            _add_box(b, mb, (x, y, g - 0.3 + (h + 0.3) / 2), (w / 2, d / 2, (h + 0.3) / 2),
                     R, STRUCTURE, o)
            pitch = np.deg2rad(rng.uniform(12.0, 22.0))
            rh = 0.5 * d / np.cos(pitch) + 0.3
            for s in (-1.0, 1.0):  # two roof planes over the long side
                rc = np.array([0.0, s * 0.25 * d, 0.0])
                Rr = R @ np.array([[1, 0, 0], [0, np.cos(pitch), s * np.sin(pitch)],
                                   [0, -s * np.sin(pitch), np.cos(pitch)]])  # slopes down
                c = np.array([x, y, g + h + 0.25 * d * np.tan(pitch)]) + R @ rc
                _add_box(b, mr, c, (w / 2 + 0.3, rh / 2, 0.03), Rr, STRUCTURE, o)
            door = R @ np.array([0.0, -sy * (d / 2 + 0.01), 0.0])
            md.box((x + door[0], y + door[1], g + 1.0), (0.6, 0.02, 1.0), R)
            wall_mat = "metal" if rng.random() < 0.6 else "wood"
            b.part(f"shed_{o}", STRUCTURE, wall_mat, (0.95, 0.95, 0.95, 1), mb)
            b.part(f"roof_{o}", STRUCTURE, "metal",
                   [(0.55, 0.2, 0.15, 1), (0.4, 0.42, 0.45, 1)][int(rng.integers(2))], mr)
            b.part(f"door_{o}", STRUCTURE, "flat", (0.25, 0.22, 0.2, 1), md)
            b.footprints.append((x, y, 0.5 * np.hypot(w, d)))
            b.objects.append({"kind": "shed", "x": round(x, 2), "y": round(y, 2),
                              "size": [round(w, 2), round(d, 2), round(h, 2)]})
            # water tank beside the shed
            tr = rng.uniform(0.8, 1.2)
            tx = x + sx * (w / 2 + tr + 0.6)
            if b.free(tx, y, tr):
                th = rng.uniform(2.0, 2.8)
                gt = float(H(tx, y))
                mt = MeshBuilder()
                p0, p1 = np.array([tx, y, gt - 0.1]), np.array([tx, y, gt + th])
                mt.tube(np.array([p0, p1]), np.array([tr, tr]), sides=24)
                ot = b.obj()
                b.solids.add_capsule(p0 + [0, 0, tr], p1 - [0, 0, tr], tr, tr, STRUCTURE, ot)
                b.solids.add_box((tx, y, gt + th / 2), (0.7 * tr, 0.7 * tr, th / 2), None,
                                 STRUCTURE, ot)
                b.part(f"tank_{ot}", STRUCTURE, "metal", (0.55, 0.7, 0.6, 1), mt)
                b.footprints.append((tx, y, tr))
                b.objects.append({"kind": "tank", "x": round(tx, 2), "y": round(y, 2)})

    # ---- stacks of fruit bins at row ends
    if rng.random() < cfg.bins_prob:
        mb = MeshBuilder()
        o = b.obj()
        for _ in range(int(rng.integers(1, 4))):
            yr = float(rng.choice(lay.row_y)) + rng.uniform(-0.5, 0.5) * lay.row_spacing
            side = rng.choice([-1.0, 1.0])
            x = (xmax if side > 0 else xmin) + side * rng.uniform(2.5, 4.5)
            if not b.free(x, yr, 1.0):
                continue
            yaw = rng.uniform(-0.3, 0.3)
            g = float(H(x, yr))
            for level in range(int(rng.integers(1, 4))):
                _add_box(b, mb, (x, yr, g + 0.38 + 0.76 * level), (0.6, 0.5, 0.375),
                         _rot_z(yaw), STRUCTURE, o)
            b.footprints.append((x, yr, 0.8))
        b.part(f"bins_{o}", STRUCTURE, "wood" if rng.random() < 0.5 else "flat",
               (0.8, 0.7, 0.55, 1) if rng.random() < 0.5 else (0.2, 0.35, 0.6, 1), mb)

    # ---- a parked tractor in a headland
    if rng.random() < cfg.tractor_prob:
        side = rng.choice([-1.0, 1.0])
        x = (xmax if side > 0 else xmin) + side * rng.uniform(3.5, 6.0)
        y = rng.uniform(ymin, ymax)
        if b.free(x, y, 2.2):
            yaw = np.pi / 2 + rng.normal(0.0, 0.3)
            R = _rot_z(yaw)
            g = float(H(x, y))
            o = b.obj()
            mb, mw = MeshBuilder(), MeshBuilder()

            def at(dx: float, dy: float, dz: float) -> np.ndarray:
                return np.array([x, y, g]) + R @ np.array([dx, dy, dz])

            _add_box(b, mb, at(0.2, 0, 1.0), (1.3, 0.55, 0.45), R, STRUCTURE, o)  # body
            _add_box(b, mb, at(-0.6, 0, 2.0), (0.6, 0.6, 0.6), R, STRUCTURE, o)  # cab
            for dx, rw, wy in ((-0.7, 0.7, 0.85), (1.1, 0.45, 0.75)):
                for sgn in (-1.0, 1.0):
                    a, c = at(dx, sgn * (wy - 0.18), rw), at(dx, sgn * (wy + 0.18), rw)
                    mw.tube(np.array([a, c]), np.array([rw, rw]), sides=16)
                    b.solids.add_capsule(a, c, rw, rw, STRUCTURE, o)
            col = [(0.7, 0.1, 0.08, 1), (0.15, 0.45, 0.15, 1), (0.15, 0.3, 0.6, 1)][
                int(rng.integers(3))]
            b.part(f"tractor_{o}", STRUCTURE, "flat", col, mb)
            b.part(f"wheels_{o}", STRUCTURE, "flat", (0.08, 0.08, 0.08, 1), mw)
            b.footprints.append((x, y, 2.2))
            b.objects.append({"kind": "tractor", "x": round(x, 2), "y": round(y, 2)})

    # ---- boundary on 1-3 sides: stone wall, wooden fence, wire fence or hedge
    n_sides = int(rng.integers(cfg.boundary_sides[0], cfg.boundary_sides[1] + 1))
    for side in rng.permutation(4)[:n_sides]:
        kind = ("stone_wall", "wood_fence", "wire_fence", "hedge")[
            int(rng.choice(4, p=cfg.boundary_types))]
        gap = rng.uniform(*cfg.boundary_gap)
        if side < 2:  # a line x = const, running along y
            x0 = xmin - gap if side == 0 else xmax + gap
            a, c = np.array([x0, ymin - gap]), np.array([x0, ymax + gap])
        else:
            y0 = ymin - gap if side == 2 else ymax + gap
            a, c = np.array([xmin - gap, y0]), np.array([xmax + gap, y0])
        _boundary(b, rng, H, kind, a, c)


def _boundary(b: _Builder, rng: np.random.Generator, H, kind: str, a: np.ndarray,
              c: np.ndarray) -> None:
    length = float(np.linalg.norm(c - a))
    u = (c - a) / length
    yaw = float(np.arctan2(u[1], u[0]))
    R = _rot_z(yaw)
    gate = rng.uniform(0.2, 0.8) * length  # a 4 m gate gap somewhere along the line
    o = b.obj()
    mb = MeshBuilder()
    mw = MeshBuilder()
    if kind == "stone_wall":
        seg = 1.2
        th = rng.uniform(0.45, 0.6)
        hb = rng.uniform(0.9, 1.4)
        for s in np.arange(0.0, length, seg):
            if abs(s + seg / 2 - gate) < 2.0:
                continue
            p = a + u * (s + seg / 2)
            if not b.free(p[0], p[1], 0.5):
                continue
            g = float(H(*p))
            h = hb + rng.normal(0.0, 0.07)
            Rk = R @ _rot_z(rng.normal(0.0, 0.03))
            _add_box(b, mb, (p[0], p[1], g - 0.2 + (h + 0.2) / 2),
                     (seg / 2 + 0.02, th / 2, (h + 0.2) / 2), Rk, STRUCTURE, o)
        b.part(f"wall_{o}", STRUCTURE, "stone", (0.95, 0.93, 0.9, 1), mb)
    elif kind == "wood_fence":
        step = 2.4
        rails = (0.45, 0.85, 1.2)[: int(rng.integers(2, 4))]
        ss = np.arange(0.0, length + 0.01, step)
        for s0, s1 in zip(ss[:-1], ss[1:], strict=True):
            if abs(0.5 * (s0 + s1) - gate) < 2.0:
                continue
            p0, p1 = a + u * s0, a + u * s1
            if not (b.free(p0[0], p0[1], 0.3) and b.free(p1[0], p1[1], 0.3)):
                continue
            g0, g1 = float(H(*p0)), float(H(*p1))
            _add_box(b, mb, (p0[0], p0[1], g0 + 0.5), (0.06, 0.06, 0.8), R, STRUCTURE, o)
            for h in rails:
                m = 0.5 * (p0 + p1)
                _add_box(b, mb, (m[0], m[1], 0.5 * (g0 + g1) + h), (step / 2, 0.02, 0.06),
                         R, STRUCTURE, o)
        b.part(f"fence_{o}", STRUCTURE, "wood", (0.9, 0.85, 0.8, 1), mb)
    elif kind == "wire_fence":
        step = 3.0
        ss = np.arange(0.0, length + 0.01, step)
        posts = [(a + u * s) for s in ss if abs(s - gate) > 2.0]
        tops = []
        for p in posts:
            g = float(H(*p))
            p0, p1 = np.array([p[0], p[1], g - 0.3]), np.array([p[0], p[1], g + 1.5])
            mb.tube(np.array([p0, p1]), np.array([0.045, 0.04]), sides=8)
            b.solids.add_capsule(p0, p1, 0.045, 0.04, STRUCTURE, o)
            tops.append(g)
        for i in range(len(posts) - 1):
            if np.linalg.norm(posts[i + 1] - posts[i]) > step + 0.1:
                continue  # the gate
            for h in (0.3, 0.6, 0.9, 1.2):
                p0 = np.array([*posts[i], tops[i] + h])
                p1 = np.array([*posts[i + 1], tops[i + 1] + h])
                mw.tube(np.array([p0, p1]), np.full(2, 0.002), sides=4, cap_end=False)
                b.solids.add_capsule(p0, p1, 0.002, 0.002, STRUCTURE, o)
        b.part(f"fenceposts_{o}", STRUCTURE, "wood", (0.8, 0.75, 0.7, 1), mb)
        b.part(f"fencewire_{o}", STRUCTURE, "flat", (0.4, 0.4, 0.42, 1), mw)
    else:  # hedge
        hh = rng.uniform(1.6, 2.4)
        for s in np.arange(0.0, length, 0.7):
            if abs(s - gate) < 2.0:
                continue
            p = a + u * s + rng.normal(0.0, 0.1, 2)
            if not b.free(p[0], p[1], 0.6):
                continue
            g = float(H(*p))
            r = rng.uniform(0.55, 0.85)
            rz = 0.5 * hh * rng.uniform(0.85, 1.1)
            cc = (p[0], p[1], g + 0.95 * rz)
            mb.ellipsoid(cc, (r, r, rz), rng, jitter=0.25, subdiv=2)
            b.solids.add_ellipsoid(cc, (r, r, rz), UNDERGROWTH, o)
        b.part(f"hedge_{o}", UNDERGROWTH, "hedge", (1, 1, 1, 1), mb)
    b.objects.append({"kind": kind, "from": [round(float(v), 2) for v in a],
                      "to": [round(float(v), 2) for v in c]})


def _drape(H, xs: np.ndarray, y_lo: np.ndarray, y_hi: np.ndarray, n_across: int,
           lift: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A thin sheet over the terrain between y_lo(x) and y_hi(x)."""
    t = np.linspace(0.0, 1.0, n_across)
    X = np.repeat(xs[:, None], n_across, axis=1)
    Y = y_lo[:, None] + t[None, :] * (y_hi - y_lo)[:, None]
    Z = H(X, Y) + lift
    v = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    nx = len(xs)
    i = np.arange(nx - 1)[:, None] * n_across + np.arange(n_across - 1)[None, :]
    i = i.ravel()
    f = np.vstack([np.column_stack([i, i + n_across, i + n_across + 1]),
                   np.column_stack([i, i + n_across + 1, i + 1])])
    uv = v[:, :2] * 0.5
    return v, f, uv


def _smooth_noise(rng: np.random.Generator, n: int, corr: int) -> np.ndarray:
    w = rng.normal(0.0, 1.0, n + 4 * corr)
    k = np.exp(-0.5 * (np.arange(-2 * corr, 2 * corr + 1) / max(corr, 1)) ** 2)
    s = np.convolve(w, k / np.sqrt((k ** 2).sum()), mode="same")[2 * corr: 2 * corr + n]
    return s


def _ground_cover(lay, cfg: FarmConfig, b: _Builder, H) -> None:
    rng = np.random.default_rng([lay.seed, 8484])
    xmin, ymin, xmax, ymax = lay.bbox()
    # soil strips under the rows, with ragged edges
    for i, yr in enumerate(lay.row_y):
        xs = np.arange(xmin - 1.2, xmax + 1.2, 0.1)
        w = rng.uniform(0.45, 0.7)
        lo = yr - w * (1.0 + 0.12 * _smooth_noise(rng, len(xs), 15))
        hi = yr + w * (1.0 + 0.12 * _smooth_noise(rng, len(xs), 15))
        v, f, uv = _drape(H, xs, lo, hi, 9, 0.012)
        tint = rng.uniform(0.85, 1.0)
        b.parts.append(MeshPart(f"strip_{i}", GROUND, "soil_mesh", (tint, tint, tint, 1),
                                v, f, uv))
    # a gravel track along one or two headlands
    if rng.random() < cfg.track_prob:
        for side in rng.permutation(2)[: int(rng.integers(1, 3))]:
            wd = rng.uniform(2.5, 3.5)
            off = rng.uniform(3.0, 4.5)
            xs = np.arange(xmin - 8.0, xmax + 8.0, 0.2)
            yc = (ymin - off - wd / 2) if side == 0 else (ymax + off + wd / 2)
            wob = 0.15 * _smooth_noise(rng, len(xs), 30)
            v, f, uv = _drape(H, xs, yc - wd / 2 + wob, yc + wd / 2 + wob, 7, 0.01)
            b.parts.append(MeshPart(f"track_{side}", GROUND, "gravel", (1, 1, 1, 1), v, f,
                                    uv))
            b.objects.append({"kind": "track", "y": round(float(yc), 2),
                              "width": round(wd, 2)})


def _horizon(lay, b: _Builder) -> None:
    """A ring of low wooded hills ~180 m out, so the horizon is not a flat green line."""
    rng = np.random.default_rng([lay.seed, 9595])
    xmin, ymin, xmax, ymax = lay.bbox()
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    R = 0.5 * max(xmax - xmin, ymax - ymin) + rng.uniform(150.0, 190.0)
    n = 360
    th = np.linspace(0.0, 2.0 * np.pi, n + 1)
    h = 12.0 + 9.0 * _smooth_noise(rng, n + 1, 12) + 5.0 * _smooth_noise(rng, n + 1, 3)
    h = np.maximum(h, 3.0)
    x, y = cx + R * np.cos(th), cy + R * np.sin(th)
    g = lay.ground.plane(x, y)
    bot = np.column_stack([x, y, g - 3.0])
    top = np.column_stack([x, y, g + h])
    v = np.vstack([bot, top])
    i = np.arange(n)
    f = np.vstack([np.column_stack([i, i + n + 2, i + 1]),
                   np.column_stack([i, i + n + 1, i + n + 2])])  # facing the centre
    uv = np.column_stack([np.concatenate([th, th]) * R * 0.05,
                          np.concatenate([np.zeros(n + 1), h * 0.05])])
    b.parts.append(MeshPart("horizon", GROUND, "hedge", (0.55, 0.65, 0.6, 1), v, f, uv))


__all__ = ["FarmConfig", "FarmScene", "CLASS_RANGES", "make_farm", "build_scene"]
