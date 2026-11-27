"""Procedural orchard: a randomised layout (the ground truth) and the MuJoCo geometry for it.

Each episode draws a new orchard: number of rows, row length, row spacing, tree spacing,
trunk and canopy sizes, missing trees and position jitter are all random. The agent is
never told any of these; the layout is used only to build the scene and to score the
agent afterwards.

Trees are modelled for under-canopy flight (nut / olive style): a bare trunk up to a
canopy base of ~1.6-2.3 m, then a crown made of a few overlapping ellipsoids. A strip of
bare soil runs under each row, as in a managed orchard.

Two worlds share the same trunk positions for a given seed:

* ``classic``: flat ground, one tree size per orchard, nothing but trees (the world of the
  README results).
* ``farm``: the most detailed world (:mod:`orchardscout.farm`): procedural trees with
  branches and leaf clusters, crown forms and seasons, gentle terrain with berms and ruts,
  bushes, rocks, walls, fences, hedges, a shed, bins, a tractor, trellis wires.
* ``realistic``: drawn from a second random stream on top of the classic layout. Uneven
  ground (:mod:`orchardscout.terrain`); trees of three size classes (small / medium /
  large, defined by trunk diameter, see ``TREE_CLASSES``), mixed as in a real orchard (a
  main planting, sometimes a second block planted in another year, young replants and old
  survivors); bushes in the tree lines, alleys and headlands; low grass tufts; and low
  branches that hang from the trees into the flight band, with leaf clusters along them.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import textures
from .terrain import Terrain
from .trees import CLASS_DIAMETER_BOUNDS, CLASS_NAMES, classify_diameter

SIZE_PRESETS: dict[str, dict[str, tuple]] = {
    "small": {"n_rows": (4, 6), "row_length": (20.0, 35.0)},
    "medium": {"n_rows": (8, 12), "row_length": (40.0, 70.0)},
    "large": {"n_rows": (14, 20), "row_length": (80.0, 120.0)},
    "any": {"n_rows": (4, 20), "row_length": (20.0, 120.0)},
}

# Tree size classes (defined by trunk diameter in :mod:`orchardscout.trees`). Within a
# class, trunk radius, crown radius and canopy base (m) are drawn from these ranges. Trees
# of one planting year have similar sizes; small gaps around the class boundaries keep the
# labels well defined.
TREE_CLASSES: dict[str, dict[str, tuple[float, float]]] = {
    "small": {"trunk_radius": (0.040, 0.0675), "crown_radius": (0.7, 1.0),
              "canopy_base": (1.60, 1.85)},
    "medium": {"trunk_radius": (0.0725, 0.1175), "crown_radius": (1.0, 1.4),
               "canopy_base": (1.75, 2.10)},
    "large": {"trunk_radius": (0.1225, 0.180), "crown_radius": (1.3, 1.9),
              "canopy_base": (1.90, 2.35)},
}
assert list(TREE_CLASSES) == CLASS_NAMES
assert all(2 * TREE_CLASSES[n]["trunk_radius"][0] > b
           for n, b in zip(CLASS_NAMES[1:], CLASS_DIAMETER_BOUNDS, strict=True))
__all__ = ["CLASS_DIAMETER_BOUNDS", "CLASS_NAMES", "TREE_CLASSES", "classify_diameter",
           "OrchardConfig", "OrchardLayout", "generate_layout", "sample_start_pose",
           "world_elements", "SIZE_PRESETS", "CLEAR_SKY", "WORLDS"]


WORLDS = ("classic", "realistic", "farm")


@dataclass
class OrchardConfig:
    """Ranges that orchard parameters are drawn from (uniformly, per episode)."""

    n_rows: tuple[int, int] = (4, 20)
    row_length: tuple[float, float] = (20.0, 120.0)  # m, planted length of each row
    row_spacing: tuple[float, float] = (3.0, 6.0)  # m between row centre lines
    tree_spacing: tuple[float, float] = (1.5, 4.0)  # m between trees in a row
    max_tree_to_row_ratio: float = 0.8  # tree spacing <= 0.8 x row spacing
    trunk_radius: tuple[float, float] = (0.07, 0.15)  # m
    canopy_base: tuple[float, float] = (1.7, 2.3)  # m, height of the lowest leaves
    missing_prob: float = 0.05  # chance that a planting position is empty
    jitter: float = 0.12  # m, std of tree position noise
    field_margin: float = 300.0  # m of open field around the orchard
    # ---- realistic world only (see the module docstring)
    world: str = "classic"  # or "realistic"
    terrain_relief: tuple[float, float] = (0.2, 1.0)  # m peak to peak
    terrain_slope_deg: tuple[float, float] = (0.0, 3.0)
    second_block_prob: float = 0.35  # rows from a random index on are of another class
    replant_prob: float = 0.08  # a young (small) tree in place of a dead one
    old_tree_prob: float = 0.04  # an old (large) survivor
    bush_in_row_prob: float = 0.12  # per gap between neighbouring trees of a row
    bushes_per_100m_alley: tuple[float, float] = (2.0, 6.0)
    bush_at_row_end_prob: float = 0.15  # per row end, in the headland
    tufts_per_100m2: float = 4.0  # low grass tufts (0.15-0.35 m): not obstacles
    branch_prob: float = 0.10  # per tree: a low branch hanging into the flight band

    @classmethod
    def preset(cls, size: str = "any", world: str = "classic", **overrides) -> OrchardConfig:
        if size not in SIZE_PRESETS:
            raise ValueError(f"unknown size {size!r}; choose from {sorted(SIZE_PRESETS)}")
        if world not in WORLDS:
            raise ValueError(f"unknown world {world!r}; choose from {WORLDS}")
        return cls(**{**SIZE_PRESETS[size], "world": world, **overrides})


@dataclass
class OrchardLayout:
    """Ground-truth description of one generated orchard."""

    seed: int
    n_rows: int
    row_length: float
    row_spacing: float
    tree_spacing: float
    canopy_base: float
    field_margin: float
    row_y: np.ndarray  # (n_rows,) nominal y of each row centre line
    trunks: np.ndarray  # (N, 4): x, y, radius, top z (above the ground at the tree)
    canopies: np.ndarray  # (M, 7): tree index, cx, cy, cz, rx, ry, rz (z above the ground)
    row_index: np.ndarray  # (N,) row of each tree
    config: dict = field(default_factory=dict)
    # ---- realistic world (empty or zero in the classic orchard); z below is absolute
    tree_class: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))  # (N,)
    ground_z: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (N,) ground at tree
    bushes: np.ndarray = field(default_factory=lambda: np.zeros((0, 7)))
    # (B, 7): bush index, cx, cy, cz, rx, ry, rz (several ellipsoids per bush)
    tufts: np.ndarray = field(default_factory=lambda: np.zeros((0, 5)))  # x, y, z, r, rz
    branches: np.ndarray = field(default_factory=lambda: np.zeros((0, 8)))
    # (K, 8): tree index, x0, y0, z0, x1, y1, z1, radius (a capsule from trunk to tip)
    branch_leaves: np.ndarray = field(default_factory=lambda: np.zeros((0, 6)))
    # (L, 6): branch index, x, y, z, r, rz (ellipsoid leaf clusters along a branch)
    terrain: dict = field(default_factory=dict)  # Terrain.to_dict(); empty = flat
    farm: dict = field(default_factory=dict)  # farm world: per-tree parameters (farm.py)

    def __post_init__(self) -> None:
        n = len(self.trunks)
        if len(self.ground_z) != n:
            self.ground_z = np.zeros(n)
        if len(self.tree_class) != n:  # classic orchard: classes from the trunk diameter
            self.tree_class = (classify_diameter(2.0 * self.trunks[:, 2]).astype(np.int64)
                               if n else np.zeros(0, np.int64))
        self._terrain = Terrain.from_dict(self.terrain)
        self._scene = None

    @property
    def ground(self) -> Terrain:
        return self._terrain

    @property
    def scene(self):
        """Farm world only: solids and render meshes (:class:`orchardscout.farm.FarmScene`),
        built on first use."""
        if self.world != "farm":
            return None
        if self._scene is None:
            from .farm import build_scene

            self._scene = build_scene(self)
        return self._scene

    @property
    def world(self) -> str:
        return self.config.get("world", "classic")

    @property
    def n_trees(self) -> int:
        return len(self.trunks)

    def bbox(self) -> tuple[float, float, float, float]:
        """Bounding box of the trunk centres: (xmin, ymin, xmax, ymax)."""
        xy = self.trunks[:, :2]
        return (*xy.min(axis=0).tolist(), *xy.max(axis=0).tolist())

    def min_canopy_z(self) -> float:
        """Lowest point of any canopy ellipsoid above its tree's ground (the ceiling for
        under-canopy flight)."""
        if self.world == "farm":
            return float(np.min(self.farm["canopy_base"])) - 0.05
        return float((self.canopies[:, 3] - self.canopies[:, 6]).min())

    def clearance(self, x: float, y: float) -> float:
        """Horizontal distance from (x, y) to the nearest obstacle at flight height: trunk
        surfaces, bushes taller than 0.7 m and low branches with their leaves. In the farm
        world: the distance to any solid from the point 1 m above the ground."""
        if self.world == "farm":
            p = np.array([x, y, float(self.ground.height(x, y)) + 1.0])
            return self.scene.solids.clearance(p)
        out = float((np.hypot(self.trunks[:, 0] - x, self.trunks[:, 1] - y)
                     - self.trunks[:, 2]).min())
        b = self.bushes
        if len(b):
            tall = b[:, 3] + b[:, 6] - self.ground.height(b[:, 1], b[:, 2]) > 0.7
            if tall.any():
                b = b[tall]
                out = min(out, float((np.hypot(b[:, 1] - x, b[:, 2] - y)
                                      - np.maximum(b[:, 4], b[:, 5])).min()))
        if len(self.branches):
            p = np.array([x, y])
            a, c = self.branches[:, 1:3], self.branches[:, 4:6]
            ab = c - a
            t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
            d = np.linalg.norm(a + t[:, None] * ab - p, axis=1) - self.branches[:, 7]
            out = min(out, float(d.min()))
        lv = self.branch_leaves
        if len(lv):
            out = min(out, float((np.hypot(lv[:, 1] - x, lv[:, 2] - y) - lv[:, 4]).min()))
        return out

    def ground_truth(self) -> dict:
        """The numbers the agent has to recover, for evaluation only."""
        xmin, ymin, xmax, ymax = self.bbox()
        rows_present = np.unique(self.row_index)
        return {
            "n_rows": int(len(rows_present)),
            "n_trees": self.n_trees,
            "row_spacing_m": round(self.row_spacing, 3),
            "tree_spacing_m": round(self.tree_spacing, 3),
            "length_m": round(xmax - xmin, 3),  # along the rows, end trunk to end trunk
            # across the rows, between the outermost row centre lines (as planted)
            "width_m": round(float(np.ptp(self.row_y[rows_present])), 3),
            "width_trunks_m": round(ymax - ymin, 3),  # trunk-centre extent, incl. jitter
            "area_m2": round((xmax - xmin) * float(np.ptp(self.row_y[rows_present])), 2),
            "bbox_xyxy": [round(v, 3) for v in (xmin, ymin, xmax, ymax)],
            "canopy_base_m": round(self.canopy_base, 3),
            "min_canopy_z_m": round(self.min_canopy_z(), 3),
            "world": self.world,
            "tree_classes": {name: int(np.sum(self.tree_class == i))
                             for i, name in enumerate(CLASS_NAMES)},
            "n_bushes": (sum(o["kind"] == "bush" for o in self.scene.objects)
                         if self.world == "farm" else
                         int(len(np.unique(self.bushes[:, 0]))) if len(self.bushes) else 0),
            "n_branches": int(len(self.branches)),
            "terrain_range_m": round(self._terrain_range(), 3),
            **({"season": self.farm["season"],
                "forms": sorted(set(self.farm["form"]))} if self.world == "farm" else {}),
        }

    def _terrain_range(self) -> float:
        if self.ground.is_flat:
            return 0.0
        xmin, ymin, xmax, ymax = self.bbox()
        xs, ys = np.meshgrid(np.linspace(xmin, xmax, 60), np.linspace(ymin, ymax, 60))
        return float(np.ptp(self.ground.height(xs, ys)))

    def to_dict(self) -> dict:
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, np.ndarray):
                d[k] = v.tolist()
        d["ground_truth"] = self.ground_truth()
        return d

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))

    @classmethod
    def load_json(cls, path: str | Path) -> OrchardLayout:
        d = json.loads(Path(path).read_text())
        d.pop("ground_truth", None)
        for k in ("row_y", "trunks", "canopies", "row_index", "tree_class", "ground_z",
                  "bushes", "tufts", "branches", "branch_leaves"):
            if k in d:
                d[k] = np.asarray(d[k])
        return cls(**d)


def generate_layout(
    seed: int, size: str = "any", config: OrchardConfig | None = None,
    world: str = "classic",
) -> OrchardLayout:
    """Draw a random orchard. The same ``seed`` and config always give the same orchard.

    ``world`` is used only when ``config`` is not given.
    """
    cfg = config or OrchardConfig.preset(size, world=world)
    rng = np.random.default_rng(seed)

    n_rows = int(rng.integers(cfg.n_rows[0], cfg.n_rows[1] + 1))
    row_length = float(rng.uniform(*cfg.row_length))
    row_spacing = float(rng.uniform(*cfg.row_spacing))
    # In a planted orchard trees within a row are closer than the rows are apart.
    tree_hi = min(cfg.tree_spacing[1], cfg.max_tree_to_row_ratio * row_spacing)
    tree_spacing = float(rng.uniform(cfg.tree_spacing[0], max(tree_hi, cfg.tree_spacing[0])))
    trunk_r_mean = float(rng.uniform(*cfg.trunk_radius))
    base_mean = float(rng.uniform(*cfg.canopy_base))
    crown_r_mean = float(np.clip(rng.uniform(0.32, 0.42) * row_spacing, 0.9, 2.2))

    n_per_row = int(np.floor(row_length / tree_spacing)) + 1
    row_y = (np.arange(n_rows) - (n_rows - 1) / 2.0) * row_spacing
    x0 = -(n_per_row - 1) * tree_spacing / 2.0

    trunks, canopies, row_index = [], [], []
    for i, y_row in enumerate(row_y):
        for j in range(n_per_row):
            if rng.random() < cfg.missing_prob:
                continue
            x = x0 + j * tree_spacing + rng.normal(0.0, cfg.jitter)
            y = y_row + rng.normal(0.0, cfg.jitter)
            radius = trunk_r_mean * rng.uniform(0.85, 1.15)
            base = max(base_mean + rng.uniform(-0.1, 0.1), cfg.canopy_base[0] - 0.1)
            rx = crown_r_mean * rng.uniform(0.85, 1.15)
            ry = rx * rng.uniform(0.9, 1.1)
            rz = rx * rng.uniform(0.7, 0.9)
            k = len(trunks)
            canopies.append([k, x, y, base + rz, rx, ry, rz])
            for _ in range(2):  # two smaller lobes make the crown look less like a ball
                a = rng.uniform(0.0, 2.0 * np.pi)
                d = rng.uniform(0.3, 0.6) * rx
                r2 = rx * rng.uniform(0.5, 0.75)
                rz2 = 0.8 * r2
                cz = base + rz2 + rng.uniform(0.2, 0.7) * rz
                canopies.append([k, x + d * np.cos(a), y + d * np.sin(a), cz, r2, r2, rz2])
            trunks.append([x, y, radius, base + rz])
            row_index.append(i)

    layout = OrchardLayout(
        seed=seed,
        n_rows=n_rows,
        row_length=row_length,
        row_spacing=row_spacing,
        tree_spacing=tree_spacing,
        canopy_base=base_mean,
        field_margin=cfg.field_margin,
        row_y=row_y,
        trunks=np.asarray(trunks, dtype=np.float64),
        canopies=np.asarray(canopies, dtype=np.float64),
        row_index=np.asarray(row_index, dtype=np.int64),
        config=asdict(cfg),
    )
    if cfg.world == "realistic":
        _make_realistic(layout, cfg, np.random.default_rng([seed, 7177]))
    elif cfg.world == "farm":
        from .farm import make_farm

        make_farm(layout)
    return layout


def _crowns(rng: np.random.Generator, k: int, x: float, y: float, base: float,
            rx: float) -> list[list[float]]:
    """A main crown ellipsoid plus two smaller lobes (z above the ground at the tree)."""
    ry = rx * rng.uniform(0.9, 1.1)
    rz = rx * rng.uniform(0.7, 0.9)
    out = [[k, x, y, base + rz, rx, ry, rz]]
    for _ in range(2):
        a = rng.uniform(0.0, 2.0 * np.pi)
        d = rng.uniform(0.3, 0.6) * rx
        r2 = rx * rng.uniform(0.5, 0.75)
        rz2 = 0.8 * r2
        cz = base + rz2 + rng.uniform(0.2, 0.7) * rz
        out.append([k, x + d * np.cos(a), y + d * np.sin(a), cz, r2, r2, rz2])
    return out


def _make_realistic(lay: OrchardLayout, cfg: OrchardConfig, rng: np.random.Generator) -> None:
    """Add terrain, tree classes, low branches, bushes and tufts to a classic layout."""
    xmin, ymin, xmax, ymax = lay.bbox()
    terrain = Terrain.random(rng, (xmin, ymin, xmax, ymax), relief=cfg.terrain_relief,
                             slope_deg=cfg.terrain_slope_deg)
    lay.terrain = terrain.to_dict()
    lay._terrain = terrain
    xy = lay.trunks[:, :2]
    lay.ground_z = terrain.height(xy[:, 0], xy[:, 1])

    # ---- tree classes: a main planting, maybe a second block, replants, old survivors
    main = int(rng.integers(3))
    row_cls = np.full(lay.n_rows, main)
    if lay.n_rows >= 3 and rng.random() < cfg.second_block_prob:
        split = int(rng.integers(1, lay.n_rows))
        row_cls[split:] = (main + int(rng.integers(1, 3))) % 3
    cls = row_cls[lay.row_index].copy()
    u = rng.random(len(cls))
    cls[u < cfg.replant_prob] = 0
    cls[(u >= cfg.replant_prob) & (u < cfg.replant_prob + cfg.old_tree_prob)] = 2
    lay.tree_class = cls.astype(np.int64)
    crown_cap = 0.48 * lay.row_spacing
    canopies, bases = [], np.zeros(lay.n_trees)
    for k, (x, y, _, _) in enumerate(lay.trunks):
        spec = TREE_CLASSES[CLASS_NAMES[cls[k]]]
        r = rng.uniform(*spec["trunk_radius"])
        bases[k] = rng.uniform(*spec["canopy_base"])
        rx = min(rng.uniform(*spec["crown_radius"]), crown_cap)
        cr = _crowns(rng, k, x, y, bases[k], rx)
        canopies.extend(cr)
        lay.trunks[k, 2] = r
        lay.trunks[k, 3] = cr[0][3]  # the trunk reaches the crown centre
    lay.canopies = np.asarray(canopies, dtype=np.float64)

    # ---- low branches: leave a trunk below the canopy and droop into the flight band
    branches, leaves = [], []
    for k, (x, y, r, _) in enumerate(lay.trunks):
        if rng.random() >= cfg.branch_prob:
            continue
        a = np.pi / 2 * rng.choice([-1.0, 1.0]) + rng.normal(0.0, 0.5)  # into an alley
        if rng.random() < 0.2:
            a = rng.choice([0.0, np.pi]) + rng.normal(0.0, 0.3)  # along the row
        length = rng.uniform(0.7, 1.6)
        g = lay.ground_z[k]
        p0 = np.array([x + r * np.cos(a), y + r * np.sin(a),
                       g + rng.uniform(1.35, max(bases[k] - 0.05, 1.4))])
        tip = np.array([x + (r + length) * np.cos(a), y + (r + length) * np.sin(a)])
        p1 = np.array([*tip, float(terrain.height(*tip)) + rng.uniform(0.85, 1.30)])
        j = len(branches)
        branches.append([k, *p0, *p1, rng.uniform(0.02, 0.035)])
        for t in rng.uniform(0.45, 1.0, size=int(rng.integers(2, 5))):
            c = p0 + t * (p1 - p0)
            lr = rng.uniform(0.12, 0.25)
            leaves.append([j, c[0] + rng.normal(0, 0.05), c[1] + rng.normal(0, 0.05),
                           c[2] + rng.uniform(-0.05, 0.1), lr, 0.7 * lr])
    lay.branches = np.asarray(branches, dtype=np.float64).reshape(-1, 8)
    lay.branch_leaves = np.asarray(leaves, dtype=np.float64).reshape(-1, 6)

    # ---- bushes (0.4-1.3 m tall) in the tree lines, the alleys and the headlands
    centres = []  # (x, y, radius, height)
    order = np.lexsort((xy[:, 0], lay.row_index))
    for a, b in zip(order[:-1], order[1:], strict=True):
        if lay.row_index[a] != lay.row_index[b] or rng.random() >= cfg.bush_in_row_prob:
            continue
        m = 0.5 * (xy[a] + xy[b]) + rng.normal(0.0, 0.2, 2)
        centres.append((m[0], m[1], rng.uniform(0.25, 0.5), rng.uniform(0.4, 1.2)))
    for i in range(lay.n_rows - 1):
        yc = 0.5 * (lay.row_y[i] + lay.row_y[i + 1])
        n = rng.poisson(rng.uniform(*cfg.bushes_per_100m_alley) * (xmax - xmin) / 100.0)
        for _ in range(n):
            off = rng.uniform(-0.5, 0.5) * max(lay.row_spacing - 1.2, 0.5)
            centres.append((rng.uniform(xmin, xmax), yc + off, rng.uniform(0.2, 0.45),
                            rng.uniform(0.5, 1.3)))
    for y_row in lay.row_y:
        for end, sgn in ((xmin, -1.0), (xmax, 1.0)):
            if rng.random() < cfg.bush_at_row_end_prob:
                centres.append((end + sgn * rng.uniform(1.5, 5.0), y_row + rng.normal(0, 0.5),
                                rng.uniform(0.3, 0.6), rng.uniform(0.5, 1.3)))
    bushes, kept = [], []
    for x, y, rb, hb in centres:
        if (np.hypot(xy[:, 0] - x, xy[:, 1] - y) - lay.trunks[:, 2] - rb).min() < 0.1:
            continue
        if kept and min(np.hypot(px - x, py - y) - pr - rb for px, py, pr in kept) < 0.1:
            continue
        kept.append((x, y, rb))
        g = float(terrain.height(x, y))
        bi, rz = len(kept) - 1, 0.5 * hb
        bushes.append([bi, x, y, g + 0.9 * rz, rb, rb * rng.uniform(0.85, 1.15), rz])
        for _ in range(int(rng.integers(1, 3))):  # lobes
            a = rng.uniform(0, 2 * np.pi)
            r2 = rb * rng.uniform(0.5, 0.8)
            rz2 = min(0.9 * r2, rz)
            bushes.append([bi, x + 0.5 * rb * np.cos(a), y + 0.5 * rb * np.sin(a),
                           g + 0.9 * rz2, r2, r2, rz2])
    lay.bushes = np.asarray(bushes, dtype=np.float64).reshape(-1, 7)

    # ---- grass tufts: visual clutter below the flight band
    area = (xmax - xmin + 16.0) * (ymax - ymin + 16.0)
    n = int(rng.poisson(cfg.tufts_per_100m2 * area / 100.0))
    tx = rng.uniform(xmin - 8.0, xmax + 8.0, n)
    ty = rng.uniform(ymin - 8.0, ymax + 8.0, n)
    tr = rng.uniform(0.1, 0.25, n)
    th = rng.uniform(0.15, 0.35, n)
    lay.tufts = np.column_stack([tx, ty, terrain.height(tx, ty) + 0.3 * th, tr, 0.5 * th])


def sample_start_pose(
    layout: OrchardLayout,
    rng: np.random.Generator,
    mode: str = "alley",
    clearance: float = 0.8,
) -> tuple[float, float, float]:
    """Random collision-free start (x, y, yaw).

    ``alley``: in the middle of a random alley between two rows.
    ``edge``: 2-5 m outside a random side of the orchard.
    The heading is uniform, so the agent cannot assume the rows are aligned with it.
    """
    xmin, ymin, xmax, ymax = layout.bbox()
    for _ in range(1000):
        if mode == "alley":
            i = int(rng.integers(0, layout.n_rows - 1))
            y = 0.5 * (layout.row_y[i] + layout.row_y[i + 1])
            x = rng.uniform(xmin + 1.0, xmax - 1.0)
        elif mode == "edge":
            off = rng.uniform(2.0, 5.0)
            side = int(rng.integers(4))
            if side == 0:
                x, y = xmin - off, rng.uniform(ymin, ymax)
            elif side == 1:
                x, y = xmax + off, rng.uniform(ymin, ymax)
            elif side == 2:
                x, y = rng.uniform(xmin, xmax), ymin - off
            else:
                x, y = rng.uniform(xmin, xmax), ymax + off
        else:
            raise ValueError(f"unknown start mode {mode!r}")
        if layout.clearance(x, y) >= clearance:
            return float(x), float(y), float(rng.uniform(-np.pi, np.pi))
    raise RuntimeError("could not find a collision-free start pose")


def _f(v: float) -> str:
    return f"{v:.4f}".rstrip("0").rstrip(".")


def _strip_mesh(terrain: Terrain, x0: float, x1: float, y: float, half_w: float,
                step: float = 0.5, lift: float = 0.025, thick: float = 0.03) -> str:
    """A soil strip draped over the terrain: a thin closed slab as an inline MJCF mesh."""
    xs = np.linspace(x0, x1, max(2, int(np.ceil((x1 - x0) / step)) + 1))
    n = len(xs)
    top = []
    for yy in (y - half_w, y + half_w):
        z = terrain.height(xs, np.full(n, yy)) + lift
        top.append(np.column_stack([xs, np.full(n, yy), z]))
    top = np.vstack(top)  # 0..n-1 left edge, n..2n-1 right edge
    verts = np.vstack([top, top - [0.0, 0.0, thick]])
    uv = np.vstack([top[:, :2], top[:, :2]]) * 0.5
    f = []
    for i in range(n - 1):
        a, b, c, d = i, i + 1, n + i + 1, n + i  # top quad, counter-clockwise from above
        f += [(a, b, c), (a, c, d)]
        o = 2 * n
        f += [(a + o, c + o, b + o), (a + o, d + o, c + o)]  # bottom
        f += [(a, a + o, b + o), (a, b + o, b)]  # left side
        f += [(d, c, c + o), (d, c + o, d + o)]  # right side
    o = 2 * n
    f += [(0, n, n + o), (0, n + o, o)]  # ends
    f += [(n - 1, n - 1 + o, 2 * n - 1 + o), (n - 1, 2 * n - 1 + o, 2 * n - 1)]
    fmt = lambda a: " ".join(_f(v) for v in np.ravel(a))  # noqa: E731
    return (f'vertex="{fmt(verts)}" texcoord="{fmt(uv)}" '
            f'face="{" ".join(str(i) for t in f for i in t)}"')


CLEAR_SKY = ((0.40, 0.58, 0.84), (0.86, 0.90, 0.96))


def world_elements(
    layout: OrchardLayout, sky: tuple = CLEAR_SKY
) -> tuple[str, str, dict[str, bytes]]:
    """MJCF ``<asset>`` block, worldbody geoms and texture files for an orchard.

    A non-flat terrain adds a height field named ``terrain``; the simulator fills its
    samples after compiling (see :meth:`Terrain.hfield`). ``sky``: zenith and horizon
    colours of the sky gradient.
    """
    if layout.world == "farm":
        return _farm_elements(layout, sky)
    assets = textures.make_textures(layout.seed)
    terrain = layout.ground
    rng = np.random.default_rng(layout.seed + 7919)
    xmin, ymin, xmax, ymax = layout.bbox()
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    gx = 0.5 * (xmax - xmin) + layout.field_margin
    gy = 0.5 * (ymax - ymin) + layout.field_margin

    extra_assets = []
    lines = []
    strip_len = 0.5 * (xmax - xmin) + 1.0
    if terrain.is_flat:
        lines.append(f'    <geom name="ground" type="plane" size="{_f(gx)} {_f(gy)} 10" '
                     f'pos="{_f(cx)} {_f(cy)} 0" material="grass"/>')
    else:
        # outer field: a plane tilted like the hillside; the height field covers the orchard
        n = np.array([-terrain.slope[0], -terrain.slope[1], 1.0])
        n /= np.linalg.norm(n)
        ax = np.cross([0.0, 0.0, 1.0], n)
        ang = float(np.arcsin(min(np.linalg.norm(ax), 1.0)))
        ax = ax / np.linalg.norm(ax) if np.linalg.norm(ax) > 1e-12 else np.array([1.0, 0, 0])
        q = np.concatenate([[np.cos(ang / 2)], np.sin(ang / 2) * ax])
        z0 = float(terrain.plane(cx, cy))
        lines.append(f'    <geom name="ground" type="plane" size="{_f(gx)} {_f(gy)} 10" '
                     f'pos="{_f(cx)} {_f(cy)} {_f(z0)}" '
                     f'quat="{" ".join(_f(v) for v in q)}" material="grass"/>')
        hz, zmin, zmax = terrain.hfield()
        hcx, hcy, hx, hy = terrain.hfield_box()
        extra_assets.append(
            f'    <hfield name="terrain" nrow="{hz.shape[0]}" ncol="{hz.shape[1]}" '
            f'size="{_f(hx)} {_f(hy)} {_f(max(zmax - zmin, 1e-3))} 0.1"/>')
        lines.append(f'    <geom name="terrain" type="hfield" hfield="terrain" '
                     f'pos="{_f(hcx)} {_f(hcy)} {_f(zmin)}" material="grass"/>')

    for i, y in enumerate(layout.row_y):
        half_w = rng.uniform(0.4, 0.7)
        if terrain.is_flat:
            lines.append(
                f'    <geom name="strip{i}" type="plane" size="{_f(strip_len)} {_f(half_w)} 2" '
                f'pos="{_f(cx)} {_f(y)} 0.01" material="soil"/>')
        else:
            mesh = _strip_mesh(terrain, cx - strip_len, cx + strip_len, y, half_w)
            extra_assets.append(f'    <mesh name="strip{i}" {mesh}/>')
            lines.append(f'    <geom name="strip{i}" type="mesh" mesh="strip{i}" '
                         f'material="soil_mesh"/>')
    for k, (x, y, r, top) in enumerate(layout.trunks):
        t = rng.uniform(0.8, 1.0)
        g = layout.ground_z[k]
        base = g - 0.1 if not terrain.is_flat else 0.0  # sink trunks into a slope
        h = top + g - base
        lines.append(
            f'    <geom name="trunk{k}" type="cylinder" size="{_f(r)} {_f(h / 2)}" '
            f'pos="{_f(x)} {_f(y)} {_f(base + h / 2)}" material="bark" '
            f'rgba="{_f(t)} {_f(t * rng.uniform(0.95, 1.0))} {_f(t * rng.uniform(0.9, 1.0))} 1"/>'
        )
    for k, (ti, x, y, z, rx, ry, rz) in enumerate(layout.canopies):
        tint = (rng.uniform(0.8, 1.0), rng.uniform(0.85, 1.0), rng.uniform(0.75, 0.95))
        z = z + layout.ground_z[int(ti)]
        lines.append(
            f'    <geom name="crown{k}" type="ellipsoid" size="{_f(rx)} {_f(ry)} {_f(rz)}" '
            f'pos="{_f(x)} {_f(y)} {_f(z)}" material="leaves" '
            f'rgba="{_f(tint[0])} {_f(tint[1])} {_f(tint[2])} 1"/>'
        )
    # realistic-world clutter (none in the classic orchard)
    for k, (bi, x, y, z, rx, ry, rz) in enumerate(layout.bushes):
        tint = (rng.uniform(0.6, 0.85), rng.uniform(0.7, 0.95), rng.uniform(0.5, 0.75))
        lines.append(
            f'    <geom name="bush{int(bi)}_{k}" type="ellipsoid" '
            f'size="{_f(rx)} {_f(ry)} {_f(rz)}" pos="{_f(x)} {_f(y)} {_f(z)}" '
            f'material="leaves" rgba="{_f(tint[0])} {_f(tint[1])} {_f(tint[2])} 1"/>')
    for k, (x, y, z, r, rz) in enumerate(layout.tufts):
        tint = rng.uniform(0.7, 1.0)
        lines.append(
            f'    <geom name="tuft{k}" type="ellipsoid" size="{_f(r)} {_f(r)} {_f(rz)}" '
            f'pos="{_f(x)} {_f(y)} {_f(z)}" material="grass" '
            f'rgba="{_f(tint)} {_f(tint)} {_f(0.8 * tint)} 1"/>')
    for k, (_, x0, y0, z0, x1, y1, z1, r) in enumerate(layout.branches):
        lines.append(
            f'    <geom name="branch{k}" type="capsule" size="{_f(r)}" '
            f'fromto="{_f(x0)} {_f(y0)} {_f(z0)} {_f(x1)} {_f(y1)} {_f(z1)}" material="bark"/>')
    for k, (bi, x, y, z, r, rz) in enumerate(layout.branch_leaves):
        tint = (rng.uniform(0.8, 1.0), rng.uniform(0.85, 1.0), rng.uniform(0.75, 0.95))
        lines.append(
            f'    <geom name="leaves{int(bi)}_{k}" type="ellipsoid" '
            f'size="{_f(r)} {_f(r)} {_f(rz)}" pos="{_f(x)} {_f(y)} {_f(z)}" '
            f'material="leaves" rgba="{_f(tint[0])} {_f(tint[1])} {_f(tint[2])} 1"/>')

    s1, s2 = (" ".join(f"{v:.2f}" for v in c) for c in sky)
    asset_xml = f"""
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="{s1}"
             rgb2="{s2}" width="512" height="3072"/>
    <texture name="grass" type="2d" file="grass.png"/>
    <texture name="soil" type="2d" file="soil.png"/>
    <texture name="bark" type="cube" file="bark.png"/>
    <texture name="leaves" type="cube" file="leaves.png"/>
    <material name="grass" texture="grass" texrepeat="0.25 0.25" texuniform="true"
              specular="0" shininess="0"/>
    <material name="soil" texture="soil" texrepeat="0.5 0.5" texuniform="true"
              specular="0" shininess="0"/>
    <material name="soil_mesh" texture="soil" texrepeat="1 1" specular="0" shininess="0"/>
    <material name="bark" texture="bark" texrepeat="2 2" texuniform="true"
              specular="0.05" shininess="0.1"/>
    <material name="leaves" texture="leaves" texrepeat="1 1" texuniform="true"
              specular="0.1" shininess="0.2"/>
""" + "\n".join(extra_assets) + """
  </asset>"""
    return asset_xml, "\n".join(lines), assets


def _farm_elements(layout: OrchardLayout, sky: tuple) -> tuple[str, str, dict[str, bytes]]:
    """Assets, ground and height field of the farm world. The meshes of trees, clutter and
    structures (``layout.scene.parts``) are added by the simulator through ``MjSpec``."""
    assets = {**textures.make_textures(layout.seed), **textures.make_farm_textures(layout.seed)}
    terrain = layout.ground
    xmin, ymin, xmax, ymax = layout.bbox()
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    gx = 0.5 * (xmax - xmin) + layout.field_margin
    gy = 0.5 * (ymax - ymin) + layout.field_margin
    n = np.array([-terrain.slope[0], -terrain.slope[1], 1.0])
    n /= np.linalg.norm(n)
    ax = np.cross([0.0, 0.0, 1.0], n)
    ang = float(np.arcsin(min(np.linalg.norm(ax), 1.0)))
    ax = ax / np.linalg.norm(ax) if np.linalg.norm(ax) > 1e-12 else np.array([1.0, 0, 0])
    q = np.concatenate([[np.cos(ang / 2)], np.sin(ang / 2) * ax])
    z0 = float(terrain.plane(cx, cy))
    hz, zmin, zmax = terrain.hfield()
    hcx, hcy, hx, hy = terrain.hfield_box()
    world = "\n".join([
        f'    <geom name="ground" type="plane" size="{_f(gx)} {_f(gy)} 10" '
        f'pos="{_f(cx)} {_f(cy)} {_f(z0)}" quat="{" ".join(_f(v) for v in q)}" '
        f'material="grass"/>',
        f'    <geom name="terrain" type="hfield" hfield="terrain" '
        f'pos="{_f(hcx)} {_f(hcy)} {_f(zmin)}" material="grass"/>'])
    s1, s2 = (" ".join(f"{v:.2f}" for v in c) for c in sky)
    tex = {"bark": "bark", "leaves": "leaves", "leaves_autumn": "leaves_autumn",
           "hedge": "hedge", "stone": "stone", "wood": "wood", "metal": "metal",
           "gravel": "gravel", "soil_mesh": "soil"}
    rep = {"bark": 2.0, "leaves": 1.5, "leaves_autumn": 1.5, "hedge": 1.0, "stone": 0.7,
           "wood": 1.0, "metal": 0.5, "gravel": 0.5, "soil_mesh": 2.0}
    spec = {"leaves": (0.08, 0.2), "leaves_autumn": (0.08, 0.2), "metal": (0.25, 0.4)}
    mats = []
    for name, t in tex.items():
        sp, sh = spec.get(name, (0.02, 0.05))
        mats.append(f'    <material name="{name}" texture="f_{t}" texrepeat="{rep[name]} '
                    f'{rep[name]}" specular="{sp}" shininess="{sh}"/>')
    tex_xml = "\n".join(f'    <texture name="f_{t}" type="2d" file="{f}.png"/>'
                        for t, f in sorted({(t, t) for t in tex.values()}))
    asset_xml = f"""
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="{s1}"
             rgb2="{s2}" width="512" height="3072"/>
    <texture name="grass" type="2d" file="grass2.png"/>
{tex_xml}
    <material name="grass" texture="grass" texrepeat="0.35 0.35" texuniform="true"
              specular="0" shininess="0"/>
    <material name="flat" specular="0.05" shininess="0.1"/>
""" + "\n".join(mats) + f"""
    <hfield name="terrain" nrow="{hz.shape[0]}" ncol="{hz.shape[1]}"
            size="{_f(hx)} {_f(hy)} {_f(max(zmax - zmin, 1e-3))} 0.1"/>
  </asset>"""
    return asset_xml, world, assets
