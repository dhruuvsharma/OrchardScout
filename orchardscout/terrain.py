"""Uneven ground for the realistic orchard: a gentle hillside with rolling relief and bumps.

Height is an analytic function of (x, y), so the simulator can evaluate it exactly anywhere
(altitude hold, collisions, placing trees) and the same function fills the MuJoCo height
field that is rendered:

    z(x, y) = slope . (x - cx, y - cy)  +  w(x, y) * (relief(x, y) + bumps(x, y) + d) - d

* slope: a planar hillside, 0-3 deg in a random direction. The open field outside the
  height field is a plane tilted the same way, so the two meet without a step.
* relief: a few long cosine waves (30-80 m), 0.2-1.0 m peak to peak over the orchard.
* bumps: short waves (2-5 m) a few centimetres high, like tussocks and wheel ruts.
* w: 1 over the orchard and a margin, tapering to 0 at the edge of the height field.
* d: the outer plane sits d below the lowest point of the relief (3 cm lower still), so it
  never shows through the height field; beyond the margin the ground eases down to it.

The flat classic orchard is ``Terrain.flat()`` (z = 0 everywhere). The farm world uses
:class:`FarmTerrain`: gentler (0-1.5 deg, 5-30 cm of relief), sampled every 10 cm, with row
berms, wheel ruts and sometimes a drainage ditch.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

SINK = 0.03  # m the outer plane sits below the height field


@dataclass
class Terrain:
    centre: tuple[float, float] = (0.0, 0.0)
    slope: tuple[float, float] = (0.0, 0.0)  # dz/dx, dz/dy of the hillside
    waves: list = field(default_factory=list)  # [amplitude, kx, ky, phase] (relief + bumps)
    half_extent: tuple[float, float] = (0.0, 0.0)  # full relief inside this box (m)
    taper: float = 20.0  # m over which the relief fades out beyond half_extent
    res: float = 0.25  # m, height-field sample spacing
    drop: float = SINK  # m from the hillside plane down to the outer plane (d above)

    @classmethod
    def flat(cls) -> Terrain:
        return cls()

    @property
    def is_flat(self) -> bool:
        return not self.waves and self.slope == (0.0, 0.0)

    @classmethod
    def random(
        cls,
        rng: np.random.Generator,
        bbox: tuple[float, float, float, float],
        relief: tuple[float, float] = (0.2, 1.0),
        slope_deg: tuple[float, float] = (0.0, 3.0),
        relief_wavelength: tuple[float, float] = (30.0, 80.0),
        bump_height: tuple[float, float] = (0.02, 0.05),
        bump_wavelength: tuple[float, float] = (2.0, 5.0),
        margin: float = 8.0,
        taper: float = 20.0,
    ) -> Terrain:
        xmin, ymin, xmax, ymax = bbox
        centre = (0.5 * (xmin + xmax), 0.5 * (ymin + ymax))
        half = (0.5 * (xmax - xmin) + margin, 0.5 * (ymax - ymin) + margin)
        a = rng.uniform(0.0, 2.0 * np.pi)
        s = np.tan(np.deg2rad(rng.uniform(*slope_deg)))
        waves = []
        p2p = rng.uniform(*relief)
        n_relief = 3
        for _ in range(n_relief):  # sum of 3 unit cosines spans about +-2: scale to p2p
            lam = rng.uniform(*relief_wavelength)
            th = rng.uniform(0.0, np.pi)
            k = 2.0 * np.pi / lam
            waves.append([p2p / 4.0, k * np.cos(th), k * np.sin(th),
                          rng.uniform(0.0, 2.0 * np.pi)])
        bump = rng.uniform(*bump_height)
        for _ in range(6):
            lam = rng.uniform(*bump_wavelength)
            th = rng.uniform(0.0, np.pi)
            k = 2.0 * np.pi / lam
            waves.append([bump / 4.0, k * np.cos(th), k * np.sin(th),
                          rng.uniform(0.0, 2.0 * np.pi)])
        t = cls(centre=centre, slope=(float(s * np.cos(a)), float(s * np.sin(a))),
                waves=waves, half_extent=half, taper=taper)
        cx, cy, hx, hy = t.hfield_box()
        xs, ys = np.meshgrid(np.arange(cx - hx, cx + hx, 0.5), np.arange(cy - hy, cy + hy, 0.5))
        t.drop = SINK + max(0.0, -float(t._relief(xs, ys).min()))
        return t

    # ------------------------------------------------------------ evaluation
    def _window(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        dx = np.maximum(np.abs(x - self.centre[0]) - self.half_extent[0], 0.0)
        dy = np.maximum(np.abs(y - self.centre[1]) - self.half_extent[1], 0.0)
        t = np.clip(np.hypot(dx, dy) / self.taper, 0.0, 1.0)
        return 0.5 * (1.0 + np.cos(np.pi * t))  # 1 inside, 0 beyond the taper

    def _relief(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        rel = np.zeros(np.broadcast(x, y).shape)
        for amp, kx, ky, ph in self.waves:
            rel = rel + amp * np.cos(kx * x + ky * y + ph)
        return rel

    def plane(self, x, y) -> np.ndarray:
        """Height of the tilted outer plane: the hillside, lowered by ``drop``."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        if self.is_flat:
            return np.zeros(np.broadcast(x, y).shape)
        return (self.slope[0] * (x - self.centre[0]) + self.slope[1] * (y - self.centre[1])
                - self.drop)

    def height(self, x, y) -> np.ndarray:
        """Ground height (m) at world (x, y); arrays broadcast."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        if self.is_flat:
            return np.zeros(np.broadcast(x, y).shape)
        return self.plane(x, y) + self._window(x, y) * (self._relief(x, y) + self.drop)

    def gradient(self, x, y, eps: float = 0.05) -> np.ndarray:
        """(dz/dx, dz/dy) by central differences."""
        gx = (self.height(x + eps, y) - self.height(x - eps, y)) / (2 * eps)
        gy = (self.height(x, y + eps) - self.height(x, y - eps)) / (2 * eps)
        return np.stack([gx, gy], axis=-1)

    # ------------------------------------------------------------ height field
    def hfield_box(self) -> tuple[float, float, float, float]:
        """(cx, cy, half-size x, half-size y) of the rendered height field."""
        return (*self.centre, self.half_extent[0] + self.taper, self.half_extent[1] + self.taper)

    def hfield(self) -> tuple[np.ndarray, float, float]:
        """Samples for a MuJoCo ``hfield``: (nrow, ncol) heights (row = y, from -y), zmin, zmax."""
        cx, cy, hx, hy = self.hfield_box()
        ncol = int(np.ceil(2 * hx / self.res)) + 1
        nrow = int(np.ceil(2 * hy / self.res)) + 1
        xs = np.linspace(cx - hx, cx + hx, ncol)
        ys = np.linspace(cy - hy, cy + hy, nrow)
        z = self.height(xs[None, :], ys[:, None])
        return z, float(z.min()), float(z.max())

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> Terrain:
        if not d:
            return cls.flat()
        d = dict(d)
        for k in ("centre", "slope", "half_extent"):
            d[k] = tuple(d[k])
        if "rows_y" in d and cls is Terrain:
            return FarmTerrain(**d)
        return cls(**d)


@dataclass
class FarmTerrain(Terrain):
    """Gentler ground of the farm world, with the marks of orchard work on top:

    * berms: the tree rows sit on low ridges (4-12 cm, about 1 m wide);
    * wheel ruts: two shallow troughs along every alley where the tractor drives;
    * a drainage ditch along one side of the orchard (40 % of orchards), outside the rows.

    All are smooth analytic profiles added to the relief, so heights stay exact.
    """

    rows_y: list = field(default_factory=list)  # row centre lines (y)
    row_x: tuple[float, float] = (0.0, 0.0)  # x extent of the planted rows
    berm: tuple[float, float] = (0.0, 0.6)  # height, width (Gaussian sigma) in m
    ruts: tuple[float, float, float] = (0.0, 0.8, 0.12)  # depth, offset from alley centre, sigma
    ditch: list = field(default_factory=list)  # [axis (0 = along x), position, depth, sigma]

    @classmethod
    def random_farm(
        cls,
        rng: np.random.Generator,
        bbox: tuple[float, float, float, float],
        rows_y: np.ndarray,
        relief: tuple[float, float] = (0.05, 0.3),
        slope_deg: tuple[float, float] = (0.0, 1.5),
        relief_wavelength: tuple[float, float] = (40.0, 120.0),
        berm_height: tuple[float, float] = (0.04, 0.12),
        rut_depth: tuple[float, float] = (0.02, 0.06),
        ditch_prob: float = 0.4,
        margin: float = 18.0,
        taper: float = 15.0,
    ) -> FarmTerrain:
        xmin, ymin, xmax, ymax = bbox
        centre = (0.5 * (xmin + xmax), 0.5 * (ymin + ymax))
        half = (0.5 * (xmax - xmin) + margin, 0.5 * (ymax - ymin) + margin)
        a = rng.uniform(0.0, 2.0 * np.pi)
        s = np.tan(np.deg2rad(rng.uniform(*slope_deg)))
        p2p = rng.uniform(*relief)
        waves = []
        for _ in range(3):
            lam = rng.uniform(*relief_wavelength)
            th = rng.uniform(0.0, np.pi)
            k = 2.0 * np.pi / lam
            waves.append([p2p / 4.0, k * np.cos(th), k * np.sin(th),
                          rng.uniform(0.0, 2.0 * np.pi)])
        for lam_rng, amp in (((3.0, 8.0), rng.uniform(0.01, 0.025)),
                             ((0.6, 2.0), rng.uniform(0.004, 0.01))):
            for _ in range(4):  # tussocks and small bumps
                lam = rng.uniform(*lam_rng)
                th = rng.uniform(0.0, np.pi)
                k = 2.0 * np.pi / lam
                waves.append([amp / 2.0, k * np.cos(th), k * np.sin(th),
                              rng.uniform(0.0, 2.0 * np.pi)])
        rows_y = [float(v) for v in np.sort(rows_y)]
        ditch = []
        if rng.random() < ditch_prob:
            side = int(rng.integers(4))
            off = rng.uniform(3.0, 5.0)
            pos = [xmin - off, xmax + off, ymin - off, ymax + off][side]
            ditch = [0 if side >= 2 else 1, float(pos), float(rng.uniform(0.3, 0.6)),
                     float(rng.uniform(0.5, 0.8))]
        t = cls(centre=centre, slope=(float(s * np.cos(a)), float(s * np.sin(a))),
                waves=waves, half_extent=half, taper=taper, res=0.1, rows_y=rows_y,
                row_x=(float(xmin - 0.6), float(xmax + 0.6)),
                berm=(float(rng.uniform(*berm_height)), float(rng.uniform(0.45, 0.65))),
                ruts=(float(rng.uniform(*rut_depth)), float(rng.uniform(0.6, 0.9)), 0.12),
                ditch=ditch)
        cx, cy, hx, hy = t.hfield_box()
        xs, ys = np.meshgrid(np.arange(cx - hx, cx + hx, 0.25), np.arange(cy - hy, cy + hy, 0.25))
        t.drop = SINK + max(0.0, -float(t._relief(xs, ys).min()))
        return t

    def _along_rows(self, x: np.ndarray, pad: float) -> np.ndarray:
        x0, x1 = self.row_x
        return 1.0 / (1.0 + np.exp(-(x - x0 + pad) / 0.4)) / (1.0 + np.exp(-(x1 + pad - x) / 0.4))

    def _relief(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        rel = super()._relief(x, y)
        ry = np.asarray(self.rows_y, float)
        if len(ry) == 0:
            return rel
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        # distance to the nearest row line, and to the nearest alley centre line
        idx = (np.clip(np.searchsorted(ry, y), 1, len(ry) - 1) if len(ry) > 1
               else np.zeros(y.shape, int))
        if len(ry) > 1:
            lo, hi = ry[idx - 1], ry[idx]
            d_row = np.minimum(np.abs(y - lo), np.abs(y - hi))
            d_alley = np.abs(y - 0.5 * (lo + hi))
            inside = (y >= ry[0]) & (y <= ry[-1])
        else:
            d_row = np.abs(y - ry[0])
            d_alley = np.full(y.shape, np.inf)
            inside = np.zeros(y.shape, bool)
        h, w = self.berm
        rel = rel + h * np.exp(-0.5 * (d_row / w) ** 2) * self._along_rows(x, 0.3)
        depth, off, sig = self.ruts
        if depth > 0:
            rut = np.exp(-0.5 * ((d_alley - off) / sig) ** 2)
            rel = rel - depth * rut * inside * self._along_rows(x, 3.0)
        if self.ditch:
            axis, pos, dd, ds = self.ditch
            d = np.abs((x if int(axis) == 1 else y) - pos)
            rel = rel - dd * np.exp(-0.5 * (d / ds) ** 2)
        return rel
