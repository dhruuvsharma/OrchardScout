"""Hazard grid on synthetic depth: flat ground, sky, and box-shaped obstacles."""

import numpy as np

from orchardscout import geometry as geo
from orchardscout.hazards import HazardGrid
from orchardscout.mapping import MapConfig, OccupancyGrid

W, H = 320, 240
K = geo.intrinsics(W, H, 75.0)


def camera(x=0.0, y=0.0, yaw=0.0, pitch_deg=5.0, height=1.0) -> np.ndarray:
    """Camera pose in the map frame (OpenCV axes), looking along ``yaw``, pitched down."""
    p = np.deg2rad(pitch_deg)
    # body: x forward, y left, z up; camera: x right, y down, z forward
    fwd = np.array([np.cos(p) * np.cos(yaw), np.cos(p) * np.sin(yaw), -np.sin(p)])
    left = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    down = np.cross(fwd, -left)
    R = np.column_stack([-left, down, fwd])
    return geo.make_T(R, np.array([x, y, height]))


def render(T: np.ndarray, boxes=(), slope: float = 0.0,
           x0: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    """Planar depth and sky mask for ground plus axis-aligned boxes (lo, hi corners). The
    ground is flat up to x = ``x0`` and rises with ``slope`` (dz/dx) beyond it."""
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(u.shape)], -1)
    d = rays @ T[:3, :3].T  # map-frame direction per unit planar depth
    o = T[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(d[..., 2] < -1e-9, -o[2] / d[..., 2], np.inf)
        t = np.where(o[0] + t * d[..., 0] < x0, t, np.inf)  # flat part
        if slope:
            ts = (slope * (o[0] - x0) - o[2]) / (d[..., 2] - slope * d[..., 0])
            ok = (ts > 0) & (o[0] + ts * d[..., 0] >= x0)
            t = np.where(ok & (ts < t), ts, t)
    t = np.where(t * np.linalg.norm(d[..., :2], axis=-1) > 200, np.inf, t)
    for lo, hi in boxes:
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (lo - o) / d
            t2 = (hi - o) / d
        tn = np.nanmax(np.minimum(t1, t2), axis=-1)
        tf = np.nanmin(np.maximum(t1, t2), axis=-1)
        hit = (tn <= tf) & (tf > 0)
        t = np.where(hit & (tn > 0) & (tn < t), tn, t)
    sky = ~np.isfinite(t)
    return t.astype(np.float32), sky


def make() -> HazardGrid:
    return HazardGrid(OccupancyGrid(MapConfig(size_m=40.0)))


def near(hz: np.ndarray, lo, hi, margin=0.3) -> np.ndarray:
    return ((hz[:, 0] > lo[0] - margin) & (hz[:, 0] < hi[0] + margin)
            & (hz[:, 1] > lo[1] - margin) & (hz[:, 1] < hi[1] + margin))


def test_open_ground_gives_no_hazards():
    g = make()
    for k in range(5):
        T = camera(x=0.3 * k)
        depth, sky = render(T)
        g.update(depth, sky, K, T)
    assert len(g.hazards()) == 0


def test_bush_in_the_band_becomes_a_hazard_after_two_frames():
    bush = ((2.5, -0.3, 0.0), (2.9, 0.3, 1.1))
    g = make()
    T = camera()
    depth, sky = render(T, [bush])
    g.update(depth, sky, K, T)
    assert len(g.hazards()) == 0  # one frame is not enough
    g.update(depth, sky, K, T)
    hz = g.hazards()
    assert len(hz) > 0 and near(hz, *bush).all()


def test_low_weeds_and_canopy_are_ignored():
    weeds = ((2.0, -0.5, 0.0), (2.6, 0.5, 0.4))
    canopy = ((2.0, -1.0, 1.7), (3.5, 1.0, 2.5))
    g = make()
    T = camera()
    depth, sky = render(T, [weeds, canopy])
    for _ in range(4):
        g.update(depth, sky, K, T)
    assert len(g.hazards()) == 0


def test_branch_is_not_erased_by_ground_rays_passing_under_it():
    branch = ((2.4, -0.4, 1.15), (2.6, 0.4, 1.35))  # hangs into the band from above
    g = make()
    for k in range(8):  # approach slowly; rays to the ground pass under the branch
        T = camera(x=-1.0 + 0.15 * k)
        depth, sky = render(T, [branch])
        g.update(depth, sky, K, T)
    hz = g.hazards()
    assert len(hz) > 0 and near(hz, *branch).any()


def test_hazard_fades_when_the_place_is_seen_clear():
    blob = ((2.5, -0.3, 0.7), (2.8, 0.3, 1.2))
    g = make()
    T = camera()
    depth, sky = render(T, [blob])
    for _ in range(2):
        g.update(depth, sky, K, T)
    assert len(g.hazards()) > 0
    depth, sky = render(T)  # the "blob" was noise: the same view without it
    for _ in range(6):
        g.update(depth, sky, K, T)
    assert len(g.hazards()) == 0


def test_points_near_trunk_detections_are_left_to_the_trunk_map():
    trunk = ((2.9, -0.1, 0.0), (3.1, 0.1, 2.0))
    g = make()
    T = camera()
    depth, sky = render(T, [trunk])
    for _ in range(3):
        g.update(depth, sky, K, T, trunks_xy=np.array([[3.0, 0.0]]))
    assert len(g.hazards()) == 0


def test_rising_ground_is_not_a_hazard_but_a_bush_on_it_is():
    """Ground rising 15 % from 1.5 m (0.4 m higher at 4 m): the altitude hold climbs with it,
    so it is not an obstacle; a 1 m bush standing on the slope still is."""
    g = make()
    for k in range(4):
        T = camera(x=0.1 * k)
        depth, sky = render(T, slope=0.15)
        g.update(depth, sky, K, T)
    assert len(g.hazards()) == 0
    z = 0.15 * (3.0 - 1.5)
    bush = ((2.8, -0.3, z), (3.2, 0.3, z + 1.0))
    for _ in range(5):  # the place was seen clear 4 times before the bush "appeared"
        depth, sky = render(T, [bush], slope=0.15)
        g.update(depth, sky, K, T)
    hz = g.hazards()
    assert len(hz) > 0 and near(hz, *bush).all()
