"""Image filters: vegetation indices, normals, motion-parallax depth, labels, quality."""

import numpy as np

from orchardscout import geometry as geo
from orchardscout import scene as sc
from orchardscout.filters import (
    FrameAnalyzer,
    depth_normals,
    image_quality,
    parallax_depth,
    vegetation_indices,
)

K = geo.intrinsics(160, 120, 75.0)


def test_vegetation_index_separates_leaves_from_bark():
    img = np.zeros((2, 2, 3), np.uint8)
    img[0, 0] = (60, 140, 40)  # leaf green
    img[1, 1] = (110, 85, 60)  # bark brown
    _, exgr = vegetation_indices(img)
    assert exgr[0, 0] > 0.1 and exgr[1, 1] < 0.0


def test_normals_of_a_ground_plane_point_up():
    h, w = 120, 160
    v, _ = np.mgrid[0:h, 0:w].astype(np.float64)
    # level camera 1 m above a flat floor: depth = f * 1 / (v - cy) below the horizon
    d = np.where(v > K[1, 2] + 2, K[1, 1] * 1.0 / np.maximum(v - K[1, 2], 1e-6), np.inf)
    n = depth_normals(d.astype(np.float32), K, step=2, smooth=3)
    lower = n[100:110, 40:120].reshape(-1, 3)
    lower = lower[np.isfinite(lower).all(1)]
    assert np.median(np.abs(lower[:, 1])) > 0.95  # camera y is down: normal is vertical


def test_parallax_depth_recovers_a_wall():
    h, w = 120, 160
    Z = 4.0
    t = np.array([0.3, 0.0, 0.0])  # current camera 0.3 m to the right of the previous
    T_prev_cur = np.eye(4)
    T_prev_cur[:3, 3] = t
    v, u = np.mgrid[0:h, 0:w].astype(np.float64)
    X = (u - K[0, 2]) * Z / K[0, 0]
    up = K[0, 0] * (X + t[0]) / Z + K[0, 2]  # pixel of the same point in the previous frame
    flow = np.stack([up - u, np.zeros_like(u)], -1).astype(np.float32)
    d, ang = parallax_depth(flow, K, T_prev_cur, min_parallax_deg=1.0)
    ok = np.isfinite(d)
    assert ok.mean() > 0.5
    assert np.allclose(d[ok], Z, rtol=0.02)


def test_quality_flags_blur():
    rng = np.random.default_rng(0)
    sharp = (rng.random((120, 160)) * 255).astype(np.uint8)
    flat = np.full((120, 160), 128, np.uint8)
    assert image_quality(sharp)["usable"] and not image_quality(flat)["usable"]


def test_labels_ground_sky_and_green_canopy():
    h, w = 120, 160
    fa = FrameAnalyzer(K)
    T = np.eye(4)
    T[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    T[2, 3] = 1.0
    v, _ = np.mgrid[0:h, 0:w].astype(np.float64)
    depth = np.where(v > K[1, 2] + 2, K[1, 1] / np.maximum(v - K[1, 2], 1e-6), 3.0)
    sky = v < 20
    depth[sky] = np.inf
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[...] = (120, 100, 80)  # soil
    rgb[20:55] = (50, 130, 40)  # a green crown above the horizon, 3 m ahead
    info = fa(rgb, rgb[..., 0], depth.astype(np.float32), sky, T)
    lab = info.labels
    assert np.mean(lab[110:] == sc.GROUND) > 0.8
    assert np.all(lab[:15] == sc.SKY)
    assert np.mean(lab[22:40] == sc.FOLIAGE) > 0.7
