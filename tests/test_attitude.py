"""Attitude from trunk lines, levelling, and invalid pixels in perception."""

import cv2
import numpy as np

from orchardscout.attitude import (
    AttitudeEstimator,
    level_rotation,
    roll_pitch,
    up_from_roll_pitch,
    vertical_direction,
    warp_to,
)
from orchardscout.perception import Perception
from orchardscout.vo import rotation_between

W, H = 360, 640
F = 0.5 * H / np.tan(np.deg2rad(70) / 2)
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])


def camera_rotation(roll: float, pitch: float) -> np.ndarray:
    """R_cw (world z-up, x-forward -> OpenCV camera) for a camera at this roll and pitch."""
    base = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)  # level, looking along +x
    up_level = base @ np.array([0, 0, 1.0])
    return rotation_between(up_level, up_from_roll_pitch(roll, pitch)) @ base


def forest_image(roll: float, pitch: float, seed: int = 0) -> np.ndarray:
    """Dark vertical trunks on a bright background, seen at this roll and pitch."""
    rng = np.random.default_rng(seed)
    R = camera_rotation(roll, pitch)
    img = np.full((H, W), 200, np.uint8)
    for _ in range(40):
        x, y = rng.uniform(3, 15), rng.uniform(-6, 6)
        P = np.array([[x, y, -1.0], [x, y, 4.0]]) @ R.T  # base and top of a trunk
        if (P[:, 2] < 0.5).any():
            continue
        p = P @ K.T
        p = p[:, :2] / p[:, 2:]
        cv2.line(img, tuple(np.int32(p[0])), tuple(np.int32(p[1])), 40,
                 max(2, int(4 * 8 / x)), cv2.LINE_AA)
    noise = rng.normal(0, 4, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def test_roll_pitch_round_trip():
    for r, p in [(0, 0), (30, -10), (-60, 15), (80, -5)]:
        assert np.allclose(roll_pitch(up_from_roll_pitch(r, p)), (r, p), atol=1e-9)
    # right side down = positive roll: the camera x axis points partly down
    R = camera_rotation(20, 0)
    assert (R @ np.array([0, 0, 1.0]))[0] < 0  # world up leans to image left


def test_vertical_direction_from_trunks():
    from orchardscout.attitude import line_segments

    rng = np.random.default_rng(1)
    for roll, pitch in [(0, -9), (35, -5), (-50, 10)]:
        g = forest_image(roll, pitch)
        seg = line_segments(g, 30)
        u, inl, sup = vertical_direction(seg, K, up_from_roll_pitch(roll * 0.6, 0), 45, 1.5,
                                         300, rng)
        assert u is not None and sup > 500
        r, p = roll_pitch(u)
        assert abs(r - roll) < 1.5 and abs(p - pitch) < 1.5, (roll, pitch, r, p)


def test_estimator_tracks_roll():
    est = AttitudeEstimator(K, W, pitch0_deg=-5)
    for roll in [5, 12, 20, 28, 35]:  # a banking turn, same scene
        a = est.update(forest_image(roll, -5, seed=3))
    assert a.measured and abs(a.roll_deg - 35) < 2.0 and abs(a.pitch_deg + 5) < 2.0


def test_levelling_removes_roll_keeps_pitch():
    up = up_from_roll_pitch(40, -12)
    R = level_rotation(up)
    r, p = roll_pitch(R @ up)
    assert abs(r) < 1e-6 and abs(p + 12) < 1e-6
    # a pure roll: the optical axis does not move
    assert np.allclose(R @ np.array([0, 0, 1.0]), [0, 0, 1.0], atol=1e-9)
    r, p = roll_pitch(level_rotation(up, -5.0) @ up)
    assert abs(r) < 1e-6 and abs(p + 5) < 1e-6
    # the levelled image of a rolled scene shows upright trunks
    img = forest_image(40, -12)
    lev, invalid = warp_to(img, K, R)
    assert invalid[0, 0] and invalid[-1, -1] and not invalid[H // 2, W // 2]
    est = AttitudeEstimator(K, W, pitch0_deg=-12)
    a = est.update(lev)
    assert abs(a.roll_deg) < 1.5
    same, none = warp_to(img, K, np.eye(3))
    assert not none.any() and np.array_equal(same, img)


def test_perception_ignores_invalid_pixels():
    h, w = 120, 160
    Kp = np.array([[100.0, 0, 80], [0, 100.0, 60], [0, 0, 1]])
    per = Perception(Kp, 5.0, 1.0)
    rgb = np.full((h, w, 3), 90, np.uint8)
    raw = np.full((h, w), 3.0, np.float32)
    invalid = np.zeros((h, w), bool)
    invalid[:, :40] = True
    fr = per.process(rgb, raw, invalid)
    assert np.isinf(fr.depth[invalid]).all()
    assert not fr.map_mask[invalid].any() and not fr.feature_mask[invalid].any()
    assert not fr.sky[invalid].any()
