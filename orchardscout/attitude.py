"""Camera attitude (roll and pitch) from the video alone, and a levelled virtual camera.

A fast FPV drone banks into every turn: the camera rolls by tens of degrees and pitches
with the speed. The pipeline assumes no roll: the ground plane is fitted in the bottom band
of the image and gated against the expected 'up', the sky rule uses a horizon row, and the
depth network was trained on upright images. Without an IMU log the attitude has to come
from the images:

* Absolute (trees): trunks are vertical, so their image lines meet at the vertical
  vanishing point, which is the world 'up' direction in the camera frame. Line segments
  come from LSD; a segment and the camera centre span a plane with unit normal n, and the
  vertical direction u satisfies n . u = 0 for every trunk segment. RANSAC over pairs
  (u = n1 x n2) near the predicted up, then a weighted least-squares refinement.
* Relative (a gyro substitute): the rotation between consecutive frames, from tracked
  corners and the essential matrix. It carries the estimate through blurred frames and
  views without clear trunks.
* A complementary filter: predict with the relative rotation, then pull towards the trunk
  measurement with a gain set by its support (total inlier line length).

Levelling removes the roll: the frame a camera with the same position and pitch but no
roll would have seen. A pure rotation of the camera, so the warp ``K R K^-1`` is exact for
any scene (for roll alone, an image rotation about the principal point); a target pitch can
be set as well. Pixels outside the original frame are marked invalid.

Assumptions: trunks are close to vertical (leaning trees are outliers); a pinhole camera
(undistort first); the focal length is known or guessed (a wrong focal length biases the
pitch, not the roll).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class AttitudeConfig:
    work_width: int = 360  # images are analysed at this width
    min_seg_px: float = 30.0  # shortest LSD segment used, at work width
    prior_deg: float = 30.0  # segments must agree with the predicted up within this
    first_prior_deg: float = 60.0  # wider search on the first frame (unknown attitude)
    inlier_deg: float = 1.5  # |n . u| < sin(this) for an inlier segment
    iters: int = 300
    min_support_px: float = 250.0  # inlier line length (work px) for a measurement
    max_jump_deg: float = 20.0  # measurements this far from the prediction are rejected...
    reset_after: int = 8  # ...unless that many in a row disagree (the prediction is lost)
    gain: float = 0.35  # complementary-filter gain at full support
    full_support_px: float = 1200.0
    klt_corners: int = 300
    max_rotation_deg: float = 25.0  # frame-to-frame rotations above this are failures
    upright: bool = True  # never upside down: |roll| < 90 deg (no flips)


@dataclass
class Attitude:
    up: np.ndarray  # world up in the camera frame (OpenCV axes), unit
    roll_deg: float  # bank angle, positive = right side down
    pitch_deg: float  # elevation of the optical axis, positive = looking up
    measured: bool  # a trunk measurement was used this frame
    support_px: float  # inlier line length of the measurement (work px)
    n_lines: int  # candidate line segments
    rotation_ok: bool  # the frame-to-frame rotation was measured
    segments: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))  # inliers, input px
    up_meas: np.ndarray | None = None


def roll_pitch(up: np.ndarray) -> tuple[float, float]:
    """(roll, pitch) in degrees from world up in the camera frame."""
    u = up / np.linalg.norm(up)
    roll = -np.degrees(np.arctan2(u[0], -u[1]))
    pitch = np.degrees(np.arcsin(np.clip(u[2], -1.0, 1.0)))
    return float(roll), float(pitch)


def up_from_roll_pitch(roll_deg: float, pitch_deg: float) -> np.ndarray:
    """World up in the camera frame for a camera at this roll and pitch (inverse of
    :func:`roll_pitch`)."""
    r, p = np.deg2rad(roll_deg), np.deg2rad(pitch_deg)
    return np.array([-np.sin(r) * np.cos(p), -np.cos(r) * np.cos(p), np.sin(p)])


def line_segments(gray: np.ndarray, min_len: float) -> np.ndarray:
    """LSD line segments (N, 4) as x1, y1, x2, y2, at least ``min_len`` pixels long."""
    lsd = cv2.createLineSegmentDetector()
    seg = lsd.detect(gray)[0]
    if seg is None:
        return np.zeros((0, 4))
    seg = seg.reshape(-1, 4).astype(np.float64)
    length = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
    return seg[length >= min_len]


def plane_normals(seg: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Unit normals (N, 3) of the planes through the camera centre and each segment."""
    Ki = np.linalg.inv(K)
    a = np.c_[seg[:, :2], np.ones(len(seg))] @ Ki.T
    b = np.c_[seg[:, 2:], np.ones(len(seg))] @ Ki.T
    n = np.cross(a, b)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def vertical_direction(seg: np.ndarray, K: np.ndarray, prior: np.ndarray, prior_deg: float,
                       inlier_deg: float, iters: int, rng: np.random.Generator
                       ) -> tuple[np.ndarray | None, np.ndarray, float]:
    """The common direction of the segments' 3-D lines closest to ``prior`` (the vertical
    vanishing direction). Returns (u or None, inlier mask, inlier length)."""
    none = (None, np.zeros(len(seg), bool), 0.0)
    if len(seg) < 3:
        return none
    n = plane_normals(seg, K)
    length = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
    prior = prior / np.linalg.norm(prior)
    cand = np.abs(n @ prior) < np.sin(np.deg2rad(prior_deg))
    if cand.sum() < 3:
        return none
    idx = np.flatnonzero(cand)
    w = length[idx] / length[idx].sum()
    s_in = np.sin(np.deg2rad(inlier_deg))
    cos_prior = np.cos(np.deg2rad(prior_deg))
    best_u, best_score = None, 0.0
    pairs = rng.choice(idx, size=(iters, 2), p=w)
    for i, j in pairs:
        if i == j:
            continue
        u = np.cross(n[i], n[j])
        nu = np.linalg.norm(u)
        if nu < 1e-6:
            continue
        u /= nu
        if u @ prior < 0:
            u = -u
        if u @ prior < cos_prior:
            continue
        score = float(length[idx][np.abs(n[idx] @ u) < s_in].sum())
        if score > best_score:
            best_u, best_score = u, score
    if best_u is None:
        return none
    for _ in range(2):  # refine: direction most orthogonal to all inlier normals
        inl = cand & (np.abs(n @ best_u) < s_in)
        if inl.sum() < 3:
            break
        A = (n[inl] * length[inl, None]).T @ n[inl]
        u = np.linalg.eigh(A)[1][:, 0]
        best_u = u if u @ best_u > 0 else -u
    inl = cand & (np.abs(n @ best_u) < s_in)
    return best_u, inl, float(length[inl].sum())


def relative_rotation(prev: np.ndarray, cur: np.ndarray, K: np.ndarray,
                      n_corners: int = 300, max_deg: float = 25.0) -> np.ndarray | None:
    """Rotation R with x_cur = R x_prev + t (camera frames), from tracked corners and the
    essential matrix; None if tracking fails."""
    p0 = cv2.goodFeaturesToTrack(prev, n_corners, 0.01, 8)
    if p0 is None or len(p0) < 12:
        return None
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, winSize=(21, 21), maxLevel=4)
    pb, stb, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, None, winSize=(21, 21), maxLevel=4)
    ok = (st[:, 0] == 1) & (stb[:, 0] == 1) & (np.linalg.norm(pb - p0, axis=2)[:, 0] < 1.0)
    if ok.sum() < 12:
        return None
    a, b = p0[ok, 0].astype(np.float64), p1[ok, 0].astype(np.float64)
    if np.median(np.linalg.norm(b - a, axis=1)) < 0.3:
        return np.eye(3)  # no motion
    E, inl = cv2.findEssentialMat(a, b, K, cv2.RANSAC, 0.999, 1.0)
    if E is None or E.shape != (3, 3) or inl is None or inl.sum() < 10:
        return None
    _, R, _, _ = cv2.recoverPose(E, a, b, K, mask=inl.copy())
    if np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0])) > max_deg:
        return None
    return R


class AttitudeEstimator:
    """Per-frame roll and pitch from trunk lines and frame-to-frame rotation."""

    def __init__(self, K: np.ndarray, width: int, config: AttitudeConfig | None = None,
                 pitch0_deg: float = 0.0, seed: int = 0) -> None:
        self.cfg = config or AttitudeConfig()
        self.k = min(1.0, self.cfg.work_width / width)
        self.K = K.astype(np.float64).copy()
        self.Kw = self.K.copy()
        self.Kw[:2] *= self.k
        self.up: np.ndarray | None = None
        self.up0 = up_from_roll_pitch(0.0, pitch0_deg)
        self.prev: np.ndarray | None = None
        self.rng = np.random.default_rng(seed)
        self.n_reject = 0
        self.last_jump = float("nan")

    def update(self, gray: np.ndarray) -> Attitude:
        c = self.cfg
        g = gray if self.k == 1.0 else cv2.resize(
            gray, None, fx=self.k, fy=self.k, interpolation=cv2.INTER_AREA)
        R = None if self.prev is None else relative_rotation(self.prev, g, self.Kw,
                                                             c.klt_corners,
                                                             c.max_rotation_deg)
        self.prev = g
        if self.up is not None and c.upright and (R @ self.up if R is not None
                                                  else self.up)[1] > 0:
            self.up = None  # the prediction turned upside down: start again from level
        first = self.up is None
        pred = self.up0 if first else (self.up if R is None else R @ self.up)
        pred = pred / np.linalg.norm(pred)
        seg = line_segments(g, c.min_seg_px)
        u, inl, support = vertical_direction(
            seg, self.Kw, pred, c.first_prior_deg if first else c.prior_deg, c.inlier_deg,
            c.iters, self.rng)
        if u is not None and c.upright and u[1] > 0:
            u = None  # an upside-down vertical: not a trunk direction
        measured = u is not None and support >= c.min_support_px
        self.last_jump = (np.nan if u is None or first
                          else float(np.degrees(np.arccos(np.clip(u @ pred, -1, 1)))))
        gain = 1.0  # the first measurement is taken as it is
        if measured and not first:
            jump = np.degrees(np.arccos(np.clip(u @ pred, -1.0, 1.0)))
            if jump <= c.max_jump_deg:
                self.n_reject = 0
                gain = c.gain * min(1.0, support / c.full_support_px)
            else:
                self.n_reject += 1
                measured = self.n_reject >= c.reset_after  # the prediction was lost
                if measured:
                    self.n_reject = 0
        if measured:
            new = (1 - gain) * pred + gain * u
            self.up = new / np.linalg.norm(new)
        elif first:
            return Attitude(pred, *roll_pitch(pred), False, support, len(seg), False)
        else:
            self.up = pred
        roll, pitch = roll_pitch(self.up)
        return Attitude(self.up.copy(), roll, pitch, bool(measured), support, len(seg),
                        R is not None, seg[inl] / self.k if measured else np.zeros((0, 4)),
                        u if measured else None)


def level_rotation(up: np.ndarray, pitch_deg: float | None = None) -> np.ndarray:
    """Rotation R (x_virtual = R x_camera) to a camera with no roll. ``pitch_deg`` None
    keeps the current pitch: a rotation about the optical axis by the roll angle (in the
    image, a rotation about the principal point). A number also turns the camera about its
    x axis to that elevation of the optical axis. The heading is kept."""
    roll, pitch = roll_pitch(up)
    r = np.deg2rad(roll)
    Rz = np.array([[np.cos(r), -np.sin(r), 0.0], [np.sin(r), np.cos(r), 0.0], [0, 0, 1.0]])
    if pitch_deg is None:
        return Rz
    a = np.deg2rad(pitch - pitch_deg)
    Rx = np.array([[1.0, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    return Rx @ Rz


def warp_to(img: np.ndarray, K: np.ndarray, R: np.ndarray,
            out_size: tuple[int, int] | None = None, K_out: np.ndarray | None = None
            ) -> tuple[np.ndarray, np.ndarray]:
    """The image a camera rotated by R (same centre) would see: (image, invalid mask).
    ``out_size`` is (width, height); ``K_out`` defaults to K."""
    h, w = img.shape[:2]
    out_size = out_size or (w, h)
    K_out = K if K_out is None else K_out
    H = K_out @ R @ np.linalg.inv(K)
    out = cv2.warpPerspective(img, H, out_size, flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT)
    cover = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, out_size,
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return out, cover < 250


__all__ = ["Attitude", "AttitudeConfig", "AttitudeEstimator", "level_rotation",
           "line_segments", "plane_normals", "relative_rotation", "roll_pitch",
           "up_from_roll_pitch", "vertical_direction", "warp_to"]
