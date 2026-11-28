"""A recorded video as a frame source (e.g. the phone video test): frames only, no commands.

The ground station then builds its maps (2-D and 3-D) from the video, as it would from a
live drone, but nothing is flown. The camera model comes from a calibration file made by
``scripts/calibrate_camera.py`` (``K``, ``dist``, ``width``, ``height``, ``pitch_deg``,
``altitude``; frames are undistorted with it) or is approximated from a field of view
(horizontal, or vertical for portrait clips).

Footage from a banking drone (FPV) can be levelled first (``level="roll"``): the roll of
every frame is estimated from the trunks and the frame-to-frame rotation
(:mod:`orchardscout.attitude`) and removed by rotating the image about the principal point,
an exact virtual rotation of the camera. ``level="full"`` also rotates the pitch to
``level_pitch``. Burned-in overlays (captions, OSD) can be masked: they are filled in from
their surroundings and marked invalid for the pipeline.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from ..attitude import AttitudeEstimator, level_rotation, warp_to
from .ground import DroneLink, LinkFrame, make_undistorter


class VideoFileLink(DroneLink):
    def __init__(self, path: str | Path, calibration: str | Path | None = None,
                 every: int = 1, resize_width: int | None = 640, hfov_deg: float = 70.0,
                 pitch_deg: float = 5.0, altitude: float = 1.0, vfov_deg: float | None = None,
                 level: str = "off", level_pitch: float | None = None,
                 masks: list[tuple[float, ...]] | tuple = (), start_s: float = 0.0,
                 end_s: float | None = None) -> None:
        """``masks``: (x0, y0, x1, y1, t0, t1) boxes in source pixels, active from t0 to t1
        seconds of the video. ``level_pitch``: elevation of the optical axis in degrees
        (positive up) for ``level="full"``; default: minus ``pitch_deg``."""
        if level not in ("off", "roll", "full"):
            raise ValueError(level)
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise FileNotFoundError(path)
        self.every = every
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.scale = 1.0 if not resize_width else resize_width / w
        self.undistort = None
        if calibration:
            cal = json.loads(Path(calibration).read_text())
            K = np.asarray(cal["K"], float)
            K[:2] *= w / cal.get("width", w)  # calibrated at another size
            self.undistort, K = make_undistorter(K, cal.get("dist"), w, h)
            K = K.copy()
            K[:2] *= self.scale
            pitch_deg = cal.get("pitch_deg", pitch_deg)
            altitude = cal.get("altitude", altitude)
        else:
            if vfov_deg is not None:
                f = 0.5 * h / np.tan(np.deg2rad(vfov_deg) / 2)
            else:
                f = 0.5 * w / np.tan(np.deg2rad(hfov_deg) / 2)
            K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
            K[:2] *= self.scale
        self.K = K
        self.size = (int(round(w * self.scale)), int(round(h * self.scale)))
        self.camera = {"K": K.tolist(), "width": self.size[0], "height": self.size[1],
                       "pitch_deg": pitch_deg, "altitude": altitude, "dt": every / fps,
                       "codec": "file", "level": level, "fps": fps}
        self.level = level
        self.level_pitch = -pitch_deg if level_pitch is None else level_pitch
        self.attitude = (AttitudeEstimator(K, self.size[0], pitch0_deg=-pitch_deg)
                         if level != "off" else None)
        self.masks = [tuple(float(v) for v in m) for m in masks]
        self.end_s = end_s
        self._idx = 0  # next source frame
        if start_s > 0:
            self._idx = int(round(start_s * fps))
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self._idx)
        self._n = 0
        self._done = False

    def _overlay_mask(self, t: float) -> np.ndarray | None:
        boxes = [m for m in self.masks if m[4] <= t < m[5]]
        if not boxes:
            return None
        mask = np.zeros(self.size[::-1], np.uint8)
        for x0, y0, x1, y1, _, _ in boxes:
            cv2.rectangle(mask, (int(x0 * self.scale), int(y0 * self.scale)),
                          (int(np.ceil(x1 * self.scale)), int(np.ceil(y1 * self.scale))), 255, -1)
        return mask

    def get_frame(self, timeout: float = 1.0) -> LinkFrame | None:
        if self._n > 0:
            for _ in range(self.every - 1):
                self.cap.grab()
                self._idx += 1
        t_src = self._idx / self.fps
        ok, bgr = self.cap.read() if self.end_s is None or t_src < self.end_s else (False, None)
        if not ok:
            self._done = True
            return None
        src = self._idx
        self._idx += 1
        if self.undistort is not None:
            bgr = self.undistort(bgr)
        if self.scale != 1.0:
            bgr = cv2.resize(bgr, self.size, interpolation=cv2.INTER_AREA)
        overlay = self._overlay_mask(t_src)
        if overlay is not None:  # fill burned-in text from its surroundings
            bgr = cv2.inpaint(bgr, cv2.dilate(overlay, np.ones((5, 5), np.uint8)), 5,
                              cv2.INPAINT_TELEA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        invalid = None if overlay is None else overlay > 0
        telem: dict = {"src_frame": src}
        if self.attitude is not None:
            a = self.attitude.update(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
            R = level_rotation(a.up, None if self.level == "roll" else self.level_pitch)
            rgb, outside = warp_to(rgb, self.K, R)
            if invalid is not None:
                moved, _ = warp_to(invalid.astype(np.uint8) * 255, self.K, R)
                outside |= moved > 0
            invalid = outside
            lr, lp = (np.degrees(v) for v in _residual(R @ a.up))
            telem |= {"roll_deg": round(a.roll_deg, 2), "pitch_deg": round(a.pitch_deg, 2),
                      "att_measured": a.measured, "att_support": round(a.support_px),
                      "att_lines": a.n_lines, "att_rot_ok": a.rotation_ok,
                      "att_segments": np.round(a.segments, 1).tolist(),
                      "level_R": np.round(R, 5).tolist(),
                      "levelled_roll_deg": round(float(lr), 2),
                      "levelled_pitch_deg": round(float(lp), 2)}
        fr = LinkFrame(self._n, self._n * self.camera["dt"], rgb, telemetry=telem,
                       received=time.monotonic(), invalid=invalid)
        self._n += 1
        return fr

    def send_command(self, frame: int, v_body, yaw_rate: float, mode: str = "fly",
                     **info) -> None:
        return None  # a recording cannot be steered

    @property
    def finished(self) -> bool:
        return self._done

    def close(self) -> None:
        self.cap.release()


def _residual(up: np.ndarray) -> tuple[float, float]:
    """(roll, pitch) in radians of a levelled camera (check: roll ~ 0)."""
    u = up / np.linalg.norm(up)
    return float(-np.arctan2(u[0], -u[1])), float(np.arcsin(np.clip(u[2], -1, 1)))


__all__ = ["VideoFileLink"]
