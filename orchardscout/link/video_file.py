"""A recorded video as a frame source (e.g. the phone video test): frames only, no commands.

The ground station then builds its maps (2-D and 3-D) from the video, as it would from a
live drone, but nothing is flown. The camera model comes from a calibration file made by
``scripts/calibrate_camera.py`` (``K``, ``dist``, ``width``, ``height``, ``pitch_deg``,
``altitude``; frames are undistorted with it) or is approximated from a field of view.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .ground import DroneLink, LinkFrame, make_undistorter


class VideoFileLink(DroneLink):
    def __init__(self, path: str | Path, calibration: str | Path | None = None,
                 every: int = 1, resize_width: int | None = 640, hfov_deg: float = 70.0,
                 pitch_deg: float = 5.0, altitude: float = 1.0) -> None:
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise FileNotFoundError(path)
        self.every = every
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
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
            f = 0.5 * w / np.tan(np.deg2rad(hfov_deg) / 2)
            K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
            K[:2] *= self.scale
        self.camera = {"K": K.tolist(), "width": int(round(w * self.scale)),
                       "height": int(round(h * self.scale)), "pitch_deg": pitch_deg,
                       "altitude": altitude, "dt": every / fps, "codec": "file"}
        self._n = 0
        self._done = False

    def get_frame(self, timeout: float = 1.0) -> LinkFrame | None:
        for _ in range(self.every - 1):
            self.cap.grab()
        ok, bgr = self.cap.read()
        if not ok:
            self._done = True
            return None
        if self.undistort is not None:
            bgr = self.undistort(bgr)
        if self.scale != 1.0:
            bgr = cv2.resize(bgr, (self.camera["width"], self.camera["height"]),
                             interpolation=cv2.INTER_AREA)
        fr = LinkFrame(self._n, self._n * self.camera["dt"], cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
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


__all__ = ["VideoFileLink"]
