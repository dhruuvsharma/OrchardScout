"""DJI / Ryze Tello over its Wi-Fi SDK (2.0): video, state and ``rc`` velocity commands.

Written to the published Tello SDK 2.0 user guide; **not yet tested on a drone** (none
is available yet). The Tello is the first-drone candidate in the hardware plan: 80 g
(under the 100 g registration limit in Japan), forward camera, a downward time-of-flight
sensor for height, and all computing on the ground.

* commands: UDP text to 192.168.10.1:8889 (``command``, ``streamon``, ``takeoff``,
  ``rc a b c d`` with a = left/right, b = forward/back, c = up/down, d = yaw, each -100..100,
  ``land``); the drone answers ``ok`` / ``error``;
* state: UDP text on port 8890, ~10 Hz: ``pitch:..;roll:..;yaw:..;vgx:..;tof:..;h:..;bat:..``;
* video: raw H.264 (960 x 720, ~30 fps) on UDP port 11111, decoded with PyAV.

The ``rc`` sticks are not calibrated velocities: ``speed_per_unit`` (m/s per stick unit)
must be measured on the drone. The Tello also hovers by itself if ``rc`` stops (~0.5 s).
Its camera needs a calibration (``K``) and its mount pitch; the defaults are approximate.
"""

from __future__ import annotations

import socket
import threading
import time

import numpy as np

from .codec import H264Decoder
from .ground import DroneLink, LinkFrame, make_undistorter

TELLO = ("192.168.10.1", 8889)


def tello_intrinsics(width: int = 960, height: int = 720, diag_fov_deg: float = 82.6
                     ) -> np.ndarray:
    """Approximate pinhole model from the stated diagonal field of view (calibrate!)."""
    f = 0.5 * np.hypot(width, height) / np.tan(np.deg2rad(diag_fov_deg) / 2)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])


class TelloLink(DroneLink):
    def __init__(self, K: np.ndarray | None = None, pitch_deg: float = 0.0,
                 altitude: float = 1.0, speed_per_unit: float = 0.01,
                 yaw_rate_per_unit: float = np.deg2rad(1.0), takeoff: bool = True,
                 dist=None) -> None:
        self.cmd_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.cmd_sock.bind(("0.0.0.0", 8889))
        self.cmd_sock.settimeout(5.0)
        self.state_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.state_sock.bind(("0.0.0.0", 8890))
        self.state_sock.settimeout(0.5)
        self.video_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.video_sock.bind(("0.0.0.0", 11111))
        self.video_sock.settimeout(0.5)
        self.speed_per_unit = speed_per_unit
        self.yaw_per_unit = yaw_rate_per_unit
        K = tello_intrinsics() if K is None else np.asarray(K, float)
        self.undistort, K = make_undistorter(K, dist, 960, 720)
        self.camera = {"K": K.tolist(), "width": 960, "height": 720, "pitch_deg": pitch_deg,
                       "altitude": altitude, "dt": 1.0 / 30.0, "codec": "h264"}
        self.decoder = H264Decoder()
        self.state: dict = {}
        self._latest: LinkFrame | None = None
        self._taken = -1
        self._seq = 0
        self._cv = threading.Condition()
        self._stop = False
        self._t0 = time.monotonic()
        self._send("command")
        self._send("streamon")
        for target in (self._video_loop, self._state_loop):
            threading.Thread(target=target, daemon=True).start()
        if takeoff:
            self._send("takeoff", timeout=20.0)
            if altitude < 0.9:  # the Tello takes off to ~0.8-1.2 m; 20 cm is its least move
                self._send("down 20", timeout=10.0)

    def _send(self, text: str, timeout: float = 5.0) -> str:
        self.cmd_sock.settimeout(timeout)
        self.cmd_sock.sendto(text.encode(), TELLO)
        try:
            return self.cmd_sock.recvfrom(1024)[0].decode(errors="ignore").strip()
        except TimeoutError:
            return "timeout"

    def _state_loop(self) -> None:
        while not self._stop:
            try:
                data = self.state_sock.recvfrom(2048)[0].decode(errors="ignore")
            except (TimeoutError, OSError):
                continue
            st = {}
            for item in data.strip().split(";"):
                if ":" in item:
                    k, v = item.split(":", 1)
                    try:
                        st[k] = float(v)
                    except ValueError:
                        pass
            if "tof" in st:
                st["agl"] = st["tof"] / 100.0
            self.state = st

    def _video_loop(self) -> None:
        while not self._stop:
            try:
                data = self.video_sock.recvfrom(4096)[0]
            except (TimeoutError, OSError):
                continue
            for rgb in self.decoder.decode_stream(data):
                rgb = self.undistort(rgb)
                fr = LinkFrame(self._seq, time.monotonic() - self._t0, rgb,
                               telemetry=dict(self.state), received=time.monotonic())
                self._seq += 1
                with self._cv:
                    self._latest = fr
                    self._cv.notify_all()

    def get_frame(self, timeout: float = 1.0) -> LinkFrame | None:
        end = time.monotonic() + timeout
        with self._cv:
            while self._latest is None or self._latest.seq <= self._taken:
                left = end - time.monotonic()
                if left <= 0:
                    return None
                self._cv.wait(left)
            self._taken = self._latest.seq
            return self._latest

    def send_command(self, frame: int, v_body, yaw_rate: float, mode: str = "fly",
                     **info) -> None:
        if mode == "stop":
            self._send("rc 0 0 0 0")
            self._send("land", timeout=20.0)
            return
        clip = lambda x: int(np.clip(round(x), -100, 100))  # noqa: E731
        fwd = clip(v_body[0] / self.speed_per_unit)
        left = clip(v_body[1] / self.speed_per_unit)
        yaw = clip(-yaw_rate / self.yaw_per_unit)  # Tello: positive yaw stick = clockwise
        self.cmd_sock.sendto(f"rc {-left} {fwd} 0 {yaw}".encode(), TELLO)

    def close(self) -> None:
        try:
            self._send("rc 0 0 0 0")
            self._send("land", timeout=20.0)
            self._send("streamoff")
        finally:
            self._stop = True
            for s in (self.cmd_sock, self.state_sock, self.video_sock):
                s.close()


__all__ = ["TelloLink", "tello_intrinsics"]
