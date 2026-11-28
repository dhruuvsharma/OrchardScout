"""Ground-station side of the link: receive frames and telemetry, send commands.

:class:`DroneLink` is the interface the ground station uses; :class:`UdpDroneLink`
implements it for our UDP protocol (the simulated drone, or a companion computer on a real
drone running the same protocol). A background thread receives, reassembles and decodes
frames as they arrive (the H.264 decoder must see every frame in order); the ground
station takes the newest decoded frame, so when it is slower than the camera it skips
frames instead of falling behind.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .codec import make_decoder
from .transport import NetEmConfig, Reassembler, Sender, pack_json, parse, udp_socket


@dataclass
class LinkFrame:
    seq: int
    t: float  # capture time (drone clock), s
    rgb: np.ndarray
    telemetry: dict = field(default_factory=dict)
    received: float = 0.0  # wall time of arrival (ground clock)
    invalid: np.ndarray | None = None  # pixels with no image content (levelling, overlays)


def make_undistorter(K: np.ndarray, dist, width: int, height: int):
    """(undistort function, new pinhole K) for a calibrated lens; identity without ``dist``.

    The pipeline assumes a pinhole camera, so real frames are undistorted first; the new
    K keeps only valid pixels (alpha 0)."""
    import cv2

    K = np.asarray(K, float)
    if dist is None or not np.any(np.asarray(dist, float)):
        return (lambda img: img), K
    dist = np.asarray(dist, float)
    newK, _ = cv2.getOptimalNewCameraMatrix(K, dist, (width, height), 0.0)
    m1, m2 = cv2.initUndistortRectifyMap(K, dist, None, newK, (width, height), cv2.CV_16SC2)
    return (lambda img: cv2.remap(img, m1, m2, cv2.INTER_LINEAR)), newK


class DroneLink:
    """What the ground station needs from a drone."""

    camera: dict  # K, width, height, pitch_deg, altitude, dt

    def get_frame(self, timeout: float = 1.0) -> LinkFrame | None:  # newest unseen frame
        raise NotImplementedError

    def send_command(self, frame: int, v_body, yaw_rate: float, mode: str = "fly",
                     **info) -> None:
        raise NotImplementedError

    @property
    def finished(self) -> bool:
        return False

    def close(self) -> None:
        pass


class UdpDroneLink(DroneLink):
    def __init__(self, listen_port: int = 5600, drone_host: str = "127.0.0.1",
                 drone_port: int = 5602, netem: NetEmConfig | None = None,
                 hello_timeout: float = 120.0) -> None:
        self.sock = udp_socket(listen_port, host="0.0.0.0", timeout=0.05)
        self.drone = (drone_host, drone_port)
        self.sender = Sender(self.sock, netem)
        self.reasm = Reassembler()
        self.decoder = None
        self.camera: dict = {}
        self._telem: dict[int, dict] = {}
        self._latest: LinkFrame | None = None
        self._taken = -1
        self._cv = threading.Condition()
        self._stop = False
        self._bye: dict | None = None
        self.stats = {"frames": 0, "decode_fail": 0, "skipped": 0, "commands": 0,
                      "keyframe_requests": 0}
        self._last_seq = -1
        self._last_key_req = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        t0 = time.monotonic()
        while not self.camera:
            if time.monotonic() - t0 > hello_timeout:
                raise TimeoutError("no hello from the drone")
            time.sleep(0.05)

    def _run(self) -> None:
        while not self._stop:
            try:
                data, addr = self.sock.recvfrom(65536)
            except (TimeoutError, OSError):
                continue
            kind, a, *rest = (*parse(data), None)
            if kind == "json":
                msg = a
                typ = msg.get("type")
                if typ == "hello":
                    if not self.camera:
                        self.camera = msg
                        self.decoder = make_decoder(msg.get("codec", "h264"))
                    self.sender.send(pack_json({"type": "hello_ack"}), self.drone)
                elif typ == "telem":
                    self._telem[int(msg["frame"])] = msg
                    if len(self._telem) > 200:
                        for k in sorted(self._telem)[:100]:
                            del self._telem[k]
                elif typ == "bye":
                    with self._cv:
                        self._bye = msg
                        self._cv.notify_all()
            elif kind == "video" and self.decoder is not None:
                done = self.reasm.add(a, rest[0])
                if done is None:
                    continue
                seq, t, payload = done
                gap = self._last_seq >= 0 and seq > self._last_seq + 1
                rgb = self.decoder.decode(payload)
                self._last_seq = max(self._last_seq, seq)
                if gap or rgb is None:
                    # a frame was lost: the next ones reference it, so ask for a key frame
                    now = time.monotonic()
                    if now - self._last_key_req > 0.3:
                        self.sender.send(pack_json({"type": "keyframe", "frame": seq}),
                                         self.drone)
                        self._last_key_req = now
                        self.stats["keyframe_requests"] += 1
                if rgb is None:
                    self.stats["decode_fail"] += 1
                    # answer anyway, so a drone in lockstep does not wait for this frame
                    self.send_command(seq, (0.0, 0.0), 0.0, mode="hold")
                    continue
                self.stats["frames"] += 1
                fr = LinkFrame(seq, t, rgb, received=time.monotonic())
                with self._cv:
                    if self._latest is not None and self._latest.seq > self._taken:
                        self.stats["skipped"] += 1
                    self._latest = fr
                    self._cv.notify_all()

    def get_frame(self, timeout: float = 1.0) -> LinkFrame | None:
        end = time.monotonic() + timeout
        with self._cv:
            while (self._latest is None or self._latest.seq <= self._taken) and \
                    self._bye is None:
                left = end - time.monotonic()
                if left <= 0:
                    return None
                self._cv.wait(left)
            if self._latest is None or self._latest.seq <= self._taken:
                return None
            fr = self._latest
            self._taken = fr.seq
        fr.telemetry = self._telem.get(fr.seq, {})
        return fr

    def send_command(self, frame: int, v_body, yaw_rate: float, mode: str = "fly",
                     **info) -> None:
        msg = {"type": "cmd", "frame": int(frame), "vx": round(float(v_body[0]), 4),
               "vy": round(float(v_body[1]), 4), "wz": round(float(yaw_rate), 4),
               "mode": mode, **info}
        self.sender.send(pack_json(msg), self.drone)
        self.stats["commands"] += 1

    @property
    def finished(self) -> bool:
        return self._bye is not None

    @property
    def bye(self) -> dict | None:
        return self._bye

    def close(self) -> None:
        self._stop = True
        self._thread.join(timeout=1.0)
        self.sender.close()
        self.sock.close()


__all__ = ["LinkFrame", "DroneLink", "UdpDroneLink", "make_undistorter"]
