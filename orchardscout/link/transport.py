"""UDP framing for the link, and a Wi-Fi emulator on the sending side.

Video datagram: a 24-byte header ``magic 'OSV1', frame number (u32), capture time
(f64, drone clock, s), access-unit length (u32), fragment index (u16), fragment count
(u16)`` and up to ``MAX_PAYLOAD`` bytes of the encoded frame. JSON datagram: ``'OSJ1'``
followed by UTF-8 JSON (telemetry, commands, heartbeats).
"""

from __future__ import annotations

import heapq
import json
import socket
import struct
import threading
import time
from dataclasses import dataclass

import numpy as np

VIDEO_MAGIC = b"OSV1"
JSON_MAGIC = b"OSJ1"
_HDR = struct.Struct("<4sIdIHH")
MAX_PAYLOAD = 1400 - _HDR.size


def fragment(seq: int, t: float, data: bytes) -> list[bytes]:
    n = max(1, -(-len(data) // MAX_PAYLOAD))
    return [_HDR.pack(VIDEO_MAGIC, seq, t, len(data), i, n)
            + data[i * MAX_PAYLOAD:(i + 1) * MAX_PAYLOAD] for i in range(n)]


def pack_json(msg: dict) -> bytes:
    return JSON_MAGIC + json.dumps(msg, separators=(",", ":")).encode()


def parse(datagram: bytes):
    """('video', (seq, t, total, idx, count), payload) or ('json', dict) or (None, None)."""
    if datagram[:4] == VIDEO_MAGIC and len(datagram) >= _HDR.size:
        _, seq, t, total, idx, cnt = _HDR.unpack_from(datagram)
        return "video", (seq, t, total, idx, cnt), datagram[_HDR.size:]
    if datagram[:4] == JSON_MAGIC:
        try:
            return "json", json.loads(datagram[4:].decode())
        except ValueError:
            return None, None
    return None, None


class Reassembler:
    """Collects fragments into frames; incomplete frames older than ``max_age`` frames
    behind the newest are given up (a lost datagram loses the frame)."""

    def __init__(self, max_age: int = 5) -> None:
        self.parts: dict[int, dict] = {}
        self.max_age = max_age
        self.newest = -1
        self.completed = 0
        self.lost = 0
        self._done: set[int] = set()  # recently completed frames (ignore resent copies)

    def add(self, hdr: tuple, payload: bytes) -> tuple[int, float, bytes] | None:
        seq, t, total, idx, cnt = hdr
        if seq in self._done:
            return None
        f = self.parts.setdefault(seq, {"t": t, "n": cnt, "total": total, "p": {}})
        f["p"][idx] = payload
        out = None
        if len(f["p"]) == f["n"]:
            data = b"".join(f["p"][i] for i in range(f["n"]))
            del self.parts[seq]
            if len(data) == total:
                self.completed += 1
                self._done.add(seq)
                if len(self._done) > 256:
                    self._done = {s for s in self._done if s > seq - 128}
                out = (seq, t, data)
        self.newest = max(self.newest, seq)
        for s in [s for s in self.parts if s < self.newest - self.max_age]:
            del self.parts[s]
            self.lost += 1
        return out


@dataclass
class NetEmConfig:
    """Wi-Fi emulation on the sending side (all zero: a perfect link)."""

    delay_ms: float = 0.0
    jitter_ms: float = 0.0
    loss: float = 0.0  # probability that a datagram is lost
    burst: float = 0.0  # probability that a loss continues into the next datagram
    bandwidth_kbps: float = 0.0  # 0: unlimited

    @property
    def active(self) -> bool:
        return any((self.delay_ms, self.jitter_ms, self.loss, self.bandwidth_kbps))

    @classmethod
    def wifi(cls) -> NetEmConfig:
        """A fair small-drone Wi-Fi link at tens of metres: 30 ms +- 10 ms, 1 % loss in
        short bursts, 8 Mbit/s."""
        return cls(delay_ms=30.0, jitter_ms=10.0, loss=0.01, burst=0.3, bandwidth_kbps=8000)


class Sender:
    """UDP sender with optional emulated delay, jitter, loss and bandwidth."""

    def __init__(self, sock: socket.socket, config: NetEmConfig | None = None,
                 seed: int = 0) -> None:
        self.sock = sock
        self.cfg = config or NetEmConfig()
        self.rng = np.random.default_rng(seed)
        self._queue: list[tuple[float, int, bytes, tuple]] = []
        self._n = 0
        self._last_release = 0.0
        self._next_free = 0.0
        self._in_loss = False
        self._lock = threading.Condition()
        self.stats = {"sent": 0, "dropped": 0, "bytes": 0}
        self._stop = False
        self._thread = None
        if self.cfg.active:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def send(self, data: bytes, addr: tuple) -> bool:
        """Send (or schedule) one datagram; False if the emulator dropped it."""
        c = self.cfg
        self.stats["bytes"] += len(data)
        if c.loss > 0:
            p = c.burst if self._in_loss else c.loss
            self._in_loss = bool(self.rng.random() < p)
            if self._in_loss:
                self.stats["dropped"] += 1
                return False
        if self._thread is None:
            self.sock.sendto(data, addr)
            self.stats["sent"] += 1
            return True
        now = time.monotonic()
        release = now + max(0.0, (c.delay_ms + c.jitter_ms * self.rng.standard_normal())
                            / 1000.0)
        if c.bandwidth_kbps > 0:
            self._next_free = max(self._next_free, now) + len(data) * 8 / (c.bandwidth_kbps
                                                                           * 1000.0)
            release = max(release, self._next_free)
        release = max(release, self._last_release)  # keep the order
        self._last_release = release
        with self._lock:
            heapq.heappush(self._queue, (release, self._n, data, addr))
            self._n += 1
            self._lock.notify()
        return True

    def _run(self) -> None:
        while not self._stop:
            with self._lock:
                while not self._queue and not self._stop:
                    self._lock.wait(0.1)
                if self._stop:
                    return
                release, _, data, addr = self._queue[0]
                wait = release - time.monotonic()
                if wait > 0:
                    self._lock.wait(min(wait, 0.05))
                    continue
                heapq.heappop(self._queue)
            try:
                self.sock.sendto(data, addr)
                self.stats["sent"] += 1
            except OSError:
                pass

    def close(self) -> None:
        self._stop = True
        if self._thread is not None:
            with self._lock:
                self._lock.notify_all()
            self._thread.join(timeout=1.0)


def udp_socket(port: int = 0, host: str = "127.0.0.1", timeout: float | None = 0.02
               ) -> socket.socket:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
    s.bind((host, port))
    s.settimeout(timeout)
    return s


__all__ = ["VIDEO_MAGIC", "JSON_MAGIC", "MAX_PAYLOAD", "fragment", "pack_json", "parse",
           "Reassembler", "NetEmConfig", "Sender", "udp_socket"]
