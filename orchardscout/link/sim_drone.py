"""The simulated drone as a network peer: it streams its camera and telemetry over UDP and
flies the velocity commands that come back, like a real drone with a Wi-Fi link.

Timing modes:

* ``lockstep``: the simulation advances one camera period per command, so the ground
  station may take as long as it needs per frame (any model size, reproducible flight).
  The command computed from frame k is flown in the period after frame k, exactly as in
  ``run_explore.py``; the simulator adds its own control latency on top. A frame that the
  camera or the emulated link loses gets no command: the drone flies on with the last one.
* ``realtime``: the simulation runs on the wall clock (``time_scale`` < 1 slows the world
  down, to emulate a faster ground computer). The drone always flies the newest command;
  if none arrives for ``cmd_timeout`` it hovers (as PX4 offboard mode does), and if the
  ground station is silent for ``link_lost_s`` it stops the flight.

Telemetry per frame: rangefinder height above the ground, IMU attitude (roll, pitch, yaw),
battery. The agent itself uses only the images and the flight height; the rest is logged.
Ground truth (true poses, collisions) stays in this process and is written to a log file
for evaluation only.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .codec import make_encoder
from .transport import NetEmConfig, Sender, fragment, pack_json, parse, udp_socket


@dataclass
class SimDroneConfig:
    ground_host: str = "127.0.0.1"
    video_port: int = 5600  # ground station listens here (video + telemetry)
    cmd_port: int = 5602  # the drone listens here (commands, heartbeats)
    codec: str = "h264"
    bitrate_kbps: int = 1200
    gop: int = 10
    mode: str = "lockstep"  # or "realtime"
    time_scale: float = 1.0  # realtime mode: sim seconds per wall second
    cmd_timeout: float = 0.5  # s (drone time) without a command: hover
    link_lost_s: float = 10.0  # s (wall) without a message from the ground: stop
    lock_timeout_s: float = 300.0  # lockstep: longest wait for one command (wall)
    rto_s: float = 1.0  # lockstep: resend an unanswered frame after this long (wall) ...
    max_resends: int = 5  # ... at most this often
    max_steps: int = 30000
    netem: NetEmConfig = field(default_factory=NetEmConfig)
    cmd_loss: float = 0.0  # share of commands lost on the way up
    seed: int = 0


class SimDroneServer:
    def __init__(self, sim, config: SimDroneConfig | None = None) -> None:
        self.sim = sim
        self.cfg = config or SimDroneConfig()
        c = self.cfg
        self.sock = udp_socket(c.cmd_port, timeout=0.005)
        self.sender = Sender(self.sock, c.netem, seed=c.seed)
        self.ground = (c.ground_host, c.video_port)
        cam = sim.cam_cfg
        self.enc = make_encoder(c.codec, cam.width, cam.height, 1.0 / sim.drone_cfg.dt,
                                c.bitrate_kbps, c.gop)
        self.rng = np.random.default_rng([c.seed, 777])
        self.cmd = {"vx": 0.0, "vy": 0.0, "wz": 0.0, "mode": "hover", "frame": -1}
        self.cmd_time = -1e9  # drone time of the last command
        self.last_heard = time.monotonic()
        self.log: dict = {"steps": [], "frames_sent": 0, "frames_lost_camera": 0,
                          "frames_lost_link": 0, "commands": 0, "commands_lost": 0,
                          "latency_frames": [], "latency_ms": [], "hover_steps": 0,
                          "status": "running"}
        self._sent_wall: dict[int, float] = {}
        self.ack_frame = -1
        self._force_key = False
        self._last_packets: list[bytes] = []

    # ------------------------------------------------------------------ messages
    def hello(self) -> dict:
        s = self.sim
        return {"type": "hello", "K": s.K.tolist(), "width": s.cam_cfg.width,
                "height": s.cam_cfg.height, "pitch_deg": s.cam_cfg.pitch_deg,
                "altitude": s.drone_cfg.altitude, "dt": s.drone_cfg.dt,
                "codec": self.cfg.codec, "mode": self.cfg.mode}

    def _poll(self, wait_s: float = 0.0) -> None:
        """Read every waiting datagram (for up to ``wait_s``)."""
        end = time.monotonic() + wait_s
        while True:
            try:
                data, _ = self.sock.recvfrom(65536)
            except (TimeoutError, OSError):
                if time.monotonic() >= end:
                    return
                continue
            kind, msg = parse(data)
            if kind != "json":
                continue
            self.last_heard = time.monotonic()
            if msg.get("type") == "cmd":
                # lockstep sync counts every command that arrived, even one the emulated
                # link then loses (otherwise both sides would wait for each other)
                self.ack_frame = max(self.ack_frame, int(msg.get("frame", -1)))
                if msg.get("mode") == "hold":  # the ground could not use that frame
                    self.log["holds"] = self.log.get("holds", 0) + 1
                    continue
                if self.cfg.cmd_loss > 0 and self.rng.random() < self.cfg.cmd_loss:
                    self.log["commands_lost"] += 1
                    continue
                if msg.get("frame", -1) >= self.cmd.get("frame", -1):
                    self.cmd = msg
                    self.cmd_time = self.sim.t
                    self.log["commands"] += 1
                    k = int(msg.get("frame", -1))
                    if k in self._sent_wall:
                        self.log["latency_ms"].append(
                            round(1000 * (time.monotonic() - self._sent_wall.pop(k)), 1))
            elif msg.get("type") == "hello_ack":
                self._acked = True
            elif msg.get("type") == "keyframe":  # the ground lost a frame: resynchronise
                self._force_key = True
                self.log["keyframe_requests"] = self.log.get("keyframe_requests", 0) + 1

    def _send_frame(self, k: int) -> bool:
        s = self.sim
        rgb = s.rgb()
        data = self.enc.encode(rgb, key=self._force_key)
        self._force_key = False
        st = s.state
        agl = st.pos[2] - s.ground_height(*st.pos[:2])
        telem = {"type": "telem", "frame": k, "t": round(s.t, 3),
                 "agl": round(float(agl + 0.01 * self.rng.standard_normal()), 3),
                 "roll": round(float(st.roll), 4), "pitch": round(float(st.pitch), 4),
                 "yaw": round(float(st.yaw), 4), "battery": 1.0, "bytes": len(data)}
        self._last_packets = [pack_json(telem)] + fragment(k, s.t, data)
        ok = True
        for i, d in enumerate(self._last_packets):  # telemetry before the frame it describes
            sent = self.sender.send(d, self.ground)
            ok &= sent or i == 0
        self._sent_wall[k] = time.monotonic()
        self.log["frames_sent"] += 1
        if not ok:
            self.log["frames_lost_link"] += 1
        return ok

    # ------------------------------------------------------------------ main loop
    def run(self) -> dict:
        c, s = self.cfg, self.sim
        self._acked = False
        t0 = time.monotonic()
        while not self._acked:  # handshake: camera model and flight height
            self.sender.send(pack_json(self.hello()), self.ground)
            self._poll(0.2)
            if time.monotonic() - t0 > 120:
                self.log["status"] = "no_ground_station"
                return self.log
        self.last_heard = time.monotonic()
        next_tick = time.monotonic()
        for k in range(c.max_steps):
            delivered = False
            self._last_packets = []
            if s.drop_frame():
                self.log["frames_lost_camera"] += 1
            else:
                delivered = self._send_frame(k)
            self._log_step(k)
            if c.mode == "lockstep":
                if delivered or self._last_packets:
                    # wait for the answer; if none comes within rto, send the frame again
                    # (like a retransmission timer: the drone cannot know what was lost)
                    t_wait = t_sent = tick = time.monotonic()
                    tries = 0
                    while self.ack_frame < k:
                        self._poll(0.02)
                        now = time.monotonic()
                        if now - tick > 5.0:  # this process was suspended (GPU watchdog):
                            t_wait += now - tick  # time frozen is not time waited
                            t_sent = now
                        tick = now
                        if now - t_sent > c.rto_s and tries < c.max_resends:
                            for d in self._last_packets:
                                self.sender.send(d, self.ground)
                            tries += 1
                            t_sent = now
                            self.log["resends"] = self.log.get("resends", 0) + 1
                        elif tries >= c.max_resends and now - t_sent > c.rto_s:
                            break  # give up on this frame: fly on with the last command
                        if now - t_wait > c.lock_timeout_s:
                            self.log["status"] = "ground_timeout"
                            return self._finish()
                else:
                    self._poll(0.0)
            else:
                next_tick += s.drone_cfg.dt / c.time_scale
                self._poll(max(0.0, next_tick - time.monotonic()))
                if time.monotonic() - self.last_heard > c.link_lost_s:
                    self.log["status"] = "link_lost"
                    return self._finish()
            if self.cmd.get("mode") == "stop":
                self.log["status"] = str(self.cmd.get("status", "done"))
                return self._finish()
            fresh = s.t - self.cmd_time <= c.cmd_timeout + 1e-9
            if fresh and self.cmd.get("mode") == "fly":
                v, w = (self.cmd["vx"], self.cmd["vy"]), self.cmd["wz"]
                self.log["latency_frames"].append(k - int(self.cmd.get("frame", k)))
            else:
                v, w = (0.0, 0.0), 0.0  # hover: no fresh command
                self.log["hover_steps"] += 1
            s.step(v, w)
        self.log["status"] = "max_steps"
        return self._finish()

    def _log_step(self, k: int) -> None:
        s = self.sim
        T = s.T_world_cam()
        self.log["steps"].append({"frame": k, "t": round(s.t, 3),
                                  "pos": [round(float(v), 4) for v in s.state.pos],
                                  "yaw": round(float(s.state.yaw), 5),
                                  "T_world_cam": np.round(T, 5).tolist(),
                                  # running totals, for the dashboard video
                                  "resends": self.log.get("resends", 0),
                                  "lost_link": self.log["frames_lost_link"],
                                  "dropped": self.sender.stats["dropped"],
                                  "contacts": len(s.collisions)})

    def _finish(self) -> dict:
        s = self.sim
        self.log.update({"distance_m": round(float(s.distance), 2), "sim_time_s": round(s.t, 2),
                         "collisions": [(round(t, 2), n) for t, n in s.collisions],
                         "link": dict(self.sender.stats)})
        for _ in range(3):  # tell the ground station the flight is over
            self.sender.send(pack_json({"type": "bye", "status": self.log["status"]}),
                             self.ground)
        time.sleep(0.2)
        self.sender.close()
        self.sock.close()
        return self.log


__all__ = ["SimDroneConfig", "SimDroneServer"]
