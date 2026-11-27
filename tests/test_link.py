"""Drone link: framing, loss emulation, and a short lockstep flight over UDP loopback."""

import threading

import numpy as np

from orchardscout.link.codec import JpegDecoder, JpegEncoder
from orchardscout.link.transport import (
    NetEmConfig,
    Reassembler,
    Sender,
    fragment,
    pack_json,
    parse,
    udp_socket,
)


def test_fragment_and_reassemble_in_any_order():
    data = bytes(np.random.default_rng(0).integers(0, 256, 5000, dtype=np.uint8))
    parts = fragment(7, 1.5, data)
    assert len(parts) == 4
    r = Reassembler()
    out = None
    for p in reversed(parts):
        kind, hdr, payload = parse(p)
        assert kind == "video"
        out = r.add(hdr, payload) or out
    assert out == (7, 1.5, data)


def test_a_lost_fragment_loses_the_frame():
    r = Reassembler(max_age=2)
    parts = fragment(1, 0.0, b"x" * 3000)
    for p in parts[:-1]:
        _, hdr, payload = parse(p)
        assert r.add(hdr, payload) is None
    for k in range(2, 6):  # newer frames arrive whole
        for p in fragment(k, 0.0, b"y" * 10):
            _, hdr, payload = parse(p)
            r.add(hdr, payload)
    assert r.lost == 1 and r.completed == 4


def test_json_messages_and_loss_rate():
    kind, msg = parse(pack_json({"type": "cmd", "vx": 0.5}))
    assert kind == "json" and msg["vx"] == 0.5
    a = udp_socket()
    s = Sender(a, NetEmConfig(loss=0.2), seed=1)
    sent = sum(s.send(b"x", ("127.0.0.1", 9)) for _ in range(2000))
    assert 0.75 < sent / 2000 < 0.85
    s.close()
    a.close()


def test_jpeg_codec_roundtrip():
    img = np.zeros((48, 64, 3), np.uint8)
    img[:, 32:] = (200, 50, 20)
    out = JpegDecoder().decode(JpegEncoder(64, 48, quality=95).encode(img))
    assert out.shape == img.shape and np.abs(out.astype(int) - img).mean() < 4


def test_lockstep_flight_over_loopback():
    from orchardscout.link.ground import UdpDroneLink
    from orchardscout.link.sim_drone import SimDroneConfig, SimDroneServer
    from orchardscout.orchard import generate_layout, sample_start_pose
    from orchardscout.sim import CameraConfig, OrchardSim

    lay = generate_layout(1, "small")
    sim = OrchardSim(lay, camera=CameraConfig(width=160, height=120), seed=1)
    sim.reset(*sample_start_pose(lay, np.random.default_rng(1), "alley"))
    vport, cport = 47611, 47612
    server = SimDroneServer(sim, SimDroneConfig(video_port=vport, cmd_port=cport,
                                                codec="jpeg", max_steps=6))
    result = {}
    def fly() -> None:
        result.update(server.run())
        sim.close()  # GL contexts must be released on the thread that made them

    th = threading.Thread(target=fly, daemon=True)
    th.start()
    link = UdpDroneLink(vport, "127.0.0.1", cport, hello_timeout=20.0)
    assert link.camera["width"] == 160
    seen = []
    for _ in range(6):
        fr = link.get_frame(timeout=10.0)
        assert fr is not None and fr.rgb.shape == (120, 160, 3)
        assert fr.telemetry.get("frame") == fr.seq
        seen.append(fr.seq)
        link.send_command(fr.seq, (0.5, 0.0), 0.0)
    th.join(timeout=20.0)
    link.close()
    assert seen == list(range(6))
    assert result["status"] == "max_steps" and result["commands"] == 6
    assert result["distance_m"] > 0.05


def test_video_file_source_and_undistortion(tmp_path):
    import json

    import cv2

    from orchardscout.link.ground import make_undistorter
    from orchardscout.link.video_file import VideoFileLink

    path = str(tmp_path / "v.avi")
    wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    for k in range(9):
        img = np.full((240, 320, 3), 40 * (k % 5), np.uint8)
        wr.write(img)
    wr.release()
    K = np.array([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]])
    cal = tmp_path / "cam.json"
    cal.write_text(json.dumps({"K": K.tolist(), "dist": [-0.2, 0.05, 0, 0, 0],
                               "width": 320, "height": 240, "pitch_deg": 7.0}))
    link = VideoFileLink(path, cal, every=3, resize_width=160)
    assert link.camera["width"] == 160 and link.camera["pitch_deg"] == 7.0
    frames = []
    while (fr := link.get_frame()) is not None:
        frames.append(fr)
    assert len(frames) == 3 and frames[0].rgb.shape == (120, 160, 3) and link.finished
    f, K2 = make_undistorter(K, None, 320, 240)
    assert np.allclose(K2, K) and f(np.zeros((2, 2))) is not None


def test_lossy_h264_lockstep_recovers_with_key_frames():
    import pytest

    from orchardscout.link.codec import h264_available

    if not h264_available():
        pytest.skip("PyAV with libx264 not installed")
    from orchardscout.link.ground import UdpDroneLink
    from orchardscout.link.sim_drone import SimDroneConfig, SimDroneServer
    from orchardscout.orchard import generate_layout, sample_start_pose
    from orchardscout.sim import CameraConfig, OrchardSim

    lay = generate_layout(1, "small")
    sim = OrchardSim(lay, camera=CameraConfig(width=160, height=120), seed=1)
    sim.reset(*sample_start_pose(lay, np.random.default_rng(1), "alley"))
    vport, cport = 47621, 47622
    server = SimDroneServer(sim, SimDroneConfig(video_port=vport, cmd_port=cport, codec="h264",
                                                max_steps=40, lock_timeout_s=20.0,
                                                bitrate_kbps=300, netem=NetEmConfig(loss=0.15),
                                                rto_s=0.2, seed=3))
    result = {}

    def fly() -> None:
        result.update(server.run())
        sim.close()

    th = threading.Thread(target=fly, daemon=True)
    th.start()
    link = UdpDroneLink(vport, "127.0.0.1", cport, hello_timeout=20.0)
    got = 0
    while not link.finished:
        fr = link.get_frame(timeout=5.0)
        if fr is None:
            continue
        got += 1
        link.send_command(fr.seq, (0.3, 0.0), 0.0)
    th.join(timeout=30.0)
    link.close()
    assert result["status"] == "max_steps"  # no deadlock after lost frames
    assert result["frames_lost_link"] > 0 and result.get("resends", 0) > 0
    assert got >= 35  # resent frames arrive; the decoder never loses its reference
