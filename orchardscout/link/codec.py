"""Video codecs for the link: H.264 (PyAV / FFmpeg, like real drones) or JPEG (OpenCV).

H.264 is set up for low latency: no B-frames, x264 ``ultrafast`` + ``zerolatency``, a key
frame every ``gop`` frames (so a lost frame corrupts the picture only until the next key
frame), and a fixed bit rate like a Wi-Fi video link.
"""

from __future__ import annotations

import cv2
import numpy as np


def h264_available() -> bool:
    try:
        import av

        return "libx264" in av.codecs_available and "h264" in av.codecs_available
    except Exception:  # noqa: BLE001
        return False


class H264Encoder:
    name = "h264"

    def __init__(self, width: int, height: int, fps: float = 10.0,
                 bitrate_kbps: int = 2500, gop: int = 10) -> None:
        import av

        self.av = av
        c = av.CodecContext.create("libx264", "w")
        c.width, c.height = width, height
        c.pix_fmt = "yuv420p"
        c.bit_rate = bitrate_kbps * 1000
        c.framerate = int(round(fps))
        c.gop_size = gop
        c.max_b_frames = 0
        c.options = {"preset": "ultrafast", "tune": "zerolatency", "forced-idr": "1",
                     "x264-params": f"keyint={gop}:min-keyint={gop}:scenecut=0"}
        self.ctx = c
        self.n = 0

    def encode(self, rgb: np.ndarray, key: bool = False) -> bytes:
        """One frame -> one access unit; ``key`` forces a key frame (after a loss)."""
        fr = self.av.VideoFrame.from_ndarray(rgb, format="rgb24")
        if key:
            from av.video.frame import PictureType

            fr.pict_type = PictureType.I
        fr.pts = self.n
        self.n += 1
        return b"".join(bytes(p) for p in self.ctx.encode(fr))


class H264Decoder:
    name = "h264"

    def __init__(self) -> None:
        import av

        self.av = av
        self.ctx = av.CodecContext.create("h264", "r")

    def decode(self, data: bytes) -> np.ndarray | None:
        """One access unit -> RGB image (None if the decoder has nothing to show)."""
        out = None
        try:
            for f in self.ctx.decode(self.av.Packet(data)):
                out = f.to_ndarray(format="rgb24")
        except self.av.error.InvalidDataError:
            return None
        return out

    def decode_stream(self, data: bytes) -> list[np.ndarray]:
        """Raw Annex-B bytes in arbitrary pieces (Tello) -> any complete frames."""
        frames = []
        try:
            for pkt in self.ctx.parse(data):
                for f in self.ctx.decode(pkt):
                    frames.append(f.to_ndarray(format="rgb24"))
        except self.av.error.InvalidDataError:
            pass
        return frames


class JpegEncoder:
    name = "jpeg"

    def __init__(self, width: int, height: int, quality: int = 80, **_) -> None:
        self.quality = quality

    def encode(self, rgb: np.ndarray, key: bool = False) -> bytes:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        return buf.tobytes() if ok else b""


class JpegDecoder:
    name = "jpeg"

    def decode(self, data: bytes) -> np.ndarray | None:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def make_encoder(codec: str, width: int, height: int, fps: float, bitrate_kbps: int,
                 gop: int = 10):
    if codec == "h264":
        return H264Encoder(width, height, fps, bitrate_kbps, gop)
    if codec == "jpeg":
        return JpegEncoder(width, height)
    raise ValueError(f"unknown codec {codec!r}")


def make_decoder(codec: str):
    return H264Decoder() if codec == "h264" else JpegDecoder()


__all__ = ["h264_available", "H264Encoder", "H264Decoder", "JpegEncoder", "JpegDecoder",
           "make_encoder", "make_decoder"]
