"""Calibrate a camera from a video of a printed checkerboard (phone, Tello, any camera).

Film the board for ~20 s from different angles and distances, filling different parts of
the image, with focus and exposure locked (the real-video-test checklist). Then:

    python scripts/calibrate_camera.py board.mp4 --cols 9 --rows 6 --square 0.025 \\
        --pitch 5 --altitude 1.0 --out phone.json

``--cols`` / ``--rows`` count the *inner* corners. The JSON (K, distortion, image size,
mount pitch, flight height, reprojection error) is what ``ground_station.py --calib``
reads; frames are undistorted with it before the pipeline sees them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--cols", type=int, default=9)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--square", type=float, default=0.025, help="square size, m")
    ap.add_argument("--every", type=int, default=10, help="try every n-th frame")
    ap.add_argument("--max-views", type=int, default=60)
    ap.add_argument("--pitch", type=float, default=5.0, help="mount pitch, deg down")
    ap.add_argument("--altitude", type=float, default=1.0, help="flight height, m")
    ap.add_argument("--out", default="camera.json")
    args = ap.parse_args()

    pattern = (args.cols, args.rows)
    objp = np.zeros((args.cols * args.rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * args.square
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.video}")
    obj, img, size, n = [], [], None, 0
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    while len(img) < args.max_views:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        if n % args.every:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        found, corners = cv2.findChessboardCorners(
            gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if found:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)
            obj.append(objp)
            img.append(corners)
    if len(img) < 8:
        raise SystemExit(f"only {len(img)} views with the board found; need 8 or more")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj, img, size, None, None)
    fov = np.degrees(2 * np.arctan(np.array(size) / (2 * np.array([K[0, 0], K[1, 1]]))))
    out = {"K": K.tolist(), "dist": dist.ravel().tolist(), "width": size[0],
           "height": size[1], "pitch_deg": args.pitch, "altitude": args.altitude,
           "rms_px": round(float(rms), 3), "views": len(img),
           "fov_deg": [round(float(v), 1) for v in fov]}
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    if rms > 1.0:
        print("warning: reprojection error above 1 px; film more varied views")


if __name__ == "__main__":
    main()
