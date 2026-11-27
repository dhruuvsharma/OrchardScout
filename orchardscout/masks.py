"""Pixel masks computed from the camera image and the predicted depth (no ground truth)."""

from __future__ import annotations

import cv2
import numpy as np


def sky_mask(rgb: np.ndarray, overcast: bool = True,
             horizon_row: float | None = None) -> np.ndarray:
    """True where the pixel is sky.

    Clear sky: a colour rule (bright, blue above red and green), which grass, leaves, bark
    and soil never satisfy. Overcast sky is grey, so with ``overcast`` a second rule adds
    regions of pixels that are bright, unsaturated and smooth (camera noise only, no
    texture) and either reach the top or sides of the image, or lie wholly above
    ``horizon_row`` (sky seen through gaps between crowns): leaves, bark and grass are
    textured or saturated, and a bright grey patch on the ground is below the horizon. The
    result then grows into adjacent bright grey pixels, which fail the texture test only
    because their window overlaps a leaf edge. The depth network gives sky a finite depth,
    so these pixels must be removed before mapping. On real footage a segmentation network
    would be more robust (white buildings, poles against the sky).
    """
    img = rgb.astype(np.int16)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    sky = (b > r + 15) & (b >= g) & (b > 150)
    if overcast:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        bright = hsv[..., 2] > 140
        grey = hsv[..., 1] < 50
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        m1 = cv2.blur(gray, (7, 7))
        m2 = cv2.blur(gray * gray, (7, 7))
        smooth = (m2 - m1 * m1) < 36.0  # local std below 6 grey levels
        cand = (bright & grey & smooth) | sky
        n, lab, st, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8),
                                                         connectivity=4)
        h = rgb.shape[0]
        border = np.concatenate([lab[0], lab[: h // 2, 0], lab[: h // 2, -1]])
        keep = np.zeros(n, bool)
        keep[np.unique(border[border > 0])] = True
        if horizon_row is not None:  # bottom edge of the region above the horizon
            above = (st[:, cv2.CC_STAT_TOP] + st[:, cv2.CC_STAT_HEIGHT] < horizon_row)
            keep |= above & (st[:, cv2.CC_STAT_AREA] >= 20)
        keep[0] = False
        sky = sky | keep[lab]
        grow = bright & grey
        for _ in range(4):
            sky = sky | (cv2.dilate(sky.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & grow
    sky = cv2.morphologyEx(sky.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return sky.astype(bool)


def depth_edge_mask(
    depth: np.ndarray, ratio: float = 1.15, size: int = 5, max_rel_grad: float = 0.05
) -> np.ndarray:
    """True near depth discontinuities (silhouettes of trunks and crowns).

    A network smooths a depth step into a ramp several pixels wide. Pixels on the ramp
    ("flying pixels") get a depth between foreground and background and would appear as
    ghost objects in the gap, so two tests are used: the max/min ratio in a window, and
    the depth gradient relative to depth (per pixel). Ground and trunk surfaces stay well
    below ``max_rel_grad`` within mapping range; ramps exceed it.
    """
    k = np.ones((size, size), np.uint8)
    d = depth.astype(np.float32)
    hi = cv2.dilate(d, k)
    lo = cv2.erode(d, k)
    edge = hi > ratio * np.maximum(lo, 1e-3)
    gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    rel = np.sqrt(gx**2 + gy**2) / np.maximum(d, 1e-3)
    ramp = cv2.dilate((rel > max_rel_grad).astype(np.uint8), np.ones((3, 3), np.uint8))
    return edge | ramp.astype(bool)
