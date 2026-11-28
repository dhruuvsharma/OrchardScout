"""Flight recorder (dashboard video data) and the perspective cube view."""

import json
from types import SimpleNamespace

import numpy as np

from orchardscout.export3d import exposed_faces, height_colors, render_view
from orchardscout.record import (
    TILE,
    TILES,
    FlightRecorder,
    filter_tiles,
    load_cloud,
    mosaic,
    split_mosaic,
)
from orchardscout.voxels import VoxelCloud


def _info(h=240, w=320):
    rng = np.random.default_rng(0)
    return SimpleNamespace(
        labels=rng.integers(-1, 8, (2 * h, 2 * w)), exg=rng.normal(0, 0.2, (h, w)),
        vertical_edges=rng.random((h, w)), gray_eq=rng.integers(0, 255, (h, w), np.uint8),
        normals=np.dstack([np.zeros((h, w)), np.zeros((h, w)), -np.ones((h, w))]),
        height=rng.random((h, w)) * 3, flow=rng.normal(0, 3, (h, w, 2)).astype(np.float32),
        parallax_depth=np.full((h, w), np.nan), quality={}, vegetation=np.zeros((h, w), bool))


def test_filter_tiles_mosaic_roundtrip():
    gray = np.full((480, 640), 128, np.uint8)
    tiles = filter_tiles(_info(), gray)
    assert list(tiles) == list(TILES)
    assert all(t.shape == (*TILE, 3) and t.dtype == np.uint8 for t in tiles.values())
    back = split_mosaic(mosaic(tiles))
    assert all(np.array_equal(back[k], tiles[k]) for k in TILES)


def test_recorder_writes_frames_and_voxels(tmp_path):
    rec = FlightRecorder(tmp_path / "rec", {"model": "x"}, voxel_every=1)
    rgb = np.zeros((480, 640, 3), np.uint8)
    depth = np.full((480, 640), 2.5, np.float32)
    rec.frame(1, rgb, depth, rgb[..., 0], _info(), np.zeros((50, 50, 3), np.uint8), {"n": 1})
    c = np.array([[0.05, 0.05, 0.05], [0.15, 0.05, 0.05]])
    rec.voxels(1, VoxelCloud(c, np.zeros((2, 3), np.uint8), np.array([1, 2]),
                             np.ones(2, np.int32), np.ones(2), 0.1))
    rec.close()
    d = tmp_path / "rec"
    assert json.loads((d / "meta.json").read_text())["tiles"] == list(TILES)
    assert (d / "filters" / "00001.jpg").exists() and (d / "map" / "00001.jpg").exists()
    import cv2

    mm = cv2.imread(str(d / "depth" / "00001.png"), cv2.IMREAD_UNCHANGED)
    assert mm.dtype == np.uint16 and mm[0, 0] == 2500
    cen, _, cls, v = load_cloud(d / "vox" / "00001.npz")
    assert v == 0.1 and np.allclose(cen, c) and list(cls) == [1, 2]


def test_exposed_faces_and_view():
    g = np.stack(np.meshgrid(*[np.arange(3)] * 3, indexing="ij"), -1).reshape(-1, 3)
    c = (g + 0.5) * 0.1
    ex = exposed_faces(c, 0.1)
    centre = np.all(g == 1, axis=1)
    assert not ex[centre].any() and ex[~centre].any(axis=1).all()
    img = render_view(c, height_colors(c[:, 2]), 0.1, eye=(1.0, -1.0, 1.0),
                      target=(0.15, 0.15, 0.15), size=(120, 160), exposed=ex, fog=None)
    assert img.shape == (120, 160, 3)
    assert (np.abs(img.astype(int) - [17, 21, 26]).sum(-1) > 30).mean() > 0.02  # cubes drawn
    empty = render_view(c, height_colors(c[:, 2]), 0.1, eye=(1.0, -1.0, 1.0),
                        target=(3.0, -3.0, 1.0), size=(60, 80), fog=None)
    assert (empty == [17, 21, 26]).all()  # looking away: nothing drawn
