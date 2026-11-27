"""3-D voxel map: hits, free-space clearing, thin structures, exports."""

import numpy as np

from orchardscout import geometry as geo
from orchardscout.export3d import cube_mesh, height_colors, save_glb, save_ply_mesh, save_viewer
from orchardscout.voxels import VoxelConfig, VoxelMap

K = geo.intrinsics(160, 120, 75.0)
# camera at 1 m height looking along +x (OpenCV axes: x right, y down, z forward)
T = np.eye(4)
T[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
T[2, 3] = 1.0


def wall_depth(x: float) -> np.ndarray:
    return np.full((120, 160), x, np.float32)  # a fronto-parallel wall at distance x


def test_wall_is_mapped_and_cleared_when_it_moves():
    vm = VoxelMap(VoxelConfig(stride=1))
    valid = np.ones((120, 160), bool)
    for _ in range(3):
        vm.integrate(wall_depth(3.0), valid, K, T)
    c = vm.occupied()
    assert len(c) > 100
    assert np.all(np.abs(c.centres[:, 0] - 3.0) < 0.15)
    # the wall is gone: the camera now sees 6 m through where it was
    for _ in range(8):
        vm.integrate(wall_depth(6.0), valid, K, T)
    near = vm.occupied().centres
    assert not np.any(np.abs(near[:, 0] - 3.0) < 0.15)


def test_thin_pole_survives_views_through_the_gaps():
    vm = VoxelMap(VoxelConfig(stride=1))
    d = wall_depth(6.0)
    d[:, 78:82] = 2.0  # a pole 4 px wide at 2 m in front of a far wall
    valid = np.ones_like(d, bool)
    for _ in range(6):
        vm.integrate(d, valid, K, T)
    c = vm.occupied().centres
    pole = c[np.abs(c[:, 0] - 2.0) < 0.15]
    assert len(pole) >= 5  # still there after six frames


def test_colours_and_classes_are_kept():
    vm = VoxelMap(VoxelConfig(stride=2))
    rgb = np.zeros((120, 160, 3), np.uint8)
    rgb[..., 1] = 200
    lab = np.full((120, 160), 4)
    for _ in range(2):
        vm.integrate(wall_depth(3.0), np.ones((120, 160), bool), K, T, rgb=rgb, labels=lab)
    c = vm.occupied()
    assert np.all(c.cls == 4)
    assert np.allclose(c.rgb.mean(0), [0, 200, 0], atol=1)


def test_cube_mesh_drops_shared_faces_and_files_are_written(tmp_path):
    centres = np.array([[0.05, 0.05, 0.05], [0.15, 0.05, 0.05]])
    V, F, C = cube_mesh(centres, 0.1, height_colors(centres[:, 2]))
    assert len(F) == 2 * 10  # 12 faces minus the 2 shared ones, 2 triangles each
    save_glb(tmp_path / "a.glb", V, F, C)
    assert (tmp_path / "a.glb").read_bytes()[:4] == b"glTF"
    save_ply_mesh(tmp_path / "a.ply", V, F, C)
    assert (tmp_path / "a.ply").read_bytes()[:3] == b"ply"
    vm = VoxelMap(VoxelConfig(stride=2))
    for _ in range(2):
        vm.integrate(wall_depth(3.0), np.ones((120, 160), bool), K, T)
    save_viewer(tmp_path / "v.html", vm.occupied(), trajectory=np.zeros((3, 3)))
    html = (tmp_path / "v.html").read_text(encoding="utf-8")
    assert "InstancedMesh" in html and '"n":' in html


def test_scores_count_ground_and_objects():
    from orchardscout import eval3d
    from orchardscout import scene as sc

    rng = np.random.default_rng(0)
    obj = np.column_stack([rng.uniform(0, 1, 500), rng.uniform(0, 1, 500), np.full(500, 1.0)])
    obj_cls = np.full(500, sc.FOLIAGE)
    seen = np.array([[0.5, 0.5, 1.0], [5.0, 5.0, 0.0], [9.0, 9.0, 0.0]])
    recon = np.array([[0.5, 0.5, 1.05], [5.0, 5.0, 0.04], [3.0, 3.0, 1.5]])
    s = eval3d.score(recon, obj, obj_cls, seen, np.array([sc.FOLIAGE, sc.GROUND, sc.GROUND]))
    assert abs(s["precision@0.2"] - 2 / 3) < 1e-3  # the voxel floating at 1.5 m is wrong
    assert abs(s["recall@0.2"] - 2 / 3) < 1e-3  # the ground at (9, 9) was missed


def test_trunk_columns_replace_smeared_trunk_voxels():
    from orchardscout.voxels import VoxelCloud, with_trunk_columns

    smeared = np.array([[1.25, 1.05, 0.55], [3.05, 3.05, 0.05]])  # one 0.2 m off the axis
    c = VoxelCloud(smeared, np.zeros((2, 3), np.uint8), np.array([2, 1]),
                   np.ones(2, np.float32), np.ones(2, np.int64), 0.1)
    out = with_trunk_columns(c, np.array([[1.0, 1.0]]), np.array([0.2]))
    near = np.hypot(out.centres[:, 0] - 1.0, out.centres[:, 1] - 1.0)
    assert near[out.cls == 2].max() <= 0.1 + 0.08  # only the column, inside its radius
    assert (np.abs(out.centres - [3.05, 3.05, 0.05]).sum(1) < 1e-9).any()  # others kept
    assert out.centres[:, 2].max() < 1.8
