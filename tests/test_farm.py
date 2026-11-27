"""Farm world: deterministic generation, solids, meshes, terrain marks, segmentation."""

import numpy as np
import pytest

from orchardscout import scene as sc
from orchardscout.orchard import generate_layout, sample_start_pose
from orchardscout.scene import MeshBuilder, Solids, sample_surface
from orchardscout.terrain import FarmTerrain, Terrain
from orchardscout.treegen import MEASURE_HEIGHT, TreeParams, build_tree, trunk_radius_at


@pytest.fixture(scope="module")
def farm():
    return generate_layout(2, "small", world="farm")


def test_same_rows_and_trunks_as_classic(farm):
    classic = generate_layout(2, "small")
    assert np.allclose(farm.trunks[:, :2], classic.trunks[:, :2])
    assert np.allclose(farm.row_y, classic.row_y)


def test_deterministic_scene():
    a = generate_layout(4, "small", world="farm").scene
    b = generate_layout(4, "small", world="farm").scene
    assert len(a.parts) == len(b.parts)
    assert all(np.allclose(p.verts, q.verts) for p, q in zip(a.parts, b.parts, strict=True))
    assert len(a.solids) == len(b.solids)


def test_trunk_solid_and_alley_clearance(farm):
    s = farm.scene.solids
    x, y, r, _ = farm.trunks[0]
    g = farm.ground.height(x, y)
    hit = s.hit(np.array([x, y, g + MEASURE_HEIGHT]), 0.01)
    assert hit is not None and hit[0] == sc.TRUNK and hit[1] == 0
    pose = sample_start_pose(farm, np.random.default_rng(0), "alley")
    p = np.array([pose[0], pose[1], farm.ground.height(pose[0], pose[1]) + 1.0])
    assert s.hit(p, 0.18) is None
    assert farm.clearance(pose[0], pose[1]) >= 0.8


def test_flight_band_is_below_the_canopy(farm):
    assert farm.min_canopy_z() > 1.0 + 0.18


def test_tree_measure_radius_and_foliage_inside_solids():
    p = TreeParams(x=0.0, y=0.0, ground=0.3, trunk_r=0.1, canopy_base=1.9, crown_r=1.3,
                   form="leader", season="summer", fruit=10, low_branch=True)
    t = build_tree(p, np.random.default_rng(0))
    assert abs(float(trunk_radius_at(p, MEASURE_HEIGHT)) - 0.1) < 0.002
    assert len(t.blobs) >= 8 and len(t.fruit) == 10 and t.low_branch is not None
    # rendered clusters are jittered inwards: every vertex lies inside its ellipsoid
    mb = MeshBuilder()
    e = t.blobs[0]
    mb.ellipsoid(e[:3], e[3:6], np.random.default_rng(1), jitter=0.2)
    v, _, _ = mb.arrays()
    q = (((v - e[:3]) / e[3:6]) ** 2).sum(1)
    assert q.max() <= 1.0 + 1e-9
    bare = build_tree(TreeParams(0, 0, 0, 0.1, 1.9, 1.3, form="vase", season="bare"),
                      np.random.default_rng(0))
    assert len(bare.blobs) == 0 and len(bare.branches) > 6


def test_solids_shapes():
    s = Solids()
    s.add_capsule((0, 0, 0), (0, 0, 2), 0.2, 0.1, sc.TRUNK, 1)
    s.add_box((3, 0, 1), (0.5, 0.5, 1.0), None, sc.STRUCTURE, 2)
    s.add_ellipsoid((0, 3, 1), (0.5, 0.5, 0.3), sc.FOLIAGE, 3)
    s.finalize()
    assert s.hit(np.array([0.25, 0, 0.1]), 0.1) == (sc.TRUNK, 1)
    assert s.hit(np.array([0.25, 0, 1.9]), 0.1) is None  # thinner at the top
    assert s.hit(np.array([3.55, 0, 1]), 0.1) == (sc.STRUCTURE, 2)
    assert s.hit(np.array([0, 3, 1.35]), 0.1) == (sc.FOLIAGE, 3)
    assert abs(s.clearance(np.array([3.0, 0.0, 3.0])) - 1.0) < 1e-6


def test_mesh_surface_sampling_density():
    mb = MeshBuilder()
    mb.box((0, 0, 0), (0.5, 0.5, 0.5))
    v, f, _ = mb.arrays()
    pts = sample_surface(v, f, 0.05, np.random.default_rng(0))
    assert abs(len(pts) - 6.0 / 0.05 ** 2) / (6.0 / 0.05 ** 2) < 0.05
    assert np.allclose(np.abs(pts).max(axis=1), 0.5)


def test_farm_terrain_marks_and_roundtrip(farm):
    t = farm.ground
    assert isinstance(t, FarmTerrain)
    assert t.res == 0.1
    y_row, y_alley = farm.row_y[1], 0.5 * (farm.row_y[1] + farm.row_y[2])
    xs = np.linspace(-5, 5, 41)
    berm = t.height(xs, np.full_like(xs, y_row)) - t.height(xs, np.full_like(xs, y_row + 1.3))
    assert np.median(berm) > 0.02
    t2 = Terrain.from_dict(t.to_dict())
    assert isinstance(t2, FarmTerrain)
    assert np.allclose(t2.height(xs, np.full_like(xs, y_alley)),
                       t.height(xs, np.full_like(xs, y_alley)))


def test_farm_sim_segmentation_and_collision(farm):
    from orchardscout.sim import OrchardSim

    sim = OrchardSim(farm, seed=2)
    x, y, yaw = sample_start_pose(farm, np.random.default_rng(1), "alley")
    sim.reset(x, y, yaw)
    seg = sim.segmentation((120, 160))
    present = set(np.unique(seg).tolist())
    assert {sc.SKY, sc.GROUND} <= present
    assert present & {sc.TRUNK, sc.FOLIAGE}
    tx, ty, _, _ = farm.trunks[0]
    name = sim.collision_at(np.array([tx, ty, farm.ground.height(tx, ty) + 1.0]))
    assert name == "trunk0"
    sim.close()
