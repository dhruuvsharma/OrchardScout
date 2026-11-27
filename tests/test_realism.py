"""The realistic world: terrain, tree classes, bushes, branches and real-world effects."""

import mujoco
import numpy as np
import pytest

from orchardscout.orchard import (
    CLASS_DIAMETER_BOUNDS,
    OrchardLayout,
    classify_diameter,
    generate_layout,
    sample_start_pose,
)
from orchardscout.sim import OrchardSim, RealismConfig
from orchardscout.terrain import Terrain


@pytest.fixture(scope="module")
def world():
    lay = generate_layout(4, "small", world="realistic")
    sim = OrchardSim(lay, seed=4, realism=RealismConfig.on())
    yield lay, sim
    sim.close()


def test_realistic_keeps_the_classic_trunk_positions():
    for seed in range(5):
        a = generate_layout(seed, "medium")
        b = generate_layout(seed, "medium", world="realistic")
        np.testing.assert_array_equal(a.trunks[:, :2], b.trunks[:, :2])
        c = generate_layout(seed, "medium", world="realistic")
        np.testing.assert_array_equal(b.trunks, c.trunks)
        np.testing.assert_array_equal(b.bushes, c.bushes)
        np.testing.assert_array_equal(b.branches, c.branches)


def test_tree_classes_follow_trunk_diameter():
    seen = set()
    for seed in range(12):
        lay = generate_layout(seed, "small", world="realistic")
        np.testing.assert_array_equal(classify_diameter(2 * lay.trunks[:, 2]), lay.tree_class)
        seen |= set(lay.tree_class.tolist())
        assert lay.min_canopy_z() > 1.5
    assert seen == {0, 1, 2}
    assert classify_diameter(np.array([0.1, 0.2, 0.3])).tolist() == [0, 1, 2]
    assert CLASS_DIAMETER_BOUNDS == (0.14, 0.24)


def test_terrain_is_smooth_and_meets_the_outer_plane():
    t = Terrain.random(np.random.default_rng(0), (-20, -10, 20, 10))
    g = t.gradient(np.linspace(-25, 25, 50), np.zeros(50))
    assert np.degrees(np.arctan(np.abs(g).max())) < 12.0
    cx, cy, hx, hy = t.hfield_box()
    edge_x = np.full(20, cx + hx)
    ys = np.linspace(cy - hy, cy + hy, 20)
    np.testing.assert_allclose(t.height(edge_x, ys), t.plane(edge_x, ys), atol=1e-9)
    xs, ys = np.meshgrid(np.linspace(cx - hx, cx + hx, 80), np.linspace(cy - hy, cy + hy, 80))
    assert (t.height(xs, ys) >= t.plane(xs, ys) - 1e-9).all()  # the plane never shows through
    assert Terrain.flat().height(3.0, 4.0) == 0.0


def test_rendered_terrain_matches_the_height_function(world):
    lay, sim = world
    rng = np.random.default_rng(1)
    xmin, ymin, xmax, ymax = lay.bbox()
    gid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, "terrain")
    hits = 0
    for _ in range(40):
        x, y = rng.uniform(xmin - 5, xmax + 5), rng.uniform(ymin - 5, ymax + 5)
        geom = np.zeros(1, np.int32)
        d = mujoco.mj_ray(sim.model, sim.data, np.array([x, y, 30.0]), np.array([0, 0, -1.0]),
                          None, 1, -1, geom)
        if geom[0] != gid:  # hit a tree, bush or soil strip
            continue
        hits += 1
        assert abs((30.0 - d) - sim.ground_height(x, y)) < 0.01
    assert hits > 10


def test_altitude_hold_follows_the_terrain(world):
    lay, sim = world
    sim.reset(mode="edge")
    err = []
    for _ in range(150):
        sim.step((1.0, 0.0), 0.2)
        p = sim.state.pos
        err.append(p[2] - sim.ground_height(p[0], p[1]) - sim.drone_cfg.altitude)
    assert np.abs(err).max() < 0.12
    assert abs(np.mean(err)) < 0.05


def test_start_poses_are_clear_of_bushes_and_branches(world):
    lay, sim = world
    rng = np.random.default_rng(0)
    for mode in ("alley", "edge"):
        for _ in range(20):
            x, y, _ = sample_start_pose(lay, rng, mode)
            p = np.array([x, y, sim.ground_height(x, y) + 1.0])
            assert sim.collision_at(p) is None


def _fly_at(sim, target_xy, z_above, approach=2.0):
    """Start ``approach`` m from a target point at flight height, facing it; fly into it."""
    d = np.array([1.0, 0.0])
    for a in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        d = np.array([np.cos(a), np.sin(a)])
        start = target_xy - approach * d
        p = np.array([*start, sim.ground_height(*start) + z_above])
        if sim.collision_at(p) is None and sim.layout.clearance(*start) > 0.5:
            break
    sim.reset(*start, yaw=float(np.arctan2(d[1], d[0])))
    return [sim.step((0.8, 0.0), 0.0) for _ in range(60)]


def test_flying_into_a_low_branch_is_a_collision():
    for seed in range(20):
        lay = generate_layout(seed, "small", world="realistic")
        if len(lay.branch_leaves):
            break
    sim = OrchardSim(lay, seed=0)  # no wind or latency: a clean approach
    lv = lay.branch_leaves
    leaf = lv[np.argmin(np.abs(lv[:, 3] - lay.ground.height(lv[:, 1], lv[:, 2]) - 1.0))]
    z_rel = leaf[3] - sim.ground_height(leaf[1], leaf[2])
    if abs(z_rel - 1.0) > leaf[5] + 0.15:
        pytest.skip("lowest leaf cluster is not at flight height in these orchards")
    hits = _fly_at(sim, leaf[1:3], 1.0)
    names = [h.collision_with for h in hits if h.collided]
    assert names and all(n.startswith(("branch", "trunk", "crown", "bush")) for n in names)
    assert any(n.startswith("branch") for n in names)
    sim.close()


def test_flying_into_a_tall_bush_is_a_collision(world):
    lay, sim = world
    g = lay.ground.height(lay.bushes[:, 1], lay.bushes[:, 2])
    tall = np.nonzero(lay.bushes[:, 3] + lay.bushes[:, 6] - g > 1.0)[0]
    assert len(tall)
    b = lay.bushes[tall[0]]
    clean = OrchardSim(lay, seed=0)
    hits = _fly_at(clean, b[1:3], 1.0)
    assert any(h.collided and h.collision_with.startswith("bush") for h in hits)
    clean.close()


def test_command_latency_delays_the_first_command():
    lay = generate_layout(1, "small", world="realistic")
    sim = OrchardSim(lay, seed=1, realism=RealismConfig.on(wind_speed=(0.0, 0.0),
                                                           drift_std=0.0, yaw_noise=0.0))
    sim.reset(mode="alley")
    yaw0 = sim.state.yaw
    sim.step((0.0, 0.0), 0.5)
    assert abs(sim.state.yaw - yaw0) < 1e-9  # the command has not arrived yet
    sim.step((0.0, 0.0), 0.5)
    assert abs(sim.state.yaw - yaw0) > 0.04
    sim.close()


def test_camera_effects(world):
    lay, sim = world
    sim.reset(mode="alley")
    clean, noisy = sim.render("onboard"), sim.rgb()
    assert noisy.shape == clean.shape and noisy.dtype == np.uint8
    diff = noisy.astype(float) - clean
    assert 0.5 < diff.std() < 25.0
    assert 30 < noisy.mean() < 220


def test_realistic_layout_json_roundtrip(tmp_path):
    lay = generate_layout(2, "small", world="realistic")
    lay.save_json(tmp_path / "layout.json")
    back = OrchardLayout.load_json(tmp_path / "layout.json")
    np.testing.assert_allclose(back.branches, lay.branches)
    np.testing.assert_array_equal(back.tree_class, lay.tree_class)
    assert back.ground_truth() == lay.ground_truth()
    assert back.ground.height(1.0, 2.0) == pytest.approx(lay.ground.height(1.0, 2.0))
