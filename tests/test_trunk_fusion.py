"""Trunk landmarks: information-form fusion, range-bias-proof correction, diameters."""

import numpy as np
import pytest

from orchardscout import geometry as geo
from orchardscout.mapping import MapConfig, TrunkConfig, TrunkMap
from orchardscout.orchard import generate_layout
from orchardscout.perception import Perception
from orchardscout.sim import OrchardSim
from orchardscout.trees import classify_diameter
from orchardscout.trunk_vision import measure_trunks


def biased(true_xy, cam_xy, bias):
    """A detection whose range is off by ``bias`` m along the viewing ray."""
    r = true_xy - cam_xy
    return true_xy + bias * r / np.linalg.norm(r)


def test_information_fusion_triangulates_through_range_bias():
    truth = np.array([0.0, 0.0])
    cams = [np.array([-3.0, 0.2]), np.array([0.3, -3.0])]  # two views, 90 deg apart
    err = {}
    for fusion in ("info", "mean"):
        tm = TrunkMap(TrunkConfig(fusion=fusion))
        for c in cams:
            tm.add(biased(truth, c, 0.25)[None], c)
        err[fusion] = np.linalg.norm(tm.xy[0] - truth)
    assert err["mean"] > 0.15  # averaging biased ranges keeps most of the bias
    assert err["info"] < 0.25 * err["mean"]  # bearings from two views triangulate it away


def test_correction_reads_less_of_a_range_bias_as_pose_error():
    lm = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 3.0], [2.0, 3.0], [4.0, 1.5]])
    cam = np.array([1.0, -2.5])
    dets = np.array([biased(p, cam, 0.2) for p in lm])
    shift = {}
    for fusion in ("info", "mean"):
        tm = TrunkMap(TrunkConfig(fusion=fusion, min_obs=1, snap_gain=1.0, correct_gain=1.0))
        tm.xy, tm.count = lm.copy(), np.ones(len(lm), np.int64)
        fit = tm.fit_correction(dets, cam)
        shift[fusion] = np.linalg.norm(fit[1]) if fit is not None else 0.0
    assert shift["mean"] > 0.1  # the plain mean reads the range bias as a pose error
    # From one viewpoint a range bias partly looks like a move along the viewing direction,
    # so information weighting halves the leak rather than removing it (a bounded offset).
    assert shift["info"] < 0.6 * shift["mean"]


def test_correction_still_recovers_a_real_offset():
    lm = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 3.0], [2.0, 3.0], [4.0, 1.5]])
    cam = np.array([1.0, -2.5])
    offset = np.array([0.3, -0.2])
    tm = TrunkMap(TrunkConfig(min_obs=1))
    tm.xy, tm.count = lm.copy(), np.ones(len(lm), np.int64)
    ang, shift = tm.fit_correction(lm - offset, cam)
    assert ang == 0.0
    assert np.allclose(shift / TrunkConfig().snap_gain, offset, atol=0.02)


def test_diameters_give_size_classes():
    tm = TrunkMap(TrunkConfig(min_obs=2))
    cam = np.array([0.0, -2.0])
    trunks = np.array([[-2.0, 0.0], [0.0, 0.0], [2.0, 0.0]])  # within diameter range
    true_d = np.array([0.10, 0.18, 0.30])
    rng = np.random.default_rng(0)
    for _ in range(6):
        tm.add(trunks + rng.normal(0, 0.02, trunks.shape), cam,
               true_d * rng.uniform(0.95, 1.05, 3))
    assert tm.tree_classes().tolist() == [0, 1, 2]
    tm2 = TrunkMap(TrunkConfig(min_obs=2))
    for _ in range(3):
        tm2.add(trunks, cam)  # no diameters measured
    assert (tm2.tree_classes() == -1).all()


@pytest.fixture(scope="module")
def sim():
    s = OrchardSim(generate_layout(2, "small"), seed=0)
    yield s
    s.close()


def test_trunk_diameter_from_rendered_frames(sim):
    """With perfect depth, image edges give trunk diameters within a few per cent."""
    lay = sim.layout
    per = Perception(sim.K, sim.cam_cfg.pitch_deg, 1.0)
    tm, mc = TrunkMap(), MapConfig()
    rng = np.random.default_rng(3)
    xmin, ymin, xmax, ymax = lay.bbox()
    rel = []
    for _ in range(12):
        i = int(rng.integers(0, lay.n_rows - 1))
        y = 0.5 * (lay.row_y[i] + lay.row_y[i + 1])
        x = rng.uniform(xmin + 1, xmax - 1)
        sim.reset(x, y, yaw=rng.uniform(-np.pi, np.pi))
        sim.step((0.0, 0.0), 0.0)
        frame = per.process(sim.rgb(), sim.depth_gt())
        T = sim.T_world_cam()
        d = np.where(frame.map_mask, frame.depth, 0.0)
        P, _ = geo.backproject(d, sim.K, stride=2, max_depth=5.0)
        Pm = geo.transform_points(T, P)
        dets = tm.detect(Pm[(Pm[:, 2] > 0.25) & (Pm[:, 2] < 1.45)], mc.trunk_voxel, T[:2, 3])
        meas = measure_trunks(frame.gray, frame.depth, sim.K, T, dets)
        for k in np.nonzero(meas.refined)[0]:
            j = np.argmin(np.linalg.norm(lay.trunks[:, :2] - dets[k], axis=1))
            rel.append(meas.diameter[k] / (2 * lay.trunks[j, 2]) - 1)
    assert len(rel) >= 10
    assert abs(np.median(rel)) < 0.05
    assert np.percentile(np.abs(rel), 80) < 0.1
    assert classify_diameter(0.13) == 0 and classify_diameter(0.15) == 1


def test_bushes_are_green_and_trunks_are_not():
    """The colour check that keeps bushes out of the trunk map, on rendered frames."""
    from orchardscout.sim import RealismConfig
    from orchardscout.trunk_vision import greenness

    lay = generate_layout(1, "small", world="realistic")
    s = OrchardSim(lay, seed=1, realism=RealismConfig.on(wind_speed=(0.0, 0.0)))
    try:
        g = lay.ground
        tall = lay.bushes[lay.bushes[:, 3] + lay.bushes[:, 6] - g.height(lay.bushes[:, 1],
                                                                          lay.bushes[:, 2]) > 0.9]
        checked = 0
        for target, is_bush in ((tall[0, 1:3], True), (lay.trunks[5, :2], False)):
            for a in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                start = target - 2.5 * np.array([np.cos(a), np.sin(a)])
                if lay.clearance(*start) > 0.6:
                    break
            s.reset(*start, yaw=float(a))
            s.step((0.0, 0.0), 0.0)
            s.step((0.0, 0.0), 0.0)
            T = s.T_world_cam()
            T[2, 3] -= s.ground_height(*s.state.pos[:2])
            val = greenness(s.rgb(), s.K, T, target[None])[0]
            assert (val > 0.2) == is_bush, (is_bush, val)
            checked += 1
        assert checked == 2
    finally:
        s.close()
