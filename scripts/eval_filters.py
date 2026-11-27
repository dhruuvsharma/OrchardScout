"""Measure the image filters against simulator truth on a scripted farm-world flight.

* Rule-based semantic labels (:class:`orchardscout.filters.FrameAnalyzer`) vs the true
  per-pixel classes: intersection over union per class, and pixel accuracy.
* Motion-parallax depth (optical flow + odometry motion) vs true depth, next to the
  network's depth on the same pixels: median relative error and coverage.

The flight is steered with ground truth (test harness); the agent's pose is its own
(visual odometry) unless ``--pose gt``.

    python scripts/eval_filters.py --size small --seed 2 --alleys 1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_3d import clear_route  # noqa: E402

from orchardscout import geometry as geo  # noqa: E402
from orchardscout import scene as sc  # noqa: E402
from orchardscout.agent import Agent, AgentConfig  # noqa: E402
from orchardscout.control import PathFollower, lawnmower_route  # noqa: E402
from orchardscout.filters import FrameAnalyzer  # noqa: E402
from orchardscout.orchard import generate_layout  # noqa: E402
from orchardscout.sim import OrchardSim, RealismConfig  # noqa: E402
from orchardscout.thermal import add_thermal_args, guard_from_args  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--size", default="small")
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--alleys", type=int, default=1)
    ap.add_argument("--depth", default="net", choices=["net", "gt"])
    ap.add_argument("--model", default="da2-small")
    ap.add_argument("--pose", default="vo", choices=["vo", "gt"])
    ap.add_argument("--every", type=int, default=3, help="score every n-th frame")
    ap.add_argument("--out", default="runs/filters")
    ap.add_argument("--tag", default="")
    add_thermal_args(ap)
    args = ap.parse_args()
    guard = guard_from_args(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    layout = generate_layout(args.seed, args.size, world="farm")
    sim = OrchardSim(layout, seed=args.seed, realism=RealismConfig.on(overcast_prob=0.0))
    first = max(0, layout.n_rows // 2 - 1)
    route = clear_route(layout, lawnmower_route(layout, first, args.alleys))
    sim.reset(route[0][0], route[0][1], float(np.arctan2(*(route[8] - route[0])[::-1])))
    fol = PathFollower()
    fol.set_path(route)
    if args.depth == "net":
        from orchardscout.depth import make_depth

        depth_fn = make_depth(args.model, sim.K)
    else:
        depth_fn = lambda rgb: sim.depth_gt()  # noqa: E731
    agent = Agent(sim.K, sim.cam_cfg.pitch_deg, 1.0, depth_fn, AgentConfig(), seed=args.seed)
    fa = FrameAnalyzer(sim.K)
    C = len(sc.SEM_CLASSES)
    conf = np.zeros((C, C), np.int64)  # true x predicted
    par_err, net_err, par_cov = [], [], []
    T_M_W, h0 = None, sim.ground_height(*sim.state.pos[:2])
    last = sim.state.pos[:2].copy()
    for step in range(6000):
        T_W = sim.T_world_cam()
        rgb = sim.rgb()
        override = None
        if args.pose == "gt" and T_M_W is not None:
            override = T_M_W @ T_W
            override[2, 3] -= sim.ground_height(*sim.state.pos[:2]) - h0
        guard.step()
        res = agent.step(rgb, override)
        if res.T_M_cam is not None:
            if T_M_W is None:
                Rm = res.T_M_cam[:3, :3] @ T_W[:3, :3].T
                Rz = geo.rot_z(float(np.arctan2(Rm[1, 0], Rm[0, 0])))
                T_M_W = geo.make_T(Rz, res.T_M_cam[:3, 3] - Rz @ T_W[:3, 3])
            f = res.frame
            info = fa(f.rgb, f.gray, f.depth, f.sky, res.T_M_cam)
            if step % args.every == 0:
                seg = sim.segmentation()
                ok = info.labels >= 0
                np.add.at(conf, (seg[ok], info.labels[ok]), 1)
                if info.parallax_depth is not None:
                    gt = sim.depth_gt()
                    k = 1.0 / info.extras["work_scale"]
                    pd = info.parallax_depth
                    hh, ww = pd.shape
                    vv, uu = np.mgrid[0:hh, 0:ww]
                    g = gt[(vv * k).astype(int), (uu * k).astype(int)]
                    nd = f.depth[(vv * k).astype(int), (uu * k).astype(int)]
                    m = np.isfinite(pd) & np.isfinite(g) & (g < 8.0) & (g > 0.3)
                    par_cov.append(float(m.mean()))
                    if m.sum() > 50:
                        par_err.append(float(np.median(np.abs(pd[m] - g[m]) / g[m])))
                        net_err.append(float(np.median(np.abs(nd[m] - g[m]) / g[m])))
        v, w = fol.command(*sim.state.pos[:2], sim.state.yaw)
        if fol.done:
            break
        sim.step(v, w)
        if step % 100 == 0 and step:
            if np.linalg.norm(sim.state.pos[:2] - last) < 0.3:
                break
            last = sim.state.pos[:2].copy()
    iou = {}
    for c, name in enumerate(sc.SEM_CLASSES):
        tp = conf[c, c]
        den = conf[c].sum() + conf[:, c].sum() - tp
        if conf[c].sum() > 0:
            iou[name] = round(float(tp / max(den, 1)), 3)
    res = {"commit": _commit(), "size": args.size, "seed": args.seed, "depth": args.depth,
           "model": args.model, "pose": args.pose,
           "pixel_accuracy": round(float(np.trace(conf) / max(conf.sum(), 1)), 3),
           "iou": iou, "mean_iou": round(float(np.mean(list(iou.values()))), 3),
           "class_share_true": {n: round(float(conf[i].sum() / conf.sum()), 3)
                                for i, n in enumerate(sc.SEM_CLASSES)},
           "parallax_depth": {"frames": len(par_err),
                              "coverage": round(float(np.mean(par_cov)), 3) if par_cov else 0,
                              "median_rel_err": round(float(np.median(par_err)), 3)
                              if par_err else None,
                              "network_rel_err_same_pixels": round(float(np.median(net_err)), 3)
                              if net_err else None},
           "confusion": conf.tolist()}
    name = f"filters_{args.size}{args.seed}_{args.depth}_{args.pose}{args.tag}"
    (out / f"{name}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "confusion"}, indent=1))


def _commit() -> str:
    import subprocess

    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                          text=True).stdout.strip()


if __name__ == "__main__":
    main()
