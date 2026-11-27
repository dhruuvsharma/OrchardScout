"""Trunk detection quality on a scripted flight: position and diameter of every detection.

The drone flies a lawnmower route along a few alleys, steered with simulator ground truth.
Each frame goes through the agent's perception (network depth, ground-plane scale, masks),
trunk detection and image refinement, but with the true camera pose, so the errors are
those of perception alone, not of odometry. Every detection is matched to the nearest true
trunk (within 0.6 m) and scored: centre error for the depth cluster and for the refined
centre, diameter error, tree class.

    python scripts/eval_trunks.py --world realistic --size small --seed 1 --out runs/trunks
    python scripts/eval_trunks.py ... --depth gt   # perfect depth (diagnostic)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orchardscout import geometry as geo  # noqa: E402
from orchardscout.control import PathFollower, lawnmower_route  # noqa: E402
from orchardscout.mapping import MapConfig, TrunkMap  # noqa: E402
from orchardscout.orchard import generate_layout  # noqa: E402
from orchardscout.perception import Perception  # noqa: E402
from orchardscout.sim import OrchardSim, RealismConfig  # noqa: E402
from orchardscout.thermal import add_thermal_args, guard_from_args  # noqa: E402
from orchardscout.trees import classify_diameter  # noqa: E402
from orchardscout.trunk_vision import greenness, measure_trunks  # noqa: E402


def summarize(rows: list[dict]) -> dict:
    out = {}
    if not rows:
        return out
    r = np.array([x["range"] for x in rows])
    for lo, hi in ((0, 2), (2, 3), (3, 4), (4, 5), (0, 5)):
        sel = [x for x, rr in zip(rows, r, strict=True) if lo <= rr < hi]
        if not sel:
            continue
        e_cl = np.array([x["err_cluster"] for x in sel])
        ref = [x for x in sel if x["refined"]]
        acr = np.array([abs(x["across_cluster"]) for x in sel])
        alc = np.array([x["along_cluster"] for x in sel])
        d = {"n": len(sel), "cluster_err_med": float(np.median(e_cl)),
             "cluster_across_med": float(np.median(acr)),
             "cluster_along_bias": float(np.median(alc)),
             "cluster_err_p90": float(np.percentile(e_cl, 90)),
             "refined_frac": len(ref) / len(sel)}
        if ref:
            e_rf = np.array([x["err_refined"] for x in ref])
            e_cl_same = np.array([x["err_cluster"] for x in ref])
            dd = np.array([x["diam_est"] - x["diam_true"] for x in ref])
            rel = dd / np.array([x["diam_true"] for x in ref])
            d.update({
                "refined_err_med": float(np.median(e_rf)),
                "refined_across_med": float(np.median([abs(x["across_refined"]) for x in ref])),
                "cluster_across_med_same": float(np.median([abs(x["across_cluster"])
                                                            for x in ref])),
                "refined_along_bias": float(np.median([x["along_refined"] for x in ref])),
                "refined_err_p90": float(np.percentile(e_rf, 90)),
                "cluster_err_med_same": float(np.median(e_cl_same)),
                "diam_err_med_cm": float(100 * np.median(dd)),
                "diam_abs_rel_med": float(np.median(np.abs(rel))),
                "class_acc": float(np.mean([x["class_est"] == x["class_true"] for x in ref])),
            })
        out[f"{lo}-{hi}m"] = d
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--size", default="small", choices=["small", "medium", "large", "any"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--world", default="realistic", choices=["classic", "realistic", "farm"])
    ap.add_argument("--alleys", type=int, default=2)
    ap.add_argument("--every", type=int, default=3, help="evaluate every n-th frame")
    ap.add_argument("--depth", default="net", choices=["net", "gt"])
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--no-colour", action="store_true", help="no green-cluster rejection")
    ap.add_argument("--out", default="runs/trunks")
    add_thermal_args(ap)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    guard = guard_from_args(args)

    layout = generate_layout(args.seed, args.size, world=args.world)
    realism = RealismConfig.on() if args.world != "classic" else None
    sim = OrchardSim(layout, seed=args.seed, realism=realism)
    first = max(0, layout.n_rows // 2 - 1)
    route = lawnmower_route(layout, start_alley=first, n_alleys=args.alleys)
    start_yaw = float(np.arctan2(*(route[8] - route[0])[::-1]))
    sim.reset(route[0][0], route[0][1], start_yaw)
    follower = PathFollower()
    follower.set_path(route)
    if args.depth == "net":
        from orchardscout.depth import MonoDepth

        net = MonoDepth(fp16=args.fp16)
        depth_fn = net
    else:
        depth_fn = lambda rgb: sim.depth_gt()  # noqa: E731
    per = Perception(sim.K, sim.cam_cfg.pitch_deg, sim.drone_cfg.altitude, seed=args.seed)
    mc = MapConfig()
    tm = TrunkMap()
    gt_xy, gt_d = layout.trunks[:, :2], 2 * layout.trunks[:, 2]
    rows: list[dict] = []
    reasons: dict = {}
    counts = {"detections": 0, "false_detections": 0, "green_rejected_true": 0,
              "green_rejected_false": 0}
    tc = TrunkMap().cfg
    stuck = 0
    for step in range(args.max_steps):
        x, y, _ = sim.state.pos
        v, w = follower.command(x, y, sim.state.yaw)  # ground-truth steering (test harness)
        if follower.done:
            break
        res = sim.step(v, w)
        stuck = stuck + 1 if res.collided else 0
        if stuck > 10:  # a bush in the way: skip ahead along the route
            i = min(follower._i + 12, len(follower.path) - 1)
            while i < len(follower.path) - 1 and layout.clearance(*follower.path[i]) < 0.6:
                i += 1
            sim.reset(*follower.path[i], yaw=sim.state.yaw)
            stuck = 0
        if step % args.every:
            continue
        rgb = sim.rgb()
        guard.step()
        frame = per.process(rgb, depth_fn(rgb))
        if frame.up_cam is None:
            continue
        T = sim.T_world_cam()
        T[2, 3] -= sim.ground_height(x, y)  # map-frame heights: above the local ground
        d = np.where(frame.map_mask, frame.depth, 0.0)
        Pt, _ = geo.backproject(d, sim.K, stride=mc.trunk_stride, max_depth=mc.hit_range)
        Ptm = geo.transform_points(T, Pt)
        band = (Ptm[:, 2] > mc.obstacle_min_z) & (Ptm[:, 2] < mc.obstacle_max_z)
        cam_xy = T[:2, 3]
        dets = tm.detect(Ptm[band], mc.trunk_voxel, cam_xy)
        if not args.no_colour and len(dets):
            green = np.nan_to_num(greenness(rgb, sim.K, T, dets), nan=0.0) > tc.max_green
            for gd in dets[green]:  # rejected for colour: a real trunk or not?
                real = np.min(np.linalg.norm(gt_xy - gd, axis=1)) <= 0.6
                counts["green_rejected_true" if real else "green_rejected_false"] += 1
            dets = dets[~green]
        for dd in dets:
            counts["detections"] += 1
            false = np.min(np.linalg.norm(gt_xy - dd, axis=1)) > 0.6
            counts["false_detections"] += int(false)
            if false and layout.world == "farm":  # what was it? (nearest solid, evaluation)
                from orchardscout.scene import SEM_CLASSES

                g = layout.ground.height(*dd)
                hit = None
                for r in (0.1, 0.3, 0.6):
                    hit = layout.scene.solids.hit(np.array([dd[0], dd[1], g + 0.8]), r)
                    if hit:
                        break
                key = "false_" + (SEM_CLASSES[hit[0]] if hit else "nothing")
                counts[key] = counts.get(key, 0) + 1
        meas = measure_trunks(frame.gray, frame.depth, sim.K, T, dets, stats=reasons)
        for k in range(len(dets)):
            dist = np.linalg.norm(gt_xy - dets[k], axis=1)
            j = int(np.argmin(dist))
            if dist[j] > 0.6:
                continue
            ray = (gt_xy[j] - cam_xy) / np.linalg.norm(gt_xy[j] - cam_xy)
            side = np.array([-ray[1], ray[0]])
            ec, er = dets[k] - gt_xy[j], meas.xy[k] - gt_xy[j]
            rows.append({
                "along_cluster": float(ec @ ray), "across_cluster": float(ec @ side),
                "along_refined": float(er @ ray), "across_refined": float(er @ side),
                "range": float(np.linalg.norm(dets[k] - cam_xy)),
                "err_cluster": float(dist[j]),
                "refined": bool(meas.refined[k]),
                "err_refined": float(np.linalg.norm(meas.xy[k] - gt_xy[j])),
                "diam_est": float(meas.diameter[k]),
                "diam_true": float(gt_d[j]),
                "class_est": int(classify_diameter(meas.diameter[k]))
                if meas.refined[k] else -1,
                "class_true": int(layout.tree_class[j]),
            })
        if step % 150 == 0:
            print(f"step {step}: {len(rows)} matched detections", flush=True)
    summary = {"world": args.world, "size": args.size, "seed": args.seed, "depth": args.depth,
               "fp16": args.fp16, "n_frames": step // args.every, "by_range": summarize(rows),
               "not_refined": reasons, "counts": counts,
               **guard.stats.to_dict()}
    print(json.dumps(summary, indent=1))
    tag = f"{args.world}_{args.size}_s{args.seed}_{args.depth}{'_fp16' if args.fp16 else ''}"
    (out / f"trunks_{tag}.json").write_text(json.dumps({**summary, "rows": rows}, indent=1))
    sim.close()


if __name__ == "__main__":
    main()
