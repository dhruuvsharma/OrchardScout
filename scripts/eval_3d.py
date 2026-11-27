"""Evaluate the 3-D voxel map on a scripted flight through a farm-world orchard.

The drone follows a lawnmower route along a few alleys (steered with simulator ground
truth: a test harness for mapping, not the exploring agent). The agent builds its voxel
map from the camera alone (or, as diagnostics, with perfect depth and / or pose), and the
map is scored against the true surfaces (:mod:`orchardscout.eval3d`): precision, recall
and F-score at 0.1 / 0.2 / 0.3 m, overall and per semantic class.

    python scripts/eval_3d.py --size small --seed 2 --alleys 2                  # camera only
    python scripts/eval_3d.py ... --pose gt                                     # perfect pose
    python scripts/eval_3d.py ... --depth gt --pose gt                          # both perfect
    python scripts/eval_3d.py ... --model da3-metric-large                      # other network
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orchardscout import eval3d  # noqa: E402
from orchardscout import geometry as geo  # noqa: E402
from orchardscout.agent import Agent, AgentConfig  # noqa: E402
from orchardscout.control import PathFollower, lawnmower_route  # noqa: E402
from orchardscout.export3d import save_viewer  # noqa: E402
from orchardscout.metrics import start_alignment_2d  # noqa: E402
from orchardscout.orchard import generate_layout  # noqa: E402
from orchardscout.sim import OrchardSim, RealismConfig  # noqa: E402
from orchardscout.thermal import add_thermal_args, guard_from_args  # noqa: E402


def clear_route(layout, route: np.ndarray, need: float = 0.45) -> np.ndarray:
    """Shift route points sideways (up to 1 m) around obstacles at flight height, using the
    layout's clearance (test harness only), then smooth the result."""
    out = route.copy()
    offsets = np.array([0.0, 0.2, -0.2, 0.4, -0.4, 0.6, -0.6, 0.8, -0.8, 1.0, -1.0])
    d = np.gradient(route, axis=0)
    nrm = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(
        np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    shift = np.zeros(len(route))
    for i, (p, n) in enumerate(zip(route, nrm, strict=True)):
        best, best_c = 0.0, -1.0
        for o in offsets:
            c = layout.clearance(*(p + o * n))
            if c >= need:
                best = o
                break
            if c > best_c:
                best, best_c = o, c
        shift[i] = best
    # spread each sidestep to its neighbours (keeping the largest), then smooth: the full
    # shift then holds while passing the obstacle
    pad = np.pad(shift, 8, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, 17)
    spread = win[np.arange(len(shift)), np.abs(win).argmax(axis=1)]
    k = np.ones(9) / 9.0
    shift = np.convolve(np.pad(spread, 4, mode="edge"), k, mode="valid")
    return out + shift[:, None] * nrm


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--size", default="small", choices=["small", "medium", "large"])
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--alleys", type=int, default=2)
    ap.add_argument("--start-alley", type=int, default=None)
    ap.add_argument("--depth", default="net", choices=["net", "gt"])
    ap.add_argument("--model", default="da2-small")
    ap.add_argument("--input-size", type=int, default=None)
    ap.add_argument("--precision", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--pose", default="vo", choices=["vo", "gt"])
    ap.add_argument("--labels", default="gt", choices=["none", "gt"],
                    help="per-pixel classes for the voxels: none, or simulator truth "
                         "(diagnostic; only colours the classes, never the geometry)")
    ap.add_argument("--voxel", type=float, default=0.1)
    ap.add_argument("--max-range", type=float, default=7.0)
    ap.add_argument("--sky", default="sun", choices=["sun", "overcast", "random"])
    ap.add_argument("--max-steps", type=int, default=8000)
    ap.add_argument("--dump", default=None,
                    help="save every frame (depth, masks, pose, colour, labels) to this "
                         "directory for scripts/sweep_voxels.py")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="runs/eval3d")
    add_thermal_args(ap)
    args = ap.parse_args()
    guard = guard_from_args(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.dump:
        Path(args.dump).mkdir(parents=True, exist_ok=True)
    name = (f"{args.size}{args.seed}_a{args.alleys}_{args.depth}"
            f"{'-' + args.model if args.depth == 'net' else ''}_{args.pose}{args.tag}")

    layout = generate_layout(args.seed, args.size, world="farm")
    realism = RealismConfig.on(overcast_prob={"sun": 0.0, "overcast": 1.0,
                                              "random": 0.3}[args.sky])
    sim = OrchardSim(layout, seed=args.seed, realism=realism)
    first = args.start_alley if args.start_alley is not None else max(0, layout.n_rows // 2 - 1)
    route = clear_route(layout, lawnmower_route(layout, start_alley=first,
                                                n_alleys=args.alleys))
    start_yaw = float(np.arctan2(*(route[8] - route[0])[::-1]))
    sim.reset(route[0][0], route[0][1], start_yaw)
    follower = PathFollower()
    follower.set_path(route)

    if args.depth == "net":
        from orchardscout.depth import make_depth

        depth_fn = make_depth(args.model, sim.K, fp16=args.precision == "fp16",
                              input_size=args.input_size)
    else:
        depth_fn = lambda rgb: sim.depth_gt()  # noqa: E731  diagnostic only
    cfg = AgentConfig(voxels=True)
    cfg.voxel.voxel = args.voxel
    cfg.voxel.max_range = args.max_range
    seg_now: dict = {}
    labeller = (lambda frame, pose: seg_now["seg"]) if args.labels == "gt" else None  # noqa
    agent = Agent(sim.K, sim.cam_cfg.pitch_deg, sim.drone_cfg.altitude, depth_fn, cfg,
                  seed=args.seed, labeller=labeller)
    observed = eval3d.ObservedGT(layout, sim.K, voxel=args.voxel, max_range=args.max_range)

    T_M_W = None
    R2 = t2 = None
    h_start = sim.ground_height(*sim.state.pos[:2])
    n_frames, t0, contacts = 0, time.perf_counter(), 0
    stuck, last_xy = False, sim.state.pos[:2].copy()
    traj_est, traj_gt = [], []
    for step in range(args.max_steps):
        T_W = sim.T_world_cam()
        rgb = sim.rgb()
        seg = sim.segmentation() if (args.labels == "gt" or step % 2 == 0) else None
        if seg is not None:
            seg_now["seg"] = seg
        if step % 2 == 0:
            observed.add(sim.depth_gt(), seg, T_W)
        override = None
        if args.pose == "gt" and T_M_W is not None:
            override = T_M_W @ T_W
            override[2, 3] -= sim.ground_height(*sim.state.pos[:2]) - h_start
        guard.step()
        res = agent.step(rgb, override)
        if res.T_M_cam is not None:
            n_frames += 1
            if T_M_W is None:  # level map frame from the first agent pose (see run_explore)
                Rm = res.T_M_cam[:3, :3] @ T_W[:3, :3].T
                Rz = geo.rot_z(float(np.arctan2(Rm[1, 0], Rm[0, 0])))
                T_M_W = geo.make_T(Rz, res.T_M_cam[:3, 3] - Rz @ T_W[:3, 3])
                R2, t2 = start_alignment_2d(res.T_M_cam, T_W)
            traj_est.append(res.T_M_cam[:3, 3].copy())
            if args.dump:
                f = res.frame
                np.savez_compressed(
                    Path(args.dump) / f"{n_frames:05d}.npz",
                    depth=f.depth.astype(np.float16), mask=np.packbits(f.map_mask),
                    T=res.T_M_cam, rgb=f.rgb, labels=seg_now.get("seg", np.zeros(1)).astype(
                        np.uint8), shape=np.array(f.depth.shape))
            traj_gt.append(T_W[:3, 3].copy())
        x, y, _ = sim.state.pos
        v, w = follower.command(x, y, sim.state.yaw)
        if follower.done:
            break
        hit = sim.step(v, w)
        if hit.collided:
            contacts += 1
        if step % 100 == 0:
            if step and np.linalg.norm(sim.state.pos[:2] - last_xy) < 0.3:
                stuck = True
                print("stuck: no progress in 100 steps", flush=True)
                break
            last_xy = sim.state.pos[:2].copy()
        if step % 200 == 0:
            print(f"step {step} frames {n_frames} voxels {agent.voxmap.n} blocks, "
                  f"{time.perf_counter() - t0:.0f} s", flush=True)

    cloud = agent.voxmap.occupied()
    xy_w = cloud.centres[:, :2] @ R2.T + t2
    recon_agl = np.column_stack([xy_w, cloud.centres[:, 2]])
    obj_pts, obj_cls = eval3d.gt_object_surfaces(layout)
    seen, seen_cls = observed.voxels()
    if args.dump:
        np.savez_compressed(Path(args.dump) / "truth.npz", obj=obj_pts.astype(np.float32),
                            obj_cls=obj_cls, seen=seen, seen_cls=seen_cls, R2=R2, t2=t2,
                            K=sim.K, trunks=agent.mapper.trunks.confirmed(),
                            diameters=agent.mapper.trunks.diameters())
    scores = eval3d.score(recon_agl, obj_pts, obj_cls, seen, seen_cls)
    te = np.asarray(traj_est)
    tg = np.asarray(traj_gt)
    xy_err = np.linalg.norm(te[:, :2] @ R2.T + t2 - tg[:, :2], axis=1)
    result = {
        "name": name, "commit": _commit(), "world": "farm", "size": args.size,
        "seed": args.seed, "alleys": args.alleys, "depth": args.depth,
        "model": args.model if args.depth == "net" else "gt", "pose": args.pose,
        "labels": args.labels, "voxel": args.voxel, "max_range": args.max_range,
        "frames": n_frames, "contact_steps": contacts, "stuck": stuck,
        "wall_s": round(time.perf_counter() - t0, 1),
        "pose_xy_error_m": {"median": round(float(np.median(xy_err)), 3),
                            "max": round(float(xy_err.max()), 3)},
        "timing_ms": agent.timing_summary(), "voxel_map_mb": round(agent.voxmap.memory_mb, 1),
        "gpu": guard.stats.to_dict() if hasattr(guard, "stats") else None,
        **scores,
    }
    print(json.dumps({k: v for k, v in result.items() if k != "per_class"}, indent=1))
    (out / f"{name}.json").write_text(json.dumps(result, indent=1))
    np.savez_compressed(out / f"{name}_voxels.npz", centres=cloud.centres, rgb=cloud.rgb,
                        cls=cloud.cls, hits=cloud.hits, traj=te, voxel=cloud.voxel)
    save_viewer(out / f"{name}_3d.html", cloud, trajectory=te,
                title=f"OrchardScout 3-D map: farm {args.size} #{args.seed}")


def _commit() -> str:
    import subprocess

    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


if __name__ == "__main__":
    main()
