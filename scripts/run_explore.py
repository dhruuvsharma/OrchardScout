"""Autonomous exploration of a randomly generated orchard of unknown size.

The agent sees only the onboard camera (plus the nominal flight height). It estimates
depth, tracks itself with visual odometry, maps trunks and free space, explores frontiers
near trees until none are left, and reports the orchard's size. The simulator's ground
truth is used only to score the run afterwards.

    python scripts/run_explore.py --size small --seed 0 --start alley --video --out runs/explore
    python scripts/run_explore.py ... --depth gt   # perfect depth (diagnostic upper bound)
    python scripts/run_explore.py ... --world realistic   # terrain, bushes, branches, wind...

A GPU thermal guard keeps the GPU below --gpu-temp-limit (default 70 C) by throttling and
pausing the run (see orchardscout/thermal.py).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orchardscout import geometry as geo  # noqa: E402
from orchardscout.agent import Agent, AgentConfig  # noqa: E402
from orchardscout.explore import Explorer  # noqa: E402
from orchardscout.metrics import icp_2d, match_points, size_errors, start_alignment_2d  # noqa: E402
from orchardscout.orchard import WORLDS, generate_layout, sample_start_pose  # noqa: E402
from orchardscout.sim import OrchardSim, RealismConfig  # noqa: E402
from orchardscout.thermal import add_thermal_args, guard_from_args  # noqa: E402
from orchardscout.trees import CLASS_NAMES  # noqa: E402
from orchardscout.viz import (  # noqa: E402
    compose_frame,
    plot_coverage,
    plot_map,
    plot_size_convergence,
    render_map_panel,
)


def coverage(grid, layout, R, t) -> float:
    """Fraction of the orchard (trunk bounding box + 1 m) that the map has observed."""
    xmin, ymin, xmax, ymax = layout.bbox()
    xs, ys = np.meshgrid(np.arange(xmin - 1, xmax + 1, 0.5), np.arange(ymin - 1, ymax + 1, 0.5))
    W = np.stack([xs.ravel(), ys.ravel()], 1)
    ij = grid.to_cell((W - t) @ R)  # world -> map frame
    ok = grid.inside(ij)
    return float(np.mean(grid.seen[ij[ok, 0], ij[ok, 1]])) if ok.any() else 0.0


def collision_events(hits: list[tuple[float, str]], gap: float = 0.15) -> list[dict]:
    """Merge contact steps into events: start time, duration and what was hit."""
    events: list[dict] = []
    for t, name in hits:
        if events and t - events[-1]["t_end"] <= gap and events[-1]["with"] == name:
            events[-1]["t_end"] = t
        else:
            events.append({"t": round(t, 2), "t_end": t, "with": name})
    for e in events:
        e["duration_s"] = round(e.pop("t_end") - e["t"] + 0.1, 2)
    return events


def gt_obstacles(layout) -> np.ndarray:
    """True non-trunk obstacles at flight height as (x, y, radius) discs (evaluation)."""
    out = []
    g = layout.ground
    if layout.world == "farm":
        from orchardscout import scene as sc

        so = layout.scene.solids
        lo, hi = 0.55, 1.45
        e = so.ell[so.ell_cls != sc.TRUNK]
        h = g.height(e[:, 0], e[:, 1])
        m = (e[:, 2] - e[:, 5] - h < hi) & (e[:, 2] + e[:, 5] - h > lo)
        out += [(x, y, max(rx, ry)) for x, y, _, rx, ry, _ in e[m]]
        for c in so.cap[so.cap_cls != sc.TRUNK]:
            for t in np.linspace(0, 1, 6):
                q = c[0:3] + t * (c[3:6] - c[0:3])
                r = c[6] + t * (c[7] - c[6])
                if lo - r < q[2] - g.height(q[0], q[1]) < hi + r:
                    out.append((q[0], q[1], max(r, 0.02)))
        for b in so.box:
            R = b[6:15].reshape(3, 3)
            zext = float(np.abs(R[2]) @ b[3:6])
            hb = g.height(b[0], b[1])
            if b[2] - zext - hb < hi and b[2] + zext - hb > lo:
                out.append((b[0], b[1], float(np.hypot(b[3], b[4]))))
        return np.asarray(out).reshape(-1, 3)
    for _, x, y, z, rx, ry, rz in layout.bushes:
        if z + rz - g.height(x, y) > 0.55:
            out.append((x, y, max(rx, ry)))
    for _, x, y, z, r, rz in layout.branch_leaves:
        if 0.55 - rz < z - g.height(x, y) < 1.45 + rz:
            out.append((x, y, r))
    for _, x0, y0, z0, x1, y1, z1, r in layout.branches:
        for t in np.linspace(0, 1, 6):
            x, y, z = x0 + t * (x1 - x0), y0 + t * (y1 - y0), z0 + t * (z1 - z0)
            if 0.55 < z - g.height(x, y) < 1.45:
                out.append((x, y, r))
    return np.asarray(out).reshape(-1, 3)


def in_view(obs: np.ndarray, T_W_cam: np.ndarray, max_range: float = 4.0,
            half_fov: float = 0.75) -> np.ndarray:
    """True obstacle discs within ``max_range`` and the horizontal field of view of the
    camera (occlusion ignored)."""
    if len(obs) == 0:
        return np.zeros(0, bool)
    d = obs[:, :2] - T_W_cam[:2, 3]
    f = T_W_cam[:2, 2] / (np.linalg.norm(T_W_cam[:2, 2]) + 1e-9)
    ang = np.arctan2(f[0] * d[:, 1] - f[1] * d[:, 0], d @ f)
    return (np.linalg.norm(d, axis=1) - obs[:, 2] < max_range) & (np.abs(ang) < half_fov)


def hazard_scores(hz_w: np.ndarray, layout, traj_gt_xy: np.ndarray,
                  frames_in_view: np.ndarray | None = None) -> dict:
    """Mapped hazard cells near a true obstacle (precision); true obstacles passed within
    3 m, and those in view within 4 m for at least 10 frames, that have a mapped hazard
    cell nearby (recall). Positions after the trunk-map alignment, so odometry drift blurs
    these numbers."""
    obs = gt_obstacles(layout)
    tr = layout.trunks
    out = {"hazard_cells": int(len(hz_w)), "true_obstacle_discs": int(len(obs))}
    if len(hz_w):
        d_obs = (np.min(np.linalg.norm(hz_w[:, None] - obs[None, :, :2], axis=2)
                        - obs[None, :, 2], axis=1) if len(obs) else np.full(len(hz_w), np.inf))
        d_tr = np.min(np.linalg.norm(hz_w[:, None] - tr[None, :, :2], axis=2) - tr[None, :, 2],
                      axis=1)
        out["hazard_cells_on_obstacles"] = float(np.mean(d_obs < 0.4))
        out["hazard_cells_on_trunks"] = float(np.mean((d_tr < 0.4) & (d_obs >= 0.4)))
    if len(obs):
        passed = np.min(np.linalg.norm(obs[:, None, :2] - traj_gt_xy[None, ::5], axis=2),
                        axis=1) < 3.0
        out["obstacle_discs_passed"] = int(passed.sum())
        if passed.any() and len(hz_w):
            dd = np.min(np.linalg.norm(obs[passed, None, :2] - hz_w[None], axis=2), axis=1)
            out["obstacle_discs_detected"] = float(np.mean(dd < obs[passed, 2] + 0.4))
        if frames_in_view is not None:
            seen = frames_in_view >= 10
            out["obstacle_discs_seen"] = int(seen.sum())
            if seen.any() and len(hz_w):
                dd = np.min(np.linalg.norm(obs[seen, None, :2] - hz_w[None], axis=2), axis=1)
                out["seen_discs_detected"] = float(np.mean(dd < obs[seen, 2] + 0.4))
    return out


def class_scores(trunks_w: np.ndarray, classes: np.ndarray, layout) -> dict:
    """Tree size classes: accuracy and confusion over mapped trees matched to true trees
    (0.6 m), and the inventory (trees per class, estimated vs true)."""
    gt_xy = layout.trunks[:, :2]
    out = {"inventory_true": {n: int(np.sum(layout.tree_class == i))
                              for i, n in enumerate(CLASS_NAMES)},
           "inventory_est": {n: int(np.sum(classes == i)) for i, n in enumerate(CLASS_NAMES)},
           "unclassified": int(np.sum(classes < 0))}
    if len(trunks_w) == 0:
        return out
    d = np.linalg.norm(trunks_w[:, None] - gt_xy[None], axis=2)
    j = np.argmin(d, axis=1)
    ok = (d[np.arange(len(j)), j] < 0.6) & (classes >= 0)
    if ok.any():
        t, e = layout.tree_class[j[ok]], classes[ok]
        conf = np.zeros((3, 3), int)
        np.add.at(conf, (t, e), 1)
        out["class_accuracy"] = float(np.mean(t == e))
        out["confusion_true_by_est"] = conf.tolist()
        out["classified_matched"] = int(ok.sum())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--size", default="small", choices=["small", "medium", "large", "any"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", default="alley", choices=["alley", "edge"])
    ap.add_argument("--depth", default="net", choices=["net", "gt"])
    ap.add_argument("--pose", default="vo", choices=["vo", "gt"])
    ap.add_argument("--input-size", type=int, default=518)
    ap.add_argument("--max-steps", type=int, default=30000)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--video-every", type=int, default=2)
    ap.add_argument("--tag", default="")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--no-correct", action="store_true", help="no landmark/compass/lattice")
    ap.add_argument("--no-compass", action="store_true")
    ap.add_argument("--no-lattice", action="store_true")
    ap.add_argument("--no-landmark", action="store_true", help="no landmark re-sighting")
    ap.add_argument("--world", default="classic", choices=list(WORLDS),
                    help="realistic: terrain, tree classes, bushes, low branches, wind, latency, "
                         "camera effects, random lighting")
    ap.add_argument("--no-effects", action="store_true",
                    help="realistic world without flight and camera effects (diagnostic)")
    ap.add_argument("--sky", default="random", choices=["random", "sun", "overcast"],
                    help="realistic world: force the weather (wind and the rest unchanged)")
    ap.add_argument("--precision", default="fp16", choices=["fp16", "fp32"],
                    help="depth network precision (fp16: half the GPU time and heat)")
    ap.add_argument("--no-hazards", action="store_true", help="ignore non-trunk obstacles")
    ap.add_argument("--near-tree-cost", type=float, default=None,
                    help="path cost multiplier within 1.4 m of a mapped trunk (keeps paths in "
                         "the alley centre, away from low branches); default: explorer's")
    ap.add_argument("--fusion", default="mean", choices=["info", "mean"],
                    help="trunk landmark fusion: range-weighted mean or information form")
    ap.add_argument("--out", default="runs/explore")
    add_thermal_args(ap)
    args = ap.parse_args()
    guard = guard_from_args(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    world = {"classic": "", "realistic": "real_", "farm": "farm_"}[args.world]
    tag = f"{world}{args.size}_s{args.seed}_{args.start}_{args.depth}_{args.pose}{args.tag}"

    layout = generate_layout(args.seed, args.size, world=args.world)
    gt = layout.ground_truth()
    realism = None
    if args.world != "classic" and not args.no_effects:
        realism = RealismConfig.on(overcast_prob={"random": 0.3, "sun": 0.0,
                                                  "overcast": 1.0}[args.sky])
    sim = OrchardSim(layout, seed=args.seed, realism=realism)
    rng = np.random.default_rng(args.seed + 100)
    sim.reset(*sample_start_pose(layout, rng, args.start))

    if args.depth == "net":
        from orchardscout.depth import MonoDepth

        depth_fn = MonoDepth(input_size=args.input_size, fp16=args.precision == "fp16")
    else:
        depth_fn = lambda rgb: sim.depth_gt()  # noqa: E731  diagnostic only
    cfg = AgentConfig()
    cfg.hazards = not args.no_hazards
    cfg.trunk.fusion = args.fusion
    cfg.trunk.correct = not (args.no_correct or args.no_landmark)
    if args.no_correct or args.no_compass:
        cfg.trunk.compass_gain = 0.0
    if args.no_correct or args.no_lattice:
        cfg.trunk.lattice_gain = 0.0
    agent = Agent(sim.K, sim.cam_cfg.pitch_deg, sim.drone_cfg.altitude, depth_fn, cfg,
                  seed=args.seed)
    explorer = Explorer()
    if args.near_tree_cost is not None:
        explorer.cfg.near_cost = args.near_tree_cost
    explorer.debug = args.debug

    writer = None
    if args.video:
        writer = cv2.VideoWriter(str(out / f"explore_{tag}_raw.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), 10, (1280, 720))

    T_M_W = None
    traj_gt, traj_est, hist = [], [], []
    distance, R, t = 0.0, None, None
    t_start = time.perf_counter()
    status = "max_steps"
    h_start = sim.ground_height(*sim.state.pos[:2])
    obs_gt = gt_obstacles(layout)
    obs_frames = np.zeros(len(obs_gt), np.int64)  # frames each obstacle was in view (eval)
    contacts: list[dict] = []  # situation at the start of each contact (eval)
    hazards = np.zeros((0, 2))
    for step in range(args.max_steps):
        T_W = sim.T_world_cam()
        override = None
        if args.pose == "gt" and T_M_W is not None:
            override = T_M_W @ T_W
            # The agent's map frame measures height from the ground under the drone (the
            # odometry fixes height from the ground plane every frame); on uneven ground the
            # perfect pose must follow the same convention, or hills enter the height bands.
            override[2, 3] -= sim.ground_height(*sim.state.pos[:2]) - h_start
        rgb = sim.rgb()
        obs_frames += in_view(obs_gt, T_W)
        guard.step()
        res = agent.step(rgb, override)
        if res.T_M_cam is None:  # no ground plane yet: turn slowly until one is visible
            sim.step((0.0, 0.0), 0.3)
            continue
        if T_M_W is None:
            # Perfect pose (diagnostic) uses the world pose in a level map frame: heading and
            # position from the first agent pose, no tilt. The agent's first frame is levelled
            # on the ground plane under the start; on a hillside that tilt (a few degrees)
            # grew to a height error of ~1 m across a medium orchard, trunks left the
            # detection band and the ground entered the hazard band. (The odometry itself
            # re-levels on the local ground every frame.)
            Rm = res.T_M_cam[:3, :3] @ T_W[:3, :3].T
            Rz = geo.rot_z(float(np.arctan2(Rm[1, 0], Rm[0, 0])))
            T_M_W = geo.make_T(Rz, res.T_M_cam[:3, 3] - Rz @ T_W[:3, 3])
            R, t = start_alignment_2d(res.T_M_cam, T_W)
        if traj_gt:
            distance += float(np.linalg.norm(T_W[:2, 3] - traj_gt[-1][:2, 3]))
        traj_gt.append(T_W)
        traj_est.append(res.T_M_cam)

        trunks = agent.mapper.trunks.confirmed()
        samples = agent.mapper.row_spacing_samples()
        explorer.row_spacing = float(np.median(samples)) if len(samples) else None
        explorer.need_spacing = not agent.mapper.spacing_ready
        explorer.row_dir = agent.mapper.row_direction()
        hazards = agent.hazards()
        v, w = explorer.command(res.T_M_cam, agent.mapper.grid,
                                agent.mapper.trunks.provisional(explorer.cfg.relevance_min_obs),
                                agent.mapper.trunks.provisional(3), hazards)

        est = None
        if step % 25 == 0 or explorer.done:
            est = agent.estimate()
            hist.append({"step": step, "distance_m": distance,
                         "coverage": coverage(agent.mapper.grid, layout, R, t),
                         "n_trunks": int(len(trunks)), **(est.to_dict() if est else {})})
        if args.debug and step % 50 == 0 and R is not None:
            pe = res.T_M_cam[:2, 3] @ R.T + t
            fe, fg = res.T_M_cam[:2, 2] @ R.T, T_W[:2, 2]
            yerr = np.degrees(np.arctan2(fe[0] * fg[1] - fe[1] * fg[0], fe @ fg))
            m = agent.mapper
            print(f"  dbg {step}: xy err {np.linalg.norm(pe - T_W[:2, 3]):.2f} m, yaw err "
                  f"{-yerr:+.1f} deg, compass n={len(m.compass_log)} last "
                  f"{(m.compass_log or [0])[-1]:+.1f}, lattice n={len(m.lattice_log)} last "
                  f"{(m.lattice_log or [0])[-1]:+.2f}, mode {explorer.mode}", flush=True)
        if step % 200 == 0:
            h = hist[-1]
            print(f"step {step:5d} {explorer.mode:6s} dist {distance:6.1f} m cov "
                  f"{100 * h['coverage']:5.1f}% trunks {len(trunks):4d} rows {h.get('n_rows')} "
                  f"L {h.get('length_m', float('nan')):.1f} W {h.get('width_m', float('nan')):.1f} "
                  f"coll {len(sim.collisions)} | {time.perf_counter() - t_start:.0f}s", flush=True)
        if writer is not None and step % args.video_every == 0:
            e = est or agent.estimate()
            lines = [f"distance {distance:5.1f} m   trees mapped {len(trunks)}   "
                     f"mode {explorer.mode}"]
            if e is not None:
                lines.append(f"estimate: {e.n_rows} rows, {e.length_m:.1f} m x {e.width_m:.1f} m, "
                             f"row spacing {e.row_spacing_m:.2f} m")
            cls = agent.tree_classes()
            if args.world != "classic":
                lines.append("trees: " + ", ".join(
                    f"{n} {int(np.sum(cls == i))}" for i, n in enumerate(CLASS_NAMES))
                    + f", unmeasured {int(np.sum(cls < 0))}   hazard cells {len(hazards)}")
            path_xy = np.array([T[:2, 3] for T in traj_est])
            panel = render_map_panel(agent.mapper.grid, trunks, path_xy, res.T_M_cam,
                                     explorer.plan, explorer.last_frontiers, e, text_lines=lines,
                                     hazards=hazards, classes=cls)
            frame = compose_frame(rgb, res.frame.depth, panel,
                                  caption="map: agent's own estimate (no ground truth)")
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        if explorer.done:
            status = explorer.status
            break
        if sim.drop_frame():  # the camera drops a frame: the drone flies on unseen
            sim.step(v, w)
        hit = sim.step(v, w)
        if hit.collided and (not contacts or contacts[-1]["with"] != hit.collision_with
                             or sim.t - contacts[-1]["t"] > 1.0):
            # diagnostics for the first step of each contact (evaluation only)
            p_m = res.T_M_cam[:2, 3]
            near_hz = np.linalg.norm(hazards - p_m, axis=1).min() if len(hazards) else None
            ptr = agent.mapper.trunks.provisional(3)
            near_tr = np.linalg.norm(ptr - p_m, axis=1).min() if len(ptr) else None
            k = (int(np.argmin(np.linalg.norm(obs_gt[:, :2] - sim.state.pos[:2], axis=1)))
                 if len(obs_gt) else None)
            fwd = np.array([np.cos(sim.state.yaw), np.sin(sim.state.yaw)])
            to_obs = (obs_gt[k, :2] - sim.state.pos[:2]) if k is not None else None
            contacts.append({
                "t": round(sim.t, 1), "with": hit.collision_with, "mode": explorer.mode,
                "cmd_v": [round(float(x), 2) for x in v], "cmd_w": round(float(w), 2),
                "nearest_hazard_cell_m": None if near_hz is None else round(float(near_hz), 2),
                "nearest_mapped_trunk_m": None if near_tr is None else round(float(near_tr), 2),
                "nearest_obstacle_frames_in_view": None if k is None else int(obs_frames[k]),
                "nearest_obstacle_bearing_deg": None if k is None else round(float(np.degrees(
                    np.arctan2(fwd[0] * to_obs[1] - fwd[1] * to_obs[0], fwd @ to_obs))), 0),
                "wind_drift_mps": round(float(np.linalg.norm(sim._drift)), 2),
            })
        if hit.collided and args.debug:
            p_m = res.T_M_cam[:2, 3]
            dmin = (np.min(np.linalg.norm(trunks - p_m, axis=1)) if len(trunks) else np.inf)
            print(f"  collision step {step} with {hit.collision_with} at gt {sim.state.pos[:2]}"
                  f" est {p_m} mode {explorer.mode} cmd v={v} w={w:.2f} goal "
                  f"{None if explorer.plan is None else explorer.plan.goal} nearest mapped trunk"
                  f" {dmin:.2f} m", flush=True)

    wall = time.perf_counter() - t_start
    if writer is not None:
        writer.release()
    traj_gt, traj_est = np.stack(traj_gt), np.stack(traj_est)
    to_world = lambda xy: xy @ R.T + t  # noqa: E731
    p_est = to_world(traj_est[:, :2, 3])
    err = np.linalg.norm(p_est - traj_gt[:, :2, 3], axis=1)
    trunks_w = to_world(agent.mapper.trunks.confirmed())
    hz_m = agent.hazards()
    hz_w = to_world(hz_m) if len(hz_m) else np.zeros((0, 2))
    classes = agent.tree_classes()
    est = agent.estimate()
    icp = None
    trunks_icp, hz_icp = trunks_w, hz_w
    if len(trunks_w) >= 3:
        Ri, ti = icp_2d(trunks_w, layout.trunks[:, :2])
        trunks_icp = trunks_w @ Ri.T + ti
        hz_icp = hz_w @ Ri.T + ti if len(hz_w) else hz_w
        icp = match_points(trunks_icp, layout.trunks[:, :2], 0.5)
    events = collision_events(sim.collisions)
    by_type: dict[str, int] = {}
    for e in events:
        kind = "".join(ch for ch in e["with"] if ch.isalpha())
        by_type[kind] = by_type.get(kind, 0) + 1
    result = {
        "orchard": gt,
        "start": args.start,
        "depth_source": args.depth,
        "pose_source": args.pose,
        "status": status,
        "steps": len(traj_gt),
        "sim_time_s": round(sim.t, 1),
        "wall_time_s": round(wall, 1),
        "distance_m": distance,
        "coverage": hist[-1]["coverage"] if hist else 0.0,
        "collisions": len(sim.collisions),  # simulation steps in contact
        "collision_events": events,
        "collision_events_by_type": by_type,
        "contact_diagnostics": contacts,
        "world": args.world,
        "effects": realism is not None,
        "precision": args.precision if args.depth == "net" else None,
        "fusion": args.fusion,
        "weather": None if realism is None else {
            "wind_mps": round(float(np.linalg.norm(sim.wind)), 2),
            "overcast": sim.render_cfg.overcast},
        "trees": class_scores(trunks_icp, classes, layout),
        "hazards": None if args.no_hazards else hazard_scores(hz_icp, layout,
                                                               traj_gt[:, :2, 3], obs_frames),
        "hazard_stops": explorer.n_hazard_stops,
        "bumps": explorer.n_bumps,
        **guard.stats.to_dict(),
        "vo_final_xy_error_m": float(err[-1]),
        "vo_drift_pct": float(100 * err[-1] / max(distance, 1e-9)),
        "trunks_start_aligned": match_points(trunks_w, layout.trunks[:, :2], 0.5),
        "trunks_icp_aligned": icp,
        "estimate": est.to_dict() if est else None,
        "size": size_errors(est.to_dict(), gt) if est else None,
        "plans": explorer.n_plans,
        "safety_interventions": explorer.n_safety,
        "fallback_plans": explorer.n_fallback,
        "final_spins": explorer.n_final_spins,
        "measure_spins": explorer.n_measure_spins,
        "escapes": explorer.n_escapes,
        "spacing_samples": {"close_range_window": len(agent.mapper.local_row_spacing),
                            "single_frame": len(agent.mapper.frame_row_spacing)},
        **agent.timing_summary(),
    }
    brief = {k: v for k, v in result.items() if k not in ("orchard", "estimate")}
    print(json.dumps(brief, indent=1))
    (out / f"explore_{tag}.json").write_text(json.dumps({**result, "history": hist}, indent=1))
    corners_w = to_world(np.array(est.corners)) if est else None
    title = (f"{args.depth} depth, {args.pose} pose: {distance:.0f} m flown, {status} | "
             + (f"est {est.n_rows} rows, {est.length_m:.1f} x {est.width_m:.1f} m | "
                f"true {gt['n_rows']} rows, {gt['length_m']:.1f} x {gt['width_m']:.1f} m"
                if est else "no estimate"))
    plot_map(agent.mapper.grid, trunks_w, layout.trunks, traj_gt[:, :2, 3], p_est, corners_w,
             out / f"explore_{tag}_map.png", title=title, transform=(R, t), hazards_w=hz_w,
             gt_obstacles=gt_obstacles(layout) if args.world != "classic" else None,
             trunk_classes=classes)
    plot_size_convergence(hist, gt, out / f"explore_{tag}_size.png")
    plot_coverage(hist, out / f"explore_{tag}_coverage.png")
    sim.close()
    print(f"saved to {out.resolve()}")


if __name__ == "__main__":
    main()
