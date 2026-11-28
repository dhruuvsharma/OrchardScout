"""The ground station: receives the drone's video, runs every model, flies the drone.

Everything that needs compute runs here, on the ground computer: monocular depth, visual
odometry, the 2-D maps, the 3-D voxel map, the image filters and the explorer. Commands
(body-frame velocity and yaw rate) go back over the link, each stamped with the frame it
was computed from.

    python scripts/ground_station.py --link udp --out runs/net          # simulated drone
    python scripts/ground_station.py --link tello --model da2-small     # a Tello (untested)
    python scripts/ground_station.py --link video --video walk.mp4 --calib phone.json
    python scripts/ground_station.py --link video --video fpv.mp4 --every 1 --width 360 \
        --vfov 70 --level roll --pitch 9 --no-rows --no-explore   # banking FPV footage

Outputs in ``--out`` (prefix ``--tag``): ``*_estimate.json`` (orchard size, tree classes,
timing, link statistics), ``*_trajectory.npz``, ``*_map.png`` (2-D map), and the 3-D map
as ``*_3d.html`` (interactive viewer), ``*_voxels.npz``, ``*_cubes.glb`` and ``*_cubes.ply``.
``--record DIR`` also keeps every panel and number of the flight for the dashboard video
(:mod:`orchardscout.record`, ``scripts/make_update_video.py``).
No simulator ground truth is used here.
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

from orchardscout.agent import Agent, AgentConfig  # noqa: E402
from orchardscout.explore import Explorer  # noqa: E402
from orchardscout.export3d import (  # noqa: E402
    cube_mesh,
    height_colors,
    render_png,
    save_glb,
    save_ply_mesh,
    save_viewer,
)
from orchardscout.filters import FrameAnalyzer  # noqa: E402
from orchardscout.record import FlightRecorder, frame_state  # noqa: E402
from orchardscout.thermal import add_thermal_args, guard_from_args  # noqa: E402
from orchardscout.trees import CLASS_NAMES  # noqa: E402
from orchardscout.viz import compose_frame, render_map_panel  # noqa: E402
from orchardscout.voxels import with_trunk_columns  # noqa: E402


def open_link(args):
    if args.link == "udp":
        from orchardscout.link.ground import UdpDroneLink

        return UdpDroneLink(args.listen_port, args.drone_host, args.drone_port)
    if args.link == "tello":
        from orchardscout.link.tello import TelloLink

        cal = json.loads(Path(args.calib).read_text()) if args.calib else {}
        return TelloLink(K=np.asarray(cal["K"]) if "K" in cal else None,
                         pitch_deg=cal.get("pitch_deg", args.pitch),
                         altitude=cal.get("altitude", args.altitude), dist=cal.get("dist"))
    from orchardscout.link.video_file import VideoFileLink

    masks = [tuple(float(v) for v in m.split(",")) for m in args.mask]
    if any(len(m) != 6 for m in masks):
        raise SystemExit("--mask takes x0,y0,x1,y1,t0,t1")
    return VideoFileLink(args.video, args.calib, every=args.every, pitch_deg=args.pitch,
                         altitude=args.altitude, resize_width=args.width,
                         hfov_deg=args.hfov, vfov_deg=args.vfov, level=args.level,
                         level_pitch=args.level_pitch, masks=masks, start_s=args.start,
                         end_s=args.end)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--link", default="udp", choices=["udp", "tello", "video"])
    ap.add_argument("--listen-port", type=int, default=5600)
    ap.add_argument("--drone-host", default="127.0.0.1")
    ap.add_argument("--drone-port", type=int, default=5602)
    ap.add_argument("--video", default=None)
    ap.add_argument("--calib", default=None, help="camera calibration JSON (K, width, ...)")
    ap.add_argument("--every", type=int, default=3, help="video: use every n-th frame")
    ap.add_argument("--width", type=int, default=640, help="video: working width, px")
    ap.add_argument("--hfov", type=float, default=70.0,
                    help="video without --calib: horizontal field of view, deg")
    ap.add_argument("--vfov", type=float, default=None,
                    help="video without --calib: vertical field of view, deg (overrides --hfov)")
    ap.add_argument("--level", default="off", choices=["off", "roll", "full"],
                    help="video: remove the camera roll (and pitch: full), estimated from "
                         "trunk lines and frame-to-frame rotation")
    ap.add_argument("--level-pitch", type=float, default=None,
                    help="--level full: optical-axis elevation, deg (default -pitch)")
    ap.add_argument("--mask", action="append", default=[],
                    help="video: burned-in overlay box x0,y0,x1,y1,t0,t1 (source px, s)")
    ap.add_argument("--start", type=float, default=0.0, help="video: start time, s")
    ap.add_argument("--end", type=float, default=None, help="video: end time, s")
    ap.add_argument("--pitch", type=float, default=5.0, help="camera mount pitch, deg down")
    ap.add_argument("--altitude", type=float, default=1.0, help="flight height, m")
    ap.add_argument("--model", default="da2-small")
    ap.add_argument("--precision", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--input-size", type=int, default=None)
    ap.add_argument("--no-voxels", action="store_true")
    ap.add_argument("--voxel", type=float, default=0.1)
    ap.add_argument("--no-filters", action="store_true",
                    help="no rule-based class labels for the voxels")
    ap.add_argument("--no-explore", action="store_true", help="map only, never steer")
    ap.add_argument("--no-rows", action="store_true",
                    help="not an orchard (e.g. a forest): no row compass or lattice corrections")
    ap.add_argument("--max-frames", type=int, default=30000)
    ap.add_argument("--show", action="store_true", help="live window (camera, depth, map)")
    ap.add_argument("--record", default=None,
                    help="directory: record every frame's panels and numbers (video)")
    ap.add_argument("--record-voxels-every", type=int, default=10)
    ap.add_argument("--out", default="runs/net")
    ap.add_argument("--tag", default="ground")
    add_thermal_args(ap)
    args = ap.parse_args()
    guard = guard_from_args(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pre = out / args.tag

    link = open_link(args)
    cam = link.camera
    K = np.asarray(cam["K"], float)
    print(f"ground: camera {cam['width']}x{cam['height']}, pitch {cam['pitch_deg']} deg, "
          f"flight height {cam['altitude']} m; depth model {args.model}", flush=True)
    from orchardscout.depth import make_depth

    depth_fn = make_depth(args.model, K, fp16=args.precision == "fp16",
                          input_size=args.input_size)
    cfg = AgentConfig(voxels=not args.no_voxels)
    cfg.voxel.voxel = args.voxel
    if args.no_rows:
        cfg.trunk.compass_gain = 0.0
        cfg.trunk.lattice_gain = 0.0
    analyzer = None if args.no_filters else FrameAnalyzer(K)
    last_info: dict = {}

    def labeller(frame, pose):
        t = time.perf_counter()
        info = analyzer(frame.rgb, frame.gray, frame.depth, frame.sky, pose,
                        cam["altitude"])
        last_info["info"] = info
        last_info["ms"] = 1e3 * (time.perf_counter() - t)
        return info.labels

    def box(e):  # the orchard-size box means nothing without rows (e.g. a forest)
        return None if args.no_rows else e

    agent = Agent(K, cam["pitch_deg"], cam["altitude"], depth_fn, cfg,
                  labeller=None if analyzer is None else labeller)
    explorer = None if args.no_explore else Explorer()
    rec = None
    if args.record:
        rec = FlightRecorder(args.record, {
            "camera": {k: cam[k] for k in ("width", "height", "pitch_deg", "altitude")},
            "K": K.tolist(), "model": args.model, "link": args.link,
            "voxel_m": args.voxel, "filters": analyzer is not None,
            "video": args.video, "level": args.level, "rows": not args.no_rows,
            "camera_full": {k: v for k, v in cam.items() if k != "K"}},
            voxel_every=args.record_voxels_every,
            tile=(320, 180) if cam["height"] > cam["width"] else (240, 320))

    traj, seqs, lat, att = [], [], [], []
    status, t0, n = "link_closed", time.perf_counter(), 0
    idle = 0
    v, w = np.zeros(2), 0.0
    while n < args.max_frames:
        fr = link.get_frame(timeout=2.0)
        if fr is None:
            if link.finished:
                status = (getattr(link, "bye", None) or {}).get("status", "link_closed")
                break
            idle += 1
            if idle > 60:
                status = "no_video"
                break
            continue
        idle = 0
        n += 1
        guard.step()
        res = agent.step(fr.rgb, invalid=fr.invalid)
        if "roll_deg" in fr.telemetry:
            att.append((fr.telemetry["roll_deg"], fr.telemetry["pitch_deg"],
                        fr.telemetry["att_measured"]))
        if res.T_M_cam is None:  # no ground plane yet: turn slowly until one is visible
            link.send_command(fr.seq, (0.0, 0.0), 0.3)
            continue
        traj.append(res.T_M_cam)
        seqs.append(fr.seq)
        if explorer is not None:
            m = agent.mapper
            samples = m.row_spacing_samples()
            explorer.row_spacing = float(np.median(samples)) if len(samples) else None
            explorer.need_spacing = not m.spacing_ready
            explorer.row_dir = m.row_direction()
            v, w = explorer.command(res.T_M_cam, m.grid,
                                    m.trunks.provisional(explorer.cfg.relevance_min_obs),
                                    m.trunks.provisional(3), agent.hazards())
            done = explorer.done
            link.send_command(fr.seq, v, w, mode="stop" if done else "fly",
                              status=explorer.status if done else "")
            if done:
                status = explorer.status
                break
        lat.append(time.monotonic() - fr.received)
        if rec is not None:
            info = last_info.pop("info", None)
            st = frame_state(n, fr, res, agent, explorer, guard, link, 1e3 * lat[-1], info,
                             last_info.pop("ms", None))
            st["cmd"] = [round(float(v[0]), 3), round(float(v[1]), 3), round(float(w), 3)]
            e = agent.estimate()
            lines = [f"trees mapped {st['trees']}   mode "
                     f"{'-' if explorer is None else explorer.mode}"]
            if e is not None and not args.no_rows:
                lines.append(f"estimate: {e.n_rows} rows, {e.length_m:.1f} m x "
                             f"{e.width_m:.1f} m, row spacing {e.row_spacing_m:.2f} m")
            panel = render_map_panel(agent.mapper.grid, agent.mapper.trunks.confirmed(),
                                     np.array([T[:2, 3] for T in traj]), res.T_M_cam,
                                     None if explorer is None else explorer.plan,
                                     None if explorer is None else explorer.last_frontiers, box(e),
                                     size=(720, 720), text_lines=lines,
                                     hazards=agent.hazards(), classes=agent.tree_classes())
            rec.frame(n, fr.rgb, res.frame.depth, res.frame.gray, info, panel, st)
            if agent.voxmap is not None and n % rec.voxel_every == 0:
                rec.voxels(n, agent.voxmap.occupied())
        if n % 200 == 0:
            e = agent.estimate()
            print(f"ground: frame {fr.seq} ({n} processed) trees "
                  f"{len(agent.mapper.trunks.confirmed())} rows {e.n_rows if e else None} "
                  f"voxels {0 if agent.voxmap is None else agent.voxmap.n} blocks, "
                  f"{time.perf_counter() - t0:.0f} s", flush=True)
        if args.show:
            e = agent.estimate()
            panel = render_map_panel(agent.mapper.grid, agent.mapper.trunks.confirmed(),
                                     np.array([T[:2, 3] for T in traj]), res.T_M_cam,
                                     None if explorer is None else explorer.plan,
                                     None if explorer is None else explorer.last_frontiers, box(e),
                                     hazards=agent.hazards(), classes=agent.tree_classes())
            img = compose_frame(fr.rgb, res.frame.depth, panel, caption="ground station")
            cv2.imshow("OrchardScout ground station", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            if cv2.waitKey(1) & 0xFF == 27:
                status = "operator_stop"
                link.send_command(fr.seq, (0.0, 0.0), 0.0, mode="stop", status=status)
                break
    wall = time.perf_counter() - t0
    if rec is not None:
        if agent.voxmap is not None:
            rec.voxels(n, agent.voxmap.occupied())
        rec.close()
    link_stats = getattr(link, "stats", {})
    link.close()

    # ------------------------------------------------------------ outputs
    e = agent.estimate()
    cls = agent.tree_classes()
    result = {
        "status": status, "frames_processed": n, "wall_s": round(wall, 1),
        "model": args.model, "link": args.link, "link_stats": link_stats,
        "processing_latency_ms": {"median": round(1000 * float(np.median(lat)), 1)
                                  if lat else None,
                                  "p95": round(1000 * float(np.percentile(lat, 95)), 1)
                                  if lat else None},
        "estimate": e.to_dict() if e else None,
        "trees": {name: int(np.sum(cls == i)) for i, name in enumerate(CLASS_NAMES)}
        | {"unmeasured": int(np.sum(cls < 0))},
        "timing_ms": agent.timing_summary(), "gpu": guard.stats.to_dict(),
        "vo_lost_frames": int(agent.vo.n_lost),
    }
    if att:
        a = np.asarray(att, float)
        result["attitude"] = {"frames": len(a), "trunk_measured_frac": round(a[:, 2].mean(), 3),
                              "roll_deg": [round(a[:, 0].min(), 1), round(a[:, 0].max(), 1)],
                              "pitch_deg": [round(a[:, 1].min(), 1), round(a[:, 1].max(), 1)],
                              "abs_roll_median": round(float(np.median(np.abs(a[:, 0]))), 1)}
    T = np.asarray(traj) if traj else np.zeros((0, 4, 4))
    np.savez_compressed(f"{pre}_trajectory.npz", seq=np.asarray(seqs), T_M_cam=T,
                        trunks=agent.mapper.trunks.confirmed(), tree_classes=cls,
                        diameters=agent.mapper.trunks.diameters(),
                        hazards=agent.hazards())
    if len(T):
        panel = render_map_panel(agent.mapper.grid, agent.mapper.trunks.confirmed(), T[:, :2, 3],
                                 T[-1], None, None, box(e), hazards=agent.hazards(), classes=cls)
        cv2.imwrite(f"{pre}_map.png", cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
    if agent.voxmap is not None:
        raw = agent.voxmap.occupied()
        # exported world: mapped trunks drawn as solid columns (measured diameter, else 15 cm)
        cloud = with_trunk_columns(raw, agent.mapper.trunks.confirmed(),
                                   agent.mapper.trunks.diameters())
        result["voxels"] = {"occupied": len(cloud), "blocks": agent.voxmap.n,
                            "memory_mb": round(agent.voxmap.memory_mb, 1),
                            "voxel_m": cloud.voxel}
        for name, c in (("voxels_raw", raw), ("voxels", cloud)):
            np.savez_compressed(f"{pre}_{name}.npz", centres=c.centres, rgb=c.rgb, cls=c.cls,
                                hits=c.hits, logodds=c.logodds, voxel=c.voxel)
        save_viewer(f"{pre}_3d.html", cloud, trajectory=T[:, :3, 3] if len(T) else None,
                    title="OrchardScout 3-D map")
        if len(cloud):
            V, F, C = cube_mesh(cloud.centres, cloud.voxel, height_colors(cloud.centres[:, 2]))
            save_glb(f"{pre}_cubes.glb", V, F, C)
            save_ply_mesh(f"{pre}_cubes.ply", V, F, C)
            render_png(f"{pre}_3d.png", cloud.centres, height_colors(cloud.centres[:, 2]),
                       cloud.voxel, trajectory=T[:, :3, 3] if len(T) else None)
    Path(f"{pre}_estimate.json").write_text(json.dumps(result, indent=1))
    print("ground:", json.dumps({k: result[k] for k in ("status", "frames_processed",
                                                         "estimate", "trees")}), flush=True)


if __name__ == "__main__":
    main()
