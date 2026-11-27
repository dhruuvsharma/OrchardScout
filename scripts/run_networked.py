"""One autonomous flight with the drone and the ground station as two processes on a UDP
link, then the scores (orchard size, contacts, link latency, 3-D map).

    python scripts/run_networked.py --world farm --size small --seed 0 --out runs/net
    python scripts/run_networked.py ... --wifi                    # emulated Wi-Fi link
    python scripts/run_networked.py ... --mode realtime --time-scale 0.5
    python scripts/run_networked.py ... -- --model da3-metric-large   # ground-station args

Everything after ``--`` goes to ``ground_station.py``.
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orchardscout import eval3d  # noqa: E402
from orchardscout.metrics import size_errors, start_alignment_2d  # noqa: E402
from orchardscout.orchard import WORLDS, generate_layout  # noqa: E402


def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def collision_events(hits, gap: float = 0.15) -> list[dict]:
    events: list[dict] = []
    for t, name in hits:
        if events and t - events[-1]["t_end"] <= gap and events[-1]["with"] == name:
            events[-1]["t_end"] = t
        else:
            events.append({"t": round(t, 2), "t_end": t, "with": name})
    for e in events:
        e["duration_s"] = round(e.pop("t_end") - e["t"] + 0.1, 2)
    return events


def evaluate(drone: dict, ground_prefix: Path, voxel_eval: bool) -> dict:
    layout = generate_layout(drone["seed"], drone["size"], world=drone["world"])
    gt = layout.ground_truth()
    est = json.loads(Path(f"{ground_prefix}_estimate.json").read_text())
    res = {"status_drone": drone["status"], "status_ground": est["status"],
           "frames_sent": drone["frames_sent"], "frames_processed": est["frames_processed"],
           "frames_lost_camera": drone["frames_lost_camera"],
           "frames_lost_link": drone["frames_lost_link"],
           "hover_steps": drone["hover_steps"], "distance_m": drone["distance_m"],
           "contact_events": collision_events(drone["collisions"]),
           "latency_frames_median": float(np.median(drone["latency_frames"]))
           if drone["latency_frames"] else None,
           "command_latency_ms": {
               "median": float(np.median(drone["latency_ms"])) if drone["latency_ms"] else None,
               "p95": float(np.percentile(drone["latency_ms"], 95))
               if drone["latency_ms"] else None},
           "ground": {k: est[k] for k in ("processing_latency_ms", "timing_ms", "gpu",
                                          "trees", "link_stats") if k in est},
           "gt": gt}
    if est.get("estimate"):
        res["size"] = size_errors(est["estimate"], gt)
    tr = np.load(f"{ground_prefix}_trajectory.npz")
    if len(tr["seq"]) and voxel_eval and drone["world"] == "farm":
        steps = {s["frame"]: np.asarray(s["T_world_cam"]) for s in drone["steps"]}
        s0 = int(tr["seq"][0])
        R2, t2 = start_alignment_2d(tr["T_M_cam"][0], steps[s0])
        xy_err = [np.linalg.norm(T[:2, 3] @ R2.T + t2 - steps[int(s)][:2, 3])
                  for s, T in zip(tr["seq"], tr["T_M_cam"], strict=True) if int(s) in steps]
        res["pose_xy_error_m"] = {"median": round(float(np.median(xy_err)), 3),
                                  "max": round(float(np.max(xy_err)), 3)}
        seen_f = Path(drone["_path"]).with_suffix(".seen.npz")
        obj = ocls = None
        for key, suffix in (("map3d", "voxels"), ("map3d_raw", "voxels_raw")):
            vf = Path(f"{ground_prefix}_{suffix}.npz")
            if not (vf.exists() and seen_f.exists()):
                continue
            if obj is None:
                obj, ocls = eval3d.gt_object_surfaces(layout)
                seen = np.load(seen_f)
            c = np.load(vf)["centres"]
            recon = np.column_stack([c[:, :2] @ R2.T + t2, c[:, 2]])
            res[key] = eval3d.score(recon, obj, ocls, seen["seen"], seen["cls"])
    return res


def main() -> None:
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--world", default="farm", choices=WORLDS)
    ap.add_argument("--size", default="small")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", default="alley")
    ap.add_argument("--sky", default="random")
    ap.add_argument("--mode", default="lockstep", choices=["lockstep", "realtime"])
    ap.add_argument("--time-scale", type=float, default=1.0)
    ap.add_argument("--codec", default="h264")
    ap.add_argument("--wifi", action="store_true")
    ap.add_argument("--max-steps", type=int, default=30000)
    ap.add_argument("--no-3d-eval", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="runs/net")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"net_{args.world}_{args.size}{args.seed}_{args.mode}" \
           f"{'_wifi' if args.wifi else ''}{args.tag}"
    vport, cport = free_port(), free_port()
    py = sys.executable
    drone_cmd = [py, "-u", str(ROOT / "scripts/sim_drone.py"), "--world", args.world,
                 "--size", args.size, "--seed", str(args.seed), "--start", args.start,
                 "--sky", args.sky, "--mode", args.mode, "--time-scale", str(args.time_scale),
                 "--codec", args.codec, "--video-port", str(vport), "--cmd-port", str(cport),
                 "--max-steps", str(args.max_steps), "--out", str(out / f"{name}_drone.json")]
    if args.wifi:
        drone_cmd.append("--wifi")
    if not args.no_3d_eval and args.world == "farm":
        drone_cmd.append("--observe-gt")
    ground_cmd = [py, "-u", str(ROOT / "scripts/ground_station.py"), "--link", "udp",
                  "--listen-port", str(vport), "--drone-port", str(cport), "--out", str(out),
                  "--tag", f"{name}_ground", *extra]
    t0 = time.time()
    with open(out / f"{name}_drone.log", "w") as fd, open(out / f"{name}_ground.log", "w") as fg:
        pd = subprocess.Popen(drone_cmd, stdout=fd, stderr=subprocess.STDOUT, cwd=ROOT)
        pg = subprocess.Popen(ground_cmd, stdout=fg, stderr=subprocess.STDOUT, cwd=ROOT)
        rd, rg = pd.wait(), pg.wait()
    print(f"{name}: drone exit {rd}, ground exit {rg}, {time.time() - t0:.0f} s", flush=True)
    drone = json.loads((out / f"{name}_drone.json").read_text())
    drone["_path"] = str(out / f"{name}_drone.json")
    res = evaluate(drone, out / f"{name}_ground", not args.no_3d_eval)
    res.update({"name": name, "commit": subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
        cwd=ROOT).stdout.strip(), "mode": args.mode, "wifi": args.wifi,
        "ground_args": extra, "wall_s": round(time.time() - t0, 1)})
    (out / f"{name}_result.json").write_text(json.dumps(res, indent=1))
    brief = {k: res.get(k) for k in ("status_drone", "status_ground", "frames_sent",
                                     "frames_processed", "distance_m", "command_latency_ms",
                                     "pose_xy_error_m")}
    brief["contacts"] = len(res["contact_events"])
    if "size" in res:
        s = res["size"]
        brief["rows"] = f"{s.get('n_rows_est')}/{s.get('n_rows_true')}"
        brief["length_err_pct"] = round(s.get("length_m_err_pct", float("nan")), 1)
        brief["width_err_pct"] = round(s.get("width_m_err_pct", float("nan")), 1)
    if "map3d" in res:
        brief["map3d"] = {k: v for k, v in res["map3d"].items() if k.startswith("f@")}
    print(json.dumps(brief, indent=1))


if __name__ == "__main__":
    main()
