"""The simulated drone as a separate process: streams video and telemetry over UDP to a
ground station and flies the commands it gets back (see :mod:`orchardscout.link`).

    python scripts/sim_drone.py --world farm --size small --seed 0 --out runs/net/drone.json
    python scripts/ground_station.py --out runs/net            # in another terminal

Ground truth (true trajectory, collisions; with ``--observe-gt`` also the true surfaces
the camera saw, for the 3-D scores) is written to ``--out`` for evaluation only; nothing of
it is sent to the ground station.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orchardscout.link.sim_drone import SimDroneConfig, SimDroneServer  # noqa: E402
from orchardscout.link.transport import NetEmConfig  # noqa: E402
from orchardscout.orchard import WORLDS, generate_layout, sample_start_pose  # noqa: E402
from orchardscout.sim import OrchardSim, RealismConfig  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--world", default="farm", choices=WORLDS)
    ap.add_argument("--size", default="small", choices=["small", "medium", "large", "any"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", default="alley", choices=["alley", "edge"])
    ap.add_argument("--sky", default="random", choices=["random", "sun", "overcast"])
    ap.add_argument("--no-effects", action="store_true")
    ap.add_argument("--mode", default="lockstep", choices=["lockstep", "realtime"])
    ap.add_argument("--time-scale", type=float, default=1.0)
    ap.add_argument("--codec", default="h264", choices=["h264", "jpeg"])
    ap.add_argument("--bitrate", type=int, default=2500, help="kbit/s")
    ap.add_argument("--wifi", action="store_true", help="emulate a Wi-Fi link (delay, "
                    "jitter, 1 %% loss in bursts, 8 Mbit/s)")
    ap.add_argument("--loss", type=float, default=None, help="datagram loss (overrides)")
    ap.add_argument("--cmd-loss", type=float, default=0.0)
    ap.add_argument("--ground-host", default="127.0.0.1")
    ap.add_argument("--video-port", type=int, default=5600)
    ap.add_argument("--cmd-port", type=int, default=5602)
    ap.add_argument("--max-steps", type=int, default=30000)
    ap.add_argument("--observe-gt", action="store_true",
                    help="record the true surfaces seen (farm world, for 3-D scores)")
    ap.add_argument("--out", default="runs/net/drone.json")
    args = ap.parse_args()

    layout = generate_layout(args.seed, args.size, world=args.world)
    realism = None
    if args.world != "classic" and not args.no_effects:
        realism = RealismConfig.on(overcast_prob={"random": 0.3, "sun": 0.0,
                                                  "overcast": 1.0}[args.sky])
    sim = OrchardSim(layout, seed=args.seed, realism=realism)
    rng = np.random.default_rng(args.seed + 100)
    sim.reset(*sample_start_pose(layout, rng, args.start))
    netem = NetEmConfig.wifi() if args.wifi else NetEmConfig()
    if args.loss is not None:
        netem.loss = args.loss
    cfg = SimDroneConfig(ground_host=args.ground_host, video_port=args.video_port,
                         cmd_port=args.cmd_port, codec=args.codec, bitrate_kbps=args.bitrate,
                         mode=args.mode, time_scale=args.time_scale, max_steps=args.max_steps,
                         netem=netem, cmd_loss=args.cmd_loss, seed=args.seed)
    server = SimDroneServer(sim, cfg)
    observed = None
    if args.observe_gt and args.world == "farm":
        from orchardscout.eval3d import ObservedGT

        observed = ObservedGT(layout, sim.K)
        log_step = server._log_step

        def log_and_observe(k: int) -> None:  # evaluation only, never sent
            log_step(k)
            if k % 2 == 0:
                observed.add(sim.depth_gt(), sim.segmentation(), sim.T_world_cam())

        server._log_step = log_and_observe
    print(f"drone: {args.world} {args.size} #{args.seed}, {args.mode}, codec {args.codec}, "
          f"link {'wifi' if args.wifi else 'perfect'}; waiting for the ground station",
          flush=True)
    log = server.run()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log.update({"world": args.world, "size": args.size, "seed": args.seed,
                "start": args.start, "mode": args.mode, "codec": args.codec,
                "wifi": bool(args.wifi), "layout_gt": layout.ground_truth(),
                "render": {"overcast": bool(sim.render_cfg.overcast)},
                "wind_mps": round(float(np.linalg.norm(sim.wind)), 2)})
    out.write_text(json.dumps(log))
    if observed is not None:
        seen, cls = observed.voxels()
        np.savez_compressed(out.with_suffix(".seen.npz"), seen=seen, cls=cls)
    print(f"drone: {log['status']} after {len(log['steps'])} frames, "
          f"{log['distance_m']} m, {len(log['collisions'])} contact steps", flush=True)


if __name__ == "__main__":
    main()
