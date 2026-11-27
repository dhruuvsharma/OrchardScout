"""Build a shareable page of a 3-D map: the cube world plus the flight's facts.

    python scripts/make_map_page.py runs/net_v1/net_farm_small0_lockstep --out map.html

Reads ``<prefix>_ground_voxels.npz``, ``_ground_trajectory.npz`` and ``_result.json`` from a
``run_networked.py`` flight and writes one HTML page (three.js from a CDN), theme-aware,
without ``<html>``/``<head>``/``<body>`` (made for publishing as a claude.ai artifact).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orchardscout.export3d import viewer_payload  # noqa: E402
from orchardscout.voxels import VoxelCloud  # noqa: E402

PAGE = (Path(__file__).parent / "map_page_template.html").read_text(encoding="utf-8")



def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("prefix", help="run prefix, e.g. runs/net_v1/net_farm_small0_lockstep")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-voxels", type=int, default=400_000)
    args = ap.parse_args()
    pre = args.prefix
    v = np.load(f"{pre}_ground_voxels.npz")
    tr = np.load(f"{pre}_ground_trajectory.npz")
    res = json.loads(Path(f"{pre}_result.json").read_text())
    cloud = VoxelCloud(v["centres"], v["rgb"], v["cls"], v["logodds"], v["hits"],
                       float(v["voxel"]))
    payload = viewer_payload(cloud, tr["T_M_cam"][:, :3, 3] if len(tr["T_M_cam"]) else None,
                             max_voxels=args.max_voxels)
    gt, s, m3 = res["gt"], res.get("size", {}), res.get("map3d", {})
    facts = [
        ("Orchard (truth)", f"{gt['n_rows']} rows, {gt['length_m']:.0f} x {gt['width_m']:.0f} m"),
        ("Rows counted", f"{s.get('n_rows_est')} of {gt['n_rows']}"),
        ("Row length / width error",
         f"{s.get('length_m_err_pct', float('nan')):+.1f} / "
         f"{s.get('width_m_err_pct', float('nan')):+.1f} %"),
        ("Flown", f"{res['distance_m']:.0f} m, {res['frames_processed']} frames"),
        ("Cubes shown (10 cm)", f"{payload['n']:,}"),
        ("Cubes within 20 cm of a true surface", f"{100 * m3.get('precision@0.2', 0):.0f} %"),
        ("Seen surfaces mapped (20 cm)", f"{100 * m3.get('recall@0.2', 0):.0f} %"),
        ("Link", "emulated Wi-Fi" if res.get("wifi") else "loss-free UDP"),
    ]
    season = gt.get("season", "")
    forms = ", ".join(gt.get("forms", []))
    sub = (f"Simulated farm orchard ({season}, {forms} trees), mapped from one drone camera "
           "by the OrchardScout ground station. Development run.")
    html = (PAGE.replace("__HEADLINE__", "Voxel Orchard")
            .replace("__SUB__", sub)
            .replace("__FACTS__", "".join(f"<dt>{k}</dt><dd>{val}</dd>" for k, val in facts))
            .replace("__DATA__", json.dumps(payload)))
    Path(args.out).write_text(html, encoding="utf-8")
    print(f"wrote {args.out}: {payload['n']} cubes, {len(html) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
