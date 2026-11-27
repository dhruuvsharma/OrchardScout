"""Table of networked flights (``run_networked.py`` results) as Markdown.

    python scripts/summarize_net.py runs/net_v1
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _f(x, fmt: str = ".0f") -> str:
    return "-" if x is None else format(x, fmt)


def row(r: dict) -> str:
    s = r.get("size", {})
    gt = r["gt"]
    m3 = r.get("map3d", {})
    lat = r.get("command_latency_ms", {})
    cont = r.get("contact_events", [])
    name = r["name"].replace("net_", "")
    return " | ".join(str(x) for x in [
        name, "Wi-Fi" if r.get("wifi") else "perfect", r["status_ground"],
        f"{s.get('n_rows_est')}/{gt['n_rows']}",
        _f(s.get("length_m_err_pct"), "+.1f") + " %",
        _f(s.get("width_m_err_pct"), "+.1f") + " %",
        f"{r['distance_m']:.0f}",
        f"{len(cont)} ({sum(c['duration_s'] for c in cont):.1f} s)",
        f"{_f(m3.get('precision@0.2'), '.2f')} / {_f(m3.get('recall@0.2'), '.2f')}"
        f" / {_f(m3.get('f@0.2'), '.2f')}",
        _f((r.get("pose_xy_error_m") or {}).get("median"), ".2f"),
        f"{_f(lat.get('median'))} / {_f(lat.get('p95'))}",
        f"{r['frames_lost_link'] + r['frames_lost_camera']} / {r['frames_sent']}",
    ])


def main() -> None:
    d = Path(sys.argv[1])
    rows = [json.loads(p.read_text()) for p in sorted(d.glob("*_result.json"))]
    print("| flight | link | status | rows est/true | length err | width err | flown (m) | "
          "contacts | 3-D map P / R / F @0.2 m | pose err (m, median) | "
          "command latency ms (median / p95) | frames lost / sent |")
    print("|" + "---|" * 12)
    for r in rows:
        print("| " + row(r) + " |")


if __name__ == "__main__":
    main()
