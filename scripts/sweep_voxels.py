"""Replay frames dumped by ``eval_3d.py --dump`` into voxel maps with different settings and
score each against the truth, to tune the 3-D map without flying again.

    python scripts/eval_3d.py --depth net --pose gt --dump D:/Data/dumps/small2
    python scripts/sweep_voxels.py D:/Data/dumps/small2 --out runs/sweep/small2.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orchardscout import eval3d  # noqa: E402
from orchardscout.masks import depth_edge_mask  # noqa: E402
from orchardscout.voxels import VoxelConfig, VoxelMap  # noqa: E402


def load(dump: Path):
    frames = []
    for f in sorted(dump.glob("0*.npz")):
        z = np.load(f)
        shape = tuple(z["shape"])
        mask = np.unpackbits(z["mask"])[: shape[0] * shape[1]].reshape(shape).astype(bool)
        frames.append((z["depth"].astype(np.float32), mask, z["T"], z["rgb"]))
    return frames, np.load(dump / "truth.npz")


def run(frames, truth, cfg: VoxelConfig, edge_ratio: float | None) -> dict:
    vm = VoxelMap(cfg)
    K = truth["K"]
    for depth, mask, T, rgb in frames:
        m = mask
        if edge_ratio is not None:
            d = np.where(np.isfinite(depth), depth, 1e3)
            m = mask & ~depth_edge_mask(d, ratio=edge_ratio, size=7)
        vm.integrate(depth, m, K, T, rgb=rgb)
    c = vm.occupied()
    recon = np.column_stack([c.centres[:, :2] @ truth["R2"].T + truth["t2"], c.centres[:, 2]])
    return eval3d.score(recon, truth["obj"], truth["obj_cls"], truth["seen"],
                        truth["seen_cls"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dump")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    frames, truth = load(Path(args.dump))
    print(f"{len(frames)} frames", flush=True)
    grid = {
        "max_range": [4.0, 5.5, 7.0],
        "min_hits": [2, 3],
        "occ_thresh": [1.2, 2.0],
        "edge": [None, 1.08],
    }
    rows = []
    for mr, mh, ot, er in itertools.product(*grid.values()):
        cfg = VoxelConfig(max_range=mr, min_hits=mh, occ_thresh=ot,
                          full_weight_range=min(3.0, mr))
        t0 = time.perf_counter()
        sc = run(frames, truth, cfg, er)
        row = {"max_range": mr, "min_hits": mh, "occ_thresh": ot, "edge": er,
               **{k: v for k, v in sc.items() if k != "per_class"},
               "trunk_p@0.2": sc.get("per_class", {}).get("trunk", {}).get("precision@0.2"),
               "foliage_p@0.2": sc.get("per_class", {}).get("foliage", {}).get("precision@0.2"),
               "s": round(time.perf_counter() - t0, 1)}
        rows.append(row)
        print(json.dumps({k: row[k] for k in ("max_range", "min_hits", "occ_thresh", "edge",
                                              "precision@0.2", "recall@0.2", "f@0.2",
                                              "trunk_p@0.2", "foliage_p@0.2")}), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rows, indent=1))
    best = max(rows, key=lambda r: r.get("f@0.2", 0))
    print("best:", json.dumps(best))


if __name__ == "__main__":
    main()
