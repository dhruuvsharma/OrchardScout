"""3-D voxel map of the orchard, built from the drone's video: occupancy, colour and class.

Input per frame: metric depth (rescaled, as for the 2-D maps), the pixels that may be used
(no sky, no depth edges), the camera pose in the map frame, and optionally the RGB image
and a per-pixel semantic label image. The map frame is the agent's: gravity-aligned from
the ground plane, z = height above the local ground (the odometry holds the camera at the
flight height above the ground it sees), so the voxels' z is height above the ground.

Update (a probabilistic occupancy map in log-odds, as in OctoMap, with a projective
free-space update as in nvblox / supereight):

* **hits**: depth points within range are binned into voxels; every voxel hit in a frame
  gains ``l_hit``, weighted down beyond ``full_weight_range`` because monocular depth error
  grows with range. Colour (running mean) and class votes are kept per voxel.
* **free space**: each voxel ever hit, in the camera frustum, is projected
  into the image and compared with the *minimum* depth over the pixels it covers (a
  min-pyramid picks the level that matches the voxel's footprint). It is cleared only if
  every one of those pixels sees beyond it by a margin that grows with range. Thin
  branches therefore survive views through the gaps around them, and depth noise at
  range does not erase surfaces seen well from closer.

A voxel is reported occupied when its log-odds reach ``occ_thresh`` after at least
``min_hits`` frames: one frame's depth is never enough, which removes most single-frame
depth outliers (multi-view consistency).

Storage: blocks of 8 x 8 x 8 voxels, allocated on first hit, kept in pooled arrays and
found through a dict of block keys. A medium orchard (~3500 m2) needs ~100-200 MB.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

B = 8  # voxels per block side
B3 = B * B * B
_OFF = 1 << 20  # block coordinates are offset to be non-negative in the key
_LOCAL = np.stack(np.meshgrid(np.arange(B), np.arange(B), np.arange(B), indexing="ij"),
                  axis=-1).reshape(-1, 3)  # local voxel index -> (i, j, k)


@dataclass
class VoxelConfig:
    voxel: float = 0.1  # m
    min_range: float = 0.3  # m
    max_range: float = 7.0  # m, depth used for hits
    full_weight_range: float = 3.0  # m; hits further away count less ...
    min_weight: float = 0.3  # ... down to this at max_range
    stride: int = 2  # pixel subsampling for hits
    l_hit: float = 0.85
    l_free: float = -0.4
    l_min: float = -2.0
    l_max: float = 3.5
    occ_thresh: float = 1.2
    min_hits: int = 2
    free_margin_rel: float = 0.08  # free only this far (fraction of depth) in front ...
    free_margin_min: float = 0.2  # ... and at least this many metres
    free_max_range: float = 8.0  # m, voxels further away are not cleared
    max_levels: int = 6  # min-pyramid levels for the free-space test
    n_classes: int = 8


@dataclass
class VoxelCloud:
    """Occupied voxels: centres (N, 3) in the map frame, mean colour (N, 3) uint8, class
    (N,) (-1 = no labels), log-odds (N,), frames with a hit (N,)."""

    centres: np.ndarray
    rgb: np.ndarray
    cls: np.ndarray
    logodds: np.ndarray
    hits: np.ndarray
    voxel: float

    def __len__(self) -> int:
        return len(self.centres)


def _keys(b: np.ndarray) -> np.ndarray:
    b = b.astype(np.int64) + _OFF
    return (b[:, 0] << 42) | (b[:, 1] << 21) | b[:, 2]


class VoxelMap:
    def __init__(self, config: VoxelConfig | None = None) -> None:
        self.cfg = config or VoxelConfig()
        self.index: dict[int, int] = {}
        self.cap = 0
        self.n = 0
        self.block_xyz = np.zeros((0, 3), np.int64)
        self.logodds = np.zeros((0, B3), np.float32)
        self.hits = np.zeros((0, B3), np.uint16)
        self.rgb = np.zeros((0, B3, 3), np.float32)
        self.votes = np.zeros((0, B3, self.cfg.n_classes), np.uint8)
        self.frames = 0
        self._grow(256)

    # ---------------------------------------------------------------- storage
    def _grow(self, cap: int) -> None:
        def ext(a: np.ndarray, shape: tuple, dtype, fill=0) -> np.ndarray:
            out = np.full((cap, *shape), fill, dtype)
            out[: self.n] = a[: self.n]
            return out

        self.block_xyz = ext(self.block_xyz, (3,), np.int64)
        self.logodds = ext(self.logodds, (B3,), np.float32)
        self.hits = ext(self.hits, (B3,), np.uint16)
        self.rgb = ext(self.rgb, (B3, 3), np.float32)
        self.votes = ext(self.votes, (B3, self.cfg.n_classes), np.uint8)
        self.cap = cap

    def _slots(self, blocks: np.ndarray, create: bool) -> np.ndarray:
        """Pool slot of each block (M, 3); -1 for missing blocks when not ``create``."""
        keys = _keys(blocks)
        out = np.empty(len(keys), np.int64)
        for i, k in enumerate(keys.tolist()):
            s = self.index.get(k)
            if s is None:
                if not create:
                    out[i] = -1
                    continue
                if self.n == self.cap:
                    self._grow(2 * self.cap)
                s = self.n
                self.index[k] = s
                self.block_xyz[s] = blocks[i]
                self.n += 1
            out[i] = s
        return out

    @property
    def memory_mb(self) -> float:
        per = 4 + 2 + 12 + self.cfg.n_classes
        return self.n * B3 * per / 1e6

    # ---------------------------------------------------------------- update
    def integrate(
        self,
        depth: np.ndarray,
        valid: np.ndarray,
        K: np.ndarray,
        T_M_cam: np.ndarray,
        rgb: np.ndarray | None = None,
        labels: np.ndarray | None = None,
    ) -> dict:
        """Fuse one frame. ``depth`` planar metric depth (inf/0 where unknown), ``valid``
        the pixels to use for hits, ``labels`` optional per-pixel classes (-1 unknown)."""
        cfg = self.cfg
        self.frames += 1
        n_hit = self._hits(depth, valid, K, T_M_cam, rgb, labels)
        n_free = self._free(depth, valid, K, T_M_cam)
        return {"hit_voxels": n_hit, "freed_voxels": n_free, "blocks": self.n,
                "memory_mb": round(self.memory_mb, 1), "voxel": cfg.voxel}

    def _hits(self, depth, valid, K, T, rgb, labels) -> int:
        cfg = self.cfg
        s = cfg.stride
        d = depth[::s, ::s]
        m = valid[::s, ::s] & np.isfinite(d) & (d > cfg.min_range) & (d < cfg.max_range)
        v, u = np.nonzero(m)
        if not len(u):
            return 0
        z = d[v, u].astype(np.float64)
        uu, vv = u * s, v * s
        pc = np.column_stack([(uu - K[0, 2]) * z / K[0, 0], (vv - K[1, 2]) * z / K[1, 1], z])
        rng = np.linalg.norm(pc, axis=1)
        pm = pc @ T[:3, :3].T + T[:3, 3]
        vox = np.floor(pm / cfg.voxel).astype(np.int64)
        # one update per voxel and frame: unique voxels, with their nearest range, mean
        # colour and most frequent label
        blk = np.floor_divide(vox, B)
        loc = vox - blk * B
        lid = (loc[:, 0] * B + loc[:, 1]) * B + loc[:, 2]
        bkeys = _keys(blk)
        ukeys, binv = np.unique(bkeys, return_inverse=True)
        first = np.zeros(len(ukeys), np.int64)
        first[binv] = np.arange(len(binv))
        slots = self._slots(blk[first], create=True)
        flat = slots[binv] * B3 + lid
        uflat, inv = np.unique(flat, return_inverse=True)
        rmin = np.full(len(uflat), np.inf)
        np.minimum.at(rmin, inv, rng)
        w = np.clip(1.0 - (rmin - cfg.full_weight_range) /
                    max(cfg.max_range - cfg.full_weight_range, 1e-6) * (1.0 - cfg.min_weight),
                    cfg.min_weight, 1.0)
        lo = self.logodds.reshape(-1)
        lo[uflat] = np.clip(lo[uflat] + cfg.l_hit * w, cfg.l_min, cfg.l_max)
        hits = self.hits.reshape(-1)
        hits[uflat] = np.minimum(hits[uflat].astype(np.int64) + 1, 65535).astype(np.uint16)
        if rgb is not None:
            col = rgb[vv, uu].astype(np.float64)
            csum = np.zeros((len(uflat), 3))
            np.add.at(csum, inv, col)
            cnt = np.bincount(inv, minlength=len(uflat))[:, None]
            cmean = csum / cnt
            rf = self.rgb.reshape(-1, 3)
            h = hits[uflat].astype(np.float64)[:, None]
            rf[uflat] = (rf[uflat] * (h - 1) + cmean) / h  # running mean over frames
        if labels is not None:
            lab = labels[vv, uu].astype(np.int64)
            ok = (lab >= 0) & (lab < cfg.n_classes)
            if ok.any():
                cnts = np.zeros((len(uflat), cfg.n_classes), np.int64)
                np.add.at(cnts, (inv[ok], lab[ok]), 1)
                best = cnts.argmax(1)
                has = cnts.max(1) > 0
                vf = self.votes.reshape(-1, cfg.n_classes)
                idx = uflat[has]
                cur = vf[idx, best[has]].astype(np.int64)
                full = cur >= 255
                if full.any():  # halve all votes of saturated voxels
                    vf[idx[full]] //= 2
                vf[idx, best[has]] = np.minimum(vf[idx, best[has]].astype(np.int64) + 1, 255)
        return int(len(uflat))

    def _free(self, depth, valid, K, T) -> int:
        cfg = self.cfg
        if self.n == 0:
            return 0
        h, w = depth.shape
        # depth used for clearing: unknown pixels (depth edges, NaN) block clearing (0);
        # sky lets rays pass to the end of the range
        dd = np.where(np.isfinite(depth), depth, 2.0 * cfg.free_max_range).astype(np.float32)
        dd = np.where(valid | ~np.isfinite(depth), dd, 0.0).astype(np.float32)
        pyr = [dd]
        for _ in range(cfg.max_levels):
            a = pyr[-1]
            hh, ww = (a.shape[0] + 1) // 2 * 2, (a.shape[1] + 1) // 2 * 2
            a = np.pad(a, ((0, hh - a.shape[0]), (0, ww - a.shape[1])), mode="edge")
            pyr.append(a.reshape(hh // 2, 2, ww // 2, 2).min(axis=(1, 3)))
        # blocks near the camera and in front of it
        R, t = T[:3, :3], T[:3, 3]
        bsize = B * cfg.voxel
        centres = (self.block_xyz[: self.n] + 0.5) * bsize
        cc = (centres - t) @ R  # camera frame
        diag = 0.87 * bsize
        near = (cc[:, 2] > -diag) & (np.linalg.norm(cc, axis=1) < cfg.free_max_range + diag)
        zc = np.maximum(cc[:, 2], 1e-3)
        u = K[0, 0] * cc[:, 0] / zc + K[0, 2]
        v = K[1, 1] * cc[:, 1] / zc + K[1, 2]
        rad = K[0, 0] * diag / zc
        near &= (u > -rad) & (u < w + rad) & (v > -rad) & (v < h + rad)
        slots = np.nonzero(near)[0]
        if not len(slots):
            return 0
        # only voxels that were ever hit can turn occupied, so only they need clearing
        sl, li = np.nonzero(self.hits[slots] > 0)
        if not len(sl):
            return 0
        vc = ((self.block_xyz[slots[sl]] * B + _LOCAL[li]) + 0.5) * cfg.voxel
        flat = slots[sl] * B3 + li
        pc = (vc - t) @ R
        z = pc[:, 2]
        ok = (z > cfg.min_range) & (z < cfg.free_max_range)
        pc, z, flat = pc[ok], z[ok], flat[ok]
        u = K[0, 0] * pc[:, 0] / z + K[0, 2]
        v = K[1, 1] * pc[:, 1] / z + K[1, 2]
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        u, v, z, flat = u[ok], v[ok], z[ok], flat[ok]
        foot = K[0, 0] * cfg.voxel / z  # pixels the voxel spans
        lev = np.clip(np.ceil(np.log2(np.maximum(foot, 1.0))), 0, cfg.max_levels).astype(int)
        dmin = np.empty(len(z), np.float32)
        for L in np.unique(lev):
            sel = lev == L
            a = pyr[L]
            iu = np.minimum((u[sel] / 2 ** L).astype(int), a.shape[1] - 1)
            iv = np.minimum((v[sel] / 2 ** L).astype(int), a.shape[0] - 1)
            dmin[sel] = a[iv, iu]
        margin = np.maximum(cfg.free_margin_min, cfg.free_margin_rel * dmin)
        free = z + 0.5 * cfg.voxel < dmin - margin
        idx = flat[free]
        lo = self.logodds.reshape(-1)
        lo[idx] = np.maximum(lo[idx] + cfg.l_free, cfg.l_min)
        return int(len(idx))

    # ---------------------------------------------------------------- output
    def occupied(self, occ_thresh: float | None = None, min_hits: int | None = None
                 ) -> VoxelCloud:
        cfg = self.cfg
        th = cfg.occ_thresh if occ_thresh is None else occ_thresh
        mh = cfg.min_hits if min_hits is None else min_hits
        lo = self.logodds[: self.n]
        hi = self.hits[: self.n]
        sl, li = np.nonzero((lo >= th) & (hi >= mh))
        vox = self.block_xyz[sl] * B + _LOCAL[li]
        votes = self.votes[sl, li]
        cls = np.where(votes.max(1) > 0, votes.argmax(1), -1)
        return VoxelCloud(centres=(vox + 0.5) * cfg.voxel,
                          rgb=np.clip(self.rgb[sl, li], 0, 255).astype(np.uint8),
                          cls=cls.astype(np.int64), logodds=lo[sl, li].astype(np.float32),
                          hits=hi[sl, li].astype(np.int64), voxel=cfg.voxel)


__all__ = ["VoxelConfig", "VoxelMap", "VoxelCloud"]
