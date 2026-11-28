"""The agent: everything that would run on the drone.

Input per step: one RGB frame. Prior: the nominal flight height (for depth scale).
Output: the camera pose in the gravity-aligned map frame, the occupancy grid, the trunk
landmark map (with a size class per tree), the hazard grid (bushes, low branches), the
current orchard size estimate and, if enabled, a 3-D voxel map (:mod:`orchardscout.voxels`)
with colour and, given a per-pixel labeller, semantic classes.
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .hazards import HazardConfig
from .mapping import MapConfig, Mapper, TrunkConfig
from .perception import Frame, Perception
from .size_estimation import OrchardEstimate, estimate_orchard
from .trunk_vision import TrunkVisionConfig
from .vo import VisualOdometry, VOConfig, VOStep
from .voxels import VoxelConfig, VoxelMap


@dataclass
class AgentConfig:
    vo: VOConfig = field(default_factory=VOConfig)
    map: MapConfig = field(default_factory=MapConfig)
    trunk: TrunkConfig = field(default_factory=TrunkConfig)
    hazard: HazardConfig = field(default_factory=HazardConfig)
    vision: TrunkVisionConfig = field(default_factory=TrunkVisionConfig)
    ground_snap: bool = False
    tree_size: bool = True  # measure trunk diameters in the image (size classes)
    hazards: bool = True  # bushes, branches and other non-trunk obstacles
    colour_check: bool = True  # green clusters are bushes, not trunks
    voxels: bool = False  # build the 3-D voxel map
    voxel: VoxelConfig = field(default_factory=VoxelConfig)


@dataclass
class AgentStep:
    T_M_cam: np.ndarray | None  # None until the first ground-plane fit
    frame: Frame
    vo: VOStep | None


class Agent:
    def __init__(
        self,
        K: np.ndarray,
        cam_pitch_deg: float,
        altitude: float,
        depth_fn: Callable[[np.ndarray], np.ndarray],
        config: AgentConfig | None = None,
        seed: int = 0,
        labeller: Callable[[Frame, np.ndarray], np.ndarray] | None = None,
    ) -> None:
        """``labeller(frame, T_M_cam)`` (optional) gives per-pixel semantic classes for the
        voxel map."""
        self.cfg = config or AgentConfig()
        self.depth_fn = depth_fn
        self.altitude = altitude
        self.perception = Perception(K, cam_pitch_deg, altitude, seed=seed,
                                     ground_snap=self.cfg.ground_snap)
        self.vo = VisualOdometry(K, self.cfg.vo)
        self.mapper = Mapper(K, self.cfg.map, self.cfg.trunk, self.cfg.hazard, self.cfg.vision)
        self.T_M_cam: np.ndarray | None = None
        self.timings: dict[str, list[float]] = defaultdict(list)
        self.voxmap = VoxelMap(self.cfg.voxel) if self.cfg.voxels else None
        self.labeller = labeller
        self.K = K

    def step(self, rgb: np.ndarray, T_override: np.ndarray | None = None,
             invalid: np.ndarray | None = None) -> AgentStep:
        """Process one frame. ``T_override`` replaces the VO pose (diagnostics only);
        ``invalid`` marks pixels with no image content (e.g. outside a levelled frame)."""
        t0 = time.perf_counter()
        raw = self.depth_fn(rgb)
        t1 = time.perf_counter()
        frame = self.perception.process(rgb, raw, invalid)
        res = None
        if self.T_M_cam is None:
            if frame.up_cam is None:
                return AgentStep(None, frame, None)  # wait for a visible ground plane
            self.T_M_cam = self.vo.start(frame.gray, frame.depth, frame.feature_mask,
                                         frame.up_cam, self.altitude)
        else:
            res = self.vo.track(frame.gray, frame.depth, frame.feature_mask, frame.up_cam,
                                self.altitude)
            self.T_M_cam = res.T_M_cam
        t2 = time.perf_counter()
        pose = T_override if T_override is not None else self.T_M_cam
        C = self.mapper.update(frame.depth, frame.map_mask, pose,
                               correct=T_override is None,
                               gray=frame.gray if self.cfg.tree_size else None,
                               sky=frame.sky if self.cfg.hazards else None,
                               rgb=frame.rgb if self.cfg.colour_check else None)
        if T_override is None and not np.allclose(C, np.eye(4)):
            self.vo.apply_correction(C)  # landmark-based drift correction
            self.T_M_cam = self.vo.T_M_cam.copy()
            pose = self.T_M_cam
        t3 = time.perf_counter()
        if self.voxmap is not None:
            labels = self.labeller(frame, pose) if self.labeller is not None else None
            self.voxmap.integrate(frame.depth, frame.map_mask, self.K, pose, rgb=frame.rgb,
                                  labels=labels)
            self.timings["voxels"].append(time.perf_counter() - t3)
        self.timings["depth"].append(t1 - t0)
        self.timings["vo"].append(t2 - t1)
        self.timings["map"].append(t3 - t2)
        return AgentStep(pose.copy(), frame, res)

    def hazards(self) -> np.ndarray:
        """Hazard cells (K, 2) in the map frame: bushes, branches, other obstacles."""
        return self.mapper.hazards.hazards() if self.cfg.hazards else np.zeros((0, 2))

    def tree_classes(self) -> np.ndarray:
        """Size class per confirmed tree (0 small, 1 medium, 2 large, -1 unmeasured)."""
        return self.mapper.trunks.tree_classes()

    def estimate(self) -> OrchardEstimate | None:
        m = self.mapper
        return estimate_orchard(m.trunks.confirmed(), m.row_spacing_samples(),
                                m.tree_spacing_samples())

    def timing_summary(self) -> dict[str, float]:
        return {f"ms_{k}": 1e3 * float(np.median(v)) for k, v in self.timings.items() if v}
