"""MuJoCo simulator: a small multirotor with one forward-looking RGB camera in an orchard.

Flight model (deliberately simple, stated in the README): a velocity-commanded,
acceleration-limited body with yaw, held at a fixed height above the ground by its flight
controller. Body roll and pitch follow the commanded acceleration (small-angle multirotor
approximation) through a first-order attitude lag, plus a little noise, so the camera
does not move unrealistically smoothly. Collisions are checked exactly against trunks,
crowns and, in the realistic world, bushes, low branches, leaves, tufts and the ground.

``RealismConfig`` (off in the classic simulator, on with ``OrchardSim(realism=...)``) adds
the effects a real flight has and the agent must cope with:

* altitude hold on a downward rangefinder over uneven ground: the height follows the
  terrain with a lag and centimetre noise;
* wind: a mean wind (0-3 m/s) with gusts. The flight controller rejects most of it; what
  is left is a slowly varying velocity error, and the drone leans into the wind;
* a yaw-rate disturbance and one control period of command latency;
* camera: auto-exposure that adapts with a lag, motion blur from yaw rate and exposure
  time, read and shot noise, vignetting, and dropped frames (the run loop asks
  :meth:`OrchardSim.drop_frame`);
* lighting: random sun direction and strength per episode, and overcast skies (grey sky,
  soft light, weak shadows).

Not modelled: rolling shutter, lens distortion (the agent would undistort with its
calibration), moving leaves, rain, and battery voltage sag.

The farm world (``layout.world == "farm"``, :mod:`orchardscout.farm`) is rendered from
procedural triangle meshes added through ``MjSpec``; collisions use its solids
(:class:`orchardscout.scene.Solids`). :meth:`OrchardSim.segmentation` renders the
semantic class of every pixel (evaluation only).

The agent may only use :meth:`OrchardSim.rgb`. Everything else (ground-truth depth,
ground-truth pose, segmentation, the layout) exists for evaluation and visualisation.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace

import cv2
import mujoco
import numpy as np
from scipy.spatial import cKDTree

from . import geometry as geo
from . import scene as sc
from .orchard import CLEAR_SKY, OrchardLayout, sample_start_pose, world_elements

GRAVITY = 9.81
OVERCAST_SKY = ((0.70, 0.72, 0.76), (0.86, 0.87, 0.88))


@dataclass
class CameraConfig:
    width: int = 640
    height: int = 480
    fovy_deg: float = 75.0  # vertical field of view (horizontal is ~90 deg at 4:3)
    pitch_deg: float = 5.0  # downward tilt of the optical axis
    forward_offset: float = 0.10  # m in front of the body centre


@dataclass
class DroneConfig:
    altitude: float = 1.0  # m above ground, below the canopy base
    radius: float = 0.18  # m, collision sphere
    max_speed: float = 1.5  # m/s, horizontal
    max_accel: float = 2.0  # m/s^2
    max_yaw_rate_deg: float = 60.0
    dt: float = 0.1  # s per step = camera period (10 Hz)
    tilt_from_accel: bool = True
    attitude_tau: float = 0.25  # s, first-order lag of roll/pitch (attitude loop)
    attitude_noise_deg: float = 0.3


@dataclass
class RenderConfig:
    shadows: bool = True
    fog: bool = True
    fog_start: float = 60.0  # m
    fog_end: float = 220.0  # m
    haze: float = 0.3
    sun_dir: tuple[float, float, float] = (-0.45, -0.30, -1.0)
    sun_diffuse: float = 0.70
    ambient: float = 0.35
    shadow_size: int = 4096
    max_geom: int = 40000
    sky: tuple = CLEAR_SKY
    overcast: bool = False
    # Put the light on the sun ray through the orchard centre. MuJoCo centres a directional
    # light's shadow map on the light's position, so with a low sun and the light straight
    # above the orchard the shadowed area slid off to one corner, where uneven ground showed
    # heavy shadow acne. Off in the classic scene, which keeps its original light.
    aim_shadows: bool = False

    @classmethod
    def random(cls, rng: np.random.Generator, overcast_prob: float = 0.3) -> RenderConfig:
        """Random time of day and weather: sun azimuth and elevation, light, sky."""
        az = rng.uniform(0.0, 2.0 * np.pi)
        el = np.deg2rad(rng.uniform(25.0, 70.0))
        sun = (-np.cos(el) * np.cos(az), -np.cos(el) * np.sin(az), -np.sin(el))
        if rng.random() < overcast_prob:
            return cls(sun_dir=sun, sun_diffuse=rng.uniform(0.25, 0.4),
                       ambient=rng.uniform(0.5, 0.6), sky=OVERCAST_SKY, overcast=True,
                       fog_start=40.0, fog_end=160.0, aim_shadows=True)
        return cls(sun_dir=sun, sun_diffuse=rng.uniform(0.6, 0.8),
                   ambient=rng.uniform(0.28, 0.4), aim_shadows=True)


@dataclass
class RealismConfig:
    """Real-world effects, all off unless ``enabled`` (see the module docstring)."""

    enabled: bool = False
    # flight
    wind_speed: tuple[float, float] = (0.0, 3.0)  # m/s, mean wind per episode
    drift_std: float = 0.03  # m/s velocity error left by the flight controller ...
    drift_std_per_wind: float = 0.05  # ... plus this much per m/s of wind
    drift_tau: float = 1.5  # s, correlation time of that error
    wind_lean: float = 0.06  # drag acceleration (m/s^2) per (m/s)^2 of relative air speed
    yaw_noise: float = 0.02  # rad/s, yaw-rate disturbance
    altitude_tau: float = 0.4  # s, height-hold lag
    rangefinder_noise: float = 0.015  # m
    latency_steps: int = 1  # control periods between a command and its effect
    # camera
    exposure_ms: tuple[float, float] = (3.0, 8.0)  # sunny; overcast doubles it
    read_noise: float = 1.5  # DN
    shot_noise: float = 0.06  # variance (DN^2) per DN of signal
    vignetting: float = 0.25  # darkening at the image corners
    ae_target: float = 0.45  # mean brightness auto-exposure aims for
    ae_tau: float = 0.6  # s
    frame_drop_prob: float = 0.02
    random_lighting: bool = True
    overcast_prob: float = 0.3  # 0 or 1 forces the sky; the other draws stay the same

    @classmethod
    def on(cls, **kw) -> RealismConfig:
        return cls(enabled=True, **kw)


@dataclass
class DroneState:
    pos: np.ndarray
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    yaw: float = 0.0
    yaw_rate: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0


@dataclass
class StepResult:
    t: float
    collided: bool
    collision_with: str | None = None


def _f(v: float) -> str:
    return f"{v:.6g}"


def build_scene_xml(
    layout: OrchardLayout,
    cam: CameraConfig,
    drone: DroneConfig,
    render: RenderConfig,
) -> tuple[str, dict[str, bytes]]:
    """Full MJCF for the orchard plus the drone, and the texture assets it references."""
    asset_xml, world_xml, assets = world_elements(layout, sky=render.sky)
    xmin, ymin, xmax, ymax = layout.bbox()
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    # MuJoCo expresses near/far/fog distances relative to the model extent.
    extent = 0.5 * max(xmax - xmin, ymax - ymin) + 20.0
    sun = np.asarray(render.sun_dir, dtype=float)
    sun /= np.linalg.norm(sun)
    p = np.deg2rad(cam.pitch_deg)
    # Orthographic top-down view: vertical extent in metres, 4:3 image.
    ov = max(ymax - ymin + 16.0, 0.75 * (xmax - xmin + 16.0))
    a, s = render.ambient, render.sun_diffuse
    light_pos = np.array([cx, cy, 80.0])
    if render.aim_shadows:
        light_pos = np.array([cx, cy, 0.0]) - 80.0 * sun
    fog_rgb = "0.80 0.82 0.85" if render.overcast else "0.80 0.86 0.93"
    rotors = "\n".join(
        f'      <geom type="cylinder" size="0.07 0.004" pos="{dx} {dy} 0.03" '
        f'rgba="0.85 0.85 0.85 0.6" group="3"/>'
        for dx, dy in ((0.12, 0.12), (0.12, -0.12), (-0.12, 0.12), (-0.12, -0.12))
    )
    xml = f"""<mujoco model="orchard">
  <compiler angle="radian"/>
  <option timestep="{_f(drone.dt)}"/>
  <statistic center="{_f(cx)} {_f(cy)} 0" extent="{_f(extent)}"/>
  <visual>
    <global offwidth="1920" offheight="1440"/>
    <quality shadowsize="{render.shadow_size}" offsamples="4" numslices="24" numstacks="12"/>
    <map znear="{_f(0.03 / extent)}" zfar="{_f(500.0 / extent)}"
         fogstart="{_f(render.fog_start / extent)}" fogend="{_f(render.fog_end / extent)}"
         haze="{_f(render.haze)}"/>
    <headlight ambient="{a} {a} {a}" diffuse="0.25 0.25 0.25" specular="0 0 0"/>
    <rgba fog="{fog_rgb} 1" haze="0.86 0.90 0.96 1"/>
  </visual>
  <default>
    <geom contype="0" conaffinity="0"/>
  </default>
{asset_xml}
  <worldbody>
    <light name="sun" type="directional" castshadow="{str(render.shadows).lower()}"
           pos="{_f(light_pos[0])} {_f(light_pos[1])} {_f(light_pos[2])}"
           dir="{_f(sun[0])} {_f(sun[1])} {_f(sun[2])}"
           diffuse="{s} {s} {0.95 * s}" specular="0.05 0.05 0.05"/>
{world_xml}
    <camera name="overview" projection="orthographic" fovy="{_f(ov)}"
            pos="{_f(cx)} {_f(cy)} 150" xyaxes="1 0 0 0 1 0"/>
    <body name="drone" mocap="true" pos="{_f(cx)} {_f(cy)} {_f(drone.altitude)}">
      <geom name="drone_frame" type="box" size="0.10 0.10 0.025" rgba="0.12 0.12 0.12 1"
            group="3"/>
      <geom name="drone_nose" type="box" size="0.04 0.03 0.02" pos="0.11 0 0"
            rgba="0.9 0.3 0.1 1" group="3"/>
{rotors}
      <camera name="onboard" pos="{_f(cam.forward_offset)} 0 0"
              xyaxes="0 -1 0 {_f(np.sin(p))} 0 {_f(np.cos(p))}" fovy="{_f(cam.fovy_deg)}"/>
      <camera name="chase" pos="-2.2 0 0.4" xyaxes="0 -1 0 0.21 0 0.98" fovy="75"/>
    </body>
  </worldbody>
</mujoco>
"""
    return xml, assets


def _add_farm_meshes(spec: mujoco.MjSpec, layout: OrchardLayout) -> dict[str, int]:
    """Add the farm world's render meshes to a spec; returns {geom name: semantic class}."""
    classes = {}
    for part in layout.scene.parts:
        m = spec.add_mesh()
        m.name = part.name
        m.uservert = part.verts.astype(np.float32).ravel().tolist()
        m.userface = part.faces.astype(np.int32).ravel().tolist()
        m.usertexcoord = part.uv.astype(np.float32).ravel().tolist()
        m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        g = spec.worldbody.add_geom()
        g.name = part.name
        g.type = mujoco.mjtGeom.mjGEOM_MESH
        g.meshname = part.name
        g.material = part.material
        g.rgba = list(part.rgba)
        g.contype = 0
        g.conaffinity = 0
        classes[part.name] = part.cls
    return classes


_NAME_CLASSES = (("trunk", sc.TRUNK), ("crown", sc.FOLIAGE), ("leaves", sc.FOLIAGE),
                 ("bush", sc.UNDERGROWTH), ("tuft", sc.UNDERGROWTH), ("branch", sc.BRANCH),
                 ("strip", sc.GROUND), ("ground", sc.GROUND), ("terrain", sc.GROUND))


class _Ellipsoids:
    """Exact sphere-vs-ellipsoid overlap test (inflated ellipsoid) for many ellipsoids."""

    def __init__(self, E: np.ndarray, names: list[str]) -> None:
        self.E = E.reshape(-1, 6)  # cx, cy, cz, rx, ry, rz
        self.names = names
        self.tree = cKDTree(self.E[:, :2]) if len(self.E) else None
        self.rmax = float(self.E[:, 3:5].max()) if len(self.E) else 0.0

    def hit(self, p: np.ndarray, r: float) -> str | None:
        if self.tree is None:
            return None
        for k in self.tree.query_ball_point(p[:2], r + self.rmax):
            x, y, z, rx, ry, rz = self.E[k]
            q = (((p[0] - x) / (rx + r)) ** 2 + ((p[1] - y) / (ry + r)) ** 2
                 + ((p[2] - z) / (rz + r)) ** 2)
            if q < 1.0:
                return self.names[k]
        return None


class OrchardSim:
    """Kinematic multirotor + onboard camera in a MuJoCo orchard scene."""

    def __init__(
        self,
        layout: OrchardLayout,
        camera: CameraConfig | None = None,
        drone: DroneConfig | None = None,
        render: RenderConfig | None = None,
        seed: int = 0,
        realism: RealismConfig | None = None,
    ) -> None:
        self.layout = layout
        self.realism = realism or RealismConfig()
        self.rng = np.random.default_rng(seed)
        # effects get their own random stream, so they never change the start pose or the
        # attitude noise of a classic run with the same seed
        self._fx_rng = np.random.default_rng([seed, 31337])
        self.cam_cfg = camera or CameraConfig()
        self.drone_cfg = drone or DroneConfig()
        if render is None and self.realism.enabled and self.realism.random_lighting:
            render = RenderConfig.random(self._fx_rng, self.realism.overcast_prob)
        self.render_cfg = render or RenderConfig()
        self.farm = layout.world == "farm"
        if self.farm and render is None:  # hills on the horizon: see them through haze
            rc_ = self.render_cfg
            self.render_cfg = replace(rc_, fog_start=1.4 * rc_.fog_start,
                                      fog_end=max(1.6 * rc_.fog_end, 300.0))
        if self.drone_cfg.altitude + self.drone_cfg.radius >= layout.min_canopy_z():
            raise ValueError("flight altitude must be below the canopy")
        self.terrain = layout.ground

        xml, assets = build_scene_xml(layout, self.cam_cfg, self.drone_cfg, self.render_cfg)
        part_classes: dict[str, int] = {}
        if self.farm:
            spec = mujoco.MjSpec.from_string(xml, assets=assets)
            part_classes = _add_farm_meshes(spec, layout)
            self.model = spec.compile()
        else:
            self.model = mujoco.MjModel.from_xml_string(xml, assets)
        if not self.terrain.is_flat:
            hz, zmin, zmax = self.terrain.hfield()
            hid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_HFIELD, "terrain")
            adr, n = self.model.hfield_adr[hid], hz.size
            self.model.hfield_data[adr:adr + n] = ((hz - zmin) / max(zmax - zmin, 1e-3)).ravel()
        self.data = mujoco.MjData(self.model)
        self.K = geo.intrinsics(self.cam_cfg.width, self.cam_cfg.height, self.cam_cfg.fovy_deg)
        self._cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "onboard")
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        # semantic class of every geom (-1: the drone itself)
        self.geom_class = np.full(self.model.ngeom, -1, np.int64)
        for gi in range(self.model.ngeom):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gi) or ""
            if name in part_classes:
                self.geom_class[gi] = part_classes[name]
            elif not name.startswith("drone"):
                for prefix, c in _NAME_CLASSES:
                    if name.startswith(prefix):
                        self.geom_class[gi] = c
                        break
        if self.farm:
            self._solids = layout.scene.solids
            self._init_effects()
            self.reset()
            return

        lay = layout
        self._trunk_tree = cKDTree(lay.trunks[:, :2])
        self._trunk_top = lay.trunks[:, 3] + lay.ground_z
        self._max_trunk_r = float(lay.trunks[:, 2].max())
        crowns = lay.canopies[:, 1:7].copy()
        crowns[:, 2] += lay.ground_z[lay.canopies[:, 0].astype(int)]
        self._obstacles = [
            _Ellipsoids(crowns, [f"crown{k}" for k in range(len(crowns))]),
            _Ellipsoids(lay.bushes[:, 1:7], [f"bush{int(b)}" for b in lay.bushes[:, 0]]),
            _Ellipsoids(lay.branch_leaves[:, [1, 2, 3, 4, 4, 5]],
                        [f"branch{int(b)}" for b in lay.branch_leaves[:, 0]]),
            _Ellipsoids(lay.tufts[:, [0, 1, 2, 3, 3, 4]],
                        [f"tuft{k}" for k in range(len(lay.tufts))]),
        ]
        self._branch_tree = cKDTree(0.5 * (lay.branches[:, 1:3] + lay.branches[:, 4:6])) \
            if len(lay.branches) else None

        self._init_effects()
        self.reset()

    def _init_effects(self) -> None:
        rc, rng = self.realism, self._fx_rng
        w = rng.uniform(*rc.wind_speed) if rc.enabled else 0.0
        a = rng.uniform(0.0, 2.0 * np.pi)
        self.wind = np.array([w * np.cos(a), w * np.sin(a)])  # m/s, air velocity (world)
        self.drift_std = rc.drift_std + rc.drift_std_per_wind * w
        lo, hi = rc.exposure_ms
        self.exposure_ms = rng.uniform(lo, hi) * (2.0 if self.render_cfg.overcast else 1.0)
        h, wd = self.cam_cfg.height, self.cam_cfg.width
        v, u = np.mgrid[0:h, 0:wd].astype(np.float32)
        rn2 = ((u - (wd - 1) / 2) ** 2 + (v - (h - 1) / 2) ** 2) / (
            ((wd - 1) / 2) ** 2 + ((h - 1) / 2) ** 2)
        self._vignette = (1.0 - rc.vignetting * rn2)[..., None].astype(np.float32)

    # ------------------------------------------------------------------ state
    def ground_height(self, x: float, y: float) -> float:
        return float(self.terrain.height(x, y))

    def reset(
        self,
        x: float | None = None,
        y: float | None = None,
        yaw: float | None = None,
        mode: str = "alley",
    ) -> None:
        if x is None or y is None:
            x, y, sampled_yaw = sample_start_pose(self.layout, self.rng, mode)
            yaw = sampled_yaw if yaw is None else yaw
        pos = np.array([x, y, self.ground_height(x, y) + self.drone_cfg.altitude])
        self.state = DroneState(pos=pos, yaw=float(yaw or 0.0))
        self.t = 0.0
        self.distance = 0.0
        self.collisions: list[tuple[float, str]] = []
        self._drift = np.zeros(2)
        self._yaw_dist = 0.0
        self._ae_gain = 1.0
        self._cmd_queue: deque = deque()
        self._apply_state()

    def _apply_state(self) -> None:
        s = self.state
        R = geo.euler_zyx(s.roll, s.pitch, s.yaw)
        self.data.mocap_pos[0] = s.pos
        self.data.mocap_quat[0] = geo.quat_wxyz_from_matrix(R)
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)

    def step(self, v_body: np.ndarray | tuple, yaw_rate: float) -> StepResult:
        """Advance one camera period.

        ``v_body`` = (forward, left) or (forward, left, up) velocity command in m/s in the
        body frame; ``yaw_rate`` in rad/s (positive = turn left). Height above the ground
        is held by the flight controller.
        """
        cfg, s, rc = self.drone_cfg, self.state, self.realism
        dt = cfg.dt
        if rc.enabled and rc.latency_steps > 0:
            self._cmd_queue.append((np.asarray(v_body, float).copy(), float(yaw_rate)))
            if len(self._cmd_queue) <= rc.latency_steps:
                v_body, yaw_rate = np.zeros(2), 0.0  # nothing has arrived yet
            else:
                v_body, yaw_rate = self._cmd_queue.popleft()
        vb = np.zeros(3)
        vb[: len(v_body)] = v_body
        c, si = np.cos(s.yaw), np.sin(s.yaw)
        v_des = np.array([c * vb[0] - si * vb[1], si * vb[0] + c * vb[1], 0.0])
        speed = np.linalg.norm(v_des[:2])
        if speed > cfg.max_speed:
            v_des[:2] *= cfg.max_speed / speed
        v_ctl = s.vel.copy()
        v_ctl[:2] -= self._drift  # the velocity the controller is producing
        v_ctl[2] = 0.0
        dv = v_des - v_ctl
        max_dv = cfg.max_accel * dt
        n = np.linalg.norm(dv)
        if n > max_dv:
            dv *= max_dv / n
        acc = dv / dt
        v_ctl = v_ctl + dv

        lean_acc = np.zeros(2)
        if rc.enabled:  # wind: residual velocity error and a lean into the wind
            k = np.exp(-dt / rc.drift_tau)
            self._drift = k * self._drift + np.sqrt(1 - k * k) * self.drift_std * \
                self._fx_rng.standard_normal(2)
            rel = self.wind - v_ctl[:2]
            lean_acc = -rc.wind_lean * np.linalg.norm(rel) * rel
            ky = np.exp(-dt / 1.0)
            self._yaw_dist = ky * self._yaw_dist + np.sqrt(1 - ky * ky) * rc.yaw_noise * \
                self._fx_rng.standard_normal()
        new_vel = v_ctl.copy()
        new_vel[:2] += self._drift
        new_xy = s.pos[:2] + new_vel[:2] * dt
        z_target = self.ground_height(*new_xy) + cfg.altitude
        if rc.enabled:
            z_target += rc.rangefinder_noise * self._fx_rng.standard_normal()
            kz = 1.0 - np.exp(-dt / rc.altitude_tau)
            new_z = s.pos[2] + kz * (z_target - s.pos[2])
        else:
            new_z = z_target
        new_vel[2] = (new_z - s.pos[2]) / dt
        new_pos = np.array([*new_xy, new_z])

        max_wz = np.deg2rad(cfg.max_yaw_rate_deg)
        s.yaw_rate = float(np.clip(yaw_rate, -max_wz, max_wz)) + self._yaw_dist
        s.yaw = float(geo.wrap_angle(s.yaw + s.yaw_rate * dt))

        if cfg.tilt_from_accel:
            a_w = acc[:2] + lean_acc
            a_fwd = c * a_w[0] + si * a_w[1]
            a_left = -si * a_w[0] + c * a_w[1]
            noise = np.deg2rad(cfg.attitude_noise_deg)
            k = 1.0 - np.exp(-dt / cfg.attitude_tau) if cfg.attitude_tau > 0 else 1.0
            pitch_target = np.arctan2(a_fwd, GRAVITY)
            roll_target = -np.arctan2(a_left, GRAVITY)
            s.pitch = float(s.pitch + k * (pitch_target - s.pitch) + self.rng.normal(0.0, noise))
            s.roll = float(s.roll + k * (roll_target - s.roll) + self.rng.normal(0.0, noise))

        hit = self.collision_at(new_pos)
        if hit is None:
            self.distance += float(np.linalg.norm(new_pos[:2] - s.pos[:2]))
            s.pos, s.vel = new_pos, new_vel
        else:  # stop at the obstacle instead of passing through it
            s.vel = np.zeros(3)
            self._drift = np.zeros(2)
            self.collisions.append((self.t + dt, hit))
        self.t += dt
        self._apply_state()
        return StepResult(t=self.t, collided=hit is not None, collision_with=hit)

    def drop_frame(self) -> bool:
        """True if the camera drops the next frame (realistic world only)."""
        rc = self.realism
        return bool(rc.enabled and self._fx_rng.random() < rc.frame_drop_prob)

    def collision_at(self, p: np.ndarray) -> str | None:
        """Name of the obstacle a drone centred at ``p`` would touch, or None."""
        r = self.drone_cfg.radius
        if p[2] - r < self.ground_height(p[0], p[1]):
            return "ground"
        if self.farm:
            hit = self._solids.hit(p, r)
            return None if hit is None else f"{sc.SEM_CLASSES[hit[0]]}{hit[1]}"
        for k in self._trunk_tree.query_ball_point(p[:2], r + self._max_trunk_r):
            x, y, tr, _ = self.layout.trunks[k]
            if np.hypot(p[0] - x, p[1] - y) < r + tr and p[2] - r < self._trunk_top[k]:
                return f"trunk{k}"
        for obs in self._obstacles:
            name = obs.hit(p, r)
            if name is not None:
                return name
        if self._branch_tree is not None:
            for k in self._branch_tree.query_ball_point(p[:2], r + 1.0):
                _, x0, y0, z0, x1, y1, z1, br = self.layout.branches[k]
                a, b = np.array([x0, y0, z0]), np.array([x1, y1, z1])
                ab = b - a
                t = np.clip((p - a) @ ab / max(ab @ ab, 1e-9), 0.0, 1.0)
                if np.linalg.norm(a + t * ab - p) < r + br:
                    return f"branch{k}"
        return None

    # ------------------------------------------------------------- rendering
    def _renderer(self, height: int, width: int) -> mujoco.Renderer:
        key = (height, width)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(
                self.model, height, width, max_geom=self.render_cfg.max_geom
            )
        return self._renderers[key]

    def render(
        self,
        camera: str = "onboard",
        depth: bool = False,
        size: tuple[int, int] | None = None,
        show_drone: bool | None = None,
        fog: bool | None = None,
    ) -> np.ndarray:
        """Render a camera. ``size`` is (height, width); defaults to the onboard camera size."""
        h, w = size or (self.cam_cfg.height, self.cam_cfg.width)
        r = self._renderer(h, w)
        opt = mujoco.MjvOption()
        opt.geomgroup[3] = int(camera != "onboard") if show_drone is None else int(show_drone)
        r.update_scene(self.data, camera=camera, scene_option=opt)
        r.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = self.render_cfg.fog if fog is None else fog
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = self.render_cfg.shadows
        if not depth:
            return r.render()
        r.enable_depth_rendering()
        try:
            return r.render().astype(np.float32)
        finally:
            r.disable_depth_rendering()

    def rgb(self) -> np.ndarray:
        """The onboard camera image: the agent's only sensor input."""
        img = self.render("onboard")
        if not self.realism.enabled:
            return img
        return self._camera_effects(img)

    def _camera_effects(self, img: np.ndarray) -> np.ndarray:
        """Exposure, motion blur, vignetting and sensor noise of a small drone camera."""
        rc, rng = self.realism, self._fx_rng
        x = img.astype(np.float32) / 255.0
        # auto-exposure: the gain moves towards the target brightness with a lag
        h, w = x.shape[:2]
        centre = x[h // 4: 3 * h // 4, w // 4: 3 * w // 4].mean()
        want = rc.ae_target / max(float(centre) * self._ae_gain, 1e-3)
        k = 1.0 - np.exp(-self.drone_cfg.dt / rc.ae_tau)
        self._ae_gain = float(np.clip(self._ae_gain * want ** k, 0.6, 2.5))
        x *= self._ae_gain * self._vignette
        # motion blur: yaw sweeps the image sideways during the exposure
        t_exp = 1e-3 * self.exposure_ms * self._ae_gain
        blur_px = abs(self.state.yaw_rate) * self.K[0, 0] * t_exp
        blur_px += np.linalg.norm(self.state.vel[:2]) * t_exp * self.K[0, 0] / 3.0
        if blur_px > 0.7:
            n = int(np.ceil(blur_px)) | 1
            kern = np.zeros((1, n), np.float32)
            kern[0, (n - int(round(blur_px))) // 2:(n + int(round(blur_px))) // 2 + 1] = 1.0
            x = cv2.filter2D(x, -1, kern / kern.sum(), borderType=cv2.BORDER_REFLECT)
        # sensor noise: read noise plus shot noise, in 8-bit digital numbers
        dn = np.clip(x, 0.0, 1.0) * 255.0
        sigma = np.sqrt(rc.read_noise ** 2 + rc.shot_noise * dn)
        dn = dn + sigma * rng.standard_normal(dn.shape, dtype=np.float32)
        return np.clip(dn + 0.5, 0, 255).astype(np.uint8)

    def segmentation(self, size: tuple[int, int] | None = None) -> np.ndarray:
        """Semantic class (:data:`orchardscout.scene.SEM_CLASSES`) of every onboard-camera
        pixel; sky where no geometry is hit. Evaluation only."""
        h, w = size or (self.cam_cfg.height, self.cam_cfg.width)
        key = (-h, -w)  # own renderer without multisampling, which would blend the ids
        if key not in self._renderers:
            ms = self.model.vis.quality.offsamples
            self.model.vis.quality.offsamples = 0
            try:
                self._renderers[key] = mujoco.Renderer(self.model, h, w,
                                                       max_geom=self.render_cfg.max_geom)
            finally:
                self.model.vis.quality.offsamples = ms
        r = self._renderers[key]
        opt = mujoco.MjvOption()
        opt.geomgroup[3] = 0
        r.update_scene(self.data, camera="onboard", scene_option=opt)
        r.enable_segmentation_rendering()
        try:
            seg = r.render()
        finally:
            r.disable_segmentation_rendering()
        ids, types = seg[..., 0], seg[..., 1]
        out = np.full((h, w), sc.SKY, np.int64)
        ok = (types == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids >= 0)
        out[ok] = self.geom_class[ids[ok]]
        out[out < 0] = sc.SKY
        return out

    def depth_gt(self) -> np.ndarray:
        """Ground-truth planar depth (m) of the onboard camera. Evaluation only."""
        return self.render("onboard", depth=True)

    def T_world_cam(self) -> np.ndarray:
        """Ground-truth onboard camera pose (OpenCV camera frame). Evaluation only."""
        R = self.data.cam_xmat[self._cam_id].reshape(3, 3) @ geo.MJ_TO_CV
        return geo.make_T(R, self.data.cam_xpos[self._cam_id].copy())

    def close(self) -> None:
        for r in self._renderers.values():
            r.close()
        self._renderers.clear()


def farm(seed: int, size: str = "any") -> tuple[OrchardLayout, OrchardSim]:
    """Convenience: a farm-world orchard and a simulator with all real-world effects."""
    from .orchard import generate_layout

    lay = generate_layout(seed, size, world="farm")
    return lay, OrchardSim(lay, seed=seed, realism=RealismConfig.on())


def realistic(seed: int, size: str = "any") -> tuple[OrchardLayout, OrchardSim]:
    """Convenience: a realistic orchard and a simulator with all real-world effects."""
    from .orchard import generate_layout

    lay = generate_layout(seed, size, world="realistic")
    return lay, OrchardSim(lay, seed=seed, realism=RealismConfig.on())


__all__ = ["CameraConfig", "DroneConfig", "RenderConfig", "RealismConfig", "DroneState",
           "StepResult", "build_scene_xml", "OrchardSim", "realistic", "farm"]
