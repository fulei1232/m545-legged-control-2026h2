"""
Unified parameterized MuJoCo scenario generator, local elevation profile sampler,
and Physics-Informed Feasibility Mask for 4 bucket-assisted extreme locomotion tasks:
  1. gap          : Full-width trench (width 0.35..1.35 m, depth 0.5..1.1 m, bank_rise)
  2. step_up      : Vertical ledge climb (height 0.30..1.05 m)
  3. step_down    : Vertical ledge / drop-off descent (height 0.30..1.05 m)
  4. obstacle     : Rigid ground barrier (wall or cylinder log/pipe), height 0.20..0.72 m,
                    arbitrary width: narrow direct-step (0.25..1.35 m) or wide climb-traverse-descend (1.40..3.20 m)
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
import mujoco as mj

from build_xml import build, OUT_XML

# Physical feasibility boundaries for M545 (wheelbase ~4.73 m, wheel radius 0.6296 m, max belly ~1.42 m)
MAX_DIRECT_GAP_WIDTH = 1.40
MAX_DIRECT_OBS_WIDTH = 1.40
MAX_OBS_HEIGHT = 0.75
MAX_STEP_HEIGHT = 1.25
MAX_WIDE_OBS_WIDTH = 3.50

TASK_TYPES = ("gap", "step_up", "step_down", "obstacle")
MODES = ("rolling", "direct_step", "step_up", "step_down", "climb_over", "reject")


@dataclass
class ScenarioSpec:
    task: str                 # 'gap', 'step_up', 'step_down', 'obstacle'
    width: float = 0.55       # trench width or obstacle width (m)
    height: float = 0.50      # step height, obstacle height, or trench depth (m)
    bank_rise: float = 0.0    # far-bank elevation offset for gap (m)
    shape: str = "wall"       # 'wall' or 'cylinder' (log/pipe) for obstacle
    station: float = 7.0      # x-coordinate of feature center (gap/obstacle) or edge (step_up/step_down)
    goal_x: float = 13.5      # target x to park cleanly past the feature
    friction: float = 0.85    # ground & wheel friction coefficient
    ctrl_delay: int = 0       # actuator command delay in 50ms control ticks
    imu_bias_deg: float = 0.0 # synthetic pitch bias (deg) for robustness stress tests
    elev_noise_m: float = 0.0 # synthetic terrain height noise std (m)
    mass_scale: float = 1.0   # base/cabin mass scaling factor
    com_shift_x: float = 0.0  # unknown longitudinal CoM shift on cabin/payload (m)
    torque_scale: float = 1.0 # hydraulic actuator force/torque derating factor
    ground_solref: float = 0.025 # ground compliance (0.025 firm .. 0.085 soft soil)
    plan_height_bias: float = 0.0 # systematic LiDAR height estimation bias (m)
    plan_station_bias: float = 0.0 # systematic LiDAR edge-position bias (m)
    cross_slope_deg: float = 0.0 # lateral terrain cross-slope (deg)
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def feasibility_mask(spec: ScenarioSpec) -> tuple[np.ndarray, str]:
    """
    Physics-Informed Action Masking (IAM) over high-level traversal modes:
    MODES = ('rolling', 'direct_step', 'step_up', 'step_down', 'climb_over', 'reject')
    Returns (binary_mask[6], recommended_mode).
    """
    mask = np.zeros(len(MODES), dtype=np.float32)
    mask[5] = 1.0  # reject is always structurally valid as fallback

    if spec.task == "gap":
        if spec.width <= 0.20:
            mask[0] = 1.0
            return mask, "rolling"
        if spec.width <= MAX_DIRECT_GAP_WIDTH and abs(spec.bank_rise) <= 0.25:
            mask[1] = 1.0
            return mask, "direct_step"
        return mask, "reject"

    if spec.task == "step_up":
        if spec.height <= 0.18:
            mask[0] = 1.0
            return mask, "rolling"
        if spec.height <= MAX_STEP_HEIGHT:
            mask[2] = 1.0
            return mask, "step_up"
        return mask, "reject"

    if spec.task == "step_down":
        if spec.height <= 0.18:
            mask[0] = 1.0
            return mask, "rolling"
        if spec.height <= MAX_STEP_HEIGHT:
            mask[3] = 1.0
            return mask, "step_down"
        return mask, "reject"

    if spec.task == "obstacle":
        if spec.height <= 0.14:
            mask[0] = 1.0
            return mask, "rolling"
        if spec.height > MAX_OBS_HEIGHT:
            return mask, "reject"
        if spec.width <= MAX_DIRECT_OBS_WIDTH:
            mask[1] = 1.0
            # Wide enough flat-top wall (>= 0.9 m) could also be climbed, but direct_step is preferred <= 1.4m
            if spec.shape == "wall" and spec.width >= 1.20:
                mask[4] = 1.0
            return mask, "direct_step"
        if spec.shape == "wall" and spec.width <= MAX_WIDE_OBS_WIDTH:
            mask[4] = 1.0
            return mask, "climb_over"
        return mask, "reject"

    return mask, "reject"


def terrain_surface_z(spec: ScenarioSpec, x: np.ndarray | float) -> np.ndarray:
    """Analytical ground/top elevation z(x) for local profile observations and clearance references."""
    x_arr = np.asarray(x, dtype=np.float64)
    z = np.zeros_like(x_arr)
    if spec.task == "gap":
        lo = spec.station - spec.width / 2.0
        hi = spec.station + spec.width / 2.0
        z = np.where((x_arr > lo) & (x_arr < hi), -spec.height, z)
        z = np.where(x_arr >= hi, spec.bank_rise, z)
    elif spec.task == "step_up":
        z = np.where(x_arr >= spec.station, spec.height, 0.0)
    elif spec.task == "step_down":
        z = np.where(x_arr <= spec.station, spec.height, 0.0)
    elif spec.task == "obstacle":
        lo = spec.station - spec.width / 2.0
        hi = spec.station + spec.width / 2.0
        if spec.shape == "cylinder":
            r_x = max(0.05, spec.width / 2.0)
            r_z = spec.height
            dx = (x_arr - spec.station) / r_x
            inside = np.abs(dx) < 1.0
            z = np.where(inside, r_z * np.sqrt(np.maximum(0.0, 1.0 - dx * dx)), 0.0)
        else:
            z = np.where((x_arr >= lo) & (x_arr <= hi), spec.height, 0.0)
    return z


def local_elevation_profile(
    spec: ScenarioSpec,
    base_x: float,
    base_ground_z: float,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    21-point standardized longitudinal elevation profile relative to chassis X in [-4.0, +6.0] m
    at 0.5 m spacing, referenced to current support ground height.
    """
    xs = base_x + np.linspace(-4.0, 6.0, 21)
    prof = terrain_surface_z(spec, xs) - base_ground_z
    if spec.elev_noise_m > 0.0 and rng is not None:
        prof = prof + rng.normal(0.0, spec.elev_noise_m, size=prof.shape)
    return np.clip(prof, -1.5, 1.5).astype(np.float32)


def build_scenario_model(spec: ScenarioSpec, xml_base: Path = OUT_XML) -> tuple[mj.MjModel, float]:
    """
    Compile a MuJoCo MjModel for the given ScenarioSpec.
    Returns (MjModel, spawn_ground_z).
    All obstacle geoms are named with prefix 'obs_' for strict collision auditing.
    """
    if not xml_base.exists():
        build(out=xml_base)
    root = ET.parse(xml_base).getroot()
    world = root.find("worldbody")
    assert world is not None

    # Push default hfield far below (-5.0 m) so clean rigid box/cylinder geometry defines exact surfaces
    track = world.find("geom[@name='track']")
    assert track is not None
    track.set("pos", "5 0 -6.0")

    fric_str = f"{spec.friction:.3f} 0.01 0.002"
    solref_ground = f"{float(spec.ground_solref):.4f} 1"
    solimp_ground = "0.85 0.95 0.005"

    def add_box(name: str, cx: float, cy: float, cz: float, sx: float, sy: float, sz: float, rgba: str):
        ET.SubElement(
            world,
            "geom",
            name=name,
            type="box",
            pos=f"{cx:.4f} {cy:.4f} {cz:.4f}",
            size=f"{sx:.4f} {sy:.4f} {sz:.4f}",
            conaffinity="2",
            friction=fric_str,
            solref=solref_ground,
            solimp=solimp_ground,
            rgba=rgba,
        )

    spawn_ground_z = 0.0

    if spec.task == "gap":
        depth = max(0.5, spec.height)
        lo = spec.station - spec.width / 2.0
        hi = spec.station + spec.width / 2.0
        # Trench bottom floor
        add_box("ground_floor", 10.0, 0.0, -depth - 0.5, 30.0, 12.0, 0.5, "0.28 0.34 0.38 1")
        # Near bank (x <= lo, top z = 0)
        sx_near = (lo + 20.0) / 2.0
        add_box("ground_near", -20.0 + sx_near, 0.0, -depth / 2.0, sx_near, 12.0, depth / 2.0, "0.42 0.48 0.52 1")
        # Far bank (x >= hi, top z = bank_rise)
        h_far = depth + spec.bank_rise
        sx_far = (40.0 - hi) / 2.0
        add_box("ground_far", hi + sx_far, 0.0, (spec.bank_rise - depth) / 2.0, sx_far, 12.0, h_far / 2.0, "0.40 0.50 0.45 1")
        spawn_ground_z = 0.0

    elif spec.task == "step_up":
        # Lower floor everywhere (z = 0)
        add_box("ground_low", 10.0, 0.0, -0.5, 35.0, 12.0, 0.5, "0.42 0.48 0.52 1")
        # Upper platform starting at x = spec.station, top z = spec.height
        sx_up = (40.0 - spec.station) / 2.0
        add_box("ground_platform", spec.station + sx_up, 0.0, spec.height / 2.0, sx_up, 12.0, spec.height / 2.0, "0.52 0.46 0.38 1")
        spawn_ground_z = 0.0

    elif spec.task == "step_down":
        # Lower floor everywhere (z = 0)
        add_box("ground_low", 10.0, 0.0, -0.5, 35.0, 12.0, 0.5, "0.42 0.48 0.52 1")
        # Upper platform ending at x = spec.station, top z = spec.height
        sx_up = (spec.station + 20.0) / 2.0
        add_box("ground_platform", -20.0 + sx_up, 0.0, spec.height / 2.0, sx_up, 12.0, spec.height / 2.0, "0.52 0.46 0.38 1")
        spawn_ground_z = spec.height

    elif spec.task == "obstacle":
        # Flat floor everywhere (z = 0)
        add_box("ground_floor", 10.0, 0.0, -0.5, 35.0, 12.0, 0.5, "0.42 0.48 0.52 1")
        if spec.shape == "cylinder":
            # Cylindrical log or pipe lying transversely along Y axis!
            # Radius r = spec.height / 2 if circular, or cylinder of radius = min(h, w)/2 stacked / offset to exact height.
            # For realistic pipe/log: radius = spec.height / 2.0 (diameter = height) if width ~= height,
            # or multi-cylinder bundle if width > height!
            r = spec.height / 2.0
            n_cyl = max(1, int(np.ceil(spec.width / max(0.15, spec.height))))
            if n_cyl == 1:
                xs_c = [spec.station]
            else:
                xs_c = np.linspace(spec.station - spec.width / 2.0 + r, spec.station + spec.width / 2.0 - r, n_cyl)
            for ci, xc in enumerate(xs_c):
                ET.SubElement(
                    world,
                    "geom",
                    name=f"obs_cyl_{ci}",
                    type="cylinder",
                    pos=f"{xc:.4f} 0.0 {r:.4f}",
                    quat="0.7071068 0.7071068 0 0",
                    size=f"{r:.4f} 8.0",
                    conaffinity="2",
                    friction=fric_str,
                    solref=solref_ground,
                    solimp=solimp_ground,
                    rgba="0.62 0.38 0.22 1",
                )
        else:
            # Rectangular wall / barrier (for wide climb_over, top is walkable platform; for direct_step, strictly obs_!)
            _, mode = feasibility_mask(spec)
            prefix = "ground_wide_wall" if mode == "climb_over" else "obs_wall"
            add_box(prefix, spec.station, 0.0, spec.height / 2.0, spec.width / 2.0, 8.0, spec.height / 2.0, "0.68 0.34 0.24 1")
        spawn_ground_z = 0.0
    else:
        raise ValueError(f"Unknown task: {spec.task}")

    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    # Apply wheel friction and optional mass domain randomization
    for wname in ("LF", "RF", "LH", "RH"):
        m.geom_friction[m.geom(wname).id, 0] = spec.friction
    need_const = False
    if abs(spec.mass_scale - 1.0) > 1e-4:
        for bname in ("BASE", "CABIN"):
            bid = m.body(bname).id
            m.body_mass[bid] *= spec.mass_scale
            m.body_inertia[bid] *= spec.mass_scale
        need_const = True
    if abs(spec.com_shift_x) > 1e-4:
        bid = m.body("CABIN").id
        m.body_ipos[bid, 0] += float(spec.com_shift_x)
        need_const = True
    if abs(spec.torque_scale - 1.0) > 1e-4:
        m.actuator_forcerange[:] *= float(spec.torque_scale)
    if abs(spec.cross_slope_deg) > 1e-4:
        ang = np.radians(float(spec.cross_slope_deg))
        m.opt.gravity[1] = float(9.81 * np.sin(ang))
        m.opt.gravity[2] = float(-9.81 * np.cos(ang))
    if need_const:
        mj.mj_setConst(m, mj.MjData(m))

    return m, spawn_ground_z


def sample_scenario(
    seed: int,
    task: str | None = None,
    stage: int = 2,
    domain_rand: bool = False,
) -> ScenarioSpec:
    """
    Sample a scenario for curriculum training or held-out evaluation.
    stage=1: easy/medium geometry; stage=2: full physical range; stage=3: full range + domain randomization.
    """
    rng = np.random.default_rng(seed)
    if task is None:
        task = str(TASK_TYPES[int(rng.integers(0, len(TASK_TYPES)))])

    dr = domain_rand or (stage >= 3)
    fric = float(rng.uniform(0.50, 1.00)) if dr else 0.85
    delay = int(rng.integers(0, 3)) if dr else 0
    imu_bias = float(rng.uniform(-2.0, 2.0)) if dr else 0.0
    elev_noise = float(rng.uniform(0.0, 0.025)) if dr else 0.0
    mass_scale = float(rng.uniform(0.92, 1.08)) if dr else 1.0

    if task == "gap":
        w = float(rng.uniform(0.40, 0.75) if stage == 1 else rng.uniform(0.35, 1.15))
        d = float(rng.uniform(0.55, 0.90))
        br = float(rng.uniform(-0.04, 0.06) if stage == 1 else rng.uniform(-0.08, 0.12))
        st = float(rng.uniform(6.6, 7.4))
        return ScenarioSpec(
            task="gap", width=w, height=d, bank_rise=br, station=st, goal_x=st + w / 2.0 + 4.8,
            friction=fric, ctrl_delay=delay, imu_bias_deg=imu_bias, elev_noise_m=elev_noise,
            mass_scale=mass_scale, seed=seed,
        )

    if task == "step_up":
        h = float(rng.uniform(0.30, 0.55) if stage == 1 else rng.uniform(0.30, 1.20))
        st = float(rng.uniform(5.8, 6.6))
        return ScenarioSpec(
            task="step_up", width=0.0, height=h, station=st, goal_x=st + 4.8,
            friction=fric, ctrl_delay=delay, imu_bias_deg=imu_bias, elev_noise_m=elev_noise,
            mass_scale=mass_scale, seed=seed,
        )

    if task == "step_down":
        h = float(rng.uniform(0.30, 0.55) if stage == 1 else rng.uniform(0.30, 1.20))
        st = float(rng.uniform(5.8, 6.6))
        return ScenarioSpec(
            task="step_down", width=0.0, height=h, station=st, goal_x=st + 4.8,
            friction=fric, ctrl_delay=delay, imu_bias_deg=imu_bias, elev_noise_m=elev_noise,
            mass_scale=mass_scale, seed=seed,
        )

    if task == "obstacle":
        shape = "cylinder" if rng.random() < 0.35 else "wall"
        if stage == 1:
            h = float(rng.uniform(0.22, 0.42))
            w = float(rng.uniform(0.25, 0.65)) if shape == "wall" else h
        else:
            h = float(rng.uniform(0.22, 0.65))
            if shape == "wall" and rng.random() < 0.25:
                # Wide flat-top barrier -> climb-traverse-descend mode
                w = float(rng.uniform(1.50, 2.80))
            else:
                w = float(rng.uniform(0.25, 1.15)) if shape == "wall" else float(rng.uniform(h, min(1.10, 2.2 * h)))
        st = float(rng.uniform(6.6, 7.4))
        return ScenarioSpec(
            task="obstacle", width=w, height=h, shape=shape, station=st, goal_x=st + w / 2.0 + 4.8,
            friction=fric, ctrl_delay=delay, imu_bias_deg=imu_bias, elev_noise_m=elev_noise,
            mass_scale=mass_scale, seed=seed,
        )

    raise ValueError(task)


if __name__ == "__main__":
    for t in TASK_TYPES:
        for s in (1, 2):
            sp = sample_scenario(100 + s, task=t, stage=s)
            mask, mode = feasibility_mask(sp)
            m, gz = build_scenario_model(sp)
            prof = local_elevation_profile(sp, 0.0, gz)
            print(f"{t:10s} stg={s} shape={sp.shape:8s} w={sp.width:.2f} h={sp.height:.2f} -> mode={mode:11s} gz={gz:.2f} prof=[{prof.min():+.2f},{prof.max():+.2f}] ngeom={m.ngeom}")
