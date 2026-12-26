"""
Unified 8-phase bucket-back flat-face force-position controller & 200 Hz auditor
for M545 extreme locomotion across Gap, Step-Up, Step-Down, and Obstacle (narrow & wide).

Design priorities:
  1. Bucket BACK flat-face bracing (3-DoF IK + 4-joint Jacobian torque/orientation control, zero tip contact).
  2. Adaptive obstacle clearance (h_obs + safe margin, never needlessly maxing out lift).
  3. Chassis stability (level pitch/roll, wide support polygon) and smooth acceleration (soft touchdown & soft landing).
  4. 5 Hz closed-loop 6D continuous RL hook across Phases 2..5 (preload, lift, cross/descend, soft-land).
  5. Built-in ablation switches for apples-to-apples Baseline (B1-B4) and Ablation (A1-A5) experiments.
"""
from __future__ import annotations
from scenarios import terrain_surface_z
from dataclasses import dataclass
from collections import deque
import time
import numpy as np
import mujoco as mj

from bucket_kinematics import (
    DT, WHEEL_RADIUS, LEGS, ARM_LEVER, Q0, QREST, ARM0, ARM_LO, ARM_HI, LEG_LO, LEG_HI,
    index_model, back_pose_world, back_align_deg, solve_bucket_back_ik,
    solve_bucket_force_ctrl, gravity_comp_arm, audit_bucket_contacts, support_polygon_margin,
)
from scenarios import (
    terrain_surface_z,
    ScenarioSpec, TASK_TYPES, feasibility_mask, build_scenario_model,
    local_elevation_profile,
)

OBS_DIM = 45
ACT_DIM = 6
RL_STRIDE = 4  # 4 * 0.05s = 0.20s -> 5 Hz closed-loop RL decisions

FOOT_XY = np.array([[2.46, 1.62], [2.46, -1.62], [-2.27, 1.26], [-2.27, -1.26]], dtype=np.float64)


@dataclass
class AxleEvent:
    axle: int                # 0 = front [LF,RF], 1 = rear [LH,RH]
    kind: str                # 'gap', 'obstacle', 'step_up', 'step_down'
    stop_wheel_x: float      # x where lifting axle stops before feature
    cross_wheel_x: float     # x where lifting axle finishes crossing feature
    bucket_x: float          # world x to plant bucket back center
    bucket_z: float          # ground elevation at bucket plant point
    start_wheel_z: float     # ground elevation under lifting axle before event
    end_wheel_z: float       # ground elevation under lifting axle after event
    sup_wheel_z: float       # ground elevation under supporting axle during event
    clear_z: float           # target wheel-bottom world z during crossing (adaptive: h_obs + margin)
    chassis_z_target: float  # desired chassis world z during crossing
    post_chassis_z: float    # desired chassis world z after landing
    pitch_target: float = 0.0  # desired chassis pitch during crossing (+ = nose-down, - = nose-up)
    post_pitch: float = 0.0    # desired chassis pitch after landing


def plan_events(spec: ScenarioSpec, planner_mode: str = "dual") -> tuple[list[AxleEvent], str]:
    """Generate unified chronological AxleEvent sequence for any feasible ScenarioSpec."""
    # Apply systematic perception bias if present (physical MuJoCo uses true spec; planner sees perceived spec)
    if abs(getattr(spec, "plan_height_bias", 0.0)) > 1e-6 or abs(getattr(spec, "plan_station_bias", 0.0)) > 1e-6:
        spec = ScenarioSpec(**{
            **spec.to_dict(),
            "height": max(0.15, float(spec.height + spec.plan_height_bias)),
            "station": float(spec.station + spec.plan_station_bias),
        })
    _, mode = feasibility_mask(spec)
    if planner_mode == "single_regime" and spec.task == "obstacle" and mode == "climb_over":
        mode = "direct_step"  # Single-regime classical planner lacks width-adaptive 4-event switching
    if mode in ("reject", "rolling"):
        return [], mode

    rest_h = 0.985

    def make_gap_events(lo: float, hi: float, z0: float, z1: float) -> list[AxleEvent]:
        top = max(z0, z1)
        clr = top + 0.14
        bx_f = max(hi + 0.80, lo - 3.01 + 4.45)
        bx_r = min(lo - 0.85, lo + 1.72 - 3.45)
        return [
            AxleEvent(0, "gap", lo - 0.55, hi + 0.55, bx_f, z1, z0, z1, z0, clr,
                      top + rest_h + 0.04, 0.5 * (z0 + z1) + rest_h),
            AxleEvent(1, "gap", lo - 0.55, hi + 0.55, bx_r, z0, z0, z1, z1, clr,
                      top + rest_h + 0.04, z1 + rest_h),
        ]

    def make_obstacle_direct_events(lo: float, hi: float, h: float) -> list[AxleEvent]:
        # Adaptive clearance: h + 0.11 m; single_regime baseline uses fixed nominal clearance (0.48 m)
        clr = 0.48 if planner_mode == "single_regime" else (h + 0.11)
        needed_from_belly = max(rest_h, h + 0.42)
        needed_from_front_leg = max(rest_h, clr + 0.30)
        ch_z = min(1.36, max(needed_from_belly, needed_from_front_leg))
        # Extra front-beam clearance past rear edge for tall walls (h > 0.52 m) so sloping RF/LF_BEAM clears edge on touchdown
        extra_x = max(0.0, (h - 0.50) * 1.6)
        bx_f = max(hi + 0.85 + extra_x, lo - 0.96 - 2.46 + 4.55)
        # Plant rear bucket close behind (-3.25m) so crossing +2.4m stretches smoothly to -5.65m with J_TELE
        bx_r = min(lo - 1.10, lo - 0.96 + 2.27 - 3.25)
        return [
            AxleEvent(0, "obstacle", lo - 0.96, hi + 1.08 + extra_x, bx_f, 0.0, 0.0, 0.0, 0.0, clr, ch_z, ch_z),
            AxleEvent(1, "obstacle", lo - 0.96, hi + 0.88, bx_r, 0.0, 0.0, 0.0, 0.0, clr, ch_z, rest_h),
        ]

    def make_step_up_events(edge: float, h: float) -> list[AxleEvent]:
        clr = h + 0.10
        if h <= 0.75 or planner_mode == "fixed_level":
            mid_z = min(1.28, max(h + 0.32, 0.50 * h + rest_h))
            p_str = 0.0
        else:
            # Controlled Terrain-Conforming Pitch-Assisted Trajectory (h in (0.75, 1.25] m):
            # Smoothly pitches nose-up so both front/rear legs stay mid-stroke with generous belly clearance!
            p_str = float(np.arcsin(np.clip((h - 0.65) / 4.73, 0.0, 0.24)))
            mid_z = max(h + 0.44, 0.50 * h + rest_h + 0.08)
        bx_f = max(edge + 0.95, edge - 0.92 - 2.46 + 4.45)
        bx_r = min(edge - 1.15, edge - 0.92 + 2.27 - 3.35)
        return [
            AxleEvent(0, "step_up", edge - 0.92, edge + 0.85, bx_f, h, 0.0, h, 0.0, clr, mid_z, mid_z, -p_str, -p_str),
            AxleEvent(1, "step_up", edge - 0.92, edge + 0.85, bx_r, 0.0, 0.0, h, h, clr, h + rest_h, h + rest_h, 0.0, 0.0),
        ]

    def make_step_down_events(edge: float, h: float) -> list[AxleEvent]:
        if h <= 0.75 or planner_mode == "fixed_level":
            mid_z = min(1.28, max(h + 0.32, 0.50 * h + rest_h))
            p_str = 0.0
            cross_f = edge + 1.25
        else:
            p_str = float(np.arcsin(np.clip((h - 0.62) / 4.73, 0.0, 0.24)))
            # Keep belly well above sharp upper cliff edge while front legs extend comfortably onto z=0
            mid_z = max(h + 0.58, 0.50 * h + rest_h + 0.18)
            cross_f = edge + 1.85
        use_pitch_sd = (h > 0.75 and planner_mode != "fixed_level")
        bx_f = max(edge + 2.15 if use_pitch_sd else edge + 1.45, edge - 0.72 - 2.46 + 5.10 if use_pitch_sd else edge - 0.72 - 2.46 + 4.85)
        bx_r = min(edge - 1.10, edge - 0.72 + 2.27 - 3.35)
        return [
            AxleEvent(0, "step_down", edge - 0.72, cross_f, bx_f, 0.0, h, 0.0, h, h + 0.06, h + rest_h, mid_z, +0.30 * p_str, +p_str),
            AxleEvent(1, "step_down", edge - 0.72, edge + 1.15, bx_r, h, h, 0.0, 0.0, h + 0.06, mid_z, rest_h, +0.30 * p_str, 0.0),
        ]

    if spec.task == "gap":
        lo, hi = spec.station - spec.width / 2.0, spec.station + spec.width / 2.0
        return make_gap_events(lo, hi, 0.0, spec.bank_rise), mode
    if spec.task == "step_up":
        return make_step_up_events(spec.station, spec.height), mode
    if spec.task == "step_down":
        return make_step_down_events(spec.station, spec.height), mode
    if spec.task == "obstacle":
        lo, hi = spec.station - spec.width / 2.0, spec.station + spec.width / 2.0
        if mode == "climb_over":
            h = spec.height
            mid_z = min(1.28, max(h + 0.32, 0.50 * h + rest_h))
            # Check whether width < wheelbase (~4.73 m):
            # If w < 4.73 m, front axle reaches far edge `hi` BEFORE rear axle reaches near edge `lo`!
            if spec.width < 4.73:
                return [
                    # 1. Front axle climbs UP onto wall at lo (rear still on z=0)
                    AxleEvent(0, "step_up", lo - 0.92, lo + 0.75, max(lo + 0.85, lo - 0.92 - 2.46 + 4.45),
                              h, 0.0, h, 0.0, h + 0.10, mid_z, mid_z),
                    # 2. Front axle steps DOWN off wall at hi (rear still on z=0, chassis belly still over wall!)
                    AxleEvent(0, "step_down", hi - 0.65, hi + 1.15, max(hi + 1.35, hi - 0.65 - 2.46 + 4.65),
                              0.0, h, 0.0, 0.0, h + 0.06, mid_z, mid_z),
                    # 3. Rear axle climbs UP onto wall at lo (front now on z=0!)
                    AxleEvent(1, "step_up", lo - 0.92, lo + 0.75, min(lo - 1.15, lo - 0.92 + 2.27 - 3.35),
                              0.0, 0.0, h, 0.0, h + 0.10, mid_z, mid_z),
                    # 4. Rear axle steps DOWN off wall at hi (front on z=0) -> both back on z=0
                    AxleEvent(1, "step_down", hi - 0.65, hi + 0.85, min(hi - 0.75, hi - 0.65 + 2.27 - 3.35),
                              h, h, 0.0, 0.0, h + 0.06, mid_z, rest_h),
                ], mode
            return make_step_up_events(lo, h) + make_step_down_events(hi, h), mode
        return make_obstacle_direct_events(lo, hi, spec.height), mode
    raise ValueError(spec.task)


def leg_q_for_chassis_and_ground(chassis_z: float, wheel_ground_z: np.ndarray, pitch_corr: np.ndarray, pitch_ref: float = 0.0) -> np.ndarray:
    z_hip = chassis_z - FOOT_XY[:, 0] * np.sin(pitch_ref)
    desired_drop = (z_hip - wheel_ground_z) - 0.985
    q = QREST + desired_drop / ARM_LEVER + pitch_corr
    return np.clip(q, LEG_LO, LEG_HI)


def brake_wheels(d: mj.MjData, wheel_qpos: np.ndarray, ref: np.ndarray) -> None:
    d.ctrl[1:8:2] = np.clip(-22.0 * (d.qpos[wheel_qpos] - ref), -3.0, 3.0)


def run_episode(
    spec: ScenarioSpec,
    policy=None,
    *,
    mode_override: str | None = None,
    ablation_tip_mode: bool = False,
    ablation_no_force_ctrl: bool = False,
    ablation_no_slip_sync: bool = False,
    ablation_scalar_obs: bool = False,
    training_mode: bool = False,
    debug_print: bool = False,
    max_ticks: int = 5600,
    trace_stride: int = 0,
    events_override=None,
    init_x: float = 0.0,
    init_y: float = 0.0,
    init_yaw_deg: float = 0.0,
    init_arm_q: np.ndarray | None = None,
    planner_mode: str = "dual",
    nominal_model_ff: bool = False,
    expanded_residual: bool = False,
) -> dict:
    t_wall0 = time.perf_counter()
    rng = np.random.default_rng(spec.seed + 99991)
    m, spawn_gz = build_scenario_model(spec)
    idx = index_model(m)
    NOMINAL_WEIGHT_N = 143540.0  # Nominal M545 CAD weight (14,632 kg * 9.81)
    NOMINAL_COM_DX = -0.30       # Nominal CoM x-offset relative to base frame
    d = mj.MjData(m)
    fk = mj.MjData(m)

    d.qpos[0] = float(init_x)
    d.qpos[1] = float(init_y)
    d.qpos[2] = spawn_gz + 1.02
    hy = 0.5 * np.radians(float(init_yaw_deg))
    d.qpos[3:7] = [np.cos(hy), 0.0, 0.0, np.sin(hy)]
    d.qpos[idx["leg_qpos"]] = Q0
    arm_init_pose = ARM0.copy() if init_arm_q is None else np.clip(np.asarray(init_arm_q, dtype=np.float64), ARM_LO, ARM_HI)
    d.qpos[idx["arm_qpos"]] = arm_init_pose
    for l in LEGS[:2]:
        d.joint(f"J_{l}_PARALLEL").qpos[0] = -Q0[0]
        d.joint(f"J_{l}_PARALLEL2").qpos[0] = Q0[0]
    d.ctrl[:8:2] = QREST
    d.ctrl[16:21] = arm_init_pose
    mj.mj_forward(m, d)
    for _ in range(300):
        d.ctrl[16:21] = gravity_comp_arm(m, d, idx, arm_init_pose)
        mj.mj_step(m, d)
    mj.mj_forward(m, d)

    if events_override is not None:
        events, planned_mode = list(events_override), (mode_override or "composite")
    else:
        events, planned_mode = plan_events(spec, planner_mode=planner_mode)
        if mode_override is not None:
            planned_mode = mode_override
            if mode_override == "rolling":
                events = []

    pitch_bias_rad = np.radians(-52.0) if ablation_tip_mode else 0.0

    arm_q = arm_init_pose.copy()
    arm_vel_cmd = np.zeros(5, dtype=np.float64)
    arm_acc_max = np.array([0.36, 0.30, 0.36, 0.28, 0.45], dtype=np.float64)
    arm_ctrl_prev = gravity_comp_arm(m, d, idx, arm_init_pose)
    legs = QREST.copy()
    steer_cmd = np.zeros(4, dtype=np.float64)
    steer_qpos_idx = np.array([10, 20, 15, 25], dtype=np.int32)  # LF, RF, LH, RH steer
    steer_sq_sum = 0.0
    steer_max_deg = 0.0
    cmd_speed = 0.0
    brake_ref = None
    ctrl_queue: deque[np.ndarray] = deque(maxlen=max(1, spec.ctrl_delay + 1))
    trace_rows = [] if trace_stride > 0 else None

    _c0 = d.sensordata[4:16].reshape(4, 3)
    _r0 = d.xmat[idx["base_body"]]
    _yaw0 = float(np.arctan2(_r0[3], _r0[0]))
    _need_stage = (
        np.linalg.norm(arm_init_pose - ARM0) > 0.08
        or (len(events) > 0 and float(_c0[:2, 0].mean()) > events[0].stop_wheel_x + 0.06)
        or (len(events) > 0 and (abs(_yaw0) > np.radians(3.0) or abs(float(d.qpos[1])) > 0.14) and float(_c0[:2, 0].mean()) > events[0].stop_wheel_x - 1.6)
    )
    phase = -1 if _need_stage else 0
    stage_reverse_target_x = (events[0].stop_wheel_x - 1.80) if len(events) > 0 else float(_c0[:2, 0].mean())
    ev_idx = 0
    clock = 0.0
    dwell = 0.0
    z_descend = 0.35
    fz_int = 0.0
    fz_cmd_smooth = 12000.0
    tele_hold = 0.02
    drive_start_x = 0.0
    x_hold = 0.0
    anchor_x = 0.0
    retract_start_arm = ARM0.copy()
    land_start_z = 0.0
    lift_ready_t = None
    cur_wheel_gz = np.full(4, spawn_gz, dtype=np.float64)
    cur_chassis_z = spawn_gz + 0.985
    cur_pitch_ref = 0.0
    peak_pitch_track_err = 0.0
    z_lift_smooth = spawn_gz
    q_lift_hold = QREST.copy()
    a_clear_smooth = 0.0
    last_az_signed = 0.0
    jerk_sq_sum = 0.0
    lift_w_z_prev = d.sensordata[4:16].reshape(4, 3)[:, 2].copy()
    lift_w_vz_prev = np.zeros(4, dtype=np.float64)
    lift_w_az_sq_sum = 0.0
    lift_w_az_cnt = 0
    max_tau_util_pct = 0.0
    shovel_vel_max_deg_s = 0.0

    rl_act = np.zeros(ACT_DIM, dtype=np.float32)
    last_rl_tick = -999
    last_rl_phase = -1
    rl_obs_list = []
    rl_act_list = []
    rl_rew_list = []
    step_last_x = float(d.qpos[0])
    policy_calls = 0
    policy_time_s = 0.0

    # 200 Hz Audit accumulators
    peak_tilt = 0.0
    tilt_sq_sum = 0.0
    peak_az = 0.0
    peak_vz = 0.0
    last_vz = float(d.qvel[2])
    min_margin = np.inf
    min_sup_wheel_fz = np.inf
    uwur_4w_ticks = 0
    uwur_4w_total = 0
    single_float_ticks = 0
    uwur_sup_ticks = 0
    uwur_sup_total = 0
    lbi_sum = 0.0
    lbi_cnt = 0
    back_contact_ticks = 0
    bucket_any_ticks = 0
    tip_violation_max_N = 0.0
    wrist_violation_max_N = 0.0
    align_sq_sum = 0.0
    align_cnt = 0
    align_max = 0.0
    max_y_spread = 0.0
    obs_collision_ticks = 0
    other_body_ticks = 0
    slip_sq_sum = 0.0
    slip_cnt = 0
    work_kJ = 0.0
    substeps = 0
    done = False
    reason = "timeout"

    # Authentic 14.6-ton Menzi Muck M545 hydraulic speeds:
    # TURN <= 26 deg/s (4.3 rpm), BOOM <= 16 deg/s, DIPPER <= 19.5 deg/s, TELE <= 0.28 m/s, SHOVEL <= 28.6 deg/s
    arm_rate_free = np.array([0.45, 0.28, 0.34, 0.28, 0.50])
    arm_rate_force = np.array([0.45, 0.48, 0.58, 0.32, 0.68])
    imu_bias_rad = np.radians(spec.imu_bias_deg)

    for tick in range(max_ticks):
        clock += DT
        c = audit_bucket_contacts(m, d, idx)
        centers = d.sensordata[4:16].reshape(4, 3)
        com_xy = d.sensordata[16:18]
        ff_weight = NOMINAL_WEIGHT_N if nominal_model_ff else idx["total_weight"]
        # Exact nominal CAD kinematic CoM: knows true encoder-driven arm/turret CoM, blind ONLY to unknown payload com_shift_x!
        cab_frac = float(m.body_mass[m.body("CABIN").id] / max(1.0, m.body_mass.sum()))
        ff_com_x = (float(com_xy[0]) - cab_frac * float(spec.com_shift_x)) if nominal_model_ff else float(com_xy[0])
        bpos, _ = back_pose_world(m, d, idx)
        r = d.xmat[idx["base_body"]]
        true_pitch = float(np.arcsin(np.clip(-r[6], -1.0, 1.0)))  # + = nose down
        true_roll = float(np.arctan2(r[7], r[8]))
        meas_pitch = true_pitch + imu_bias_rad
        pitch_rate = float(d.qvel[4])
        arm_vel = float(np.linalg.norm(d.qvel[idx["arm_dof"]]))

        has_ev = ev_idx < len(events)
        ev = events[ev_idx] if has_ev else None
        if has_ev:
            lift_legs = [0, 1] if ev.axle == 0 else [2, 3]
            sup_legs = [2, 3] if ev.axle == 0 else [0, 1]
            yaw_tgt = 0.0 if ev.axle == 0 else np.pi
            pitch_sign = +1.0 if ev.axle == 0 else -1.0
        else:
            lift_legs, sup_legs, yaw_tgt, pitch_sign = [0, 1], [2, 3], 0.0, +1.0

        # ---- 5 Hz RL Decision Hook (Phases 2..5) ----
        if policy is not None and has_ev and phase in (2, 3, 4, 5):
            if phase != last_rl_phase or (tick - last_rl_tick) >= RL_STRIDE:
                if ablation_scalar_obs:
                    prof = np.zeros(21, dtype=np.float32)
                    prof[0] = spec.width / 2.0
                    prof[1] = spec.height
                    prof[2] = spec.bank_rise
                    prof[3] = (spec.station - d.qpos[0]) / 5.0
                else:
                    prof = local_elevation_profile(spec, float(d.qpos[0]), float(cur_wheel_gz[sup_legs].mean()), rng)

                task_oh = np.array([float(spec.task == t) for t in TASK_TYPES], dtype=np.float32)
                phase_oh = np.array([float(phase == p) for p in (2, 3, 4, 5)], dtype=np.float32)
                wheel_bottoms = centers[:, 2] - WHEEL_RADIUS
                clear_err = float(ev.clear_z - wheel_bottoms[lift_legs].min())
                rem_x = float(ev.cross_wheel_x - centers[lift_legs, 0].mean())
                align_now = back_align_deg(m, d, idx) / 15.0

                state_vec = np.array([
                    float(ev.axle),
                    meas_pitch / 0.15,
                    true_roll / 0.15,
                    pitch_rate / 0.30,
                    float(d.qvel[0]) / 0.40,
                    float(d.qvel[2]) / 0.30,
                    clear_err / 0.50,
                    rem_x / 2.0,
                    float(c["back_fz"]) / 80000.0,
                    float(c["back_fx"]) / 30000.0,
                    align_now,
                    float(c["wheel_fz"][sup_legs[0]]) / 60000.0,
                    float(c["wheel_fz"][sup_legs[1]]) / 60000.0,
                    float(c["wheel_fz"][lift_legs].mean()) / 60000.0,
                    (float(d.qpos[2]) - ev.chassis_z_target) / 0.50,
                    float(bpos[0] - d.qpos[0]) / 5.0,
                ], dtype=np.float32)
                obs = np.concatenate([prof, task_oh, phase_oh, state_vec]).astype(np.float32)
                t_p0 = time.perf_counter()
                rl_act = np.asarray(policy(obs), dtype=np.float32)
                policy_time_s += time.perf_counter() - t_p0
                policy_calls += 1
                rl_obs_list.append(obs)
                rl_act_list.append(rl_act.copy())
                rl_rew_list.append(0.0)
                last_rl_tick = tick
                last_rl_phase = phase
        elif phase not in (2, 3, 4, 5):
            rl_act[:] = 0.0

        if expanded_residual:
            a_clear = 0.14 * float(rl_act[0])
            a_chz = 0.14 * float(rl_act[1])
            a_fz = 28000.0 * float(rl_act[2])
            a_vx = 0.11 * float(rl_act[3])
            a_fx = 22000.0 * float(rl_act[4])
            a_pitch = 0.0
            a_land = 0.06 * float(rl_act[5])
        else:
            a_clear = 0.08 * float(rl_act[0])
            a_chz = 0.08 * float(rl_act[1])
            a_fz = 14000.0 * float(rl_act[2])
            a_vx = 0.09 * float(rl_act[3])
            a_fx = 12000.0 * float(rl_act[4])
            a_pitch = 0.0
            a_land = 0.05 * float(rl_act[5])

        desired_speed = 0.0
        next_phase = phase
        use_force_mode = False
        arm_tgt = ARM0.copy()
        pitch_dev = meas_pitch - cur_pitch_ref
        peak_pitch_track_err = max(peak_pitch_track_err, abs(float(np.degrees(true_pitch - cur_pitch_ref))))
        lvl_corr = +0.95 * np.clip((FOOT_XY[:, 0] * pitch_dev - FOOT_XY[:, 1] * true_roll) / ARM_LEVER, -0.18, 0.18)
        stance = leg_q_for_chassis_and_ground(cur_chassis_z, cur_wheel_gz, lvl_corr, cur_pitch_ref)

        if phase == -1:
            # One-Click Autonomous Pre-Alignment & Repositioning Staging:
            # Step A1: Lift boom high & retract telescope FIRST so bucket stays strictly clear of ground!
            # Step A2: Fold dipper & slew turret to travel posture ARM0 before rolling wheels.
            # Step B:  If parked too close or misaligned off-axis, autonomously reverse to staging runway.
            arm_tgt = ARM0.copy()
            if float(d.qpos[idx["arm_qpos"][1]]) > -0.78 or float(d.qpos[idx["arm_qpos"][3]]) > 0.15:
                arm_tgt = d.qpos[idx["arm_qpos"]].copy()
                arm_tgt[1] = ARM0[1]  # raise boom first
                arm_tgt[3] = ARM0[3]  # retract telescope first
                arm_tgt[4] = ARM0[4]  # tuck bucket away from ground
            arm_folded = float(np.linalg.norm(d.qpos[idx["arm_qpos"]] - ARM0)) < 0.10
            if not arm_folded:
                desired_speed = 0.0
            else:
                front_x_now = float(centers[:2, 0].mean())
                if has_ev and front_x_now > stage_reverse_target_x:
                    desired_speed = -0.24
                else:
                    desired_speed = 0.0
                    if abs(float(d.qvel[0])) < 0.04:
                        next_phase = 0

        elif phase == 0:
            desired_speed = 0.28
            arm_tgt = ARM0.copy()
            if not has_ev:
                if d.qpos[0] >= spec.goal_x:
                    desired_speed = 0.0
                    next_phase = 7
            else:
                if ev.kind == "obstacle":
                    cur_chassis_z += np.clip(ev.chassis_z_target - cur_chassis_z, -0.08 * DT, 0.08 * DT)
                axle_x_now = float(centers[lift_legs, 0].mean())
                rem_stop = ev.stop_wheel_x - axle_x_now
                if rem_stop < 0.40:
                    desired_speed = float(np.clip(0.65 * rem_stop, 0.0, 0.28))
                if rem_stop <= 0.02:
                    desired_speed = 0.0
                    if abs(d.qvel[0]) < 0.03 and abs(cmd_speed) < 0.02:
                        if ev.axle == 0:
                            anchor_x = float(np.clip(ev.bucket_x, d.qpos[0] + 3.65, d.qpos[0] + 5.55))
                        else:
                            anchor_x = float(np.clip(ev.bucket_x, d.qpos[0] - 4.30, d.qpos[0] - 3.20))
                        x_hold = float(d.qpos[0])
                        next_phase = 1

        elif phase == 1:
            if abs(d.qpos[idx["arm_qpos"][0]] - yaw_tgt) > 0.12:
                arm_tgt = ARM0.copy()
                arm_tgt[0] = yaw_tgt
            else:
                z_hover = ev.bucket_z + 0.30
                arm_tgt, _, _ = solve_bucket_back_ik(
                    m, d, fk, idx, arm_q, np.array([anchor_x, z_hover]), yaw_tgt,
                    use_tele=True, pitch_bias_rad=pitch_bias_rad, iters=22,
                )
                pos_ok = np.linalg.norm(bpos[[0, 2]] - np.array([anchor_x, z_hover])) < 0.07
                align_ok = True if ablation_tip_mode else (back_align_deg(m, d, idx) < 3.5)
                if pos_ok and align_ok and arm_vel < 0.15:
                    z_descend = float(bpos[2])
                    x_hold = float(d.qpos[0])
                    next_phase = 2

        elif phase == 2:
            contact_f = float(c["tip_fz"] + c["back_fz"]) if ablation_tip_mode else float(c["back_fz"])
            if contact_f < 2500.0:
                z_descend = max(ev.bucket_z - 0.06, z_descend - 0.14 * DT)
                arm_tgt, _, _ = solve_bucket_back_ik(
                    m, d, fk, idx, arm_q, np.array([anchor_x, z_descend]), yaw_tgt,
                    use_tele=True, pitch_bias_rad=pitch_bias_rad, iters=16,
                )
                fz_cmd_smooth = 10000.0
                tele_hold = float(d.qpos[idx["arm_qpos"][3]])
            else:
                use_force_mode = not ablation_no_force_ctrl
                if use_force_mode:
                    fz_des = float(np.clip(22000.0 + 0.5 * a_fz, 12000.0, 38000.0))
                    fz_cmd_smooth += np.clip(fz_des - fz_cmd_smooth, -25000.0 * DT, 25000.0 * DT)
                    fx_des = float(np.clip((x_hold - d.qpos[0]) * 45000.0 - d.qvel[0] * 25000.0, -20000.0, 20000.0))
                    arm_ref = d.qpos[idx["arm_qpos"]].copy(); arm_ref[3] = tele_hold
                    arm_tgt = solve_bucket_force_ctrl(
                        m, d, idx, arm_ref, fx_des, fz_cmd_smooth, yaw_tgt,
                        pitch_bias_rad=pitch_bias_rad,
                    )
                else:
                    z_descend = max(ev.bucket_z - 0.22, z_descend - 0.05 * DT)
                    arm_tgt, _, _ = solve_bucket_back_ik(
                        m, d, fk, idx, arm_q, np.array([anchor_x, z_descend]), yaw_tgt,
                        use_tele=True, pitch_bias_rad=pitch_bias_rad, iters=14,
                    )
                if contact_f > 14000.0 and abs(true_pitch - cur_pitch_ref) < np.radians(5.0):
                    dwell += DT
                else:
                    dwell = 0.0
                if dwell >= 0.20:
                    fz_int = 0.0
                    fz_cmd_smooth = max(16000.0, min(35000.0, contact_f))
                    tele_hold = float(d.qpos[idx["arm_qpos"][3]])
                    lift_ready_t = None
                    x_hold = float(d.qpos[0])
                    next_phase = 3

        elif phase == 3:
            axle_x_sup = float(centers[sup_legs, 0].mean())
            denom = bpos[0] - axle_x_sup
            if abs(denom) < 0.5:
                denom = 4.0 if ev.axle == 0 else -4.0
            grav = float(np.clip(ff_weight * (ff_com_x - axle_x_sup) / denom, 18000.0, 98000.0))

            contact_f = float(c["tip_fz"] + c["back_fz"]) if ablation_tip_mode else float(c["back_fz"])
            if lift_ready_t is None and (contact_f >= 0.78 * grav or clock >= 1.6):
                lift_ready_t = clock

            if lift_ready_t is not None:
                z_rate_p3 = 0.16 if ev.clear_z > 0.85 else 0.12
                cur_chassis_z += np.clip((ev.chassis_z_target + a_chz) - cur_chassis_z, -z_rate_p3 * DT, z_rate_p3 * DT)
                cur_pitch_ref += np.clip(ev.pitch_target - cur_pitch_ref, -0.055 * DT, 0.055 * DT)

            blend = min(1.0, clock / 1.2)
            pitch_err = pitch_sign * (meas_pitch - (cur_pitch_ref + a_pitch))
            fz_int = float(np.clip(fz_int + pitch_err * 150000.0 * DT, -22000.0, 32000.0))
            fz_raw = (1.0 - blend) * 20000.0 + blend * (
                grav + fz_int + 280000.0 * pitch_err + 70000.0 * pitch_sign * pitch_rate
                + 40000.0 * (cur_chassis_z - d.qpos[2]) - 22000.0 * d.qvel[2] + a_fz
            )
            fz_des = float(np.clip(fz_raw, 14000.0, 115000.0))
            fz_cmd_smooth += np.clip(fz_des - fz_cmd_smooth, -48000.0 * DT, 48000.0 * DT)
            fx_des = float(np.clip((x_hold - d.qpos[0]) * 55000.0 - d.qvel[0] * 28000.0, -24000.0, 24000.0))

            if not ablation_no_force_ctrl:
                use_force_mode = True
                arm_ref = d.qpos[idx["arm_qpos"]].copy(); arm_ref[3] = tele_hold
                arm_tgt = solve_bucket_force_ctrl(
                    m, d, idx, arm_ref, fx_des, fz_cmd_smooth, yaw_tgt,
                    pitch_bias_rad=pitch_bias_rad,
                )
            else:
                z_descend = np.clip(z_descend - np.clip((fz_des - contact_f) * 1.5e-6, -0.04, 0.04) * DT, ev.bucket_z - 0.35, ev.bucket_z + 0.05)
                arm_tgt, _, _ = solve_bucket_back_ik(m, d, fk, idx, arm_q, np.array([anchor_x, z_descend]), yaw_tgt, use_tele=True, pitch_bias_rad=pitch_bias_rad, iters=12)

            stance = leg_q_for_chassis_and_ground(cur_chassis_z, cur_wheel_gz, lvl_corr, cur_pitch_ref)
            z_tgt_wheel = ev.clear_z + a_clear
            if lift_ready_t is not None:
                dt_lift = clock - lift_ready_t
                wheel_bottoms = centers[lift_legs, 2] - WHEEL_RADIUS
                z_ramp = min(z_tgt_wheel, ev.start_wheel_z + (0.28 if ev.clear_z > 0.85 else 0.22) * dt_lift)
                z_lift_smooth = z_ramp
                err_w = z_ramp - wheel_bottoms
                # Smoothly damped proportional-velocity lift (max 0.20 rad/s, deadband +-1.2 cm -> zero bang-bang!)
                err_db = np.sign(err_w) * np.maximum(0.0, np.abs(err_w) - 0.012)
                dq_step = np.clip(-0.55 * err_db / ARM_LEVER[lift_legs], -0.20, 0.20) * DT
                stance[lift_legs] = np.clip(legs[lift_legs] + dq_step, LEG_LO[lift_legs], LEG_HI[lift_legs])
                cleared = (c["wheel_fz"][lift_legs].max() < 250.0) and (wheel_bottoms.min() >= z_tgt_wheel - 0.035)
                if cleared:
                    dwell += DT
                else:
                    dwell = 0.0
                if dwell >= 0.15:
                    drive_start_x = float(d.qpos[0])
                    tele_hold = float(d.qpos[idx["arm_qpos"][3]])
                    q_lift_hold = legs.copy()
                    a_clear_smooth = float(a_clear)
                    next_phase = 4

        elif phase == 4:
            if abs(ev.pitch_target) > 1e-4 or abs(ev.post_pitch) > 1e-4 or abs(cur_pitch_ref) > 1e-4:
                cur_chassis_z += np.clip((ev.chassis_z_target + a_chz) - cur_chassis_z, -0.10 * DT, 0.10 * DT)
                cur_pitch_ref += np.clip(ev.pitch_target - cur_pitch_ref, -0.055 * DT, 0.055 * DT)
            base_v = 0.17 if ev.axle == 0 else 0.15
            desired_speed = float(np.clip(base_v + a_vx, 0.08, 0.26))
            cur_chassis_z += np.clip((ev.chassis_z_target + a_chz) - cur_chassis_z, -0.10 * DT, 0.10 * DT)

            axle_x_sup = float(centers[sup_legs, 0].mean())
            denom = bpos[0] - axle_x_sup
            if abs(denom) < 0.5:
                denom = 4.0 if ev.axle == 0 else -4.0
            grav = float(np.clip(ff_weight * (ff_com_x - axle_x_sup) / denom, 15000.0, 98000.0))
            pitch_err = pitch_sign * (meas_pitch - (cur_pitch_ref + a_pitch))
            fz_int = float(np.clip(fz_int + pitch_err * 130000.0 * DT, -22000.0, 32000.0))
            fz_des = float(np.clip(
                grav + fz_int + 280000.0 * pitch_err + 70000.0 * pitch_sign * pitch_rate
                + 40000.0 * (cur_chassis_z - d.qpos[2]) - 22000.0 * d.qvel[2] + a_fz,
                14000.0, 115000.0,
            ))
            fz_cmd_smooth += np.clip(fz_des - fz_cmd_smooth, -48000.0 * DT, 48000.0 * DT)

            if ablation_no_slip_sync:
                fx_des = 0.0
            else:
                ref_x = drive_start_x + desired_speed * clock
                fx_des = float(np.clip(
                    (desired_speed - d.qvel[0]) * 30000.0 + (ref_x - d.qpos[0]) * 24000.0 + a_fx,
                    -28000.0, 28000.0,
                ))

            # Smoothly pay out J_TELE during rear-axle crossing when dipper nears extension,
            # or retract J_TELE during front-axle crossing when chassis approaches planted bucket!
            if ev.axle == 1 and d.qpos[idx["arm_qpos"][2]] < 1.25:
                tele_hold = float(min(ARM_HI[3], tele_hold + 0.32 * DT))
            elif ev.axle == 0 and tele_hold > 0.04 and abs(bpos[0] - d.qpos[0]) < 4.5:
                tele_hold = float(max(ARM_LO[3], tele_hold - 0.25 * DT))

            if not ablation_no_force_ctrl:
                use_force_mode = True
                arm_ref = d.qpos[idx["arm_qpos"]].copy(); arm_ref[3] = tele_hold
                arm_tgt = solve_bucket_force_ctrl(
                    m, d, idx, arm_ref, fx_des, fz_cmd_smooth, yaw_tgt,
                    pitch_bias_rad=pitch_bias_rad,
                )
            else:
                contact_f = float(c["tip_fz"] + c["back_fz"]) if ablation_tip_mode else float(c["back_fz"])
                z_descend = np.clip(z_descend - np.clip((fz_des - contact_f) * 1.5e-6, -0.04, 0.04) * DT, ev.bucket_z - 0.35, ev.bucket_z + 0.05)
                arm_tgt, _, _ = solve_bucket_back_ik(m, d, fk, idx, arm_q, np.array([anchor_x, z_descend]), yaw_tgt, use_tele=True, pitch_bias_rad=pitch_bias_rad, iters=12)

            stance = leg_q_for_chassis_and_ground(cur_chassis_z, cur_wheel_gz, lvl_corr, cur_pitch_ref)
            clr_slew = 0.16 if expanded_residual else 0.04
            a_clear_smooth += np.clip(float(a_clear) - a_clear_smooth, -clr_slew * DT, clr_slew * DT)
            z_tgt_wheel = ev.clear_z + a_clear_smooth
            wheel_bottoms = centers[lift_legs, 2] - WHEEL_RADIUS
            err_w = z_tgt_wheel - wheel_bottoms
            # Rock-steady hydraulic lock in mid-air: only gently trim if wheel sags >2.5cm below target or >4.5cm above
            err_db = np.where(err_w > 0.025, err_w - 0.025, np.where(err_w < -0.045, err_w + 0.045, 0.0))
            q_lift_hold[lift_legs] = np.clip(
                q_lift_hold[lift_legs] + np.clip(-0.35 * err_db / ARM_LEVER[lift_legs], -0.06, 0.06) * DT,
                LEG_LO[lift_legs], LEG_HI[lift_legs],
            )
            stance[lift_legs] = q_lift_hold[lift_legs]
            if float(centers[lift_legs, 0].min()) >= ev.cross_wheel_x:
                desired_speed = 0.0
                x_hold = float(d.qpos[0])
                land_start_z = float(wheel_bottoms.min())
                next_phase = 5

        elif phase == 5:
            if abs(ev.pitch_target) > 1e-4 or abs(ev.post_pitch) > 1e-4 or abs(cur_pitch_ref) > 1e-4:
                cur_chassis_z += np.clip(ev.post_chassis_z - cur_chassis_z, -0.12 * DT, 0.12 * DT)
                cur_pitch_ref += np.clip(ev.post_pitch - cur_pitch_ref, -0.055 * DT, 0.055 * DT)
            desired_speed = 0.0
            cur_chassis_z += np.clip(ev.post_chassis_z - cur_chassis_z, -0.10 * DT, 0.10 * DT)
            wheel_bottoms = centers[lift_legs, 2] - WHEEL_RADIUS
            land_rate = float(np.clip(0.15 + a_land, 0.07, 0.25))
            z_land_ref = max(ev.end_wheel_z - 0.03, land_start_z - land_rate * clock)

            axle_x_sup = float(centers[sup_legs, 0].mean())
            denom = bpos[0] - axle_x_sup
            if abs(denom) < 0.5:
                denom = 4.0 if ev.axle == 0 else -4.0
            grav = float(np.clip(ff_weight * (ff_com_x - axle_x_sup) / denom, 15000.0, 98000.0))
            wheels_touching = bool(c["wheel_fz"][lift_legs].min() > 2500.0 or (clock > 4.5 and wheel_bottoms.min() <= ev.end_wheel_z + 0.05))

            if not wheels_touching:
                pitch_err = pitch_sign * (meas_pitch - (cur_pitch_ref + a_pitch))
                fz_des = float(np.clip(
                    grav + 220000.0 * pitch_err + 65000.0 * pitch_sign * pitch_rate
                    + 35000.0 * (cur_chassis_z - d.qpos[2]) - 22000.0 * d.qvel[2] + 0.5 * a_fz,
                    12000.0, 105000.0,
                ))
            else:
                # Smoothly bleed bucket vertical load down to near-zero BEFORE retracting arm (prevents Phase 6 tilt jerk!)
                fz_des = max(1000.0, fz_cmd_smooth - 36000.0 * DT)

            fz_cmd_smooth += np.clip(fz_des - fz_cmd_smooth, -40000.0 * DT, 40000.0 * DT)
            fx_des = float(np.clip((x_hold - d.qpos[0]) * 40000.0 - d.qvel[0] * 25000.0, -18000.0, 18000.0))

            if not ablation_no_force_ctrl:
                use_force_mode = True
                arm_ref = d.qpos[idx["arm_qpos"]].copy(); arm_ref[3] = tele_hold
                arm_tgt = solve_bucket_force_ctrl(
                    m, d, idx, arm_ref, fx_des, fz_cmd_smooth, yaw_tgt,
                    pitch_bias_rad=pitch_bias_rad,
                )
            else:
                z_descend = min(ev.bucket_z + 0.15, z_descend + (0.06 * DT if wheels_touching else 0.0))
                arm_tgt, _, _ = solve_bucket_back_ik(m, d, fk, idx, arm_q, np.array([anchor_x, z_descend]), yaw_tgt, use_tele=True, pitch_bias_rad=pitch_bias_rad, iters=12)

            cur_wheel_gz_tmp = cur_wheel_gz.copy()
            cur_wheel_gz_tmp[lift_legs] = ev.end_wheel_z
            stance = leg_q_for_chassis_and_ground(cur_chassis_z, cur_wheel_gz_tmp, lvl_corr)
            if not wheels_touching:
                err_w = z_land_ref - wheel_bottoms
                err_db = np.sign(err_w) * np.maximum(0.0, np.abs(err_w) - 0.012)
                dq_step = np.clip(-0.55 * err_db / ARM_LEVER[lift_legs], -0.18, 0.18) * DT
                stance[lift_legs] = np.clip(legs[lift_legs] + dq_step, LEG_LO[lift_legs], LEG_HI[lift_legs])

            contact_f = float(c["tip_fz"] + c["back_fz"]) if ablation_tip_mode else float(c["back_fz"])
            unloaded = (contact_f < 14000.0) or (clock > 6.5 and wheels_touching)
            landed_ok = (c["wheel_fz"][lift_legs].min() > 5000.0) and (c["wheel_fz"][sup_legs].min() > 5000.0) and abs(d.qvel[2]) < 0.08 and unloaded
            if landed_ok:
                dwell += DT
            else:
                dwell = 0.0
            if dwell >= 0.25:
                cur_wheel_gz[lift_legs] = ev.end_wheel_z
                cur_chassis_z = ev.post_chassis_z
                retract_start_arm = d.qpos[idx["arm_qpos"]].copy()
                arm_q = retract_start_arm.copy()
                arm_vel_cmd = np.zeros(5, dtype=np.float64)
                next_phase = 6

        elif phase == 6:
            if abs(ev.pitch_target) > 1e-4 or abs(ev.post_pitch) > 1e-4 or abs(cur_pitch_ref) > 1e-4:
                cur_chassis_z += np.clip(ev.post_chassis_z - cur_chassis_z, -0.10 * DT, 0.10 * DT)
                cur_pitch_ref += np.clip(ev.post_pitch - cur_pitch_ref, -0.055 * DT, 0.055 * DT)
            desired_speed = 0.0
            contact_f = float(c["tip_fz"] + c["back_fz"]) if ablation_tip_mode else float(c["back_fz"])
            if clock < 0.8 or contact_f > 500.0:
                arm_tgt = retract_start_arm.copy()
                arm_tgt[1] = max(ARM_LO[1], retract_start_arm[1] - 0.35 * clock)
                arm_tgt[3] = max(ARM_LO[3], retract_start_arm[3] - 0.40 * clock)
            else:
                arm_tgt = ARM0.copy()
                # Fold boom, dipper, and telescope compactly close to cab BEFORE slewing turret back!
                folded = (
                    abs(d.qpos[idx["arm_qpos"][1]] - ARM0[1]) < 0.18
                    and abs(d.qpos[idx["arm_qpos"][2]] - ARM0[2]) < 0.22
                    and d.qpos[idx["arm_qpos"][3]] < 0.15
                )
                if not folded:
                    arm_tgt[0] = retract_start_arm[0]
                if folded and abs(d.qpos[idx["arm_qpos"][0]] - ARM0[0]) < 0.035 and abs(d.qvel[idx["arm_dof"][0]]) < 0.08:
                    ev_idx += 1
                    next_phase = 0

        elif phase == 7:
            desired_speed = 0.0
            arm_tgt = ARM0.copy()
            if c["wheel_fz"].min() > 5000.0 and c["back_fz"] < 500.0 and np.linalg.norm(d.qvel[:6]) < 0.06:
                dwell += DT
            else:
                dwell = 0.0
            if dwell >= 0.5:
                done = True
                reason = "parked"
                break

        if use_force_mode:
            # Smooth force-mode slew with low-pass damping -> eliminates high-freq hydraulic chatter
            arm_ctrl = arm_ctrl_prev + np.clip(arm_tgt - arm_ctrl_prev, -arm_rate_force * DT, arm_rate_force * DT)
            arm_q = d.qpos[idx["arm_qpos"]].copy()
            arm_vel_cmd = np.zeros(5, dtype=np.float64)
        else:
            # 2nd-order acceleration-limited S-curve proportional hydraulic valve filter:
            # eliminates step-velocity recoil whip (192 deg/s^2 -> < 25 deg/s^2) on starts, stops & folds!
            v_des_arm = np.clip(2.0 * (arm_tgt - arm_q), -arm_rate_free, arm_rate_free)
            arm_vel_cmd = arm_vel_cmd + np.clip(v_des_arm - arm_vel_cmd, -arm_acc_max * DT, arm_acc_max * DT)
            arm_q = np.clip(arm_q + arm_vel_cmd * DT, ARM_LO, ARM_HI)
            arm_ctrl_raw = gravity_comp_arm(m, d, idx, arm_q)
            # Smoothly blend out any residual force-mode offset when transitioning Phase 5 -> 6
            arm_ctrl = arm_ctrl_prev + np.clip(arm_ctrl_raw - arm_ctrl_prev, -arm_rate_free * DT, arm_rate_free * DT)
        arm_ctrl_prev = arm_ctrl.copy()

        leg_rate = 0.26 if phase in (3, 4, 5) else 0.18
        legs = np.clip(legs + np.clip(stance - legs, -leg_rate * DT, leg_rate * DT), LEG_LO, LEG_HI)
        cmd_speed = cmd_speed + np.clip(desired_speed - cmd_speed, -0.35 * DT, 0.22 * DT)

        heading = float(np.arctan2(r[3], r[0]))
        # Lock all 4 wheels straight (0 deg) during all bucket-assisted phases (1..6) and stops.
        # During 4-wheel transit (phase 0), apply gentle deadbanded front-only Ackermann trim (<= 3 deg)
        # while keeping rear wheels locked straight — eliminates all useless left-right wheel wobble.
        steer_tgt = np.zeros(4, dtype=np.float64)
        if abs(cmd_speed) >= 0.08 and phase in (-1, 0):
            y_err = float(d.qpos[1])
            y_db = float(np.sign(y_err) * max(0.0, abs(y_err) - 0.05))
            h_db = float(np.sign(heading) * max(0.0, abs(heading) - 0.025))
            # During normal straight start (|y|<0.15, |yaw|<3deg), keep max steer <= 3 deg (0.052 rad);
            # if recovering from an arbitrary off-axis start, allow smooth up to 10 deg (0.175 rad) Ackermann alignment!
            s_lim = 0.175 if (abs(y_err) > 0.15 or abs(heading) > 0.055 or phase == -1) else 0.052
            if cmd_speed > 0:
                steer_tgt[:2] = float(np.clip(-0.32 * y_db - 0.75 * h_db, -s_lim, s_lim))
            else:
                # Reverse steering: steer front to swing nose toward yaw=0 while backing straight
                steer_tgt[:2] = float(np.clip(+0.25 * y_db + 0.70 * h_db, -s_lim, s_lim))
        steer_cmd = steer_cmd + np.clip(steer_tgt - steer_cmd, -0.14 * DT, 0.14 * DT)
        wheel_vel_cmd = (cmd_speed * np.cos(steer_cmd)) / WHEEL_RADIUS

        ctrl_now = np.zeros(m.nu, dtype=np.float64)
        ctrl_now[:8:2] = legs
        ctrl_now[8:12] = steer_cmd
        ctrl_now[1:8:2] = wheel_vel_cmd
        ctrl_now[16:21] = arm_ctrl

        _ctrl_prev_tick = d.ctrl.copy()
        ctrl_queue.append(ctrl_now)
        d.ctrl[:] = ctrl_queue[0]
        if abs(cmd_speed) < 1e-4:
            if brake_ref is None:
                brake_ref = d.qpos[idx["wheel_qpos"]].copy()
            brake_wheels(d, idx["wheel_qpos"], brake_ref)
            if has_ev and phase in (3, 4):
                for wl in lift_legs:
                    d.ctrl[1 + 2 * wl] = 0.0
        else:
            brake_ref = None
            if has_ev and phase == 4:
                for wl in lift_legs:
                    d.ctrl[1 + 2 * wl] = 0.0

        tick_az_max = 0.0
        tick_tilt_max = 0.0
        tick_work = 0.0
        _ctrl_start = _ctrl_prev_tick
        _ctrl_end = ctrl_queue[0].copy()
        # Preserve wheel braking/zero-vel overrides computed right above
        _ctrl_end[1:8:2] = d.ctrl[1:8:2]
        for _sub_i in range(10):
            _a = (_sub_i + 1) * 0.1
            d.ctrl[:8:2] = _ctrl_start[:8:2] + _a * (_ctrl_end[:8:2] - _ctrl_start[:8:2])
            d.ctrl[16:21] = _ctrl_start[16:21] + _a * (_ctrl_end[16:21] - _ctrl_start[16:21])
            mj.mj_step(m, d)
            substeps += 1
            vz = float(d.qvel[2])
            az_signed = (vz - last_vz) / m.opt.timestep
            az = abs(az_signed)
            jerk_z = (az_signed - last_az_signed) / m.opt.timestep
            jerk_sq_sum += jerk_z * jerk_z
            last_az_signed = az_signed
            last_vz = vz
            peak_vz = max(peak_vz, abs(vz))
            peak_az = max(peak_az, az)
            sh_v = abs(float(np.degrees(d.qvel[idx["arm_dof"][4]])))
            if sh_v > shovel_vel_max_deg_s:
                shovel_vel_max_deg_s = sh_v
            act_lim_s = np.maximum(np.abs(m.actuator_forcerange[:, 1]), 1.0)
            tu_max_s = float(np.max(np.abs(d.actuator_force) / act_lim_s)) * 100.0
            if tu_max_s > max_tau_util_pct:
                max_tau_util_pct = tu_max_s
            w_z_now = d.sensordata[4:16].reshape(4, 3)[:, 2]
            w_vz_now = (w_z_now - lift_w_z_prev) / m.opt.timestep
            w_az_now = (w_vz_now - lift_w_vz_prev) / m.opt.timestep
            if has_ev and phase == 4 and clock > 0.30:
                lift_w_az_sq_sum += float(np.mean(w_az_now[lift_legs] ** 2))
                lift_w_az_cnt += 1
            lift_w_z_prev = w_z_now.copy()
            lift_w_vz_prev = w_vz_now.copy()
            tick_az_max = max(tick_az_max, az)

            tilt = float(np.degrees(np.arccos(np.clip(d.xmat[idx["base_body"], 8], -1.0, 1.0))))
            peak_tilt = max(peak_tilt, tilt)
            tick_tilt_max = max(tick_tilt_max, tilt)
            tilt_sq_sum += tilt * tilt

            w_sub = float(np.maximum(0.0, d.actuator_force * d.actuator_velocity).sum() * m.opt.timestep / 1000.0)
            work_kJ += w_sub
            tick_work += w_sub

            cs = audit_bucket_contacts(m, d, idx)
            if cs["obs_body_fz"] > 100.0 or cs["obs_wheel_fz"].max() > 100.0:
                obs_collision_ticks += 1
            if cs["other_body_fz"] > 100.0:
                other_body_ticks += 1

            any_bf = cs["back_fz"] + cs["tip_fz"] + cs["wrist_fz"] + cs["cheek_fz"]
            if any_bf > 2000.0:
                bucket_any_ticks += 1
                if cs["back_fz"] > 2000.0 and cs["tip_fz"] < 50.0 and cs["wrist_fz"] < 50.0:
                    back_contact_ticks += 1
                al = back_align_deg(m, d, idx)
                align_sq_sum += al * al
                align_cnt += 1
                align_max = max(align_max, al)
                max_y_spread = max(max_y_spread, cs["back_y_spread"])
            tip_violation_max_N = max(tip_violation_max_N, cs["tip_fz"])
            wrist_violation_max_N = max(wrist_violation_max_N, cs["wrist_fz"])

            wfz = cs["wheel_fz"]
            # Unintended Wheel-Leg Unloading Rate (UWUR) & Lateral Load Imbalance (LBI)
            if phase in (-1, 0, 1, 6, 7) and cs["back_fz"] < 1500.0:
                uwur_4w_total += 1
                n_ld = int((wfz > 2000.0).sum())
                if n_ld < 4:
                    uwur_4w_ticks += 1
                    if n_ld == 3:
                        single_float_ticks += 1
                else:
                    lbi_f = abs(float(wfz[0] - wfz[1])) / max(1.0, float(wfz[0] + wfz[1]))
                    lbi_r = abs(float(wfz[2] - wfz[3])) / max(1.0, float(wfz[2] + wfz[3]))
                    lbi_sum += 0.5 * (lbi_f + lbi_r)
                    lbi_cnt += 1
            if has_ev and phase in (3, 4):
                min_sup_wheel_fz = min(min_sup_wheel_fz, float(wfz[sup_legs].min()))
                if cs["back_fz"] > 2000.0:
                    uwur_sup_total += 1
                    if float(wfz[sup_legs].min()) < 2000.0:
                        uwur_sup_ticks += 1
                    else:
                        lbi_s = abs(float(wfz[sup_legs[0]] - wfz[sup_legs[1]])) / max(1.0, float(wfz[sup_legs[0]] + wfz[sup_legs[1]]))
                        lbi_sum += lbi_s
                        lbi_cnt += 1
                if cs["back_fz"] > 2000.0:
                    poly = np.vstack([cs["wheel_xy"][sup_legs], cs["back_xy"]])
                    min_margin = min(min_margin, support_polygon_margin(poly, d.sensordata[16:18]))
            if has_ev and phase == 4:
                v_wheel_cmd = float(np.mean(d.ctrl[1 + 2 * np.array(sup_legs)]) * WHEEL_RADIUS)
                slip_err = v_wheel_cmd - float(d.qvel[0])
                slip_sq_sum += slip_err * slip_err
                slip_cnt += 1
            st_deg = np.degrees(d.qpos[steer_qpos_idx])
            st_abs = float(np.max(np.abs(st_deg)))
            if st_abs > steer_max_deg:
                steer_max_deg = st_abs
            steer_sq_sum += float(np.mean(st_deg * st_deg))
            if trace_rows is not None and (substeps % trace_stride == 0):
                rmat_s = d.xmat[idx["base_body"]].reshape(3, 3)
                tilt_s = float(np.degrees(np.arccos(np.clip(rmat_s[2, 2], -1.0, 1.0))))
                bdir_s = d.xmat[idx["shovel_body"]].reshape(3, 3) @ np.array([np.cos(np.radians(54.0)), 0.0, np.sin(np.radians(54.0))])
                align_s = float(np.degrees(np.arccos(np.clip(float(np.dot(bdir_s, np.array([0.0, 0.0, -1.0]))), -1.0, 1.0))))
                act_lim = np.maximum(np.abs(m.actuator_forcerange[:, 1]), 1.0)
                tau_util = np.abs(d.actuator_force) / act_lim
                trace_rows.append(dict(
                    t=substeps * m.opt.timestep,
                    phase=phase,
                    ev_idx=ev_idx,
                    qpos=d.qpos.copy(),
                    x=float(d.qpos[0]),
                    y=float(d.qpos[1]),
                    z=float(d.qpos[2]),
                    tilt_deg=tilt_s,
                    az=float(az),
                    back_fz=float(cs["back_fz"]),
                    tip_fz=float(cs["tip_fz"]),
                    wheel_fz=cs["wheel_fz"].copy(),
                    align_deg=align_s,
                    y_spread=float(cs["back_y_spread"]),
                    steer_max_deg=st_abs,
                    tau_util=tau_util.copy(),
                ))

        if rl_rew_list:
            dx_prog = float(d.qpos[0]) - step_last_x
            if expanded_residual:
                rew = (
                    2.2 * dx_prog
                    - 0.075 * tick_tilt_max
                    - 0.120 * max(0.0, tick_az_max - 0.8)
                    - 0.002 * tick_work
                    - 0.005
                )
                if not ablation_tip_mode and tip_violation_max_N > 100.0:
                    rew -= 0.30
                if has_ev and phase == 3:
                    # Reward cleanly unloading lifted axle off the true terrain
                    if float(c["wheel_fz"][lift_legs].max()) < 250.0:
                        rew += 0.06
                if has_ev and phase in (3, 4):
                    wheel_b = d.sensordata[4:16].reshape(4, 3)[lift_legs, 2] - WHEEL_RADIUS
                    # Use TRUE physical terrain height in training reward (never biased ev.clear_z!)
                    true_max_z = float(np.max(terrain_surface_z(spec, np.linspace(float(d.qpos[0]) - 1.5, float(d.qpos[0]) + 3.5, 25))))
                    true_clr = true_max_z + 0.12
                    if float(wheel_b.min()) < true_clr - 0.02:
                        rew -= 0.18 * (true_clr - float(wheel_b.min()))
                    elif float(wheel_b.min()) > true_clr + 0.24:
                        rew -= 0.04 * (float(wheel_b.min()) - (true_clr + 0.24))
                    if float(c["wheel_fz"][sup_legs].min()) < 3000.0:
                        rew -= 0.20
                if obs_collision_ticks > 0:
                    rew -= 0.60
                if other_body_ticks > 0:
                    rew -= 0.40
                if next_phase == 4 and phase == 3:
                    rew += 2.5
                if next_phase == 6 and phase == 5:
                    rew += 4.5
            else:
                rew = (
                    1.8 * dx_prog
                    - 0.045 * tick_tilt_max
                    - 0.110 * max(0.0, tick_az_max - 0.8)
                    - 0.002 * tick_work
                    - 0.004
                )
                if not ablation_tip_mode and tip_violation_max_N > 100.0:
                    rew -= 0.25
                if has_ev and phase in (3, 4):
                    wheel_b = d.sensordata[4:16].reshape(4, 3)[lift_legs, 2] - WHEEL_RADIUS
                    rew -= 0.06 * abs(float(wheel_b.min()) - ev.clear_z)
                if next_phase == 6 and phase == 5:
                    rew += 3.0
            rl_rew_list[-1] += rew
        step_last_x = float(d.qpos[0])

        if peak_tilt > 16.0:
            reason = f"tilt_exceeded_{peak_tilt:.1f}deg"
            break
        if obs_collision_ticks > 20:
            reason = "obstacle_collision"
            break
        if other_body_ticks > 30:
            reason = "chassis_ground_contact"
            break
        if clock > 42.0 and phase in (1, 2, 3, 5, 6):
            reason = f"phase_{phase}_timeout"
            break
        if clock > 55.0 and phase in (0, 4):
            reason = f"phase_{phase}_timeout"
            break

        if next_phase != phase:
            if debug_print:
                print(f"  [{spec.task} ev={ev_idx}] t={substeps*0.005:5.1f}s p{phase}->p{next_phase} x={d.qpos[0]:.2f} z={d.qpos[2]:.2f} pitch={np.degrees(true_pitch):+.1f}deg wb={(centers[lift_legs,2]-WHEEL_RADIUS).min():.2f} bfz={c['back_fz']/1000:.1f}kN bpos=({bpos[0]:.2f},{bpos[2]:.2f})")
            phase = next_phase
            clock = 0.0
            dwell = 0.0

    tip_ok = True if ablation_tip_mode else (tip_violation_max_N < 500.0)
    wrist_ok = wrist_violation_max_N < 500.0
    ok = bool(done and obs_collision_ticks == 0 and other_body_ticks == 0 and peak_tilt < 12.0 and tip_ok and wrist_ok)
    if done and not ok:
        if obs_collision_ticks > 0:
            reason = f"parked_with_obs_collision({obs_collision_ticks})"
        elif other_body_ticks > 0:
            reason = f"parked_with_body_contact({other_body_ticks})"
        elif not tip_ok:
            reason = f"parked_with_tip_contact({tip_violation_max_N:.0f}N)"
        elif not wrist_ok:
            reason = f"parked_with_wrist_contact({wrist_violation_max_N:.0f}N)"
        elif peak_tilt >= 12.0:
            reason = f"parked_with_high_tilt({peak_tilt:.1f}deg)"

    if rl_rew_list:
        if expanded_residual:
            rl_rew_list[-1] += 32.0 if ok else (-24.0 if not done else -12.0)
        else:
            rl_rew_list[-1] += 10.0 if ok else (-6.0 if not done else -2.0)

    tilt_rms = float(np.sqrt(tilt_sq_sum / max(1, substeps)))
    align_rms = float(np.sqrt(align_sq_sum / max(1, align_cnt)))
    slip_rms = float(np.sqrt(slip_sq_sum / max(1, slip_cnt)))
    back_ratio = float(back_contact_ticks / max(1, bucket_any_ticks)) if bucket_any_ticks > 0 else 1.0

    result = dict(
        ok=ok,
        done=done,
        reason=reason,
        task=spec.task,
        mode=planned_mode,
        width=spec.width,
        height=spec.height,
        shape=spec.shape,
        seed=spec.seed,
        seconds=round(substeps * m.opt.timestep, 2),
        work_kJ=round(work_kJ, 2),
        peak_tilt=round(peak_tilt, 3),
        peak_pitch_track_err=round(peak_pitch_track_err, 3),
        tilt_rms=round(tilt_rms, 3),
        peak_az=round(peak_az, 3),
        peak_vz=round(peak_vz, 3),
        min_margin_cm=round(float(min_margin * 100.0), 2) if np.isfinite(min_margin) else None,
        min_sup_wheel_kN=round(float(min_sup_wheel_fz / 1000.0), 2) if np.isfinite(min_sup_wheel_fz) else None,
        uwur_4w_pct=round(100.0 * uwur_4w_ticks / max(1, uwur_4w_total), 3),
        uwur_sup_pct=round(100.0 * uwur_sup_ticks / max(1, uwur_sup_total), 3),
        uwur_total_pct=round(100.0 * (uwur_4w_ticks + uwur_sup_ticks) / max(1, uwur_4w_total + uwur_sup_total), 3),
        single_float_pct=round(100.0 * single_float_ticks / max(1, uwur_4w_total), 3),
        lbi_pct=round(100.0 * lbi_sum / max(1, lbi_cnt), 2),
        back_contact_ratio=round(back_ratio, 4),
        tip_max_N=round(tip_violation_max_N, 1),
        wrist_max_N=round(wrist_violation_max_N, 1),
        align_rms_deg=round(align_rms, 2),
        align_max_deg=round(align_max, 2),
        max_y_spread_m=round(max_y_spread, 3),
        obs_collision_ticks=obs_collision_ticks,
        other_body_ticks=other_body_ticks,
        slip_rms=round(slip_rms, 4),
        steer_max_deg=round(steer_max_deg, 2),
        steer_rms_deg=round(float(np.sqrt(steer_sq_sum / max(1, substeps))), 2),
        jerk_z_rms=round(float(np.sqrt(jerk_sq_sum / max(1, substeps))), 2),
        lifted_wheel_az_rms=round(float(np.sqrt(lift_w_az_sq_sum / max(1, lift_w_az_cnt))), 3),
        cot=round(float((work_kJ * 1000.0) / max(1.0, idx["total_weight"] * max(0.5, float(d.qpos[0])))), 4),
        max_tau_util_pct=round(max_tau_util_pct, 1),
        shovel_vel_max_deg_s=round(shovel_vel_max_deg_s, 1),
        decisions=policy_calls,
        policy_ms=round(1000.0 * policy_time_s / max(1, policy_calls), 4),
        wall_s=round(time.perf_counter() - t_wall0, 2),
    )
    if trace_rows is not None:
        result["trace"] = trace_rows
    if policy is not None:
        result["traj"] = (
            np.asarray(rl_obs_list, dtype=np.float32).reshape(-1, OBS_DIM),
            np.asarray(rl_act_list, dtype=np.float32).reshape(-1, ACT_DIM),
            np.asarray(rl_rew_list, dtype=np.float32),
        )
    return result


if __name__ == "__main__":
    test_specs = [
        ScenarioSpec(task="gap", width=0.65, height=0.75, bank_rise=0.05, station=7.0, goal_x=12.0, seed=1),
        ScenarioSpec(task="step_up", height=0.55, station=6.2, goal_x=11.0, seed=2),
        ScenarioSpec(task="step_down", height=0.55, station=6.2, goal_x=11.0, seed=3),
        ScenarioSpec(task="obstacle", width=0.55, height=0.42, shape="wall", station=7.0, goal_x=12.0, seed=4),
        ScenarioSpec(task="obstacle", width=0.45, height=0.45, shape="cylinder", station=7.0, goal_x=12.0, seed=5),
        ScenarioSpec(task="obstacle", width=2.00, height=0.48, shape="wall", station=7.0, goal_x=13.5, seed=6),
    ]
    for sp in test_specs:
        r = run_episode(sp, debug_print=False)
        print(
            f"[{r['task']:9s}/{r['shape']:8s} w={r['width']:.2f} h={r['height']:.2f}] "
            f"ok={str(r['ok']):5s} why={r['reason']:26s} t={r['seconds']:5.1f}s "
            f"tilt={r['peak_tilt']:4.2f}deg az={r['peak_az']:4.2f}m/s2 "
            f"back={r['back_contact_ratio']*100:5.1f}% tip={r['tip_max_N']:5.0f}N "
            f"align={r['align_rms_deg']:4.2f}deg y={r['max_y_spread_m']:.2f}m work={r['work_kJ']:5.1f}kJ"
        )

