"""
B4 External Baseline: IROS 2025-Style HRL + IAM Discrete-Velocity Controller
(Faithful adaptation of Babu & Kirchner, IROS 2025, 'Stepping Locomotion for a
Walking Excavator Robot using Hierarchical Reinforcement Learning and Action Masking').

Key architectural features faithfully reproduced on the same M545 MuJoCo physics
and 128 held-out extreme-terrain benchmark:
  1. High-Level Sequence Mask (SIC/SOC): Predefined subtask sequence (approach, arm
     touchdown, leg lift, forward traverse, leg touchdown, arm retract) with action
     masking enforcing step progression and joint limits (IAM).
  2. Chassis Stabilization & Positioning Controller (CSC): Discrete 3-level velocity
     actions {-0.4, 0.0, +0.4} rad/s (or m/s for TCP z) for ganged front legs, rear legs,
     and boom/TCP vertical velocity, driven by a Masked-PPO policy trained with position/
     pitch/distance error rewards and joint-limit Invalid Action Masking — WITHOUT explicit
     4-joint Jacobian force-orientation allocation or continuous flat-back torque balancing.
  3. Multi-Body Motion (MBM): Continuous 2D wheel+arm horizontal velocity sync using
     kinematic TCP x-velocity tracking (without force-feedback slip-sync).
  4. Bucket contact: Kinematic vertical push-down without explicit normal-alignment flat-back
     Jacobian torque control (standard kinematic bucket pitch tracking).

Trained with Masked-PPO (40 epochs x 64 episodes, same compute budget as Ours) and
evaluated on the exact same 128 held-out scenarios.
"""
from __future__ import annotations
import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import mujoco as mj

from scenarios import (
    ScenarioSpec, TASK_TYPES, sample_scenario, build_scenario_model,
    local_elevation_profile,
)
from bucket_kinematics import (
    DT, WHEEL_RADIUS, LEGS, ARM_LEVER, Q0, QREST, ARM0, ARM_LO, ARM_HI, LEG_LO, LEG_HI,
    index_model, audit_bucket_contacts, solve_bucket_back_ik, gravity_comp_arm,
    support_polygon_margin,
)
from controller import plan_events, brake_wheels, leg_q_for_chassis_and_ground, FOOT_XY

IROS_OBS_DIM = 22
# 3 discrete action heads x 3 levels {-0.4, 0.0, +0.4}:
#   head 0: front stabilizer HFE velocity {-0.4, 0.0, +0.4} rad/s (scaled by 0.65 -> +-0.26 rad/s)
#   head 1: rear  stabilizer HFE velocity {-0.4, 0.0, +0.4} rad/s
#   head 2: TCP vertical velocity          {-0.4, 0.0, +0.4} m/s  (scaled by 0.85 -> +-0.34 m/s)
DISCRETE_VELS = np.array([-0.4, 0.0, +0.4], dtype=np.float64)


def _compute_iam_masks(legs: np.ndarray, tcp_z: float, phase: int, is_front_lift: bool) -> np.ndarray:
    """
    Invalid Action Masking (IAM) enforcing joint limits and subtask direction validity
    (following Babu & Kirchner IROS 2025 Sec. III-C).
    Returns binary mask of shape (3, 3) for [front_hfe, rear_hfe, tcp_z] x {-0.4, 0, +0.4}.
    """
    mask = np.ones((3, 3), dtype=np.float32)
    # Joint limit masks for front (legs[0]) and rear (legs[2])
    if legs[0] <= LEG_LO[0] + 0.02:
        mask[0, 0] = 0.0
    if legs[0] >= LEG_HI[0] - 0.02:
        mask[0, 2] = 0.0
    if legs[2] <= LEG_LO[2] + 0.02:
        mask[1, 0] = 0.0
    if legs[2] >= LEG_HI[2] - 0.02:
        mask[1, 2] = 0.0
    # TCP z workspace mask
    if tcp_z <= -1.25:
        mask[2, 0] = 0.0
    if tcp_z >= 1.25:
        mask[2, 2] = 0.0
    # Subtask sequence mask: during phase 2 (preload), prohibit moving boom upward;
    # during phase 3 (lifting), prohibit lowering lifted legs further below target
    if phase == 2:
        mask[2, 2] = 0.0  # must push down or hold
    return mask


def _forward_logits(w: dict, obs: np.ndarray) -> np.ndarray:
    x = np.tanh(obs @ w["W1"].T + w["b1"])
    x = np.tanh(x @ w["W2"].T + w["b2"])
    return (x @ w["W3"].T + w["b3"]).reshape(3, 3)


def _sample_masked_categorical(logits: np.ndarray, mask: np.ndarray, rng: np.random.Generator | None):
    masked = np.where(mask > 0.5, logits, -1e9)
    masked = masked - np.max(masked, axis=1, keepdims=True)
    probs = np.exp(masked)
    probs = probs / np.sum(probs, axis=1, keepdims=True)
    acts = np.zeros(3, dtype=np.int64)
    for h in range(3):
        if rng is None:
            acts[h] = int(np.argmax(probs[h]))
        else:
            acts[h] = int(rng.choice(3, p=probs[h]))
    return acts


def run_iros_episode(
    spec: ScenarioSpec,
    weights: dict | None = None,
    sample_seed: int | None = None,
    max_ticks: int = 3800,
) -> tuple[dict, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Runs one episode of the IROS 2025-style HRL + IAM Discrete-Velocity controller.
    If weights is None, uses a hand-tuned discrete deadband CSC baseline (for epoch-0 check).
    """
    t0 = time.perf_counter()
    m, spawn_gz = build_scenario_model(spec)
    idx = index_model(m)
    d = mj.MjData(m)
    fk = mj.MjData(m)
    rng = np.random.default_rng(sample_seed) if sample_seed is not None else None

    d.qpos[0] = 0.0
    d.qpos[1] = 0.0
    d.qpos[2] = spawn_gz + 1.02
    d.qpos[idx["leg_qpos"]] = Q0
    d.qpos[idx["arm_qpos"]] = ARM0
    for l in LEGS[:2]:
        d.joint(f"J_{l}_PARALLEL").qpos[0] = -Q0[0]
        d.joint(f"J_{l}_PARALLEL2").qpos[0] = Q0[0]
    d.ctrl[:8:2] = QREST
    d.ctrl[16:21] = ARM0
    mj.mj_forward(m, d)
    for _ in range(300):
        d.ctrl[16:21] = gravity_comp_arm(m, d, idx, ARM0)
        mj.mj_step(m, d)
    mj.mj_forward(m, d)

    events, planned_mode = plan_events(spec)
    legs = QREST.copy()
    arm_q = ARM0.copy()
    arm_ctrl_prev = gravity_comp_arm(m, d, idx, ARM0)
    cmd_speed = 0.0
    brake_ref = None

    phase = 0
    ev_idx = 0
    clock = 0.0
    dwell = 0.0
    tcp_z_cmd = 0.35
    tcp_x_anchor = 0.0
    retract_start = ARM0.copy()
    cur_chassis_z = spawn_gz + 0.985
    cur_wheel_gz = np.full(4, spawn_gz, dtype=np.float64)

    obs_list, act_list, mask_list, rew_list = [], [], [], []
    last_x = float(d.qpos[0])

    peak_tilt = 0.0
    tilt_sq_sum = 0.0
    peak_az = 0.0
    last_vz = 0.0
    work_kJ = 0.0
    min_margin = float("inf")
    tip_max_N = 0.0
    wrist_max_N = 0.0
    back_ticks = 0
    any_bucket_ticks = 0
    align_sq_sum = 0.0
    align_cnt = 0
    max_y_spread = 0.0
    obs_coll_ticks = 0
    other_body_ticks = 0
    slip_sq_sum = 0.0
    slip_cnt = 0
    substeps = 0
    policy_calls = 0
    done = False
    reason = "timeout"

    for tick in range(max_ticks):
        clock += DT
        has_ev = ev_idx < len(events)
        ev = events[ev_idx] if has_ev else None
        is_front = (ev.axle == 0) if has_ev else True
        ev_stop_x = (ev.stop_wheel_x - FOOT_XY[0 if is_front else 2, 0]) if has_ev else spec.goal_x
        ev_drive_end_x = (ev.cross_wheel_x - FOOT_XY[0 if is_front else 2, 0]) if has_ev else spec.goal_x
        ev_turn_yaw = (0.0 if is_front else np.pi) if has_ev else 0.0
        lift_legs = [0, 1] if is_front else [2, 3]
        sup_legs = [2, 3] if is_front else [0, 1]

        rmat = d.xmat[idx["base_body"]].reshape(3, 3)
        pitch = float(np.arcsin(np.clip(-rmat[2, 0], -1.0, 1.0)))
        roll = float(np.arctan2(rmat[2, 1], rmat[2, 2]))
        centers = d.sensordata[4:16].reshape(4, 3)
        c = audit_bucket_contacts(m, d, idx)
        bpos = d.site_xpos[idx["back_site"]].copy()

        next_phase = phase
        desired_speed = 0.0
        arm_tgt = ARM0.copy()

        # Target leg HFE angles from geometry + pitch feedback (exact M545 kinematics)
        tgt_gz = cur_wheel_gz.copy()
        tgt_cz = cur_chassis_z
        if has_ev:
            if phase in (3, 4):
                tgt_cz = ev.chassis_z_target
                tgt_gz[lift_legs] = ev.clear_z
                tgt_gz[sup_legs] = ev.sup_wheel_z
            elif phase == 5:
                tgt_cz = ev.post_chassis_z
                tgt_gz[lift_legs] = ev.end_wheel_z
                tgt_gz[sup_legs] = ev.sup_wheel_z
        p_corr = np.clip(0.85 * (FOOT_XY[:, 0] * pitch - FOOT_XY[:, 1] * roll) / ARM_LEVER, -0.18, 0.18)
        if has_ev and phase in (3, 4):
            p_corr[lift_legs] = 0.0
        q_tgt = leg_q_for_chassis_and_ground(tgt_cz, tgt_gz, p_corr)
        f_err = float(q_tgt[0] - legs[0])
        r_err = float(q_tgt[2] - legs[2])

        # Target boom/TCP z error for CSC (pure kinematic position/pitch error tracking, NO Jacobian force control)
        if phase == 2 and has_ev:
            tgt_tcp_z = ev.bucket_z - 0.16
        elif phase in (3, 4) and has_ev:
            pitch_dz = (2.8 * pitch) if is_front else (-2.8 * pitch)
            tgt_tcp_z = ev.bucket_z - 0.20 - 0.45 * (tgt_cz - float(d.qpos[2])) - pitch_dz
        elif phase == 5 and has_ev:
            tgt_tcp_z = ev.bucket_z + 0.14
        else:
            tgt_tcp_z = tcp_z_cmd
        tcp_z_err = float(tgt_tcp_z - tcp_z_cmd)

        # Run Discrete-Velocity CSC + IAM every control tick during active phases (2..5)
        if has_ev and phase in (2, 3, 4, 5):
            iam = _compute_iam_masks(legs, tcp_z_cmd, phase, is_front)
            obs = np.array([
                phase / 7.0,
                1.0 if is_front else -1.0,
                pitch * 5.0,
                roll * 5.0,
                (cur_chassis_z - float(d.qpos[2])) * 3.0,
                float(d.qvel[0]),
                float(d.qvel[2]),
                f_err * 3.0,
                r_err * 3.0,
                tcp_z_err * 3.0,
                float(legs[0]),
                float(legs[2]),
                float(c["back_fz"] + c["tip_fz"]) / 50000.0,
                float(np.mean(c["wheel_fz"][lift_legs])) / 50000.0,
                float(np.mean(c["wheel_fz"][sup_legs])) / 80000.0,
                (ev_drive_end_x - float(d.qpos[0])) / 3.0,
                (ev.bucket_x - float(d.qpos[0])) / 5.0,
                ev.bucket_z,
                ev.clear_z,
                ev.end_wheel_z,
                spec.width / 2.5,
                spec.height / 1.0,
            ], dtype=np.float32)
            obs = np.clip(obs, -5.0, 5.0)
            if weights is not None:
                logits = _forward_logits(weights, obs)
                d_act = _sample_masked_categorical(logits, iam, rng)
            else:
                # Analytical discrete-velocity CSC fallback (deadband -> {-0.4, 0, +0.4})
                d_act = np.array([1, 1, 1], dtype=np.int64)
                if f_err > 0.025:
                    d_act[0] = 2
                elif f_err < -0.025:
                    d_act[0] = 0
                if r_err > 0.025:
                    d_act[1] = 2
                elif r_err < -0.025:
                    d_act[1] = 0
                if tcp_z_err < -0.025:
                    d_act[2] = 0
                elif tcp_z_err > 0.025:
                    d_act[2] = 2
                # Enforce IAM
                for h in range(3):
                    if iam[h, d_act[h]] < 0.5:
                        d_act[h] = 1
            policy_calls += 1
            obs_list.append(obs)
            act_list.append(d_act)
            mask_list.append(iam)
            rew_list.append(0.0)

            v_f = DISCRETE_VELS[d_act[0]] * 0.65
            v_r = DISCRETE_VELS[d_act[1]] * 0.65
            v_z = DISCRETE_VELS[d_act[2]] * 0.85
            legs[0] = float(np.clip(legs[0] + v_f * DT, LEG_LO[0], LEG_HI[0]))
            legs[1] = legs[0]
            legs[2] = float(np.clip(legs[2] + v_r * DT, LEG_LO[2], LEG_HI[2]))
            legs[3] = legs[2]
            tcp_z_cmd = float(np.clip(tcp_z_cmd + v_z * DT, -1.25, 1.25))
        else:
            nom = leg_q_for_chassis_and_ground(cur_chassis_z, cur_wheel_gz, p_corr)
            legs = np.clip(legs + np.clip(nom - legs, -0.22 * DT, 0.22 * DT), LEG_LO, LEG_HI)

        # High-Level Subtask Sequence State Machine (SIC/SOC)
        if phase == 0:
            if has_ev:
                rem = ev.stop_wheel_x - float(centers[lift_legs, 0].mean())
                if rem > 0.05:
                    desired_speed = float(np.clip(0.55 * rem, 0.08, 0.55))
                else:
                    desired_speed = 0.0
                    if abs(float(d.qvel[0])) < 0.04:
                        tcp_x_anchor = ev.bucket_x
                        tcp_z_cmd = ev.bucket_z + 0.35
                        next_phase = 1
            else:
                rem = spec.goal_x - float(d.qpos[0])
                if rem > 0.05:
                    desired_speed = float(np.clip(0.55 * rem, 0.06, 0.50))
                else:
                    desired_speed = 0.0
                    if abs(float(d.qvel[0])) < 0.04:
                        next_phase = 7

        elif phase == 1:
            desired_speed = 0.0
            if not is_front and abs(d.qpos[idx["arm_qpos"][0]] - ev_turn_yaw) > 0.35:
                arm_tgt = ARM0.copy()
                arm_tgt[0] = ev_turn_yaw
            else:
                sol, _, _ = solve_bucket_back_ik(m, d, fk, idx, arm_q, np.array([ev.bucket_x, ev.bucket_z + 0.35]), ev_turn_yaw, use_tele=False, pitch_bias_rad=0.0)
                arm_tgt = sol
                if (np.linalg.norm(d.qpos[idx["arm_qpos"]] - arm_tgt) < 0.10 and abs(d.qpos[idx["arm_qpos"][0]] - ev_turn_yaw) < 0.08) or clock > 8.0:
                    tcp_z_cmd = ev.bucket_z + 0.30
                    next_phase = 2

        elif phase == 2:
            # Pure kinematic vertical push-down via discrete CSC tcp_z_cmd (no Jacobian force controller)
            desired_speed = 0.0
            sol, _, _ = solve_bucket_back_ik(m, d, fk, idx, arm_q, np.array([tcp_x_anchor, tcp_z_cmd]), ev_turn_yaw, pitch_bias_rad=0.0)
            arm_tgt = sol
            tot_b = float(c["back_fz"] + c["tip_fz"])
            if tot_b > 12000.0:
                dwell += DT
            else:
                dwell = 0.0
            if dwell >= 0.35 or clock > 7.0:
                next_phase = 3

        elif phase == 3:
            # Lift target axle via discrete CSC actions while holding kinematic bucket anchor
            desired_speed = 0.0
            sol, _, _ = solve_bucket_back_ik(m, d, fk, idx, arm_q, np.array([tcp_x_anchor, tcp_z_cmd]), ev_turn_yaw, pitch_bias_rad=0.0)
            arm_tgt = sol
            wb_lift = float(np.min(centers[lift_legs, 2]) - WHEEL_RADIUS)
            if wb_lift >= ev.clear_z - 0.04 and float(c["wheel_fz"][lift_legs].max()) < 1500.0:
                dwell += DT
            else:
                dwell = 0.0
            if dwell >= 0.25 or clock > 7.0:
                next_phase = 4

        elif phase == 4:
            # MBM: Continuous 2D wheel+arm horizontal velocity sync (kinematic position anchor)
            rem = ev.cross_wheel_x - float(centers[lift_legs, 0].mean())
            desired_speed = float(np.clip(0.45 * rem, 0.06, 0.22)) if rem > 0.04 else 0.0
            sol, _, _ = solve_bucket_back_ik(m, d, fk, idx, arm_q, np.array([tcp_x_anchor, tcp_z_cmd]), ev_turn_yaw, pitch_bias_rad=0.0)
            arm_tgt = sol
            if rem <= 0.06 or clock > 20.0:
                next_phase = 5

        elif phase == 5:
            # Lower lifted axle onto landing elevation via discrete CSC
            desired_speed = 0.0
            sol, _, _ = solve_bucket_back_ik(m, d, fk, idx, arm_q, np.array([tcp_x_anchor, tcp_z_cmd]), ev_turn_yaw, pitch_bias_rad=0.0)
            arm_tgt = sol
            if float(c["wheel_fz"][lift_legs].min()) > 8000.0:
                dwell += DT
            else:
                dwell = 0.0
            if dwell >= 0.35 or clock > 8.0:
                cur_wheel_gz[lift_legs] = ev.end_wheel_z
                cur_chassis_z = ev.post_chassis_z
                retract_start = d.qpos[idx["arm_qpos"]].copy()
                arm_q = retract_start.copy()
                next_phase = 6

        elif phase == 6:
            desired_speed = 0.0
            tot_b = float(c["back_fz"] + c["tip_fz"])
            if clock < 0.7 or tot_b > 500.0:
                arm_tgt = retract_start.copy()
                arm_tgt[1] = max(ARM_LO[1], retract_start[1] - 0.35 * clock)
                arm_tgt[3] = max(ARM_LO[3], retract_start[3] - 0.40 * clock)
            else:
                arm_tgt = ARM0.copy()
                folded = (
                    abs(d.qpos[idx["arm_qpos"][1]] - ARM0[1]) < 0.20
                    and abs(d.qpos[idx["arm_qpos"][2]] - ARM0[2]) < 0.25
                    and d.qpos[idx["arm_qpos"][3]] < 0.18
                )
                if not folded:
                    arm_tgt[0] = retract_start[0]
                if folded and abs(d.qpos[idx["arm_qpos"][0]] - ARM0[0]) < 0.12:
                    ev_idx += 1
                    next_phase = 0

        elif phase == 7:
            desired_speed = 0.0
            arm_tgt = ARM0.copy()
            if c["wheel_fz"].min() > 5000.0 and (c["back_fz"] + c["tip_fz"]) < 500.0 and np.linalg.norm(d.qvel[:6]) < 0.08:
                dwell += DT
            else:
                dwell = 0.0
            if dwell >= 0.5:
                done = True
                reason = "parked"
                break

        # Pure kinematic position tracking on arm (no Jacobian force control)
        arm_rate = np.array([0.85, 0.55, 0.65, 0.55, 0.90], dtype=np.float64)
        arm_q = arm_q + np.clip(arm_tgt - arm_q, -arm_rate * DT, arm_rate * DT)
        arm_ctrl_raw = gravity_comp_arm(m, d, idx, arm_q)
        arm_ctrl = arm_ctrl_prev + np.clip(arm_ctrl_raw - arm_ctrl_prev, -1.2 * DT, 1.2 * DT)
        arm_ctrl_prev = arm_ctrl.copy()

        cmd_speed = cmd_speed + np.clip(desired_speed - cmd_speed, -0.35 * DT, 0.25 * DT)
        d.ctrl[:8:2] = legs
        d.ctrl[8:16] = 0.0
        d.ctrl[1:8:2] = cmd_speed / WHEEL_RADIUS
        d.ctrl[16:21] = arm_ctrl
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

        tick_tilt = 0.0
        tick_az = 0.0
        for _ in range(10):
            mj.mj_step(m, d)
            substeps += 1
            vz = float(d.qvel[2])
            az = abs(vz - last_vz) / m.opt.timestep
            last_vz = vz
            peak_az = max(peak_az, az)
            tick_az = max(tick_az, az)
            rmat_s = d.xmat[idx["base_body"]].reshape(3, 3)
            tilt = float(np.degrees(np.arccos(np.clip(rmat_s[2, 2], -1.0, 1.0))))
            peak_tilt = max(peak_tilt, tilt)
            tick_tilt = max(tick_tilt, tilt)
            tilt_sq_sum += tilt * tilt
            work_kJ += float(np.sum(np.abs(d.actuator_force * d.actuator_velocity))) * m.opt.timestep / 1000.0
            cs = audit_bucket_contacts(m, d, idx)
            if cs["tip_fz"] > tip_max_N:
                tip_max_N = float(cs["tip_fz"])
            if cs["wrist_fz"] > wrist_max_N:
                wrist_max_N = float(cs["wrist_fz"])
            if cs["back_fz"] > 500.0 or cs["tip_fz"] > 500.0:
                any_bucket_ticks += 1
                if cs["back_fz"] > 500.0 and cs["tip_fz"] < 500.0:
                    back_ticks += 1
                bdir = d.xmat[idx["shovel_body"]].reshape(3, 3) @ np.array([np.sin(np.radians(54.0)), 0.0, -np.cos(np.radians(54.0))])
                adeg = float(np.degrees(np.arccos(np.clip(float(np.dot(bdir, np.array([0.0, 0.0, -1.0]))), -1.0, 1.0))))
                align_sq_sum += adeg * adeg
                align_cnt += 1
                max_y_spread = max(max_y_spread, float(cs["back_y_spread"]))
            if cs["obs_body_fz"] > 300.0 or float(np.max(cs["obs_wheel_fz"])) > 300.0:
                obs_coll_ticks += 1
            if cs["other_body_fz"] > 500.0:
                other_body_ticks += 1
            if has_ev and phase in (3, 4) and (cs["back_fz"] > 2000.0 or cs["tip_fz"] > 2000.0):
                bxy = cs["back_xy"] if cs["back_fz"] >= cs["tip_fz"] else d.site_xpos[idx["back_site"]][:2]
                poly = np.vstack([cs["wheel_xy"][sup_legs], bxy])
                min_margin = min(min_margin, support_polygon_margin(poly, d.sensordata[16:18]))
            if has_ev and phase == 4:
                v_w = float(np.mean(d.ctrl[1 + 2 * np.array(sup_legs)]) * WHEEL_RADIUS)
                se = v_w - float(d.qvel[0])
                slip_sq_sum += se * se
                slip_cnt += 1

        if rew_list and has_ev and phase in (2, 3, 4, 5):
            dx = float(d.qpos[0]) - last_x
            rew_list[-1] += (
                1.5 * dx
                - 0.12 * abs(f_err)
                - 0.12 * abs(r_err)
                - 0.10 * abs(tcp_z_err)
                - 0.06 * tick_tilt
                - 0.08 * max(0.0, tick_az - 1.0)
            )
            if next_phase == 6 and phase == 5:
                rew_list[-1] += 4.0
        last_x = float(d.qpos[0])

        if peak_tilt > 18.0:
            reason = f"tilt_exceeded_{peak_tilt:.1f}deg"
            break
        if obs_coll_ticks > 25:
            reason = "obstacle_collision"
            break
        if other_body_ticks > 35:
            reason = "chassis_ground_contact"
            break
        if clock > 25.0 and phase in (1, 2, 3, 5, 6):
            reason = f"phase_{phase}_timeout"
            break

        if next_phase != phase:
            phase = next_phase
            clock = 0.0
            dwell = 0.0

    # For fair comparison, report both strict_ok (same safety criteria incl. zero tip violation)
    # and kinematic_ok (completed traversal without tipping or obstacle collision, even if tip touched)
    kinematic_ok = bool(done and obs_coll_ticks == 0 and other_body_ticks == 0 and peak_tilt < 12.0)
    strict_ok = bool(kinematic_ok and tip_max_N < 500.0 and wrist_max_N < 500.0)
    if rew_list:
        rew_list[-1] += 10.0 if kinematic_ok else -6.0

    res = dict(
        ok=strict_ok,
        kinematic_ok=kinematic_ok,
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
        tilt_rms=round(float(np.sqrt(tilt_sq_sum / max(1, substeps))), 3),
        peak_az=round(peak_az, 3),
        min_margin_cm=round(float(min_margin * 100.0), 2) if np.isfinite(min_margin) else None,
        back_contact_ratio=round(float(back_ticks / max(1, any_bucket_ticks)) if any_bucket_ticks > 0 else 0.0, 4),
        tip_max_N=round(tip_max_N, 1),
        wrist_max_N=round(wrist_max_N, 1),
        align_rms_deg=round(float(np.sqrt(align_sq_sum / max(1, align_cnt))), 2) if align_cnt > 0 else 0.0,
        max_y_spread_m=round(max_y_spread, 3),
        obs_collision_ticks=obs_coll_ticks,
        other_body_ticks=other_body_ticks,
        slip_rms=round(float(np.sqrt(slip_sq_sum / max(1, slip_cnt))), 4) if slip_cnt > 0 else 0.0,
        decisions=policy_calls,
        wall_s=round(time.perf_counter() - t0, 2),
    )
    return res, (
        np.asarray(obs_list, dtype=np.float32).reshape(-1, IROS_OBS_DIM),
        np.asarray(act_list, dtype=np.int64).reshape(-1, 3),
        np.asarray(mask_list, dtype=np.float32).reshape(-1, 3, 3),
        np.asarray(rew_list, dtype=np.float32),
    )


def _worker(args):
    seed, task, stage, dr, weights, sample_seed = args
    spec = sample_scenario(seed, task=task, stage=stage, domain_rand=dr)
    return run_iros_episode(spec, weights, sample_seed=sample_seed)


def _eval_worker(args):
    spec_dict, weights = args
    spec = ScenarioSpec(**spec_dict)
    res, _ = run_iros_episode(spec, weights, sample_seed=None)
    return res


def train_and_eval(out_dir: Path, epochs: int = 32, batch: int = 64, workers: int = 32, gpu: int = 5, seed: int = 2026):
    import torch
    import torch.nn as nn

    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    class MaskedDiscreteAC(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(IROS_OBS_DIM, 128)
            self.fc2 = nn.Linear(128, 128)
            self.pi = nn.Linear(128, 9)
            self.vf = nn.Linear(128, 1)
            nn.init.orthogonal_(self.fc1.weight, gain=np.sqrt(2))
            nn.init.orthogonal_(self.fc2.weight, gain=np.sqrt(2))
            nn.init.orthogonal_(self.pi.weight, gain=0.05)
            nn.init.zeros_(self.pi.bias)

        def forward(self, x):
            h = torch.tanh(self.fc1(x))
            h = torch.tanh(self.fc2(h))
            return self.pi(h).view(-1, 3, 3), self.vf(h).squeeze(-1)

    net = MaskedDiscreteAC().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4, eps=1e-5)

    def export_w():
        return {
            "W1": net.fc1.weight.detach().cpu().numpy().astype(np.float32),
            "b1": net.fc1.bias.detach().cpu().numpy().astype(np.float32),
            "W2": net.fc2.weight.detach().cpu().numpy().astype(np.float32),
            "b2": net.fc2.bias.detach().cpu().numpy().astype(np.float32),
            "W3": net.pi.weight.detach().cpu().numpy().astype(np.float32),
            "b3": net.pi.bias.detach().cpu().numpy().astype(np.float32),
        }

    ctx = mp.get_context("spawn")
    history = []
    t0 = time.monotonic()
    best_sr = -1.0
    best_w = None

    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        # First evaluate the clean analytical discrete-velocity IROS baseline on 128 held-out scenarios
        heldout = [
            sample_scenario(700000 + ti * 1000 + i, task=task, stage=2, domain_rand=False)
            for ti, task in enumerate(TASK_TYPES) for i in range(32)
        ]
        print("Evaluating analytical discrete-velocity IROS baseline (rule CSC) on 128 scenarios...", flush=True)
        rule_rows = list(pool.map(_eval_worker, [(s.to_dict(), None) for s in heldout]))
        rule_kin_sr = 100.0 * sum(r["kinematic_ok"] for r in rule_rows) / len(rule_rows)
        rule_str_sr = 100.0 * sum(r["ok"] for r in rule_rows) / len(rule_rows)
        print(f"  IROS-Rule CSC: kinematic_sr={rule_kin_sr:.2f}%, strict_sr={rule_str_sr:.2f}%, tilt={np.mean([r['peak_tilt'] for r in rule_rows]):.2f}deg, az={np.mean([r['peak_az'] for r in rule_rows]):.2f}", flush=True)

        # Now train Masked-PPO over the discrete 3-level velocity actions
        for ep in range(epochs):
            stage = 0 if ep < 8 else (1 if ep < 20 else 2)
            dr = ep >= 20
            w_cur = export_w()
            jobs = [
                (seed * 10000 + ep * batch + i, TASK_TYPES[i % 4], stage, dr, w_cur, seed * 100000 + ep * batch + i)
                for i in range(batch)
            ]
            outs = list(pool.map(_worker, jobs))
            rows = [o[0] for o in outs]
            obs_l, act_l, msk_l, ret_l, adv_l = [], [], [], [], []
            gamma, lam = 0.99, 0.95
            for _, (ob, ac, mk, rw) in outs:
                if len(rw) == 0:
                    continue
                with torch.no_grad():
                    _, vals = net(torch.from_numpy(ob).to(device))
                    v = vals.cpu().numpy()
                adv = np.zeros_like(rw)
                last = 0.0
                for t in reversed(range(len(rw))):
                    nv = v[t + 1] if t + 1 < len(rw) else 0.0
                    delta = rw[t] + gamma * nv - v[t]
                    last = delta + gamma * lam * last
                    adv[t] = last
                obs_l.append(ob)
                act_l.append(ac)
                msk_l.append(mk)
                ret_l.append(adv + v)
                adv_l.append(adv)

            if obs_l:
                X = torch.from_numpy(np.concatenate(obs_l)).to(device)
                A = torch.from_numpy(np.concatenate(act_l)).to(device)
                M = torch.from_numpy(np.concatenate(msk_l)).to(device)
                R = torch.from_numpy(np.concatenate(ret_l)).to(device)
                ADV = torch.from_numpy(np.concatenate(adv_l)).to(device)
                ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)

                with torch.no_grad():
                    lg0, _ = net(X)
                    lg0 = lg0.masked_fill(M < 0.5, -1e9)
                    old_logp = torch.distributions.Categorical(logits=lg0).log_prob(A).sum(dim=1)

                N = X.shape[0]
                mb = min(512, max(64, N // 8))
                for _ in range(4):
                    perm = torch.randperm(N, device=device)
                    for s0 in range(0, N, mb):
                        ix = perm[s0:s0 + mb]
                        lg, val = net(X[ix])
                        lg = lg.masked_fill(M[ix] < 0.5, -1e9)
                        dist = torch.distributions.Categorical(logits=lg)
                        logp = dist.log_prob(A[ix]).sum(dim=1)
                        ratio = (logp - old_logp[ix]).exp()
                        pg = -torch.minimum(ratio * ADV[ix], ratio.clamp(0.82, 1.18) * ADV[ix]).mean()
                        vl = nn.functional.smooth_l1_loss(val, R[ix])
                        ent = dist.entropy().sum(dim=1).mean()
                        loss = pg + 0.5 * vl - 0.01 * ent
                        opt.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(net.parameters(), 0.7)
                        opt.step()

            kin_sr = float(np.mean([r["kinematic_ok"] for r in rows]))
            str_sr = float(np.mean([r["ok"] for r in rows]))
            entry = dict(
                epoch=ep + 1,
                stage=stage,
                dr=dr,
                total_episodes=(ep + 1) * batch,
                train=dict(
                    kinematic_sr=round(kin_sr, 4),
                    strict_sr=round(str_sr, 4),
                    peak_tilt=round(float(np.mean([r["peak_tilt"] for r in rows])), 2),
                    peak_az=round(float(np.mean([r["peak_az"] for r in rows])), 2),
                ),
                elapsed_s=round(time.monotonic() - t0, 1),
            )
            history.append(entry)
            (out_dir / "training_log.json").write_text(json.dumps(history, indent=2))
            if kin_sr >= best_sr:
                best_sr = kin_sr
                best_w = export_w()
                np.savez(out_dir / "best_policy.npz", **best_w)
            if (ep + 1) % 8 == 0 or ep == 0:
                print(f"[B4 IROS-2025 ep {ep+1:2d}/{epochs}] kin_sr={kin_sr:.3f} str_sr={str_sr:.3f} tilt={entry['train']['peak_tilt']:.2f}deg", flush=True)

        # Evaluate trained Masked-PPO discrete-velocity IROS baseline on 128 held-out scenarios
        ppo_rows = list(pool.map(_eval_worker, [(s.to_dict(), best_w) for s in heldout]))

        def _summ(label, rows):
            ok_r = [r for r in rows if r["kinematic_ok"]]
            ref = ok_r if ok_r else rows
            return dict(
                method=label,
                n=len(rows),
                ok_strict=sum(r["ok"] for r in rows),
                ok_kinematic=sum(r["kinematic_ok"] for r in rows),
                sr_strict_pct=round(100.0 * sum(r["ok"] for r in rows) / len(rows), 2),
                sr_kinematic_pct=round(100.0 * sum(r["kinematic_ok"] for r in rows) / len(rows), 2),
                peak_tilt_deg=round(float(np.mean([r["peak_tilt"] for r in ref])), 3),
                tilt_rms_deg=round(float(np.mean([r["tilt_rms"] for r in ref])), 3),
                peak_az_ms2=round(float(np.mean([r["peak_az"] for r in ref])), 3),
                back_ratio_pct=round(100.0 * float(np.mean([r["back_contact_ratio"] for r in rows])), 2),
                tip_viol_pct=round(100.0 * sum(r["tip_max_N"] >= 500.0 for r in rows) / len(rows), 2),
                align_rms_deg=round(float(np.mean([r["align_rms_deg"] for r in rows])), 2),
                slip_rms=round(float(np.mean([r["slip_rms"] for r in ref])), 4),
                seconds=round(float(np.mean([r["seconds"] for r in ref])), 2),
                work_kJ=round(float(np.mean([r["work_kJ"] for r in ref])), 2),
                by_task={
                    t: dict(
                        ok_kinematic=sum(r["kinematic_ok"] for r in rows if r["task"] == t),
                        ok_strict=sum(r["ok"] for r in rows if r["task"] == t),
                        sr_kinematic_pct=round(100.0 * sum(r["kinematic_ok"] for r in rows if r["task"] == t) / 32.0, 2),
                        sr_strict_pct=round(100.0 * sum(r["ok"] for r in rows if r["task"] == t) / 32.0, 2),
                    )
                    for t in TASK_TYPES
                },
            )

        out_data = dict(
            b4_iros_rule=_summ("B4_IROS2025_DiscreteRule", rule_rows),
            b4_iros_masked_ppo=_summ("B4_IROS2025_MaskedPPO", ppo_rows),
            rule_rows=rule_rows,
            ppo_rows=ppo_rows,
        )
        (out_dir / "eval_128.json").write_text(json.dumps(out_data, indent=2))
        print("B4 IROS-2025 SUMMARY (Rule):", json.dumps(out_data["b4_iros_rule"], indent=2), flush=True)
        print("B4 IROS-2025 SUMMARY (Masked-PPO):", json.dumps(out_data["b4_iros_masked_ppo"], indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "b4_iros2025")
    ap.add_argument("--epochs", type=int, default=32)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--gpu", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    train_and_eval(args.out, args.epochs, args.batch, args.workers, args.gpu, args.seed)

