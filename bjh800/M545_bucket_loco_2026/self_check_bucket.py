"""Kinematic workspace & MuJoCo flat-back contact physics self-check."""
import numpy as np
import mujoco as mj
from build_xml import build
from bucket_kinematics import (
    ARM0, QREST, Q0, LEGS, DT, WHEEL_RADIUS, ARM_LEVER, index_model,
    solve_bucket_back_ik, solve_bucket_force_ctrl, gravity_comp_arm,
    back_align_deg, back_pose_world, audit_bucket_contacts, support_polygon_margin,
)

xml_path = build()
m = mj.MjModel.from_xml_path(str(xml_path))
idx = index_model(m)
print(f"Loaded 21-DoF XML: nq={m.nq}, nv={m.nv}, nu={m.nu}, mass={m.body_mass.sum():.1f} kg")

def init_robot(m, d):
    mj.mj_resetData(m, d)
    m.hfield_data[:] = 0.5
    d.qpos[2] = 1.02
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

d = mj.MjData(m)
fk = mj.MjData(m)
init_robot(m, d)

print("\n=== 1. 3-DoF FLAT-BACK IK WORKSPACE CHECK ===")
ok_cnt = total = 0
for side_name, yaw, xs in [
    ("FRONT", 0.0, [3.6, 4.2, 4.8, 5.4, 5.8]),
    ("REAR ", np.pi, [-3.6, -4.2, -4.8, -5.4, -5.8]),
]:
    for z in [-1.1, -0.6, 0.0, 0.5, 1.0]:
        for x in xs:
            total += 1
            arm_init = ARM0.copy(); arm_init[0] = yaw
            arm_sol, perr, aerr = solve_bucket_back_ik(m, d, fk, idx, arm_init, np.array([d.qpos[0] + x, z]), yaw, use_tele=True, iters=45)
            ok_cnt += int(perr < 0.03 and aerr < 3.0)
print(f"Workspace IK pass: {ok_cnt}/{total} (pos_err < 3cm, align_err < 3 deg)")
assert ok_cnt == total

print("\n=== 2. PHYSICS FLAT-BACK PRE-ALIGN -> SOFT TOUCHDOWN -> LEVEL CHASSIS AXLE LIFT ===")
for side_name, yaw, dx_b, lift_legs, sup_legs in [
    ("FRONT_LIFT", 0.0, +4.4, [0, 1], [2, 3]),
    ("REAR_LIFT ", np.pi, -4.4, [2, 3], [0, 1]),
]:
    init_robot(m, d)
    arm_q = ARM0.copy()
    arm_ctrl_prev = gravity_comp_arm(m, d, idx, ARM0)
    legs = QREST.copy()
    arm_rate = np.array([0.9, 0.35, 0.45, 0.40, 1.6])
    target_x = float(d.qpos[0] + dx_b)
    z_base_ref = float(d.qpos[2])
    phase = 0
    z_descend = 0.30
    max_back_fz = max_tip_fz = max_wrist_fz = max_align = max_y_spread = peak_az = peak_tilt = 0.0
    last_vz = float(d.qvel[2])
    min_margin = 1e9
    fz_int = 0.0
    lift_t0 = 0.0

    for step in range(480):
        c = audit_bucket_contacts(m, d, idx)
        com = d.sensordata[16:18]
        centers = d.sensordata[4:16].reshape(4, 3)
        bpos, _ = back_pose_world(m, d, idx)
        r = d.xmat[idx["base_body"]]
        pitch = float(np.arcsin(np.clip(-r[6], -1, 1)))
        pitch_rate = float(d.qvel[4])
        arm_vel = float(np.linalg.norm(d.qvel[idx["arm_dof"]]))

        if phase == 0:
            if abs(d.qpos[idx["arm_qpos"][0]] - yaw) > 0.10:
                arm_tgt = ARM0.copy(); arm_tgt[0] = yaw
            else:
                arm_tgt, _, _ = solve_bucket_back_ik(m, d, fk, idx, arm_q, np.array([target_x, 0.30]), yaw, use_tele=False, iters=18)
                if np.linalg.norm(bpos[[0, 2]] - np.array([target_x, 0.30])) < 0.06 and back_align_deg(m, d, idx) < 3.0 and arm_vel < 0.12:
                    phase = 1
                    z_descend = float(bpos[2])
            arm_q += np.clip(arm_tgt - arm_q, -arm_rate * DT, arm_rate * DT)
            arm_ctrl = gravity_comp_arm(m, d, idx, arm_q)
        elif phase == 1:
            if c["back_fz"] < 1500.0:
                z_descend = max(-0.04, z_descend - 0.14 * DT)
                arm_tgt, _, _ = solve_bucket_back_ik(m, d, fk, idx, arm_q, np.array([target_x, z_descend]), yaw, use_tele=False, iters=12)
                arm_q += np.clip(arm_tgt - arm_q, -arm_rate * DT, arm_rate * DT)
                arm_ctrl = gravity_comp_arm(m, d, idx, arm_q)
            else:
                phase = 2
                lift_t0 = step * DT
                arm_q = d.qpos[idx["arm_qpos"]].copy()
                arm_ctrl = gravity_comp_arm(m, d, idx, arm_q)
        else:
            t_lift = step * DT - lift_t0
            axle_x = float(centers[sup_legs, 0].mean())
            grav = idx["total_weight"] * (com[0] - axle_x) / (bpos[0] - axle_x)
            blend = min(1.0, t_lift / 1.0)
            pitch_sign = +1.0 if dx_b > 0 else -1.0
            pitch_err = pitch_sign * pitch
            fz_int = float(np.clip(fz_int + pitch_err * 160000.0 * DT, -20000.0, 28000.0))
            fz = (1.0 - blend) * 12000.0 + blend * (
                grav + fz_int + 260000.0 * pitch_err + 65000.0 * pitch_sign * pitch_rate
                + 35000.0 * (z_base_ref - d.qpos[2]) - 18000.0 * d.qvel[2]
            )
            fz = float(np.clip(fz, 8000.0, 95000.0))
            fx = float(np.clip(-d.qvel[0] * 18000.0, -15000.0, 15000.0))
            arm_ctrl = solve_bucket_force_ctrl(m, d, idx, d.qpos[idx["arm_qpos"]], fx, fz, yaw)
            if t_lift > 1.25:
                z_ref = min(0.28, 0.12 * (t_lift - 1.25))
                stance = QREST.copy()
                stance[lift_legs] -= z_ref / ARM_LEVER[lift_legs]
                legs += np.clip(stance - legs, -0.20 * DT, 0.20 * DT)

        arm_ctrl = arm_ctrl_prev + np.clip(arm_ctrl - arm_ctrl_prev, -np.array([0.9, 0.35, 0.45, 0.40, 1.5])*DT, np.array([0.9, 0.35, 0.45, 0.40, 1.5])*DT)
        arm_ctrl_prev = arm_ctrl.copy()
        d.ctrl[:8:2] = legs
        d.ctrl[16:21] = arm_ctrl
        for _ in range(10):
            mj.mj_step(m, d)
            vz = float(d.qvel[2])
            peak_az = max(peak_az, abs(vz - last_vz) / m.opt.timestep)
            last_vz = vz
            tilt = float(np.degrees(np.arccos(np.clip(d.xmat[idx["base_body"], 8], -1, 1))))
            peak_tilt = max(peak_tilt, tilt)
            c = audit_bucket_contacts(m, d, idx)
            if c["back_fz"] > 5000.0:
                max_align = max(max_align, back_align_deg(m, d, idx))
                max_y_spread = max(max_y_spread, c["back_y_spread"])
                if phase == 2 and (step * DT - lift_t0) > 1.0:
                    poly = np.vstack([c["wheel_xy"][sup_legs], c["back_xy"]])
                    min_margin = min(min_margin, support_polygon_margin(poly, d.sensordata[16:18]))
            max_back_fz = max(max_back_fz, c["back_fz"])
            max_tip_fz = max(max_tip_fz, c["tip_fz"])
            max_wrist_fz = max(max_wrist_fz, c["wrist_fz"])

    c_end = audit_bucket_contacts(m, d, idx)
    centers = d.sensordata[4:16].reshape(4, 3)
    clear = float((centers[lift_legs, 2] - WHEEL_RADIUS).min())
    print(f"  [{side_name}] back_max={max_back_fz/1000:.1f}kN tip={max_tip_fz:.1f}N wrist={max_wrist_fz:.1f}N "
          f"align_max={max_align:.2f}deg y_spread={max_y_spread:.2f}m clear={clear*100:.1f}cm "
          f"peak_tilt={peak_tilt:.2f}deg peak_az={peak_az:.2f}m/s2 min_margin={min_margin*100:.1f}cm "
          f"lift_fz={c_end['wheel_fz'][lift_legs].round(0)} sup_fz={c_end['wheel_fz'][sup_legs].round(0)}")
    assert max_tip_fz < 1.0, f"{side_name} tip touched: {max_tip_fz}"
    assert max_wrist_fz < 1.0, f"{side_name} wrist touched: {max_wrist_fz}"
    assert max_align < 6.0, f"{side_name} align too large: {max_align}"
    assert clear > 0.22, f"{side_name} lift clearance too small: {clear}"
    assert peak_tilt < 4.0, f"{side_name} tilt too high: {peak_tilt}"
    assert peak_az < 2.0, f"{side_name} peak_az too high: {peak_az}"

print("\nALL 21-DoF FLAT-BACK KINEMATIC & PHYSICS SELF-CHECKS PASSED!")
