"""3-DoF bucket-back flat-face kinematics, Jacobian IK, and contact classification."""
from __future__ import annotations
import numpy as np
import mujoco as mj

DT = 0.05
PHYS_DT = 0.005
WHEEL_RADIUS = 0.6296
LEGS = ("LF", "RF", "LH", "RH")
ARM_LEVER = np.array([1.13, 1.13, -1.63, -1.63], dtype=np.float64)
Q0 = np.array([0.35, 0.35, -0.316, -0.316], dtype=np.float64)
QREST = Q0 + 0.045 / ARM_LEVER
# 5-DoF arm rest: [J_TURN, J_BOOM, J_DIPPER, J_TELE, J_SHOVEL]
ARM0 = np.array([0.0, -1.18, 1.86, 0.02, 0.45], dtype=np.float64)
ARM_LO = np.array([-3.35, -1.33, 0.59, 0.0, -2.15], dtype=np.float64)
ARM_HI = np.array([3.35, 0.43, 2.77, 1.75, 1.75], dtype=np.float64)
LEG_LO = np.array([-0.30, -0.30, -0.81, -0.81], dtype=np.float64)
LEG_HI = np.array([0.80, 0.80, 0.24, 0.24], dtype=np.float64)

# Flat-back normal in SHOVEL/ROTO_BASE local frame:
# alpha = 47.0 deg places bucket_sole1/sole2 + upper sole0 squarely flat on the ground
# while keeping bucket_edge (tip) >= +1.5 cm clear and ENDEFFECTOR >= +5.5 cm clear.
BACK_ALPHA_RAD = np.radians(54.0)
BACK_NORMAL_LOCAL = np.array([np.cos(BACK_ALPHA_RAD), 0.0, np.sin(BACK_ALPHA_RAD)], dtype=np.float64)
BACK_POINT_LOCAL = np.array([0.540, 0.0, 0.188], dtype=np.float64)

BACK_SOLE_NAMES = ("bucket_back_plate",) + tuple(f"bucket_sole{i}" for i in range(0, 14))
TIP_GEOM_NAMES = ("bucket_edge",)


def index_model(m: mj.MjModel) -> dict:
    shovel_body = m.body("SHOVEL").id
    roto_body = m.body("ROTO").id
    roto_base_body = m.body("ROTO_BASE").id
    ee_body = m.body("ENDEFFECTOR").id
    base_body = m.body("BASE").id

    back_geoms = set()
    tip_geoms = set()
    cheek_mount_geoms = set()
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == shovel_body:
            name = m.geom(g).name or ""
            if name in BACK_SOLE_NAMES:
                back_geoms.add(g)
            elif name in TIP_GEOM_NAMES:
                tip_geoms.add(g)
            else:
                cheek_mount_geoms.add(g)

    wrist_geoms = {
        g for g in range(m.ngeom)
        if m.geom_bodyid[g] in (roto_base_body, roto_body, ee_body)
    }
    wheel_geoms = {m.geom(n).id: i for i, n in enumerate(LEGS)}
    arm_names = ("J_TURN", "J_BOOM", "J_DIPPER", "J_TELE", "J_SHOVEL")
    arm_qpos = np.array([m.joint(n).qposadr[0] for n in arm_names], dtype=int)
    arm_dof = np.array([m.joint(n).dofadr[0] for n in arm_names], dtype=int)
    leg_qpos = np.array([m.joint(f"J_{k}_HFE").qposadr[0] for k in LEGS], dtype=int)
    wheel_qpos = np.array([m.joint(f"J_{k}_WHEEL").qposadr[0] for k in LEGS], dtype=int)
    # Actuator IDs for J_BOOM, J_DIPPER, J_TELE, J_SHOVEL are 17, 18, 19, 20
    # World static obstacle geom ids (tagged with prefix 'obs_')
    obstacle_geoms = {
        g for g in range(m.ngeom)
        if m.geom_bodyid[g] == 0 and (m.geom(g).name or "").startswith("obs_")
    }
    # Chassis & leg non-wheel geoms for belly/linkage clearance checks
    chassis_leg_geoms = {
        g for g in range(m.ngeom)
        if m.geom_bodyid[g] != 0
        and g not in wheel_geoms
        and m.geom_bodyid[g] not in (shovel_body, ee_body, roto_body, roto_base_body)
    }

    return dict(
        base_body=base_body,
        shovel_body=shovel_body,
        back_geoms=back_geoms,
        tip_geoms=tip_geoms,
        cheek_mount_geoms=cheek_mount_geoms,
        wrist_geoms=wrist_geoms,
        wheel_geoms=wheel_geoms,
        obstacle_geoms=obstacle_geoms,
        chassis_leg_geoms=chassis_leg_geoms,
        arm_qpos=arm_qpos,
        arm_dof=arm_dof,
        leg_qpos=leg_qpos,
        wheel_qpos=wheel_qpos,
        back_site=m.site("bucket_back_site").id,
        total_weight=float(m.body_mass.sum() * 9.81),
    )


def back_pose_world(m: mj.MjModel, d: mj.MjData, idx: dict) -> tuple[np.ndarray, np.ndarray]:
    rot = d.xmat[idx["shovel_body"]].reshape(3, 3)
    pos = d.xpos[idx["shovel_body"]] + rot @ BACK_POINT_LOCAL
    normal = rot @ BACK_NORMAL_LOCAL
    return pos, normal


def back_align_deg(m: mj.MjModel, d: mj.MjData, idx: dict, surf_normal: np.ndarray | None = None) -> float:
    if surf_normal is None:
        surf_normal = np.array([0.0, 0.0, 1.0])
    else:
        surf_normal = surf_normal / max(1e-9, np.linalg.norm(surf_normal))
    _, n_back = back_pose_world(m, d, idx)
    cos_a = float(np.clip(np.dot(n_back, -surf_normal), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_a)))


def solve_bucket_back_ik(
    m: mj.MjModel,
    d: mj.MjData,
    fk: mj.MjData,
    idx: dict,
    arm_init: np.ndarray,
    target_xz: np.ndarray,
    turret_yaw: float,
    surf_normal: np.ndarray | None = None,
    use_tele: bool = True,
    pitch_bias_rad: float = 0.0,
    iters: int = 40,
) -> tuple[np.ndarray, float, float]:
    """
    Solve 3-DoF (x, z, flat-back orientation) IK for the bucket back sole center.
    Uses J_BOOM, J_DIPPER, J_SHOVEL (and optionally J_TELE for extended reach).
    """
    if surf_normal is None:
        surf_normal = np.array([0.0, 0.0, 1.0])
    else:
        surf_normal = surf_normal / max(1e-9, np.linalg.norm(surf_normal))

    fk.qpos[:] = d.qpos
    arm = np.clip(arm_init.copy(), ARM_LO, ARM_HI)
    arm[0] = float(np.clip(turret_yaw, ARM_LO[0], ARM_HI[0]))
    fk.qpos[idx["arm_qpos"]] = arm

    sel = [1, 2, 3, 4] if use_tele else [1, 2, 4]
    dofs = idx["arm_dof"][sel]
    jacp = np.zeros((3, m.nv))
    jacr = np.zeros((3, m.nv))

    n_des = -surf_normal
    lam = np.diag([0.01, 0.01, 0.001, 0.001]) if use_tele else np.diag([0.006, 0.006, 0.004])
    step_lim = np.array([0.28, 0.28, 0.35, 0.45]) if use_tele else np.array([0.28, 0.28, 0.45])

    for _ in range(iters):
        mj.mj_kinematics(m, fk)
        mj.mj_comPos(m, fk)
        pos, n_cur = back_pose_world(m, fk, idx)
        rot = fk.xmat[idx["shovel_body"]].reshape(3, 3)
        y_axis = rot[:, 1]

        e_pos = target_xz - pos[[0, 2]]
        sin_e = float(np.dot(np.cross(n_cur, n_des), y_axis))
        cos_e = float(np.dot(n_cur, n_des))
        e_pitch = float(np.arctan2(sin_e, cos_e)) + pitch_bias_rad

        if np.linalg.norm(e_pos) < 2e-3 and abs(e_pitch) < np.radians(0.4):
            break

        mj.mj_jac(m, fk, jacp, jacr, pos, idx["shovel_body"])
        J_pos = jacp[[0, 2]][:, dofs]
        J_rot = (y_axis @ jacr[:, dofs])[None, :]
        W_rot = 1.6
        J = np.vstack([J_pos, W_rot * J_rot])
        err = np.array([e_pos[0], e_pos[1], W_rot * e_pitch])

        dq = np.linalg.solve(J.T @ J + lam, J.T @ err)
        if use_tele and np.linalg.norm(e_pos) < 0.05:
            # Tiny nullspace regularization toward compact telescope only once close to target
            Jpinv = np.linalg.solve(J.T @ J + lam, J.T)
            N = np.eye(len(sel)) - Jpinv @ J
            dq += N @ np.array([0.0, 0.0, -0.05 * arm[3], 0.0])
        dq = np.clip(dq, -step_lim, step_lim)
        arm[sel] = np.clip(arm[sel] + dq, ARM_LO[sel], ARM_HI[sel])
        fk.qpos[idx["arm_qpos"]] = arm

    mj.mj_kinematics(m, fk)
    pos, n_cur = back_pose_world(m, fk, idx)
    pos_err = float(np.linalg.norm(target_xz - pos[[0, 2]]))
    align_err = float(np.degrees(np.arccos(np.clip(np.dot(n_cur, n_des), -1.0, 1.0))))
    return arm, pos_err, align_err


def solve_bucket_force_ctrl(
    m: mj.MjModel,
    d: mj.MjData,
    idx: dict,
    arm_cur: np.ndarray,
    fx_des: float,
    fz_des: float,
    turret_yaw: float,
    surf_normal: np.ndarray | None = None,
    pitch_bias_rad: float = 0.0,
) -> np.ndarray:
    """
    Hybrid force-orientation control on the bucket back sole:
    - Computes J_BOOM, J_DIPPER, J_SHOVEL torques via full 3-joint Jacobian transpose
      tau = qfrc_bias - J_pos^T [fx_des, fz_des] so the ~55 kN*m ground reaction moment
      on J_SHOVEL is compensated exactly instead of deflecting the bucket flat back!
    - Adds orientation PD on J_SHOVEL to hold the back plane flush with surf_normal.
    """
    if surf_normal is None:
        surf_normal = np.array([0.0, 0.0, 1.0])
    else:
        surf_normal = surf_normal / max(1e-9, np.linalg.norm(surf_normal))

    pos, n_cur = back_pose_world(m, d, idx)
    rot = d.xmat[idx["shovel_body"]].reshape(3, 3)
    y_axis = rot[:, 1]

    jacp = np.zeros((3, m.nv))
    mj.mj_jac(m, d, jacp, None, pos, idx["shovel_body"])
    sel = [1, 2, 3, 4]  # J_BOOM, J_DIPPER, J_TELE, J_SHOVEL (full 4-joint force balance!)
    dofs = idx["arm_dof"][sel]
    J_xz = jacp[[0, 2]][:, dofs]
    tau = d.qfrc_bias[dofs] - J_xz.T @ np.array([fx_des, fz_des])

    # Orientation stabilization on J_SHOVEL so flat back stays aligned (< 2 deg)
    n_des = -surf_normal
    sin_e = float(np.dot(np.cross(n_cur, n_des), y_axis))
    cos_e = float(np.dot(n_cur, n_des))
    e_pitch = float(np.arctan2(sin_e, cos_e)) + pitch_bias_rad
    tau[3] += 240000.0 * e_pitch - 28000.0 * d.qvel[dofs[3]]

    # Hold J_TELE position stiffly against axial ground reaction force (prevents telescope collapse!)
    tau[2] += 180000.0 * (arm_cur[3] - d.qpos[idx["arm_qpos"][3]]) - 25000.0 * d.qvel[dofs[2]]

    gains = m.actuator_gainprm[[17, 18, 19, 20], 0]
    q_cmd = d.qpos[idx["arm_qpos"][sel]] + np.clip(tau / gains, -0.45, 0.45)

    arm_cmd = arm_cur.copy()
    arm_cmd[0] = float(np.clip(turret_yaw, ARM_LO[0], ARM_HI[0]))
    arm_cmd[1] = float(np.clip(q_cmd[0], ARM_LO[1], ARM_HI[1]))
    arm_cmd[2] = float(np.clip(q_cmd[1], ARM_LO[2], ARM_HI[2]))
    arm_cmd[3] = float(np.clip(q_cmd[2], ARM_LO[3], ARM_HI[3]))
    arm_cmd[4] = float(np.clip(q_cmd[3], ARM_LO[4], ARM_HI[4]))
    return arm_cmd


def support_polygon_margin(points: np.ndarray, com_xy: np.ndarray) -> float:
    """Signed distance (m) from projected CoM to nearest edge of support polygon (positive = inside)."""
    if len(points) < 3:
        return -1.0
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    p = points[np.argsort(angles)]
    e = np.roll(p, -1, axis=0) - p
    rel = com_xy - p
    cross = e[:, 0] * rel[:, 1] - e[:, 1] * rel[:, 0]
    lens = np.maximum(1e-8, np.linalg.norm(e, axis=1))
    return float(np.min(cross / lens))


def audit_bucket_contacts(m: mj.MjModel, d: mj.MjData, idx: dict) -> dict:
    f6 = np.zeros(6)
    back_fz = 0.0
    back_fx = 0.0
    back_xy = np.zeros(2)
    back_pts = []
    tip_fz = 0.0
    wrist_fz = 0.0
    cheek_fz = 0.0
    wheel_fz = np.zeros(4)
    wheel_xy = np.zeros((4, 2))
    obs_body_fz = 0.0
    obs_wheel_fz = np.zeros(4)
    other_body_fz = 0.0

    for j in range(d.ncon):
        c = d.contact[j]
        g1, g2 = c.geom1, c.geom2
        if m.geom_bodyid[g1] == 0:
            env_g, part, sign = g1, g2, 1.0
        elif m.geom_bodyid[g2] == 0:
            env_g, part, sign = g2, g1, -1.0
        else:
            continue

        mj.mj_contactForce(m, d, j, f6)
        f_world = (c.frame.reshape(3, 3).T @ f6[:3]) * sign
        fn = float(np.linalg.norm(f6[:3]))
        fz = max(0.0, float(f_world[2]))
        fx = float(f_world[0])

        is_obs = env_g in idx["obstacle_geoms"]

        if part in idx["back_geoms"]:
            if is_obs:
                obs_body_fz += fn
            else:
                back_fz += fz
                back_fx += fx
                back_xy += fz * c.pos[:2]
                if fz > 50.0:
                    back_pts.append(c.pos.copy())
        elif part in idx["tip_geoms"]:
            tip_fz += fn
        elif part in idx["wrist_geoms"]:
            wrist_fz += fn
        elif part in idx["cheek_mount_geoms"]:
            cheek_fz += fn
        elif part in idx["wheel_geoms"]:
            wi = idx["wheel_geoms"][part]
            if is_obs:
                obs_wheel_fz[wi] += fn
            else:
                wheel_fz[wi] += fz
                wheel_xy[wi] += fz * c.pos[:2]
        else:
            if is_obs:
                obs_body_fz += fn
            else:
                other_body_fz += fn

    if back_fz > 1.0:
        back_xy /= back_fz
    for wi in range(4):
        if wheel_fz[wi] > 1.0:
            wheel_xy[wi] /= wheel_fz[wi]

    y_spread = 0.0
    if len(back_pts) >= 2:
        ys = [p[1] for p in back_pts]
        y_spread = float(max(ys) - min(ys))

    return dict(
        back_fz=back_fz,
        back_fx=back_fx,
        back_xy=back_xy,
        back_ncon=len(back_pts),
        back_y_spread=y_spread,
        tip_fz=tip_fz,
        wrist_fz=wrist_fz,
        cheek_fz=cheek_fz,
        wheel_fz=wheel_fz,
        wheel_xy=wheel_xy,
        obs_body_fz=obs_body_fz,
        obs_wheel_fz=obs_wheel_fz,
        other_body_fz=other_body_fz,
    )


def gravity_comp_arm(m: mj.MjModel, d: mj.MjData, idx: dict, arm_q_des: np.ndarray) -> np.ndarray:
    """Add static gravity feedforward (qfrc_bias / kp) to arm position targets so the 3.6t arm does not sag."""
    ctrl = arm_q_des.copy()
    # Actuators 17, 18, 19, 20 correspond to J_BOOM, J_DIPPER, J_TELE, J_SHOVEL
    gains = m.actuator_gainprm[[17, 18, 19, 20], 0]
    dofs = idx["arm_dof"][1:5]
    ff = np.clip(d.qfrc_bias[dofs] / gains, -0.35, 0.35)
    ctrl[1:5] = arm_q_des[1:5] + ff
    return ctrl
