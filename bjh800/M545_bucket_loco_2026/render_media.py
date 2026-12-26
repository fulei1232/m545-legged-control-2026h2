"""
Headless MuJoCo EGL renderer & 200 Hz telemetry recorder for M545 Bucket-Back Extreme Locomotion.

Produces for each of the 5 showcase scenarios (Gap, Step-Up, Step-Down, Obstacle-Wall, Obstacle-Cylinder):
  - Split-view MP4 (6x playback speed, crisp 1280x540) + lightweight GIF:
      Left panel  : Full-machine tracking side view showing chassis stability & adaptive clearance
      Right panel : Live close-up zoom locked onto the bucket wrist/back showing the GREEN flat back plate
                    flush on the ground and the RED cutting edge cleanly clear in the air!
  - High-resolution keyframe PNGs (for Fig. 6 publication montage)
  - Full 200 Hz telemetry NPZ traces (for Fig. 4 mechanics/stress/acceleration time-series curves)
"""
from __future__ import annotations
import json
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
import mujoco as mj
import cv2
import imageio.v2 as imageio

from build_xml import build, OUT_XML
from bucket_kinematics import (
    DT, WHEEL_RADIUS, LEGS, ARM_LEVER, Q0, QREST, ARM0, ARM_LO, ARM_HI, LEG_LO, LEG_HI,
    index_model, back_pose_world, back_align_deg, solve_bucket_back_ik,
    solve_bucket_force_ctrl, gravity_comp_arm, audit_bucket_contacts, support_polygon_margin,
)
from scenarios import ScenarioSpec, TASK_TYPES, local_elevation_profile, build_scenario_model
from controller import plan_events, leg_q_for_chassis_and_ground, brake_wheels, FOOT_XY, RL_STRIDE
from policy_net import load_policy, make_policy_fn

OUT_DIR = Path(__file__).resolve().parent / "results" / "media"
POLICY_PATH = Path(__file__).resolve().parent / "results" / "ppo_multitask" / "best_policy.npz"


def enhance_visual_xml(src_xml: Path, dst_xml: Path) -> Path:
    """Create a bright studio-lit copy of m545_bucket.xml with distinct colors for bucket back vs tip."""
    tree = ET.parse(src_xml)
    root = tree.getroot()

    # Add visual settings & bright daylight skybox/lighting
    vis = root.find("visual")
    if vis is None:
        vis = ET.SubElement(root, "visual")
    gl = vis.find("global")
    if gl is None:
        gl = ET.SubElement(vis, "global")
    gl.set("offwidth", "1280")
    gl.set("offheight", "720")
    hl = vis.find("headlight")
    if hl is None:
        hl = ET.SubElement(vis, "headlight")
    hl.set("ambient", "0.48 0.50 0.54")
    hl.set("diffuse", "0.75 0.75 0.72")
    hl.set("specular", "0.25 0.25 0.25")

    asset = root.find("asset")
    if asset is not None and asset.find("texture[@name='skybox']") is None:
        ET.SubElement(
            asset, "texture", name="skybox", type="skybox", builtin="gradient",
            rgb1="0.82 0.90 0.98", rgb2="0.96 0.97 0.99", width="256", height="256",
        )

    world = root.find("worldbody")
    assert world is not None
    ET.SubElement(world, "light", pos="6 -12 14", dir="-0.2 0.6 -0.8", diffuse="0.9 0.9 0.88", specular="0.2 0.2 0.2", castshadow="false")
    ET.SubElement(world, "light", pos="8 10 12", dir="0 -0.5 -0.8", diffuse="0.45 0.45 0.48", specular="0.1 0.1 0.1", castshadow="false")

    # Color code robot links cleanly for publication visibility
    for body in root.iter("body"):
        bname = body.attrib.get("name", "")
        for g in body.findall("geom"):
            gname = g.attrib.get("name", "")
            if gname == "bucket_back_plate":
                g.set("rgba", "0.10 0.78 0.32 1.0")  # Bright emerald green: flat back support plane
            elif gname == "bucket_edge":
                g.set("rgba", "0.92 0.16 0.16 1.0")  # Vivid red: cutting edge (must stay clear!)
            elif gname.startswith("bucket_sole"):
                g.set("rgba", "0.24 0.28 0.32 1.0")
            elif gname in ("LF", "RF", "LH", "RH"):
                g.set("rgba", "0.14 0.15 0.17 1.0")  # Rubber tire dark gray
            elif bname == "CABIN":
                g.set("rgba", "0.92 0.68 0.08 1.0")  # Menzi Muck yellow cabin
            elif bname in ("BOOM", "DIPPER", "TELE"):
                g.set("rgba", "0.86 0.56 0.06 1.0")  # Excavator arm gold/amber
            elif bname == "BASE":
                g.set("rgba", "0.26 0.30 0.36 1.0")
            elif any(k in bname for k in ("BEAM", "KNUCKLE", "SWIVEL", "ROTATOR", "PARALLEL", "OUTRIGGER")):
                g.set("rgba", "0.35 0.40 0.46 1.0")
            elif bname in ("ROTO_BASE", "ROTO", "ENDEFFECTOR"):
                g.set("rgba", "0.30 0.34 0.40 1.0")

    tree.write(dst_xml, encoding="utf-8", xml_declaration=False)
    return dst_xml


def annotate_frame(
    wide_rgb: np.ndarray,
    zoom_rgb: np.ndarray,
    title: str,
    phase: int,
    t_sec: float,
    tilt_deg: float,
    az: float,
    back_kN: float,
    tip_N: float,
    align_deg: float,
) -> np.ndarray:
    """Compose clean side-by-side split-view frame (wide + bucket-back close-up) with crisp HUD."""
    h = 480
    w_wide = 760
    w_zoom = 520
    left = cv2.resize(wide_rgb, (w_wide, h), interpolation=cv2.INTER_AREA)
    right = cv2.resize(zoom_rgb, (w_zoom, h), interpolation=cv2.INTER_AREA)
    canvas = np.concatenate([left, right], axis=1)

    # Subtle divider line
    cv2.line(canvas, (w_wide, 0), (w_wide, h), (230, 230, 230), 2)

    # Top dark translucent banner
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w_wide + w_zoom, 54), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)

    phase_names = {
        0: "Drive", 1: "Pre-Align", 2: "Soft Touchdown", 3: "Load & Lift",
        4: "Sync Crossing", 5: "Soft Landing", 6: "Unload & Fold", 7: "Park",
    }
    hud_l = f"{title}  |  t={t_sec:5.1f}s  |  Phase {phase}: {phase_names.get(phase, '')}"
    hud_m = f"Tilt={tilt_deg:4.2f} deg   |   |az|={az:4.2f} m/s2"
    hud_r = f"BUCKET-BACK ZOOM  |  Back={back_kN:4.1f} kN  Tip={tip_N:3.0f} N  Align={align_deg:4.2f} deg"

    cv2.putText(canvas, hud_l, (14, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, hud_m, (14, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (130, 235, 175), 1, cv2.LINE_AA)
    cv2.putText(canvas, hud_r, (w_wide + 12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (140, 250, 170), 1, cv2.LINE_AA)
    cv2.putText(canvas, "GREEN = Flat Back Plate   RED = Tip Edge (0 N)", (w_wide + 12, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 235, 235), 1, cv2.LINE_AA)
    return canvas


def record_showcase(name: str, spec: ScenarioSpec, vis_xml: Path, policy_fn, out_dir: Path, render_every: int = 6):
    """Run closed-loop episode, capture 200 Hz telemetry + split-view MP4/GIF + keyframes."""
    m, spawn_gz = build_scenario_model(spec, xml_base=vis_xml)
    idx = index_model(m)
    d = mj.MjData(m)
    fk = mj.MjData(m)
    rng = np.random.default_rng(spec.seed + 99991)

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

    events, _ = plan_events(spec)
    arm_q = ARM0.copy()
    arm_ctrl_prev = gravity_comp_arm(m, d, idx, ARM0)
    legs = QREST.copy()
    cmd_speed = 0.0
    brake_ref = None
    phase = 0; ev_idx = 0; clock = 0.0; dwell = 0.0
    z_descend = 0.35; fz_int = 0.0; fz_cmd_smooth = 12000.0; tele_hold = 0.02
    drive_start_x = 0.0; x_hold = 0.0; anchor_x = 0.0
    retract_start_arm = ARM0.copy(); land_start_z = 0.0; lift_ready_t = None
    cur_wheel_gz = np.full(4, spawn_gz, dtype=np.float64)
    cur_chassis_z = spawn_gz + 0.985
    rl_act = np.zeros(6, dtype=np.float32); last_rl_tick = -999; last_rl_phase = -1
    arm_rate_free = np.array([0.65, 0.38, 0.48, 0.48, 1.8])
    arm_rate_force = np.array([0.90, 0.95, 1.15, 0.65, 2.2])

    # Renderers (wide + close-up)
    r_wide = mj.Renderer(m, height=480, width=760)
    r_zoom = mj.Renderer(m, height=480, width=520)
    vis_opt = mj.MjvOption()
    mj.mjv_defaultOption(vis_opt)
    vis_opt.geomgroup[3] = 1  # Show group-3 rubber tires (LF, RF, LH, RH)!
    cam_wide = mj.MjvCamera(); mj.mjv_defaultCamera(cam_wide)
    cam_wide.azimuth = 90.0; cam_wide.elevation = -14.0; cam_wide.distance = 13.0
    cam_zoom = mj.MjvCamera(); mj.mjv_defaultCamera(cam_zoom)
    cam_zoom.azimuth = 90.0; cam_zoom.elevation = -12.0; cam_zoom.distance = 2.8

    frames = []
    keyframes = {}  # label -> RGB frame
    telemetry = {
        "t": [], "phase": [], "ev_idx": [], "x": [], "z": [],
        "pitch_deg": [], "roll_deg": [], "tilt_deg": [], "az": [],
        "back_kN": [], "tip_kN": [], "align_deg": [],
        "wheel_kN": [], "front_clear": [], "rear_clear": [], "work_kJ": [],
    }
    last_vz = float(d.qvel[2])
    cum_work = 0.0
    substeps = 0

    title_map = {
        "gap": f"Gap Crossing (w={spec.width:.2f}m, d={spec.height:.2f}m)",
        "step_up": f"Step-Up Climbing (h={spec.height:.2f}m)",
        "step_down": f"Step-Down Descent (h={spec.height:.2f}m)",
        "obstacle_wall": f"Wall Obstacle Stepping (w={spec.width:.2f}m, h={spec.height:.2f}m)",
        "obstacle_cyl": f"Cylinder Log/Pipe Stepping (w={spec.width:.2f}m, h={spec.height:.2f}m)",
    }
    title = title_map.get(name, name)

    for tick in range(3600):
        clock += DT
        c = audit_bucket_contacts(m, d, idx)
        centers = d.sensordata[4:16].reshape(4, 3)
        com_xy = d.sensordata[16:18]
        bpos, _ = back_pose_world(m, d, idx)
        rmat = d.xmat[idx["base_body"]]
        true_pitch = float(np.arcsin(np.clip(-rmat[6], -1.0, 1.0)))
        true_roll = float(np.arctan2(rmat[7], rmat[8]))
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

        if policy_fn is not None and has_ev and phase in (2, 3, 4, 5):
            if phase != last_rl_phase or (tick - last_rl_tick) >= RL_STRIDE:
                prof = local_elevation_profile(spec, float(d.qpos[0]), float(cur_wheel_gz[sup_legs].mean()), rng)
                task_oh = np.array([float(spec.task == t) for t in TASK_TYPES], dtype=np.float32)
                phase_oh = np.array([float(phase == p) for p in (2, 3, 4, 5)], dtype=np.float32)
                wb_all = centers[:, 2] - WHEEL_RADIUS
                state_vec = np.array([
                    float(ev.axle), true_pitch / 0.15, true_roll / 0.15, pitch_rate / 0.30,
                    float(d.qvel[0]) / 0.40, float(d.qvel[2]) / 0.30,
                    float(ev.clear_z - wb_all[lift_legs].min()) / 0.50,
                    float(ev.cross_wheel_x - centers[lift_legs, 0].mean()) / 2.0,
                    float(c["back_fz"]) / 80000.0, float(c["back_fx"]) / 30000.0,
                    back_align_deg(m, d, idx) / 15.0,
                    float(c["wheel_fz"][sup_legs[0]]) / 60000.0,
                    float(c["wheel_fz"][sup_legs[1]]) / 60000.0,
                    float(c["wheel_fz"][lift_legs].mean()) / 60000.0,
                    (float(d.qpos[2]) - ev.chassis_z_target) / 0.50,
                    float(bpos[0] - d.qpos[0]) / 5.0,
                ], dtype=np.float32)
                obs = np.concatenate([prof, task_oh, phase_oh, state_vec]).astype(np.float32)
                rl_act = policy_fn(obs)
                last_rl_tick = tick; last_rl_phase = phase
        elif phase not in (2, 3, 4, 5):
            rl_act[:] = 0.0

        a_clear = 0.08 * float(rl_act[0]); a_chz = 0.08 * float(rl_act[1])
        a_fz = 14000.0 * float(rl_act[2]); a_vx = 0.09 * float(rl_act[3])
        a_fx = 12000.0 * float(rl_act[4]); a_land = 0.05 * float(rl_act[5])

        desired_speed = 0.0; next_phase = phase; use_force_mode = False; arm_tgt = ARM0.copy()
        lvl_corr = +0.95 * np.clip((FOOT_XY[:, 0] * true_pitch - FOOT_XY[:, 1] * true_roll) / ARM_LEVER, -0.18, 0.18)
        stance = leg_q_for_chassis_and_ground(cur_chassis_z, cur_wheel_gz, lvl_corr)

        if phase == 0:
            desired_speed = 0.28
            if not has_ev:
                if d.qpos[0] >= spec.goal_x:
                    desired_speed = 0.0; next_phase = 7
            else:
                if ev.kind == "obstacle":
                    cur_chassis_z += np.clip(ev.chassis_z_target - cur_chassis_z, -0.08 * DT, 0.08 * DT)
                rem_stop = ev.stop_wheel_x - float(centers[lift_legs, 0].mean())
                if rem_stop < 0.40:
                    desired_speed = float(np.clip(0.65 * rem_stop, 0.0, 0.28))
                if rem_stop <= 0.02:
                    desired_speed = 0.0
                    if abs(d.qvel[0]) < 0.03 and abs(cmd_speed) < 0.02:
                        anchor_x = float(np.clip(ev.bucket_x, d.qpos[0] + 3.65, d.qpos[0] + 5.55)) if ev.axle == 0 else float(np.clip(ev.bucket_x, d.qpos[0] - 4.30, d.qpos[0] - 3.20))
                        x_hold = float(d.qpos[0]); next_phase = 1
        elif phase == 1:
            if abs(d.qpos[idx["arm_qpos"][0]] - yaw_tgt) > 0.12:
                arm_tgt = ARM0.copy(); arm_tgt[0] = yaw_tgt
            else:
                z_hover = ev.bucket_z + 0.30
                arm_tgt, _, _ = solve_bucket_back_ik(m, d, fk, idx, arm_q, np.array([anchor_x, z_hover]), yaw_tgt, use_tele=True, iters=22)
                if np.linalg.norm(bpos[[0, 2]] - np.array([anchor_x, z_hover])) < 0.07 and back_align_deg(m, d, idx) < 3.5 and arm_vel < 0.15:
                    z_descend = float(bpos[2]); x_hold = float(d.qpos[0]); next_phase = 2
        elif phase == 2:
            if c["back_fz"] < 2500.0:
                z_descend = max(ev.bucket_z - 0.06, z_descend - 0.14 * DT)
                arm_tgt, _, _ = solve_bucket_back_ik(m, d, fk, idx, arm_q, np.array([anchor_x, z_descend]), yaw_tgt, use_tele=True, iters=16)
                fz_cmd_smooth = 10000.0; tele_hold = float(d.qpos[idx["arm_qpos"][3]])
            else:
                use_force_mode = True
                fz_des = float(np.clip(22000.0 + 0.5 * a_fz, 12000.0, 38000.0))
                fz_cmd_smooth += np.clip(fz_des - fz_cmd_smooth, -25000.0 * DT, 25000.0 * DT)
                fx_des = float(np.clip((x_hold - d.qpos[0]) * 45000.0 - d.qvel[0] * 25000.0, -20000.0, 20000.0))
                arm_ref = d.qpos[idx["arm_qpos"]].copy(); arm_ref[3] = tele_hold
                arm_tgt = solve_bucket_force_ctrl(m, d, idx, arm_ref, fx_des, fz_cmd_smooth, yaw_tgt)
                dwell = dwell + DT if (c["back_fz"] > 14000.0 and abs(true_pitch) < np.radians(5.0)) else 0.0
                if dwell >= 0.20:
                    fz_int = 0.0; fz_cmd_smooth = max(16000.0, min(35000.0, float(c["back_fz"])))
                    tele_hold = float(d.qpos[idx["arm_qpos"][3]]); lift_ready_t = None; x_hold = float(d.qpos[0]); next_phase = 3
        elif phase == 3:
            axle_x_sup = float(centers[sup_legs, 0].mean())
            denom = bpos[0] - axle_x_sup if abs(bpos[0] - axle_x_sup) >= 0.5 else (4.0 if ev.axle == 0 else -4.0)
            grav = float(np.clip(idx["total_weight"] * (com_xy[0] - axle_x_sup) / denom, 18000.0, 98000.0))
            if lift_ready_t is None and (c["back_fz"] >= 0.78 * grav or clock >= 1.6):
                lift_ready_t = clock
            if lift_ready_t is not None:
                cur_chassis_z += np.clip((ev.chassis_z_target + a_chz) - cur_chassis_z, -0.12 * DT, 0.12 * DT)
            blend = min(1.0, clock / 1.2); pitch_err = pitch_sign * true_pitch
            fz_int = float(np.clip(fz_int + pitch_err * 150000.0 * DT, -22000.0, 32000.0))
            fz_des = float(np.clip((1.0 - blend) * 20000.0 + blend * (grav + fz_int + 280000.0 * pitch_err + 70000.0 * pitch_sign * pitch_rate + 40000.0 * (cur_chassis_z - d.qpos[2]) - 22000.0 * d.qvel[2] + a_fz), 14000.0, 115000.0))
            fz_cmd_smooth += np.clip(fz_des - fz_cmd_smooth, -48000.0 * DT, 48000.0 * DT)
            fx_des = float(np.clip((x_hold - d.qpos[0]) * 55000.0 - d.qvel[0] * 28000.0, -24000.0, 24000.0))
            use_force_mode = True
            arm_ref = d.qpos[idx["arm_qpos"]].copy(); arm_ref[3] = tele_hold
            arm_tgt = solve_bucket_force_ctrl(m, d, idx, arm_ref, fx_des, fz_cmd_smooth, yaw_tgt)
            stance = leg_q_for_chassis_and_ground(cur_chassis_z, cur_wheel_gz, lvl_corr)
            z_tgt_wheel = ev.clear_z + a_clear
            if lift_ready_t is not None:
                wb = centers[lift_legs, 2] - WHEEL_RADIUS
                z_ramp = min(z_tgt_wheel, ev.start_wheel_z + 0.24 * (clock - lift_ready_t))
                stance[lift_legs] = np.clip(legs[lift_legs] - np.clip(1.8 * (z_ramp - wb), -0.10, 0.16) / ARM_LEVER[lift_legs], LEG_LO[lift_legs], LEG_HI[lift_legs])
                dwell = dwell + DT if (c["wheel_fz"][lift_legs].max() < 250.0 and wb.min() >= z_tgt_wheel - 0.035) else 0.0
                if dwell >= 0.15:
                    drive_start_x = float(d.qpos[0]); tele_hold = float(d.qpos[idx["arm_qpos"][3]]); next_phase = 4
        elif phase == 4:
            desired_speed = float(np.clip((0.17 if ev.axle == 0 else 0.15) + a_vx, 0.08, 0.26))
            cur_chassis_z += np.clip((ev.chassis_z_target + a_chz) - cur_chassis_z, -0.10 * DT, 0.10 * DT)
            axle_x_sup = float(centers[sup_legs, 0].mean())
            denom = bpos[0] - axle_x_sup if abs(bpos[0] - axle_x_sup) >= 0.5 else (4.0 if ev.axle == 0 else -4.0)
            grav = float(np.clip(idx["total_weight"] * (com_xy[0] - axle_x_sup) / denom, 15000.0, 98000.0))
            pitch_err = pitch_sign * true_pitch
            fz_int = float(np.clip(fz_int + pitch_err * 130000.0 * DT, -22000.0, 32000.0))
            fz_des = float(np.clip(grav + fz_int + 280000.0 * pitch_err + 70000.0 * pitch_sign * pitch_rate + 40000.0 * (cur_chassis_z - d.qpos[2]) - 22000.0 * d.qvel[2] + a_fz, 14000.0, 115000.0))
            fz_cmd_smooth += np.clip(fz_des - fz_cmd_smooth, -48000.0 * DT, 48000.0 * DT)
            ref_x = drive_start_x + desired_speed * clock
            fx_des = float(np.clip((desired_speed - d.qvel[0]) * 30000.0 + (ref_x - d.qpos[0]) * 24000.0 + a_fx, -28000.0, 28000.0))
            if ev.axle == 1 and d.qpos[idx["arm_qpos"][2]] < 1.25:
                tele_hold = float(min(ARM_HI[3], tele_hold + 0.32 * DT))
            elif ev.axle == 0 and tele_hold > 0.04 and abs(bpos[0] - d.qpos[0]) < 4.5:
                tele_hold = float(max(ARM_LO[3], tele_hold - 0.25 * DT))
            use_force_mode = True
            arm_ref = d.qpos[idx["arm_qpos"]].copy(); arm_ref[3] = tele_hold
            arm_tgt = solve_bucket_force_ctrl(m, d, idx, arm_ref, fx_des, fz_cmd_smooth, yaw_tgt)
            stance = leg_q_for_chassis_and_ground(cur_chassis_z, cur_wheel_gz, lvl_corr)
            wb = centers[lift_legs, 2] - WHEEL_RADIUS
            stance[lift_legs] = np.clip(legs[lift_legs] - np.clip(1.8 * (ev.clear_z + a_clear - wb), -0.08, 0.14) / ARM_LEVER[lift_legs], LEG_LO[lift_legs], LEG_HI[lift_legs])
            if float(centers[lift_legs, 0].min()) >= ev.cross_wheel_x:
                desired_speed = 0.0; x_hold = float(d.qpos[0]); land_start_z = float(wb.min()); next_phase = 5
        elif phase == 5:
            cur_chassis_z += np.clip(ev.post_chassis_z - cur_chassis_z, -0.10 * DT, 0.10 * DT)
            wb = centers[lift_legs, 2] - WHEEL_RADIUS
            z_land_ref = max(ev.end_wheel_z - 0.03, land_start_z - float(np.clip(0.15 + a_land, 0.07, 0.25)) * clock)
            axle_x_sup = float(centers[sup_legs, 0].mean())
            denom = bpos[0] - axle_x_sup if abs(bpos[0] - axle_x_sup) >= 0.5 else (4.0 if ev.axle == 0 else -4.0)
            grav = float(np.clip(idx["total_weight"] * (com_xy[0] - axle_x_sup) / denom, 15000.0, 98000.0))
            wheels_touching = bool(c["wheel_fz"][lift_legs].min() > 2500.0 or (clock > 4.5 and wb.min() <= ev.end_wheel_z + 0.05))
            if not wheels_touching:
                pitch_err = pitch_sign * true_pitch
                fz_des = float(np.clip(grav + 220000.0 * pitch_err + 65000.0 * pitch_sign * pitch_rate + 35000.0 * (cur_chassis_z - d.qpos[2]) - 22000.0 * d.qvel[2] + 0.5 * a_fz, 12000.0, 105000.0))
            else:
                fz_des = max(1000.0, fz_cmd_smooth - 36000.0 * DT)
            fz_cmd_smooth += np.clip(fz_des - fz_cmd_smooth, -40000.0 * DT, 40000.0 * DT)
            fx_des = float(np.clip((x_hold - d.qpos[0]) * 40000.0 - d.qvel[0] * 25000.0, -18000.0, 18000.0))
            use_force_mode = True
            arm_ref = d.qpos[idx["arm_qpos"]].copy(); arm_ref[3] = tele_hold
            arm_tgt = solve_bucket_force_ctrl(m, d, idx, arm_ref, fx_des, fz_cmd_smooth, yaw_tgt)
            cur_wheel_gz_tmp = cur_wheel_gz.copy(); cur_wheel_gz_tmp[lift_legs] = ev.end_wheel_z
            stance = leg_q_for_chassis_and_ground(cur_chassis_z, cur_wheel_gz_tmp, lvl_corr)
            if not wheels_touching:
                stance[lift_legs] = np.clip(legs[lift_legs] - np.clip(1.8 * (z_land_ref - wb), -0.14, 0.10) / ARM_LEVER[lift_legs], LEG_LO[lift_legs], LEG_HI[lift_legs])
            unloaded = (c["back_fz"] < 14000.0) or (clock > 6.5 and wheels_touching)
            dwell = dwell + DT if (c["wheel_fz"][lift_legs].min() > 5000.0 and c["wheel_fz"][sup_legs].min() > 5000.0 and abs(d.qvel[2]) < 0.08 and unloaded) else 0.0
            if dwell >= 0.25:
                cur_wheel_gz[lift_legs] = ev.end_wheel_z; cur_chassis_z = ev.post_chassis_z
                retract_start_arm = d.qpos[idx["arm_qpos"]].copy(); arm_q = retract_start_arm.copy(); next_phase = 6
        elif phase == 6:
            if clock < 0.8 or c["back_fz"] > 500.0:
                arm_tgt = retract_start_arm.copy()
                arm_tgt[1] = max(ARM_LO[1], retract_start_arm[1] - 0.35 * clock)
                arm_tgt[3] = max(ARM_LO[3], retract_start_arm[3] - 0.40 * clock)
            else:
                arm_tgt = ARM0.copy()
                folded = abs(d.qpos[idx["arm_qpos"][1]] - ARM0[1]) < 0.18 and abs(d.qpos[idx["arm_qpos"][2]] - ARM0[2]) < 0.22 and d.qpos[idx["arm_qpos"][3]] < 0.15
                if not folded:
                    arm_tgt[0] = retract_start_arm[0]
                if folded and abs(d.qpos[idx["arm_qpos"][0]] - ARM0[0]) < 0.10:
                    ev_idx += 1; next_phase = 0
        elif phase == 7:
            dwell = dwell + DT if (c["wheel_fz"].min() > 5000.0 and c["back_fz"] < 500.0 and np.linalg.norm(d.qvel[:6]) < 0.06) else 0.0
            if dwell >= 0.5:
                break

        if use_force_mode:
            arm_ctrl = arm_ctrl_prev + np.clip(arm_tgt - arm_ctrl_prev, -arm_rate_force * DT, arm_rate_force * DT)
            arm_q = d.qpos[idx["arm_qpos"]].copy()
        else:
            arm_q = arm_q + np.clip(arm_tgt - arm_q, -arm_rate_free * DT, arm_rate_free * DT)
            arm_ctrl_raw = gravity_comp_arm(m, d, idx, arm_q)
            arm_ctrl = arm_ctrl_prev + np.clip(arm_ctrl_raw - arm_ctrl_prev, -arm_rate_free * DT, arm_rate_free * DT)
        arm_ctrl_prev = arm_ctrl.copy()

        legs = np.clip(legs + np.clip(stance - legs, -(0.26 if phase in (3, 4, 5) else 0.18) * DT, (0.26 if phase in (3, 4, 5) else 0.18) * DT), LEG_LO, LEG_HI)
        cmd_speed = cmd_speed + np.clip(desired_speed - cmd_speed, -0.35 * DT, 0.22 * DT)
        heading = float(np.arctan2(rmat[3], rmat[0]))
        vy_cmd = float(np.clip(-0.45 * d.qpos[1] - 0.40 * heading, -0.10, 0.10)) if cmd_speed > 0.03 else 0.0
        omega_cmd = float(np.clip(-0.65 * heading, -0.08, 0.08)) if cmd_speed > 0.03 else 0.0
        vx_w = cmd_speed - omega_cmd * FOOT_XY[:, 1]; vy_w = vy_cmd + omega_cmd * FOOT_XY[:, 0]
        steer_tgt = np.clip(np.arctan2(vy_w, np.maximum(vx_w, 0.04)), -0.60, 0.60)
        steer_cmd = d.ctrl[8:12] + np.clip(steer_tgt - d.ctrl[8:12], -0.45 * DT, 0.45 * DT)
        d.ctrl[:8:2] = legs; d.ctrl[8:12] = steer_cmd
        d.ctrl[1:8:2] = (vx_w * np.cos(steer_cmd) + vy_w * np.sin(steer_cmd)) / WHEEL_RADIUS
        d.ctrl[16:21] = arm_ctrl
        if abs(cmd_speed) < 1e-4:
            if brake_ref is None: brake_ref = d.qpos[idx["wheel_qpos"]].copy()
            brake_wheels(d, idx["wheel_qpos"], brake_ref)
            if has_ev and phase in (3, 4):
                for wl in lift_legs: d.ctrl[1 + 2 * wl] = 0.0
        else:
            brake_ref = None
            if has_ev and phase == 4:
                for wl in lift_legs: d.ctrl[1 + 2 * wl] = 0.0

        tick_az = 0.0
        for _ in range(10):
            mj.mj_step(m, d)
            substeps += 1
            vz = float(d.qvel[2])
            tick_az = max(tick_az, abs(vz - last_vz) / m.opt.timestep)
            last_vz = vz
            cum_work += float(np.maximum(0.0, d.actuator_force * d.actuator_velocity).sum() * m.opt.timestep / 1000.0)

        cs = audit_bucket_contacts(m, d, idx)
        rm = d.xmat[idx["base_body"]]
        t_now = substeps * m.opt.timestep
        tilt_now = float(np.degrees(np.arccos(np.clip(rm[8], -1.0, 1.0))))
        pitch_now = float(np.degrees(np.arcsin(np.clip(-rm[6], -1.0, 1.0))))
        roll_now = float(np.degrees(np.arctan2(rm[7], rm[8])))
        al_now = back_align_deg(m, d, idx)
        ctrs = d.sensordata[4:16].reshape(4, 3)

        telemetry["t"].append(t_now); telemetry["phase"].append(phase); telemetry["ev_idx"].append(ev_idx)
        telemetry["x"].append(float(d.qpos[0])); telemetry["z"].append(float(d.qpos[2]))
        telemetry["pitch_deg"].append(pitch_now); telemetry["roll_deg"].append(roll_now); telemetry["tilt_deg"].append(tilt_now)
        telemetry["az"].append(tick_az); telemetry["back_kN"].append(cs["back_fz"] / 1000.0)
        telemetry["tip_kN"].append(cs["tip_fz"] / 1000.0); telemetry["align_deg"].append(al_now)
        telemetry["wheel_kN"].append((cs["wheel_fz"] / 1000.0).tolist())
        telemetry["front_clear"].append(float((ctrs[:2, 2] - WHEEL_RADIUS).min()))
        telemetry["rear_clear"].append(float((ctrs[2:, 2] - WHEEL_RADIUS).min()))
        telemetry["work_kJ"].append(cum_work)

        # Render video frame every `render_every` control ticks (0.3s sim -> ~20 fps = 6x speedup!)
        if tick % render_every == 0:
            bp, _ = back_pose_world(m, d, idx)
            cam_wide.lookat[:] = [float(d.qpos[0]) + 0.6, 0.0, float(d.qpos[2]) + 0.1]
            cam_zoom.lookat[:] = [float(bp[0]), 0.0, float(bp[2]) + 0.15]
            r_wide.update_scene(d, camera=cam_wide, scene_option=vis_opt)
            w_img = r_wide.render()
            r_zoom.update_scene(d, camera=cam_zoom, scene_option=vis_opt)
            z_img = r_zoom.render()
            comp = annotate_frame(w_img, z_img, title, phase, t_now, tilt_now, tick_az, cs["back_fz"] / 1000.0, cs["tip_fz"], al_now)
            frames.append(comp)

            # Capture keyframe snapshots at representative moments!
            if ev_idx == 0 and phase == 2 and "front_touchdown" not in keyframes and cs["back_fz"] > 10000.0:
                keyframes["front_touchdown"] = (w_img.copy(), z_img.copy())
            if ev_idx == 0 and phase == 4 and "front_cross" not in keyframes and clock > 2.5:
                keyframes["front_cross"] = (w_img.copy(), z_img.copy())
            if ev_idx == 1 and phase == 4 and "rear_cross" not in keyframes and clock > 2.5:
                keyframes["rear_cross"] = (w_img.copy(), z_img.copy())
            if phase == 7 and "parked" not in keyframes:
                keyframes["parked"] = (w_img.copy(), z_img.copy())

        if next_phase != phase:
            phase = next_phase; clock = 0.0; dwell = 0.0

    r_wide.close(); r_zoom.close()

    # Save telemetry NPZ
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / f"telemetry_{name}.npz",
        **{k: np.asarray(v, dtype=np.float32) for k, v in telemetry.items()},
        meta_json=json.dumps(spec.to_dict()),
    )

    # Save MP4 (crisp H.264) & GIF (lightweight preview)
    mp4_path = out_dir / f"demo_{name}.mp4"
    with imageio.get_writer(str(mp4_path), fps=20, codec="libx264", quality=7, macro_block_size=1) as w:
        for fr in frames:
            w.append_data(fr)

    gif_path = out_dir / f"demo_{name}.gif"
    gif_frames = [cv2.resize(fr, (640, 240), interpolation=cv2.INTER_AREA) for fr in frames[::2]]
    imageio.mimsave(str(gif_path), gif_frames, fps=10, loop=0)

    # Save keyframes
    kf_dir = out_dir / "keyframes" / name
    kf_dir.mkdir(parents=True, exist_ok=True)
    for kname, (wi, zi) in keyframes.items():
        imageio.imwrite(str(kf_dir / f"{kname}_wide.png"), wi)
        imageio.imwrite(str(kf_dir / f"{kname}_zoom.png"), zi)

    print(f"Rendered {name:14s}: {len(frames)} frames -> {mp4_path.name}, {gif_path.name}, {len(keyframes)} keyframes", flush=True)


def main():
    if not OUT_XML.exists():
        build(out=OUT_XML)
    vis_xml = OUT_DIR / "m545_bucket_visual.xml"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    enhance_visual_xml(OUT_XML, vis_xml)
    pol = make_policy_fn(load_policy(POLICY_PATH), deterministic=True)

    showcases = [
        ("gap", ScenarioSpec(task="gap", width=0.85, height=0.80, bank_rise=0.06, station=7.0, goal_x=12.5, seed=901)),
        ("step_up", ScenarioSpec(task="step_up", height=0.65, station=6.2, goal_x=11.2, seed=902)),
        ("step_down", ScenarioSpec(task="step_down", height=0.65, station=6.2, goal_x=11.2, seed=903)),
        ("obstacle_wall", ScenarioSpec(task="obstacle", width=0.75, height=0.52, shape="wall", station=7.0, goal_x=12.5, seed=904)),
        ("obstacle_cyl", ScenarioSpec(task="obstacle", width=0.55, height=0.52, shape="cylinder", station=7.0, goal_x=12.5, seed=905)),
    ]
    for name, sp in showcases:
        record_showcase(name, sp, vis_xml, pol, OUT_DIR)


if __name__ == "__main__":
    main()

