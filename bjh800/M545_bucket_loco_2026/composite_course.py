"""
45 m Continuous Multi-Feature Closed-Loop Extreme Locomotion Course.

Chains ALL 4 extreme obstacle archetypes in ONE uninterrupted MuJoCo episode
(zero resets, zero human intervention) using the EXACT unified controller.run_episode()
+ frozen 45D->6D PPO policy + Physics-Informed Feasibility Mask:
  1. Concrete Wall Obstacle  : x =  6.50 m, w = 0.65 m, h = 0.42 m
  2. Deep Trench (Gap)       : x = 14.50 m, w = 0.78 m, depth = 0.85 m
  3. Vertical Step-Up Ledge  : x = 22.50 m, h = 0.52 m (deck x in [22.5, 32.5] m)
  4. Vertical Step-Down      : x = 32.50 m, h = 0.52 m (back down to z = 0.0 m)
  5. Cylinder Timber Log     : x = 40.00 m, w = 0.46 m, h = 0.46 m
  6. Autonomous Final Park   : x = 46.50 m
"""
from __future__ import annotations
import json
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
import mujoco as mj

from build_xml import build, OUT_XML
from scenarios import ScenarioSpec, feasibility_mask
import controller
from policy_net import load_policy, make_policy_fn

OUT_DIR = Path(__file__).resolve().parent / "results" / "composite"

COURSE_FEATURES = [
    dict(kind="obstacle", shape="wall", station=6.50, width=0.65, height=0.42, label="Wall (0.65x0.42m)"),
    dict(kind="gap", shape="trench", station=14.50, width=0.78, height=0.85, label="Trench (w=0.78m)"),
    dict(kind="step_up", shape="ledge", station=22.50, width=10.0, height=0.52, label="Step-Up (h=0.52m)"),
    dict(kind="step_down", shape="ledge", station=32.50, width=10.0, height=0.52, label="Step-Down (h=0.52m)"),
    dict(kind="obstacle", shape="cylinder", station=40.00, width=0.46, height=0.46, label="Log (d=0.46m)"),
]
GOAL_X = 46.50


def course_surface_z(x: np.ndarray | float) -> np.ndarray:
    xa = np.asarray(x, dtype=np.float64)
    z = np.zeros_like(xa)
    z = np.where((xa >= 6.50 - 0.325) & (xa <= 6.50 + 0.325), 0.42, z)
    z = np.where((xa >= 14.50 - 0.39) & (xa <= 14.50 + 0.39), -0.85, z)
    z = np.where((xa >= 22.50) & (xa <= 32.50), 0.52, z)
    r = 0.23
    dx = np.abs(xa - 40.00)
    z = np.where(dx < r, r + np.sqrt(np.maximum(0.0, r * r - dx * dx)), z)
    return z


def build_composite_model(xml_base: Path = OUT_XML) -> tuple[mj.MjModel, float]:
    if not xml_base.is_file():
        build(xml_base)
    root = ET.parse(xml_base).getroot()
    wb = root.find("worldbody")
    for g in list(wb.findall("geom")):
        wb.remove(g)

    fric = "0.88 0.01 0.002"

    def add_box(name, cx, cy, cz, hx, hy, hz, rgba, contype="1"):
        ET.SubElement(
            wb, "geom",
            name=name, type="box",
            pos=f"{cx:.4f} {cy:.4f} {cz:.4f}",
            size=f"{hx:.4f} {hy:.4f} {hz:.4f}",
            contype=contype, conaffinity="3", friction=fric, rgba=rgba,
        )

    add_box("ground_1", 3.055, 0.0, -0.50, 11.055, 10.0, 0.50, "0.60 0.55 0.45 1")
    add_box("trench_floor", 14.50, 0.0, -1.35, 0.50, 10.0, 0.50, "0.35 0.30 0.24 1")
    add_box("ground_2", 36.445, 0.0, -0.50, 21.555, 10.0, 0.50, "0.60 0.55 0.45 1")
    add_box("obs_wall", 6.50, 0.0, 0.21, 0.325, 5.5, 0.21, "0.52 0.50 0.47 1")
    add_box("deck_platform", 27.50, 0.0, 0.26, 5.00, 6.0, 0.26, "0.58 0.54 0.46 1")
    r = 0.23
    ET.SubElement(
        wb, "geom",
        name="obs_log", type="cylinder",
        pos=f"40.0000 0.0000 {r:.4f}",
        size=f"{r:.4f} 5.5000",
        euler="1.5707963 0 0",
        contype="1", conaffinity="3", friction=fric, rgba="0.48 0.31 0.16 1",
    )

    xml_str = ET.tostring(root, encoding="unicode")
    return mj.MjModel.from_xml_string(xml_str), 0.0


def plan_composite_events():
    events = []
    iam_audit = []
    for feat in COURSE_FEATURES:
        spec = ScenarioSpec(task=feat["kind"], width=feat["width"], height=feat["height"], shape=feat["shape"], station=feat["station"])
        mask, mode = feasibility_mask(spec)
        assert mode != "reject", f"Feature {feat} rejected by IAM!"
        iam_audit.append(dict(label=feat["label"], kind=feat["kind"], mode=mode, mask=mask.tolist()))
        evs, _ = controller.plan_events(spec)
        events.extend(evs)
    return events, iam_audit


def run_composite_course(policy_path: Path, trace_stride: int = 10) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    events, iam_audit = plan_composite_events()
    w = load_policy(policy_path)
    pol = make_policy_fn(w, deterministic=True)
    spec = ScenarioSpec(task="obstacle", width=0.65, height=0.42, station=6.50, goal_x=GOAL_X, friction=0.88)

    orig_build = controller.build_scenario_model
    orig_elev = controller.local_elevation_profile

    def _comp_build(_sp):
        return build_composite_model()

    def _comp_elev(_sp, base_x, base_gz, rng=None):
        xs = base_x + np.linspace(-4.0, 6.0, 21)
        return np.clip(course_surface_z(xs) - base_gz, -1.5, 1.5).astype(np.float32)

    controller.build_scenario_model = _comp_build
    controller.local_elevation_profile = _comp_elev
    try:
        res = controller.run_episode(
            spec, policy=pol, max_ticks=14000, trace_stride=trace_stride,
            events_override=events, mode_override="composite",
        )
    finally:
        controller.build_scenario_model = orig_build
        controller.local_elevation_profile = orig_elev

    trace_rows = res.pop("trace", [])
    res.pop("traj", None)

    m_tmp, _ = build_composite_model()
    jnames = [mj.mj_id2name(m_tmp, mj.mjtObj.mjOBJ_JOINT, m_tmp.actuator_trnid[i, 0]) for i in range(m_tmp.nu)]
    tu_mat = np.array([r["tau_util"] for r in trace_rows]) if trace_rows else np.zeros((1, m_tmp.nu))

    # Pack trace into compressed npz
    packed = {
        k: np.asarray([r[k] for r in trace_rows])
        for k in ["t", "phase", "ev_idx", "qpos", "x", "y", "z", "tilt_deg", "az", "back_fz", "tip_fz", "wheel_fz", "align_deg", "y_spread", "steer_max_deg"]
    }
    packed["tau_util_max"] = np.max(tu_mat, axis=1)
    np.savez_compressed(OUT_DIR / "composite_trace.npz", **packed)

    summary = dict(
        ok=res["ok"],
        done=res["done"],
        reason=res["reason"],
        course_length_m=GOAL_X,
        final_x_m=round(float(packed["x"][-1]), 2) if len(trace_rows) else 0.0,
        max_abs_y_m=round(float(np.max(np.abs(packed["y"]))), 3) if len(trace_rows) else 0.0,
        events_total=len(events),
        seconds=res["seconds"],
        work_kJ=res["work_kJ"],
        peak_tilt_deg=res["peak_tilt"],
        tilt_rms_deg=res["tilt_rms"],
        peak_az_ms2=res["peak_az"],
        min_margin_cm=res["min_margin_cm"],
        back_contact_ratio_pct=round(100.0 * res["back_contact_ratio"], 2),
        tip_max_N=res["tip_max_N"],
        wrist_max_N=res["wrist_max_N"],
        align_rms_deg=res["align_rms_deg"],
        max_y_spread_m=res["max_y_spread_m"],
        slip_rms=res["slip_rms"],
        steer_max_deg=res["steer_max_deg"],
        steer_rms_deg=res["steer_rms_deg"],
        obs_collision_ticks=res["obs_collision_ticks"],
        other_body_ticks=res["other_body_ticks"],
        tau_util_peak_pct={jnames[i]: round(100.0 * float(np.max(tu_mat[:, i])), 1) for i in range(len(jnames))},
        iam_audit=iam_audit,
        features=COURSE_FEATURES,
    )
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print("45m COMPOSITE COURSE SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    pol = Path(__file__).resolve().parent / "results" / "ppo_multitask_s2026" / "best_policy.npz"
    if not pol.is_file():
        pol = Path(__file__).resolve().parent / "results" / "ppo_multitask" / "best_policy.npz"
    run_composite_course(pol)
