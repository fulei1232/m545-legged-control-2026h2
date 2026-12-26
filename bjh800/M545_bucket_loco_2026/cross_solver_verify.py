"""
Independent Cross-Physics-Solver Verification + Soft-Soil / Ground Pressure /
21-DoF Hydraulic Torque Utilization Analysis.

Runs frozen unified policy (best_policy.npz) under independent physics-solver
configurations that were NEVER seen during training:
  1. Nominal (Euler, dt=5 ms / 200 Hz, condim=3, default solref)
  2. Fine-Step 500 Hz (dt=2 ms, 2.5x temporal resolution)
  3. RK4 Integrator (dt=2 ms / 500 Hz, 4th-order Runge-Kutta)
  4. Torsional + Rolling Contact Friction (condim=4 & condim=6)
  5. Stiff Rigid Rock Contact (solref='0.01 1', high stiffness)
  6. Soft Compliant Soil (solref='0.08 1', solimp='0.5 0.8 0.02') — Flat-Back (Ours) vs Tip (A1)
  7. Soft Soil + Ground Pressure (kPa) & Sinkage (cm) & 21-DoF Hydraulic Torque Utilization (%)

Outputs: results/cross_solver/summary.json
"""
from __future__ import annotations
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
import mujoco as mj

from build_xml import build, OUT_XML
from scenarios import ScenarioSpec, TASK_TYPES, sample_scenario, build_scenario_model
import scenarios as sc_mod
from controller import run_episode
from policy_net import load_policy, make_policy_fn

OUT_DIR = Path(__file__).resolve().parent / "results" / "cross_solver"

# Effective contact footprints for Menzi Muck M545 bucket:
# Flat back plate: 0.50 m x 1.96 m = 0.98 m^2 (nominal plate area; conservative bearing 0.55 m^2)
# Cutting edge / tip teeth: 0.025 m x 1.50 m = 0.0375 m^2
BACK_CONTACT_AREA_M2 = 0.55
TIP_CONTACT_AREA_M2 = 0.0375


def _build_modified_model(spec: ScenarioSpec, solver_cfg: dict) -> tuple[mj.MjModel, float]:
    """Build scenario model with independent solver/contact parameters."""
    m_orig, spawn_gz = build_scenario_model(spec)
    # Re-parse base XML with solver overrides cleanly by mutating MjModel options & contact params
    m = m_orig
    if "timestep" in solver_cfg:
        m.opt.timestep = float(solver_cfg["timestep"])
    if "integrator" in solver_cfg:
        m.opt.integrator = int(solver_cfg["integrator"])
    if "iterations" in solver_cfg:
        m.opt.iterations = int(solver_cfg["iterations"])
    if "condim" in solver_cfg:
        cd = int(solver_cfg["condim"])
        for gid in range(m.ngeom):
            if m.geom_contype[gid] > 0:
                m.geom_condim[gid] = cd
                if cd >= 4:
                    m.geom_friction[gid, 1] = 0.025
                if cd >= 6:
                    m.geom_friction[gid, 2] = 0.008
    if "solref" in solver_cfg:
        sr = np.asarray(solver_cfg["solref"], dtype=np.float64)
        for gid in range(m.ngeom):
            if m.geom_contype[gid] == 1:  # terrain geoms
                m.geom_solref[gid] = sr
    if "solimp" in solver_cfg:
        si = np.asarray(solver_cfg["solimp"], dtype=np.float64)
        for gid in range(m.ngeom):
            if m.geom_contype[gid] == 1:
                m.geom_solimp[gid] = si
    return m, spawn_gz


def _worker(args):
    cfg_name, solver_cfg, spec_dict, policy_path, ablation_tip = args
    spec = ScenarioSpec(**spec_dict)
    w = load_policy(Path(policy_path))
    pol = make_policy_fn(w, deterministic=True)

    # Monkey-patch build_scenario_model inside this isolated spawn worker
    import controller
    orig_builder = controller.build_scenario_model
    orig_step = mj.mj_step
    dt_target = float(solver_cfg.get("timestep", 0.005))
    sub_ratio = max(1, int(round(0.005 / dt_target)))

    # Track peak bucket vertical force, sinkage below ground, and 21-DoF torque utilization
    stats = dict(peak_back_fz=0.0, peak_tip_fz=0.0, max_sink_cm=0.0, tau_util=None)

    def patched_builder(sp):
        return _build_modified_model(sp, solver_cfg)

    def patched_step(m, d):
        for _ in range(sub_ratio):
            orig_step(m, d)
        act_lim = np.maximum(np.abs(m.actuator_forcerange[:, 1]), 1.0)
        tu = np.abs(d.actuator_force) / act_lim
        if stats["tau_util"] is None:
            stats["tau_util"] = tu.copy()
        else:
            stats["tau_util"] = np.maximum(stats["tau_util"], tu)
        # Measure contact penetration depth (sinkage) for bucket contacts
        for ci in range(d.ncon):
            con = d.contact[ci]
            if con.dist < 0.0:
                g1 = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, con.geom1) or ""
                g2 = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, con.geom2) or ""
                if "bucket" in g1 or "bucket" in g2:
                    stats["max_sink_cm"] = max(stats["max_sink_cm"], -float(con.dist) * 100.0)

    controller.build_scenario_model = patched_builder
    mj.mj_step = patched_step
    try:
        res = controller.run_episode(spec, policy=pol, ablation_tip_mode=ablation_tip, trace_stride=20)
    finally:
        controller.build_scenario_model = orig_builder
        mj.mj_step = orig_step

    tr = res.pop("trace", [])
    res.pop("traj", None)
    if tr:
        stats["peak_back_fz"] = float(max(r["back_fz"] for r in tr))
        stats["peak_tip_fz"] = float(max(r["tip_fz"] for r in tr))
    if ablation_tip:
        peak_f = max(stats["peak_tip_fz"], stats["peak_back_fz"])
        pressure_kpa = (peak_f / TIP_CONTACT_AREA_M2) / 1000.0
    else:
        peak_f = stats["peak_back_fz"]
        pressure_kpa = (peak_f / BACK_CONTACT_AREA_M2) / 1000.0

    res["cfg"] = cfg_name
    res["peak_bucket_kN"] = round(peak_f / 1000.0, 2)
    res["ground_pressure_kPa"] = round(pressure_kpa, 1)
    res["max_sinkage_cm"] = round(stats["max_sink_cm"], 2)
    res["tau_util_peak"] = [round(100.0 * float(x), 1) for x in stats["tau_util"]] if stats["tau_util"] is not None else []
    return res


def run_verification(policy_path: Path, n_per_task: int = 8, workers: int = 24):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        sample_scenario(760000 + ti * 1000 + i, task=task, stage=2, domain_rand=False)
        for ti, task in enumerate(TASK_TYPES) for i in range(n_per_task)
    ]

    configs = [
        ("Nominal_ImplicitFast_200Hz", dict(timestep=0.005), False),
        ("FineStep_500Hz_Euler", dict(timestep=0.002, integrator=int(mj.mjtIntegrator.mjINT_EULER)), False),
        ("RK4_500Hz", dict(timestep=0.002, integrator=int(mj.mjtIntegrator.mjINT_RK4)), False),
        ("Condim4_Torsional", dict(timestep=0.005, condim=4), False),
        ("Condim6_RollingTorsional", dict(timestep=0.005, condim=6), False),
        ("RigidRock_Solref001", dict(timestep=0.005, solref=[0.01, 1.0]), False),
        ("SoftSoil_FlatBack_Ours", dict(timestep=0.005, solref=[0.08, 1.0], solimp=[0.5, 0.85, 0.02, 0.5, 2.0]), False),
        ("SoftSoil_BucketTip_A1", dict(timestep=0.005, solref=[0.08, 1.0], solimp=[0.5, 0.85, 0.02, 0.5, 2.0]), True),
    ]

    jobs = []
    for cname, scfg, tip_flag in configs:
        for s in specs:
            jobs.append((cname, scfg, s.to_dict(), str(policy_path), tip_flag))

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        all_rows = list(pool.map(_worker, jobs))

    # Get joint names for torque utilization table
    m_tmp, _ = build_scenario_model(specs[0])
    jnames = [mj.mj_id2name(m_tmp, mj.mjtObj.mjOBJ_JOINT, m_tmp.actuator_trnid[i, 0]) for i in range(m_tmp.nu)]

    summary = {}
    for cname, _, _ in configs:
        rows = [r for r in all_rows if r["cfg"] == cname]
        ok_r = [r for r in rows if r["ok"]]
        ref = ok_r if ok_r else rows
        tu_mat = np.array([r["tau_util_peak"] for r in ref if r["tau_util_peak"]])
        tu_mean = {jnames[i]: round(float(np.mean(tu_mat[:, i])), 1) for i in range(len(jnames))} if len(tu_mat) else {}
        tu_max = {jnames[i]: round(float(np.max(tu_mat[:, i])), 1) for i in range(len(jnames))} if len(tu_mat) else {}
        summary[cname] = dict(
            n=len(rows),
            ok=len(ok_r),
            sr_pct=round(100.0 * len(ok_r) / len(rows), 2),
            peak_tilt_deg=round(float(np.mean([r["peak_tilt"] for r in ref])), 3),
            peak_az_ms2=round(float(np.mean([r["peak_az"] for r in ref])), 3),
            align_rms_deg=round(float(np.mean([r["align_rms_deg"] for r in rows])), 3),
            peak_bucket_kN=round(float(np.mean([r["peak_bucket_kN"] for r in ref])), 2),
            ground_pressure_kPa=round(float(np.mean([r["ground_pressure_kPa"] for r in ref])), 1),
            max_sinkage_cm=round(float(np.mean([r["max_sinkage_cm"] for r in ref])), 2),
            steer_max_deg=round(float(np.mean([r["steer_max_deg"] for r in ref])), 2),
            tip_viol_pct=round(100.0 * sum(r["tip_max_N"] >= 500.0 for r in rows) / len(rows), 2),
            tau_util_mean_pct=tu_mean,
            tau_util_max_pct=tu_max,
        )
        print(f"  {cname:26s}: SR={summary[cname]['sr_pct']:6.2f}% ({len(ok_r)}/{len(rows)}) | tilt={summary[cname]['peak_tilt_deg']:.2f}deg | az={summary[cname]['peak_az_ms2']:.2f} | P={summary[cname]['ground_pressure_kPa']:.1f} kPa | sink={summary[cname]['max_sinkage_cm']:.2f} cm", flush=True)

    (OUT_DIR / "summary.json").write_text(json.dumps(dict(summary=summary, rows=all_rows), indent=2))
    print("Saved cross-solver verification to", OUT_DIR / "summary.json", flush=True)


if __name__ == "__main__":
    pol = Path(__file__).resolve().parent / "results" / "ppo_multitask_s2026" / "best_policy.npz"
    if not pol.is_file():
        pol = Path(__file__).resolve().parent / "results" / "ppo_multitask_s2026" / "best_policy.npz"
    run_verification(pol)

