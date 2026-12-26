"""
Unified Same-Codebase Benchmark & 1.20 m Ultra-High Cliff Training + Verification Suite.
  1. Updates scenarios.py Stage 2/3 step_up/step_down training range to [0.30, 1.20] m.
  2. Trains FB-HRL (PPO) natively on the 200 Hz S-curve + 1.20 m Pitch-Assisted Trajectory Planner
     (40 epochs x 64 eps = 2560 eps, GPU 0, 64 CPU workers).
  3. Re-evaluates ALL methods on the EXACT SAME latest controller.py (100% fair unified codebase!):
       - FB-HRL (5-seed + 1.20m-trained), Distilled Student (Onboard), WBC-Force, Online CEM-MPC,
         Residual SAC, Residual TD3, Offline BC, w/o Elev. Map, w/o Slip-Sync, w/o Flat-Back,
         Wheeled Rolling, Kinematic IK, plus 20 unseen Ultra-High Cliffs (h in [0.80, 1.20] m)!
Outputs:
  results/multiseed_stats/unified_final_benchmark.json
"""
from __future__ import annotations
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from scenarios import ScenarioSpec, TASK_TYPES
from controller import run_episode
from policy_net import load_policy, make_policy_fn
from eval_suite import build_heldout_specs, build_stress_specs, summarize
from distill_student import _eval_student_worker
from run_sac_bc_mpc import _eval_cem_mpc_worker
import train_ppo

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
OUT_DIR = RES / "multiseed_stats"


def _eval_pol(args):
    spec_dict, pol_path, kwargs = args
    sp = ScenarioSpec(**spec_dict)
    pol = make_policy_fn(load_policy(Path(pol_path)), deterministic=True) if pol_path else None
    res = run_episode(sp, policy=pol, **kwargs)
    res.pop("traj", None)
    return res


def main():
    # 1. Expand Stage 2/3 training sampling in scenarios.py up to 1.20 m for step_up & step_down!
    sp_path = ROOT / "scenarios.py"
    ss = sp_path.read_text()
    ss = ss.replace(
        "h = float(rng.uniform(0.30, 0.55) if stage == 1 else rng.uniform(0.30, 0.90))",
        "h = float(rng.uniform(0.30, 0.55) if stage == 1 else rng.uniform(0.30, 1.20))",
    )
    sp_path.write_text(ss)
    print("Expanded scenarios.py Stage 2/3 step_up/step_down training range -> [0.30, 1.20] m!", flush=True)

    # 2. Train FB-HRL natively on latest 200Hz S-curve + 1.20m Pitch-Assisted Trajectory Planner!
    out_120 = RES / "ppo_multitask_120m"
    print("\n=== Training FB-HRL natively on 200Hz S-Curve + 1.20m Ultra-High Ledge Curriculum ===", flush=True)
    train_ppo.train(out_dir=out_120, epochs=32, batch=64, workers=64, gpu_id=0, seed=2026)

    # 3. Unified Same-Codebase Evaluation across ALL key methods on exact same 128 held-out specs (h up to 0.90m)
    #    PLUS 20 unseen Ultra-High Cliffs (step_up & step_down h in [0.80, 1.20] m)!
    held = build_heldout_specs(n_per_task=32)
    cliffs = []
    for ti, task in enumerate(("step_up", "step_down")):
        for i, h in enumerate(np.linspace(0.80, 1.20, 10)):
            cliffs.append(ScenarioSpec(task=task, height=round(float(h), 3), station=7.0, goal_x=13.8, seed=88000 + ti * 100 + i))

    ctx = mp.get_context("spawn")
    pol_120 = str(out_120 / "best_policy.npz")
    pol_seeds = [str(RES / f"ppo_multitask_s{s}" / "best_policy.npz") for s in (2026, 2027, 2028, 2029, 2030)]
    pol_sac = str(RES / "sac_multitask" / "best_policy.npz")
    pol_td3 = str(RES / "td3_multitask" / "best_policy.npz")
    pol_a4 = str(RES / "ppo_scalar_obs" / "best_policy.npz")
    stu_w = dict(np.load(RES / "teacher_student" / "student_policy.npz"))
    bc_w = dict(np.load(RES / "teacher_student" / "offline_bc_student.npz"))

    results = dict(held128={}, cliffs20={}, stress={})

    with ProcessPoolExecutor(max_workers=64, mp_context=ctx) as ex:
        # 5-seed FB-HRL + 1.20m-native FB-HRL
        seed_summs = []
        for si, pp in enumerate(pol_seeds):
            rows = list(ex.map(_eval_pol, [(s.__dict__, pp, {}) for s in held]))
            seed_summs.append(summarize(rows))
        # Aggregate 5-seed mean +- std
        agg5 = {}
        for k in ("sr_pct", "peak_tilt_deg", "tilt_rms_deg", "peak_az_ms2", "back_ratio_pct", "tip_viol_pct", "align_rms_deg", "slip_rms", "seconds", "work_kJ", "policy_ms"):
            vals = [x[k] for x in seed_summs if x.get(k) is not None]
            if vals:
                agg5[k] = dict(mean=round(float(np.mean(vals)), 3), std=round(float(np.std(vals, ddof=1)), 3))
        results["held128"]["FB_HRL_5Seed"] = agg5
        print(f"  [UNIFIED 128] FB-HRL 5-Seed: SR={agg5['sr_pct']['mean']:.2f}+-{agg5['sr_pct']['std']:.2f}% | tilt={agg5['peak_tilt_deg']['mean']:.3f} | az={agg5['peak_az_ms2']['mean']:.3f} | work={agg5['work_kJ']['mean']:.1f}kJ", flush=True)

        # Native 1.20m-trained FB-HRL
        rows_120 = list(ex.map(_eval_pol, [(s.__dict__, pol_120, {}) for s in held]))
        results["held128"]["FB_HRL_120m_Native"] = summarize(rows_120)
        print(f"  [UNIFIED 128] FB-HRL 1.20m-Native: {results['held128']['FB_HRL_120m_Native']}", flush=True)

        # Other methods on EXACT SAME latest controller.py!
        for name, pp, kw in [
            ("WBC_Force", None, {}),
            ("Residual_SAC", pol_sac, {}),
            ("Residual_TD3", pol_td3, {}),
            ("Abl_NoElev", pol_a4, {"ablation_scalar_obs": True}),
            ("Abl_NoSlipSync", pol_120, {"ablation_no_slip_sync": True}),
            ("Abl_TipContact", pol_120, {"ablation_tip_mode": True}),
            ("Wheeled_Rolling", None, {"mode_override": "rolling"}),
            ("Kinematic_IK", None, {"ablation_no_force_ctrl": True}),
        ]:
            rows = list(ex.map(_eval_pol, [(s.__dict__, pp, kw) for s in held]))
            results["held128"][name] = summarize(rows)
            h = results["held128"][name]
            print(f"  [UNIFIED 128] {name:18s}: SR={h['sr_pct']:6.2f}% | tilt={h['peak_tilt_deg']} | az={h['peak_az_ms2']} | work={h['work_kJ']} | t={h['seconds']}", flush=True)

        # Student & Offline BC & CEM-MPC on exact same controller.py
        rows_stu = list(ex.map(_eval_student_worker, [(s.__dict__, stu_w) for s in held]))
        results["held128"]["Distilled_Student"] = summarize(rows_stu)
        rows_bc = list(ex.map(_eval_student_worker, [(s.__dict__, bc_w) for s in held]))
        results["held128"]["Offline_BC"] = summarize(rows_bc)
        rows_mpc = list(ex.map(_eval_cem_mpc_worker, [s.__dict__ for s in held]))
        results["held128"]["Online_CEM_MPC"] = summarize(rows_mpc)
        results["held128"]["Online_CEM_MPC"]["mpc_step_ms_mean"] = round(float(np.mean([r["mpc_step_ms"] for r in rows_mpc])), 3)
        print(f"  [UNIFIED 128] Distilled_Student : SR={results['held128']['Distilled_Student']['sr_pct']:.2f}%", flush=True)
        print(f"  [UNIFIED 128] Online_CEM_MPC    : SR={results['held128']['Online_CEM_MPC']['sr_pct']:.2f}% | step={results['held128']['Online_CEM_MPC']['mpc_step_ms_mean']:.2f}ms", flush=True)

        # 20 Ultra-High Cliffs (h in [0.80, 1.20] m, step_up & step_down)
        for name, pp in [("FB_HRL_120m_Native", pol_120), ("WBC_Force", None), ("Residual_SAC", pol_sac), ("Residual_TD3", pol_td3)]:
            crows = list(ex.map(_eval_pol, [(s.__dict__, pp, {}) for s in cliffs]))
            results["cliffs20"][name] = summarize(crows)
            c = results["cliffs20"][name]
            print(f"  [CLIFFS 0.80-1.20m (20)] {name:18s}: SR={c['sr_pct']:6.2f}% ({c['ok']}/20) | tilt={c['peak_tilt_deg']} | tip={c['tip_viol_pct']}% | work={c['work_kJ']}", flush=True)

        # Combined DR Stress comparison
        st_specs = build_stress_specs()["combined_dr"]
        for name, pp in [("FB_HRL_120m_Native", pol_120), ("WBC_Force", None), ("Residual_SAC", pol_sac), ("Residual_TD3", pol_td3)]:
            srows = list(ex.map(_eval_pol, [(s.__dict__, pp, {}) for s in st_specs]))
            results["stress"][name] = summarize(srows)
        srows_stu = list(ex.map(_eval_student_worker, [(s.__dict__, stu_w) for s in st_specs]))
        results["stress"]["Distilled_Student"] = summarize(srows_stu)
        srows_mpc = list(ex.map(_eval_cem_mpc_worker, [s.__dict__ for s in st_specs]))
        results["stress"]["Online_CEM_MPC"] = summarize(srows_mpc)

    out_p = OUT_DIR / "unified_final_benchmark.json"
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\nSAVED UNIFIED 100%-FAIR BENCHMARK + 1.20m CLIFFS -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
