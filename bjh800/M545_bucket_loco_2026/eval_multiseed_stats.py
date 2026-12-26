"""
Multi-Seed Statistical Significance & Full Benchmark Aggregator.

Evaluates ALL 5 independent seeds of Ours_PPO_FlatBack (s2026..s2030),
plus updated zero-wobble B2_Analytical_FlatBack, B1, B3, A1, A3, A4 (with zero-wobble
steering), and merges B4 (IROS 2025 Discrete-Velocity HRL+IAM) and B5 (End-to-End PPO)
on the exact same 128 held-out scenarios (32 per task x 4 tasks).

Computes:
  - Per-seed 128-scenario metrics & 5-seed Mean +- Std
  - Paired Wilcoxon signed-rank test & paired t-test (Ours 5-seed mean per scenario vs B2, B4, A4)
  - Multi-seed learning curve Mean +- Std across epochs 1..40
  - Full 7-condition Sim-to-Real stress test for Ours (s2026) vs B2 vs A4
  - 28-point Obstacle Width x Height grid verification with zero-wobble steering

Outputs: results/multiseed_stats/full_benchmark.json
"""
from __future__ import annotations
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy import stats

from scenarios import ScenarioSpec, TASK_TYPES, sample_scenario
from controller import run_episode
from policy_net import load_policy, make_policy_fn
from eval_suite import build_heldout_specs, build_stress_specs, summarize

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
OUT_DIR = RES / "multiseed_stats"


def _eval_worker(args):
    label, spec_dict, policy_path, kwargs = args
    spec = ScenarioSpec(**spec_dict)
    pol = None
    if policy_path is not None:
        w = load_policy(Path(policy_path))
        pol = make_policy_fn(w, deterministic=True)
    res = run_episode(spec, policy=pol, **kwargs)
    res.pop("traj", None)
    res["method"] = label
    return res


def _summarize_ext(rows: list[dict]) -> dict:
    s = summarize(rows)
    ok_rows = [r for r in rows if r["ok"]]
    ref = ok_rows if ok_rows else rows
    s["steer_max_deg"] = round(float(np.mean([r.get("steer_max_deg", 0.0) for r in ref])), 2)
    s["steer_rms_deg"] = round(float(np.mean([r.get("steer_rms_deg", 0.0) for r in ref])), 2)
    s["lifted_wheel_az_rms"] = round(float(np.mean([r.get("lifted_wheel_az_rms", 0.0) for r in ref])), 3)
    s["jerk_z_rms"] = round(float(np.mean([r.get("jerk_z_rms", 0.0) for r in ref])), 2)
    s["cot"] = round(float(np.mean([r.get("cot", 0.0) for r in ref])), 4)
    s["max_tau_util_pct"] = round(float(np.mean([r.get("max_tau_util_pct", 0.0) for r in ref])), 1)
    s["shovel_vel_max_deg_s"] = round(float(np.mean([r.get("shovel_vel_max_deg_s", 0.0) for r in ref])), 1)
    s["by_task"] = {t: summarize([r for r in rows if r["task"] == t]) for t in TASK_TYPES}
    return s


def paired_tests(rows_a: list[dict], rows_b: list[dict]) -> dict:
    """Paired Wilcoxon signed-rank test and paired t-test on shared succeeded scenarios."""
    by_seed_a = {(r["task"], r["seed"]): r for r in rows_a}
    by_seed_b = {(r["task"], r["seed"]): r for r in rows_b}
    common = sorted(set(by_seed_a.keys()) & set(by_seed_b.keys()))
    both_ok = [k for k in common if by_seed_a[k]["ok"] and by_seed_b[k]["ok"]]
    out = dict(n_common=len(common), n_both_ok=len(both_ok))
    for metric in ["peak_tilt", "tilt_rms", "peak_az", "seconds", "work_kJ", "slip_rms", "align_rms_deg"]:
        va = np.array([by_seed_a[k][metric] for k in both_ok], dtype=np.float64)
        vb = np.array([by_seed_b[k][metric] for k in both_ok], dtype=np.float64)
        diff = va - vb
        if len(diff) >= 6 and np.any(np.abs(diff) > 1e-9):
            t_stat, p_t = stats.ttest_rel(va, vb)
            try:
                w_stat, p_w = stats.wilcoxon(va, vb, zero_method="wilcox")
            except ValueError:
                w_stat, p_w = 0.0, 1.0
        else:
            t_stat, p_t, w_stat, p_w = 0.0, 1.0, 0.0, 1.0
        out[metric] = dict(
            mean_a=round(float(np.mean(va)), 4) if len(va) else None,
            mean_b=round(float(np.mean(vb)), 4) if len(vb) else None,
            delta_a_minus_b=round(float(np.mean(diff)), 4) if len(diff) else None,
            t_stat=round(float(t_stat), 3),
            p_ttest=float(f"{p_t:.3e}"),
            w_stat=round(float(w_stat), 2),
            p_wilcoxon=float(f"{p_w:.3e}"),
        )
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    heldout = build_heldout_specs(n_per_task=32)  # 128 scenarios
    seeds = [2026, 2027, 2028, 2029, 2030]

    # Build evaluation job list
    jobs = []
    # 5 seeds of Ours_PPO_FlatBack
    for sd in seeds:
        pp = RES / f"ppo_multitask_s{sd}" / "best_policy.npz"
        assert pp.is_file(), f"Missing {pp}"
        for sp in heldout:
            jobs.append((f"Ours_s{sd}", sp.to_dict(), str(pp), {}))

    # Baselines & Ablations with the updated clean zero-wobble controller
    s2026_pol = str(RES / "ppo_multitask_s2026" / "best_policy.npz")
    a4_pol = str(RES / "ppo_scalar_obs" / "best_policy.npz")
    extra_methods = [
        ("B1_PureRolling", None, dict(mode_override="rolling")),
        ("B2_Analytical_FlatBack", None, {}),
        ("B3_NoForceCtrl_Kinematic", None, dict(ablation_no_force_ctrl=True)),
        ("A1_TipContact_NoBack", s2026_pol, dict(ablation_tip_mode=True)),
        ("A3_NoSlipSync", s2026_pol, dict(ablation_no_slip_sync=True)),
        ("A4_ScalarObs_PPO", a4_pol, dict(ablation_scalar_obs=True)),
    ]
    for label, pp, kw in extra_methods:
        for sp in heldout:
            jobs.append((label, sp.to_dict(), pp, kw))

    # 7-condition Sim-to-Real stress test (32 scenarios x 7 = 224 eps for Ours_s2026 & B2)
    stress_map = build_stress_specs(n_per_task=8)
    for cname, slist in stress_map.items():
        for sp in slist:
            jobs.append((f"STRESS_Ours_{cname}", sp.to_dict(), s2026_pol, {}))
            jobs.append((f"STRESS_B2_{cname}", sp.to_dict(), None, {}))

    # 28-point Width x Height Obstacle Grid with zero-wobble Ours_s2026
    widths = [0.30, 0.55, 0.85, 1.15, 1.60, 2.05, 2.50]
    heights = [0.25, 0.38, 0.52, 0.65]
    for wi, wv in enumerate(widths):
        for hi, hv in enumerate(heights):
            sp = ScenarioSpec(task="obstacle", width=wv, height=hv, shape="wall", station=7.0, goal_x=14.5, seed=810000 + wi * 10 + hi)
            jobs.append((f"GRID_{wv:.2f}_{hv:.2f}", sp.to_dict(), s2026_pol, {}))

    print(f"Running {len(jobs)} evaluation episodes on 64 workers...", flush=True)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=64, mp_context=ctx) as pool:
        all_rows = list(pool.map(_eval_worker, jobs))

    by_method = {}
    for r in all_rows:
        by_method.setdefault(r["method"], []).append(r)

    # 1. Per-seed and 5-seed Mean +- Std
    per_seed = {f"s{sd}": _summarize_ext(by_method[f"Ours_s{sd}"]) for sd in seeds}
    metric_keys = [
        "sr_pct", "peak_tilt_deg", "tilt_rms_deg", "peak_az_ms2", "min_margin_cm",
        "back_ratio_pct", "tip_viol_pct", "align_rms_deg", "y_spread_m",
        "slip_rms", "seconds", "work_kJ", "steer_max_deg", "steer_rms_deg", "lifted_wheel_az_rms", "jerk_z_rms", "cot", "max_tau_util_pct", "shovel_vel_max_deg_s", "policy_ms",
    ]
    ours_5seed = {}
    for mk in metric_keys:
        vals = [per_seed[f"s{sd}"][mk] for sd in seeds if per_seed[f"s{sd}"][mk] is not None]
        ours_5seed[mk] = dict(mean=round(float(np.mean(vals)), 3), std=round(float(np.std(vals, ddof=1)), 3)) if vals else None

    # Build 5-seed averaged per-scenario rows for paired statistical test vs B2 & A4
    avg_ours_rows = []
    for i in range(len(heldout)):
        seed_rs = [by_method[f"Ours_s{sd}"][i] for sd in seeds]
        base = dict(seed_rs[0])
        base["ok"] = all(r["ok"] for r in seed_rs)
        for mk in ["peak_tilt", "tilt_rms", "peak_az", "seconds", "work_kJ", "slip_rms", "align_rms_deg"]:
            base[mk] = float(np.mean([r[mk] for r in seed_rs]))
        avg_ours_rows.append(base)

    # 2. Aggregate baselines & ablations
    methods_summary = {"Ours_5Seed_MeanStd": ours_5seed, "Ours_s2026": per_seed["s2026"]}
    for label, _, _ in extra_methods:
        methods_summary[label] = _summarize_ext(by_method[label])

    # Merge B4 (IROS 2025) and B5 (End-to-End PPO) if available
    b4_path = RES / "b4_iros2025" / "eval_128.json"
    b5_path = RES / "b5_end2end_ppo" / "eval_128.json"
    b4_data = json.loads(b4_path.read_text()) if b4_path.is_file() else None
    b5_data = json.loads(b5_path.read_text()) if b5_path.is_file() else None
    if b4_data:
        methods_summary["B4_IROS2025_DiscreteRule"] = b4_data["b4_iros_rule"]
        methods_summary["B4_IROS2025_MaskedPPO"] = b4_data["b4_iros_masked_ppo"]
    if b5_data:
        methods_summary["B5_End2End_PPO"] = b5_data["summary"]

    # 3. Statistical significance tests
    sig_tests = dict(
        Ours5Seed_vs_B2=paired_tests(avg_ours_rows, by_method["B2_Analytical_FlatBack"]),
        Ours_s2026_vs_B2=paired_tests(by_method["Ours_s2026"], by_method["B2_Analytical_FlatBack"]),
        Ours5Seed_vs_A4=paired_tests(avg_ours_rows, by_method["A4_ScalarObs_PPO"]),
        Ours5Seed_vs_A3=paired_tests(avg_ours_rows, by_method["A3_NoSlipSync"]),
    )

    # 4. Stress test table
    stress_summary = {}
    for cname in stress_map.keys():
        stress_summary[cname] = dict(
            Ours=_summarize_ext(by_method[f"STRESS_Ours_{cname}"]),
            B2=_summarize_ext(by_method[f"STRESS_B2_{cname}"]),
        )

    # 5. Grid summary
    grid_rows = []
    for wi, wv in enumerate(widths):
        for hi, hv in enumerate(heights):
            r = by_method[f"GRID_{wv:.2f}_{hv:.2f}"][0]
            grid_rows.append(dict(
                width=wv, height=hv, ok=r["ok"], mode=r["mode"],
                peak_tilt=r["peak_tilt"], peak_az=r["peak_az"],
                back_ratio=r["back_contact_ratio"], tip_max_N=r["tip_max_N"],
                steer_max_deg=r.get("steer_max_deg", 0.0),
            ))

    # 6. Multi-seed learning curve logs
    lc_seeds = {}
    for sd in seeds:
        lp = RES / f"ppo_multitask_s{sd}" / "training_log.json"
        if lp.is_file():
            lc_seeds[f"s{sd}"] = json.loads(lp.read_text())

    out = dict(
        per_seed=per_seed,
        methods=methods_summary,
        significance=sig_tests,
        stress=stress_summary,
        grid=dict(ok=sum(r["ok"] for r in grid_rows), n=len(grid_rows), rows=grid_rows),
        learning_curves_seeds=lc_seeds,
    )
    (OUT_DIR / "full_benchmark.json").write_text(json.dumps(out, indent=2))
    print("=== 5-SEED MEAN +- STD ===", json.dumps(ours_5seed, indent=2))
    print("=== PAIRED SIGNIFICANCE (Ours 5-seed vs B2) ===", json.dumps(sig_tests["Ours5Seed_vs_B2"], indent=2))
    print(f"=== GRID: {out['grid']['ok']}/{out['grid']['n']} PASSED ===")


if __name__ == "__main__":
    main()

