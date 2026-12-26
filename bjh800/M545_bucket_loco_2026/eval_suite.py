"""
Comprehensive Paper Evaluation, Baseline Comparison (B1-B3), Ablation Study (A1-A5),
and Width x Height Capability Grid Suite for M545 Bucket-Back Extreme Locomotion.

Produces:
  results/eval_suite/summary.json
  results/eval_suite/summary.md
  results/eval_suite/episodes.json
"""
from __future__ import annotations
import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from scenarios import ScenarioSpec, TASK_TYPES, sample_scenario, feasibility_mask
from controller import run_episode
from policy_net import load_policy, make_policy_fn

OUT_DIR = Path(__file__).resolve().parent / "results" / "eval_suite"
DEFAULT_POLICY = Path(__file__).resolve().parent / "results" / "ppo_multitask" / "best_policy.npz"
DEFAULT_A4_POLICY = Path(__file__).resolve().parent / "results" / "ppo_scalar_obs" / "best_policy.npz"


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


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    ok_rows = [r for r in rows if r["ok"]]
    sr = 100.0 * len(ok_rows) / max(1, n)
    # Compute all-episode and success-only metrics
    def avg(lst, key, default=None):
        vals = [r[key] for r in lst if r.get(key) is not None]
        return round(float(np.mean(vals)), 3) if vals else default

    ref = ok_rows if ok_rows else rows
    return dict(
        n=n,
        ok=len(ok_rows),
        sr_pct=round(sr, 2),
        peak_tilt_deg=avg(ref, "peak_tilt"),
        tilt_rms_deg=avg(ref, "tilt_rms"),
        peak_az_ms2=avg(ref, "peak_az"),
        min_margin_cm=avg(ref, "min_margin_cm"),
        back_ratio_pct=round(100.0 * (avg(rows, "back_contact_ratio", 0.0) or 0.0), 2),
        tip_viol_pct=round(100.0 * sum(r["tip_max_N"] >= 500.0 for r in rows) / max(1, n), 2),
        align_rms_deg=avg(rows, "align_rms_deg"),
        y_spread_m=avg(ref, "max_y_spread_m"),
        slip_rms=avg(ref, "slip_rms"),
        seconds=avg(ref, "seconds"),
        work_kJ=avg(ref, "work_kJ"),
        obs_coll_pct=round(100.0 * sum(r["obs_collision_ticks"] > 0 for r in rows) / max(1, n), 2),
        policy_ms=avg(rows, "policy_ms"),
    )


def build_heldout_specs(n_per_task: int = 32) -> list[ScenarioSpec]:
    specs = []
    for ti, task in enumerate(TASK_TYPES):
        for i in range(n_per_task):
            seed = 700000 + ti * 1000 + i
            # Held-out Stage-2 full physical range (unseen seeds!)
            specs.append(sample_scenario(seed, task=task, stage=2, domain_rand=False))
    return specs


def build_stress_specs(n_per_task: int = 8) -> dict[str, list[ScenarioSpec]]:
    base = []
    for ti, task in enumerate(TASK_TYPES):
        for i in range(n_per_task):
            base.append(sample_scenario(750000 + ti * 1000 + i, task=task, stage=2, domain_rand=False))

    def clone_with(lst, **overrides):
        out = []
        for s in lst:
            d = s.to_dict()
            d.update(overrides)
            out.append(ScenarioSpec(**d))
        return out

    return {
        "nominal": base,
        "low_friction_0.45": clone_with(base, friction=0.45),
        "delay_1tick_50ms": clone_with(base, ctrl_delay=1),
        "delay_2ticks_100ms": clone_with(base, ctrl_delay=2),
        "imu_bias_2deg": clone_with(base, imu_bias_deg=2.0),
        "elev_noise_3cm": clone_with(base, elev_noise_m=0.03),
        "combined_dr": clone_with(base, friction=0.50, ctrl_delay=1, imu_bias_deg=1.5, elev_noise_m=0.02, mass_scale=1.08),
    }


def build_obstacle_grid() -> list[ScenarioSpec]:
    widths = [0.30, 0.55, 0.80, 1.05, 1.30, 1.80, 2.50]
    heights = [0.25, 0.40, 0.55, 0.65]
    specs = []
    k = 0
    for h in heights:
        for w in widths:
            specs.append(ScenarioSpec(
                task="obstacle", width=w, height=h, shape="wall",
                station=7.0, goal_x=7.0 + w / 2.0 + 5.0, seed=810000 + k,
            ))
            k += 1
    return specs


def run_suite(policy_path: Path, out_dir: Path, workers: int = 64, n_per_task: int = 32, a4_policy_path: Path | None = DEFAULT_A4_POLICY):
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    heldout = build_heldout_specs(n_per_task=n_per_task)
    p_str = str(policy_path) if policy_path.exists() else None
    assert p_str is not None, f"Policy not found: {policy_path}"
    a4_str = str(a4_policy_path) if (a4_policy_path is not None and a4_policy_path.exists()) else None

    methods = [
        ("Ours_PPO_FlatBack", p_str, {}),
        ("B1_PureRolling", None, {"mode_override": "rolling"}),
        ("B2_Analytical_FlatBack", None, {}),
        ("B3_NoForceCtrl_Kinematic", None, {"ablation_no_force_ctrl": True}),
        ("A1_TipContact_NoBack", None, {"ablation_tip_mode": True}),
        ("A3_NoSlipSync", p_str, {"ablation_no_slip_sync": True}),
    ]
    if a4_str is not None:
        methods.append(("A4_ScalarObs_PPO", a4_str, {"ablation_scalar_obs": True}))

    all_jobs = []
    for label, pp, kw in methods:
        for sp in heldout:
            all_jobs.append((label, sp.to_dict(), pp, kw))

    print(f"Launching {len(all_jobs)} main benchmark + ablation episodes across {workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        main_rows = list(pool.map(_eval_worker, all_jobs))

        # Stress tests: Ours vs B2 (and A4 if available)
        stress_sets = build_stress_specs(n_per_task=8)
        stress_jobs = []
        for cname, specs in stress_sets.items():
            for sp in specs:
                stress_jobs.append((f"stress::{cname}::Ours", sp.to_dict(), p_str, {}))
                stress_jobs.append((f"stress::{cname}::B2", sp.to_dict(), None, {}))
                if a4_str is not None:
                    stress_jobs.append((f"stress::{cname}::A4", sp.to_dict(), a4_str, {"ablation_scalar_obs": True}))
        print(f"Launching {len(stress_jobs)} Sim-to-Real stress test episodes...", flush=True)
        stress_rows = list(pool.map(_eval_worker, stress_jobs))

        # Width x Height obstacle grid
        grid_specs = build_obstacle_grid()
        grid_jobs = [("grid::Ours", sp.to_dict(), p_str, {}) for sp in grid_specs]
        print(f"Launching {len(grid_jobs)} Width x Height obstacle grid episodes...", flush=True)
        grid_rows = list(pool.map(_eval_worker, grid_jobs))

    # Aggregate results
    summary = {"main_overall": {}, "main_by_task": {}, "stress": {}, "obstacle_grid": [], "feasibility_gate": []}
    for label, _, _ in methods:
        mrows = [r for r in main_rows if r["method"] == label]
        summary["main_overall"][label] = summarize(mrows)
        summary["main_by_task"][label] = {
            t: summarize([r for r in mrows if r["task"] == t]) for t in TASK_TYPES
        }

    for cname in stress_sets:
        entry = {
            "Ours": summarize([r for r in stress_rows if r["method"] == f"stress::{cname}::Ours"]),
            "B2": summarize([r for r in stress_rows if r["method"] == f"stress::{cname}::B2"]),
        }
        if a4_str is not None:
            entry["A4"] = summarize([r for r in stress_rows if r["method"] == f"stress::{cname}::A4"])
        summary["stress"][cname] = entry

    for r in grid_rows:
        summary["obstacle_grid"].append(dict(
            width=r["width"], height=r["height"], mode=r["mode"], ok=r["ok"],
            peak_tilt=r["peak_tilt"], peak_az=r["peak_az"], seconds=r["seconds"],
            back_ratio=r["back_contact_ratio"], tip_N=r["tip_max_N"],
        ))

    # Feasibility Gate / IAM safety rejection check
    ood_checks = [
        ScenarioSpec(task="gap", width=2.00, height=0.90),
        ScenarioSpec(task="obstacle", width=0.60, height=0.95, shape="wall"),
        ScenarioSpec(task="step_up", height=1.40),
        ScenarioSpec(task="step_down", height=1.40),
        ScenarioSpec(task="obstacle", width=2.20, height=0.50, shape="cylinder"),
    ]
    for sp in ood_checks:
        mask, mode = feasibility_mask(sp)
        summary["feasibility_gate"].append(dict(
            task=sp.task, width=sp.width, height=sp.height, shape=sp.shape,
            mode=mode, rejected=(mode == "reject"),
        ))

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out_dir / "episodes.json").write_text(json.dumps(dict(main=main_rows, stress=stress_rows, grid=grid_rows), ensure_ascii=False))

    # Render clean Markdown summary table
    lines = ["# M545 Bucket-Back Extreme Locomotion 鈥?Evaluation & Ablation Summary\n"]
    lines.append(f"Elapsed: {time.monotonic() - t0:.1f}s | Held-out set: {len(heldout)} scenarios ({n_per_task}/task 脳 4 tasks)\n")
    lines.append("## 1. Main Benchmark & Ablations (128 Held-Out Scenarios)\n")
    lines.append("| Method | SR (%) | Peak Tilt (掳) | Tilt RMS (掳) | Peak az (m/s虏) | Back Contact (%) | Tip Viol (%) | Align RMS (掳) | Slip RMS | Time (s) | Work (kJ) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for label, s in summary["main_overall"].items():
        lines.append(
            f"| {label} | {s['sr_pct']:.1f} ({s['ok']}/{s['n']}) | {s['peak_tilt_deg']} | {s['tilt_rms_deg']} | "
            f"{s['peak_az_ms2']} | {s['back_ratio_pct']:.1f} | {s['tip_viol_pct']:.1f} | {s['align_rms_deg']} | "
            f"{s['slip_rms']} | {s['seconds']} | {s['work_kJ']} |"
        )
    lines.append("\n## 2. Per-Task Breakdown (Ours vs B2 Analytical)\n")
    lines.append("| Task | Ours SR (%) | B2 SR (%) | Ours Tilt (掳) | B2 Tilt (掳) | Ours az (m/s虏) | B2 az (m/s虏) | Ours Time (s) | B2 Time (s) | Ours Work (kJ) | B2 Work (kJ) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for t in TASK_TYPES:
        o = summary["main_by_task"]["Ours_PPO_FlatBack"][t]
        b = summary["main_by_task"]["B2_Analytical_FlatBack"][t]
        lines.append(
            f"| {t} | {o['sr_pct']:.1f} | {b['sr_pct']:.1f} | {o['peak_tilt_deg']} | {b['peak_tilt_deg']} | "
            f"{o['peak_az_ms2']} | {b['peak_az_ms2']} | {o['seconds']} | {b['seconds']} | {o['work_kJ']} | {b['work_kJ']} |"
        )
    lines.append("\n## 3. Sim-to-Real Robustness Stress Tests (32 Scenarios Each)\n")
    lines.append("| Condition | Ours SR (%) | B2 SR (%) | Ours Tilt (掳) | B2 Tilt (掳) | Ours az (m/s虏) | B2 az (m/s虏) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for cname, pair in summary["stress"].items():
        o, b = pair["Ours"], pair["B2"]
        lines.append(
            f"| {cname} | {o['sr_pct']:.1f} | {b['sr_pct']:.1f} | {o['peak_tilt_deg']} | {b['peak_tilt_deg']} | {o['peak_az_ms2']} | {b['peak_az_ms2']} |"
        )
    grid_ok = sum(g["ok"] for g in summary["obstacle_grid"])
    lines.append(f"\n## 4. Obstacle Width x Height Capability Grid: {grid_ok}/{len(summary['obstacle_grid'])} Passed\n")
    md_text = "\n".join(lines) + "\n"
    (out_dir / "summary.md").write_text(md_text)
    print(md_text, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--n-per-task", type=int, default=32)
    args = ap.parse_args()
    run_suite(args.policy, args.out, args.workers, args.n_per_task)

