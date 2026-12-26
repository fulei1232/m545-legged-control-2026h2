import json, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from scenarios import ScenarioSpec
from controller import run_episode
from policy_net import load_policy, make_policy_fn

POL = "/media/fulei/m545/m545-legged-control-2026h2/bjh800/M545_bucket_loco_2026/results/ppo_multitask_s2026/best_policy.npz"

def _w(args):
    lbl, sd = args
    pol = make_policy_fn(load_policy(Path(POL)), deterministic=True)
    r = run_episode(ScenarioSpec(**sd), policy=pol)
    r.pop("traj", None)
    return lbl, r

if __name__ == "__main__":
    jobs = []
    for wv in [0.40, 0.60, 0.80, 1.00, 1.20, 1.35]:
        jobs.append((f"gap w={wv:.2f}m", ScenarioSpec(task="gap", width=wv, height=0.85, station=7.0, goal_x=14.0).to_dict()))
    for br in [-0.15, +0.15]:
        jobs.append((f"gap w=0.80 bank={br:+.2f}m", ScenarioSpec(task="gap", width=0.80, height=0.85, bank_rise=br, station=7.0, goal_x=14.0).to_dict()))
    for hv in [0.30, 0.45, 0.60, 0.75, 0.90, 1.00]:
        jobs.append((f"step_up h={hv:.2f}m", ScenarioSpec(task="step_up", height=hv, station=7.0, goal_x=14.0).to_dict()))
    for hv in [0.30, 0.45, 0.60, 0.75, 0.90, 1.00]:
        jobs.append((f"step_down h={hv:.2f}m", ScenarioSpec(task="step_down", height=hv, station=7.0, goal_x=14.0).to_dict()))
    for dv in [0.25, 0.35, 0.45, 0.55, 0.60]:
        jobs.append((f"log d={dv:.2f}m", ScenarioSpec(task="obstacle", width=dv, height=dv, shape="cylinder", station=7.0, goal_x=14.0).to_dict()))

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=25, mp_context=ctx) as pool:
        outs = list(pool.map(_w, jobs))

    summary = []
    for lbl, r in outs:
        print(f"  {lbl:26s}: ok={str(r['ok']):5s} | tilt={r['peak_tilt']:5.2f}deg | az={r['peak_az']:4.2f} | lw_az={r['lifted_wheel_az_rms']:5.3f} | tip={r['tip_max_N']:5.1f}N | steer={r['steer_max_deg']:4.2f}deg | reason={r['reason']}")
        summary.append(dict(label=lbl, ok=r["ok"], task=r["task"], width=r["width"], height=r["height"], peak_tilt=r["peak_tilt"], peak_az=r["peak_az"], lw_az=r["lifted_wheel_az_rms"], tip_max_N=r["tip_max_N"], reason=r["reason"]))
    out_p = Path(__file__).resolve().parent / "results" / "multiseed_stats" / "multi_size_sweep.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"MULTI-SIZE SWEEP TOTAL: {sum(x['ok'] for x in summary)}/{len(summary)} PASSED")
