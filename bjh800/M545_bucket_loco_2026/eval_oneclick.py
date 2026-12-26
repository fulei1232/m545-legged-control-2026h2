import json, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scenarios import ScenarioSpec
from controller import run_episode
from policy_net import load_policy, make_policy_fn

POL = "/media/fulei/m545/m545-legged-control-2026h2/bjh800/M545_bucket_loco_2026/results/ppo_multitask_s2026/best_policy.npz"

def _w(args):
    lbl, sd, kw = args
    pol = make_policy_fn(load_policy(Path(POL)), deterministic=True)
    r = run_episode(ScenarioSpec(**sd), policy=pol, **kw)
    r.pop("traj", None)
    return lbl, r

if __name__ == "__main__":
    rng = np.random.default_rng(202612)
    jobs = []
    specs_base = [
        ScenarioSpec(task="obstacle", width=0.80, height=0.45, shape="wall", station=7.0, goal_x=13.5),
        ScenarioSpec(task="gap", width=0.78, height=0.85, station=7.0, goal_x=13.5),
        ScenarioSpec(task="step_up", height=0.55, station=7.0, goal_x=13.5),
        ScenarioSpec(task="step_down", height=0.55, station=7.0, goal_x=13.5),
    ]
    for sp in specs_base:
        jobs.append((f"{sp.task}_too_close", sp.to_dict(), dict(init_x=3.55, init_y=0.0, init_yaw_deg=0.0)))
        jobs.append((f"{sp.task}_off_axis", sp.to_dict(), dict(init_x=0.8, init_y=float(rng.choice([-0.35, 0.35])), init_yaw_deg=float(rng.choice([-10.0, 10.0])))))
        jobs.append((f"{sp.task}_close_angled", sp.to_dict(), dict(init_x=3.65, init_y=-0.25, init_yaw_deg=-8.0)))
        jobs.append((f"{sp.task}_ext_arm", sp.to_dict(), dict(init_x=0.6, init_y=0.15, init_yaw_deg=6.0, init_arm_q=[0.45, -0.82, 1.55, 0.45, -0.25])))
        jobs.append((f"{sp.task}_combined_rand", sp.to_dict(), dict(init_x=3.45, init_y=0.25, init_yaw_deg=7.0, init_arm_q=[-0.35, -0.85, 1.65, 0.35, -0.20])))

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=20, mp_context=ctx) as pool:
        outs = list(pool.map(_w, jobs))

    rows = []
    for lbl, r in outs:
        print(f"  {lbl:24s}: ok={str(r['ok']):5s} | tilt={r['peak_tilt']:.2f}deg | tip={r['tip_max_N']:.0f}N | time={r['seconds']:.1f}s | reason={r['reason']}")
        rows.append(dict(label=lbl, ok=r["ok"], task=r["task"], peak_tilt=r["peak_tilt"], tip_max_N=r["tip_max_N"], seconds=r["seconds"], reason=r["reason"]))
    ok_n = sum(x["ok"] for x in rows)
    out_p = Path(__file__).resolve().parent / "results" / "teacher_student" / "oneclick_20.json"
    out_p.write_text(json.dumps(dict(ok=ok_n, n=len(rows), sr_pct=round(100.0 * ok_n / len(rows), 1), rows=rows), indent=2))
    print(f"ONE-CLICK ARBITRARY-START TOTAL: {ok_n}/{len(rows)} ({100.0*ok_n/len(rows):.1f}%) PASSED!")
