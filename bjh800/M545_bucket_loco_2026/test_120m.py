import sys, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
PROJ = Path("/media/fulei/m545/m545-legged-control-2026h2/bjh800/M545_bucket_loco_2026")
sys.path.insert(0, str(PROJ))
from scenarios import ScenarioSpec
from controller import run_episode
from policy_net import load_policy, make_policy_fn

POL = PROJ / "results" / "ppo_multitask_s2026" / "best_policy.npz"
def _run(args):
    task, h = args
    sp = ScenarioSpec(task=task, height=h, station=7.0, goal_x=13.5, seed=9900 + int(h*100))
    pol = make_policy_fn(load_policy(POL), deterministic=True)
    r = run_episode(sp, policy=pol)
    return task, h, r["ok"], r["reason"], r["peak_tilt"], r.get("peak_pitch_track_err", 0.0), r["tip_max_N"], r["back_contact_ratio"], r["seconds"]

if __name__ == "__main__":
    jobs = [(t, h) for t in ("step_up", "step_down") for h in (0.55, 0.85, 0.90, 1.00, 1.10, 1.20)]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=12, mp_context=ctx) as ex:
        for task, h, ok, reason, tilt, perr, tip, bcr, sec in ex.map(_run, jobs):
            print(f"  {task:9s} h={h:.2f}m : ok={str(ok):5s} | tilt={tilt:5.2f}deg (track_err={perr:4.2f}deg) | tip={tip:5.1f}N | back={bcr*100:5.1f}% | t={sec:5.1f}s | {reason}", flush=True)
