import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scenarios import ScenarioSpec
from hard_stress_suite import build_hard_field_stress_48
from controller import run_episode
from policy_net import load_policy, forward_np

RES = Path("/media/fulei/m545/m545-legged-control-2026h2/bjh800/M545_bucket_loco_2026/results")

def _ev(args):
    sp_d, w, exp = args
    pol = (lambda o: np.tanh(forward_np(o, w)).astype(np.float32)) if w is not None else None
    return run_episode(ScenarioSpec(**sp_d), policy=pol, nominal_model_ff=True, expanded_residual=exp)

if __name__ == "__main__":
    specs = [sp for _, sp in build_hard_field_stress_48()]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=48, mp_context=ctx) as ex:
        for label, pth in [
            ("FB_HRL_120m_Native (tight)", RES / "ppo_multitask_120m" / "best_policy.npz"),
            ("FB_HRL_s2026 (tight)", RES / "ppo_multitask_s2026" / "best_policy.npz"),
            ("FB_HRL_s2027 (tight)", RES / "ppo_multitask_s2027" / "best_policy.npz"),
            ("FB_HRL_s2028 (tight)", RES / "ppo_multitask_s2028" / "best_policy.npz"),
            ("FB_HRL_s2029 (tight)", RES / "ppo_multitask_s2029" / "best_policy.npz"),
            ("FB_HRL_s2030 (tight)", RES / "ppo_multitask_s2030" / "best_policy.npz"),
        ]:
            w = load_policy(pth)
            rs = list(ex.map(_ev, [(s.to_dict(), w, False) for s in specs]))
            sr = 100.0 * np.mean([r["ok"] for r in rs])
            ok_r = [r for r in rs if r["ok"]]
            tilt = np.mean([r["peak_tilt"] for r in ok_r])
            work = np.mean([r["work_kJ"] for r in ok_r])
            uwur = np.mean([r["uwur_total_pct"] for r in rs])
            print(f"{label:28s}: {len(ok_r):2d}/48 ({sr:5.1f}%) | tilt={tilt:.3f}deg | work={work:.1f}kJ | uwur={uwur:.3f}%")
