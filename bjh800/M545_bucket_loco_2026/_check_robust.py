import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from pathlib import Path
from hard_stress_suite import build_hard_field_stress_48
from controller import run_episode
from policy_net import load_policy, forward_np

def _ev(args):
    sp, w, kw = args
    pol = (lambda o: np.tanh(forward_np(o, w)).astype(np.float32)) if w is not None else None
    return run_episode(sp, policy=pol, **kw)

if __name__ == "__main__":
    items = build_hard_field_stress_48()
    specs = [sp for _, sp in items]
    w26 = load_policy(Path("/media/fulei/m545/m545-legged-control-2026h2/bjh800/M545_bucket_loco_2026/results/ppo_robust_s2026/best_policy.npz"))
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=48, mp_context=ctx) as ex:
        r_wbc = list(ex.map(_ev, [(s, None, {"nominal_model_ff": True}) for s in specs]))
        r_ppo = list(ex.map(_ev, [(s, w26, {"nominal_model_ff": True, "expanded_residual": True}) for s in specs]))
    for label, rows in [("WBC-Force", r_wbc), ("FB-HRL-Robust(s2026)", r_ppo)]:
        print(f"\n--- {label} ---")
        for gi, gname in enumerate(["Payload_CoM", "LiDAR_SoftSoil", "Mud_Derate_Slope", "Severe_Combined"]):
            sub = rows[gi*12:(gi+1)*12]
            ok_n = sum(r["ok"] for r in sub)
            tilt = np.mean([r["peak_tilt"] for r in sub])
            uwur = np.mean([r["uwur_total_pct"] for r in sub])
            fails = [r["reason"] for r in sub if not r["ok"]]
            print(f"  {gname:16s}: {ok_n:2d}/12 ({100*ok_n/12:5.1f}%) | tilt={tilt:.2f} | uwur={uwur:.3f}% | fails={fails[:4]}")
        print(f"  TOTAL: {sum(r['ok'] for r in rows)}/48 ({100*np.mean([r['ok'] for r in rows]):.1f}%) | tilt={np.mean([r['peak_tilt'] for r in rows]):.2f} | work={np.mean([r['work_kJ'] for r in rows]):.1f}kJ")
