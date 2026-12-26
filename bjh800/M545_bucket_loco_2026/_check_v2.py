import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from pathlib import Path
from hard_stress_suite import build_hard_field_stress_48
from eval_suite import build_heldout_specs
from controller import run_episode
from policy_net import load_policy, forward_np

def _ev(args):
    sp, w, kw = args
    pol = (lambda o: np.tanh(forward_np(o, w)).astype(np.float32)) if w is not None else None
    return run_episode(sp, policy=pol, **kw)

if __name__ == "__main__":
    items = build_hard_field_stress_48()
    specs = [sp for _, sp in items]
    held = build_heldout_specs()
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=64, mp_context=ctx) as ex:
        for s in (2026, 2027, 2028):
            w = load_policy(Path(f"/media/fulei/m545/m545-legged-control-2026h2/bjh800/M545_bucket_loco_2026/results/ppo_robust_s{s}/best_policy.npz"))
            r_st = list(ex.map(_ev, [(sp, w, {"nominal_model_ff": True, "expanded_residual": True}) for sp in specs]))
            r_hd = list(ex.map(_ev, [(sp, w, {"nominal_model_ff": True, "expanded_residual": True}) for sp in held]))
            print(f"\n=== Robust FB-HRL s{s} ===")
            print(f"  Held128 : {sum(r['ok'] for r in r_hd)}/128 ({100*np.mean([r['ok'] for r in r_hd]):.1f}%) | tilt={np.mean([r['peak_tilt'] for r in r_hd]):.3f} | az={np.mean([r['peak_az'] for r in r_hd]):.3f} | work={np.mean([r['work_kJ'] for r in r_hd]):.1f} | uwur={np.mean([r['uwur_total_pct'] for r in r_hd]):.3f}%")
            for gi, gname in enumerate(["Payload_CoM", "LiDAR_SoftSoil", "Mud_Derate_Slope", "Severe_Combined"]):
                sub = r_st[gi*12:(gi+1)*12]
                print(f"  Stress[{gname:16s}]: {sum(r['ok'] for r in sub):2d}/12 ({100*np.mean([r['ok'] for r in sub]):5.1f}%) | tilt={np.mean([r['peak_tilt'] for r in sub]):.2f} | uwur={np.mean([r['uwur_total_pct'] for r in sub]):.3f}%")
            print(f"  Stress48 TOTAL: {sum(r['ok'] for r in r_st)}/48 ({100*np.mean([r['ok'] for r in r_st]):.1f}%) | tilt={np.mean([r['peak_tilt'] for r in r_st]):.2f} | uwur={np.mean([r['uwur_total_pct'] for r in r_st]):.3f}%")
