import json, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import sys

PROJ = Path("/media/fulei/m545/m545-legged-control-2026h2/bjh800/M545_bucket_loco_2026")
sys.path.insert(0, str(PROJ))
from scenarios import ScenarioSpec
from controller import OBS_DIM, run_episode
from policy_net import load_policy, save_policy, make_policy_fn
from eval_suite import build_heldout_specs, build_stress_specs, summarize

TD3_PATH = PROJ / "results" / "td3_multitask" / "best_policy.npz"

def _ev(spec_dict):
    sp = ScenarioSpec(**spec_dict)
    w = load_policy(TD3_PATH)
    pol = make_policy_fn(w, deterministic=True)
    res = run_episode(sp, policy=pol)
    res.pop("traj", None)
    return res

def main():
    raw = load_policy(TD3_PATH)
    if "obs_mean" not in raw:
        fixed = dict(
            obs_mean=np.zeros(OBS_DIM, dtype=np.float32),
            obs_std=np.ones(OBS_DIM, dtype=np.float32),
            w1=raw["w0"].T.copy(), b1=raw["b0"].copy(),
            w2=raw["w1"].T.copy(), b2=raw["b1"].copy(),
            w3=raw["w2"].T.copy(), b3=raw["b2"].copy(),
            log_std=raw["log_std"].copy(),
        )
        save_policy(TD3_PATH, fixed)

    ctx = mp.get_context("spawn")
    held = build_heldout_specs(n_per_task=32)
    with ProcessPoolExecutor(max_workers=48, mp_context=ctx) as ex:
        rows = list(ex.map(_ev, [s.__dict__ for s in held]))
    summ = summarize(rows)
    print(f"Residual TD3 Held-Out 128: SR={summ['sr_pct']:.2f}% | tilt={summ['peak_tilt_deg']:.3f}deg | az={summ['peak_az_ms2']:.3f} | work={summ['work_kJ']:.1f}kJ", flush=True)

    stress_out = {}
    for cond, specs in build_stress_specs().items():
        with ProcessPoolExecutor(max_workers=32, mp_context=ctx) as ex:
            srows = list(ex.map(_ev, [s.__dict__ for s in specs]))
        stress_out[cond] = summarize(srows)

    curve = json.loads((PROJ / "results" / "td3_multitask" / "learning_curve.json").read_text())
    out_p = PROJ / "results" / "multiseed_stats" / "extra_td3.json"
    out_p.write_text(json.dumps(dict(Residual_TD3=dict(heldout=summ, stress=stress_out, curve=curve)), indent=2))
    print(f"SAVED {out_p}", flush=True)

if __name__ == "__main__":
    main()
