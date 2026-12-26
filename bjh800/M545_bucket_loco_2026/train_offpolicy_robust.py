"""Train Residual SAC or Residual TD3 on the exact same robust field-uncertainty distribution for 100% fair comparison."""
from __future__ import annotations
import argparse, json, multiprocessing as mp, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from scenarios import ScenarioSpec, TASK_TYPES
from hard_stress_suite import sample_field_stress_scenario
from train_fbhrl_robust import build_val_specs_36, eval_val
from controller import OBS_DIM, ACT_DIM, run_episode
from policy_net import forward_np, save_policy


def _roll_worker(args):
    spec_dict, weights, noise_std, sample_seed = args
    spec = ScenarioSpec(**spec_dict)
    rng = np.random.default_rng(sample_seed) if sample_seed is not None else None
    acts = []

    def pfn(obs):
        mu = forward_np(obs, weights).astype(np.float32)
        if rng is not None and noise_std > 0:
            a = np.tanh(mu + noise_std * rng.standard_normal(ACT_DIM).astype(np.float32))
        else:
            a = np.tanh(mu)
        acts.append(a)
        return a.astype(np.float32)

    res = run_episode(spec, policy=pfn, training_mode=(sample_seed is not None), nominal_model_ff=True, expanded_residual=True)
    obs_arr, _, rew_arr = res.pop("traj")
    act_arr = np.asarray(acts, dtype=np.float32).reshape(-1, ACT_DIM)
    return res, (obs_arr, act_arr, rew_arr)


def train_offpolicy(algo: str, out_dir: Path, gpu_id: int, epochs: int = 32, batch: int = 24, workers: int = 16, seed: int = 2026):
    import torch
    from torch import nn

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")

    actor = nn.Sequential(nn.Linear(OBS_DIM, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, ACT_DIM)).to(dev)
    nn.init.zeros_(actor[-1].weight); nn.init.zeros_(actor[-1].bias)
    actor_t = nn.Sequential(nn.Linear(OBS_DIM, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, ACT_DIM)).to(dev)
    actor_t.load_state_dict(actor.state_dict())

    def make_q():
        return nn.Sequential(nn.Linear(OBS_DIM + ACT_DIM, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1)).to(dev)

    q1, q2 = make_q(), make_q()
    q1_t, q2_t = make_q(), make_q()
    q1_t.load_state_dict(q1.state_dict()); q2_t.load_state_dict(q2.state_dict())

    opt_a = torch.optim.Adam(actor.parameters(), lr=3e-4)
    opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=1e-3)

    obs_mean = np.zeros(OBS_DIM, dtype=np.float32)
    obs_std = np.ones(OBS_DIM, dtype=np.float32)
    buf_s, buf_a, buf_r, buf_ns, buf_d = [], [], [], [], []
    max_buf = 60000

    def exp_w():
        ls = [m for m in actor if isinstance(m, nn.Linear)]
        return dict(
            w1=ls[0].weight.detach().cpu().numpy().T.copy(), b1=ls[0].bias.detach().cpu().numpy().copy(),
            w2=ls[1].weight.detach().cpu().numpy().T.copy(), b2=ls[1].bias.detach().cpu().numpy().copy(),
            w3=ls[2].weight.detach().cpu().numpy().T.copy(), b3=ls[2].bias.detach().cpu().numpy().copy(),
            obs_mean=obs_mean.copy(), obs_std=obs_std.copy(),
        )

    val_clean, val_stress = build_val_specs_36()
    best_sc = -1e9
    hist = []
    t0 = time.monotonic()

    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        for ep in range(epochs):
            w_cur = exp_w()
            noise = 0.35 if algo == "sac" else 0.30
            jobs = [(sample_field_stress_scenario(600000 + ep * batch + bi, TASK_TYPES[bi % 4]).to_dict(), w_cur, noise, 7000000 + ep * batch + bi) for bi in range(batch)]
            out = list(pool.map(_roll_worker, jobs))
            for _, tr in out:
                ob, ac, rw = tr
                if len(ob) < 2:
                    continue
                for j in range(len(ob) - 1):
                    buf_s.append(ob[j]); buf_a.append(ac[j]); buf_r.append(rw[j]); buf_ns.append(ob[j + 1]); buf_d.append(0.0)
                buf_s.append(ob[-1]); buf_a.append(ac[-1]); buf_r.append(rw[-1]); buf_ns.append(ob[-1]); buf_d.append(1.0)
            if len(buf_s) > max_buf:
                cut = len(buf_s) - max_buf
                del buf_s[:cut], buf_a[:cut], buf_r[:cut], buf_ns[:cut], buf_d[:cut]

            if ep == 0 and len(buf_s) > 100:
                arr = np.asarray(buf_s, dtype=np.float32)
                obs_mean = arr.mean(0); obs_std = np.sqrt(arr.var(0) + 1e-4).astype(np.float32)

            if len(buf_s) >= 512:
                S_all = np.clip((np.asarray(buf_s, dtype=np.float32) - obs_mean) / obs_std, -6.0, 6.0)
                NS_all = np.clip((np.asarray(buf_ns, dtype=np.float32) - obs_mean) / obs_std, -6.0, 6.0)
                A_all = np.asarray(buf_a, dtype=np.float32)
                R_all = np.asarray(buf_r, dtype=np.float32)
                D_all = np.asarray(buf_d, dtype=np.float32)
                n_buf = len(S_all)
                for step_i in range(60):
                    idx = rng.integers(0, n_buf, size=256)
                    s = torch.as_tensor(S_all[idx], device=dev)
                    ns = torch.as_tensor(NS_all[idx], device=dev)
                    a = torch.as_tensor(A_all[idx], device=dev)
                    r = torch.as_tensor(R_all[idx], device=dev).unsqueeze(1)
                    dn = torch.as_tensor(D_all[idx], device=dev).unsqueeze(1)
                    with torch.no_grad():
                        na = torch.tanh(actor_t(ns))
                        if algo == "td3":
                            na = (na + torch.randn_like(na).clamp(-0.3, 0.3) * 0.2).clamp(-1, 1)
                        else:
                            na = (na + torch.randn_like(na) * 0.15).clamp(-1, 1)
                        tq = torch.minimum(q1_t(torch.cat([ns, na], 1)), q2_t(torch.cat([ns, na], 1)))
                        if algo == "sac":
                            tq = tq - 0.05 * (na ** 2).sum(1, keepdim=True)
                        y = r + 0.99 * (1.0 - dn) * tq
                    qloss = nn.functional.mse_loss(q1(torch.cat([s, a], 1)), y) + nn.functional.mse_loss(q2(torch.cat([s, a], 1)), y)
                    opt_q.zero_grad(); qloss.backward(); nn.utils.clip_grad_norm_(list(q1.parameters()) + list(q2.parameters()), 1.0); opt_q.step()
                    if algo == "sac" or (step_i % 2 == 0):
                        pa = torch.tanh(actor(s))
                        aloss = -q1(torch.cat([s, pa], 1)).mean()
                        if algo == "sac":
                            aloss = aloss + 0.02 * (pa ** 2).mean()
                        opt_a.zero_grad(); aloss.backward(); nn.utils.clip_grad_norm_(actor.parameters(), 0.8); opt_a.step()
                        with torch.no_grad():
                            for p, pt in zip(actor.parameters(), actor_t.parameters()): pt.data.mul_(0.995).add_(0.005 * p.data)
                            for p, pt in zip(q1.parameters(), q1_t.parameters()): pt.data.mul_(0.995).add_(0.005 * p.data)
                            for p, pt in zip(q2.parameters(), q2_t.parameters()): pt.data.mul_(0.995).add_(0.005 * p.data)

            if (ep + 1) % 8 == 0 or ep == epochs - 1:
                wv = exp_w()
                vc = [r[0] for r in pool.map(_roll_worker, [(s.to_dict(), wv, 0.0, None) for s in val_clean])]
                vs = [r[0] for r in pool.map(_roll_worker, [(s.to_dict(), wv, 0.0, None) for s in val_stress])]
                v_sc, v_st = eval_val(vc, vs)
                hist.append(dict(epoch=ep + 1, val=v_st))
                print(f"[{algo.upper()} ep={ep+1:02d}/{epochs}] VAL={v_st} ({time.monotonic()-t0:.0f}s)", flush=True)
                if v_sc > best_sc:
                    best_sc = v_sc
                    save_policy(out_dir / "best_policy.npz", wv)
        save_policy(out_dir / "final_policy.npz", exp_w())
        (out_dir / "history.json").write_text(json.dumps(hist, indent=2))
        print(f"[{algo.upper()}] DONE best={best_sc:.2f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["sac", "td3"], required=True)
    ap.add_argument("--gpu", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=32)
    args = ap.parse_args()
    train_offpolicy(args.algo, Path(__file__).resolve().parent / "results" / f"{args.algo}_robust_v4", gpu_id=args.gpu, epochs=args.epochs)
