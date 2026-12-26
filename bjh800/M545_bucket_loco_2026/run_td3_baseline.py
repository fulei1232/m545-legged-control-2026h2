"""
Strong External Algorithm Comparison Suite (Part B):
  Residual TD3 (Twin Delayed Deep Deterministic Policy Gradient) on GPU 1.
  Exact same 45D obs, 6D action, 3-stage curriculum, 40 epochs x 64 eps = 2560 eps budget.
  Evaluated deterministically on the exact same 128 held-out scenarios + 7 Sim-to-Real stress tests.
Outputs: results/multiseed_stats/extra_td3.json
"""
from __future__ import annotations
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scenarios import ScenarioSpec, TASK_TYPES, sample_scenario
from controller import OBS_DIM, ACT_DIM, run_episode
from policy_net import save_policy, load_policy, make_policy_fn
from eval_suite import build_heldout_specs, build_stress_specs, summarize
from train_ppo import composite_score, build_val_tasks

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results" / "multiseed_stats"
TD3_DIR = ROOT / "results" / "td3_multitask"


class TD3Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc0 = nn.Linear(OBS_DIM, 128)
        self.fc1 = nn.Linear(128, 128)
        self.fc2 = nn.Linear(128, ACT_DIM)
        nn.init.uniform_(self.fc2.weight, -1e-3, 1e-3)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        h = torch.tanh(self.fc0(x))
        h = torch.tanh(self.fc1(h))
        return torch.tanh(self.fc2(h))

    def export_np(self):
        return dict(
            w0=self.fc0.weight.detach().cpu().numpy().astype(np.float32),
            b0=self.fc0.bias.detach().cpu().numpy().astype(np.float32),
            w1=self.fc1.weight.detach().cpu().numpy().astype(np.float32),
            b1=self.fc1.bias.detach().cpu().numpy().astype(np.float32),
            w2=self.fc2.weight.detach().cpu().numpy().astype(np.float32),
            b2=self.fc2.bias.detach().cpu().numpy().astype(np.float32),
            log_std=np.full(ACT_DIM, -2.0, dtype=np.float32),
        )


class TwinQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.q1 = nn.Sequential(nn.Linear(OBS_DIM + ACT_DIM, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1))
        self.q2 = nn.Sequential(nn.Linear(OBS_DIM + ACT_DIM, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1))

    def forward(self, o, a):
        x = torch.cat([o, a], dim=-1)
        return self.q1(x), self.q2(x)

    def q1_only(self, o, a):
        return self.q1(torch.cat([o, a], dim=-1))


def _td3_rollout(args):
    seed, task, stage, dr, aw, noise_std, sample_seed = args
    spec = sample_scenario(seed, task=task, stage=stage, domain_rand=dr)
    rng = np.random.default_rng(sample_seed) if sample_seed is not None else None
    acts = []

    def policy_fn(obs: np.ndarray) -> np.ndarray:
        h = np.tanh(obs @ aw["w0"].T + aw["b0"])
        h = np.tanh(h @ aw["w1"].T + aw["b1"])
        a = np.tanh(h @ aw["w2"].T + aw["b2"])
        if rng is not None and noise_std > 0.0:
            a = np.clip(a + noise_std * rng.standard_normal(ACT_DIM), -1.0, 1.0)
        a = a.astype(np.float32)
        acts.append(a)
        return a

    res = run_episode(spec, policy=policy_fn, training_mode=(sample_seed is not None))
    obs_arr, _, rew_arr = res.pop("traj")
    act_arr = np.asarray(acts, dtype=np.float32).reshape(-1, ACT_DIM)
    return res, (obs_arr, act_arr, rew_arr)


def _eval_saved(args):
    spec_dict, pol_path = args
    sp = ScenarioSpec(**spec_dict)
    w = load_policy(Path(pol_path))
    pol = make_policy_fn(w, deterministic=True)
    res = run_episode(sp, policy=pol)
    res.pop("traj", None)
    return res


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TD3_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:1" if torch.cuda.device_count() > 1 else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(2026)

    actor = TD3Actor().to(dev)
    actor_t = TD3Actor().to(dev)
    actor_t.load_state_dict(actor.state_dict())
    critic = TwinQ().to(dev)
    critic_t = TwinQ().to(dev)
    critic_t.load_state_dict(critic.state_dict())

    opt_a = torch.optim.Adam(actor.parameters(), lr=3e-4)
    opt_c = torch.optim.Adam(critic.parameters(), lr=3e-4)

    CAP = 200000
    buf_o = np.zeros((CAP, OBS_DIM), dtype=np.float32)
    buf_a = np.zeros((CAP, ACT_DIM), dtype=np.float32)
    buf_r = np.zeros((CAP, 1), dtype=np.float32)
    buf_o2 = np.zeros((CAP, OBS_DIM), dtype=np.float32)
    buf_d = np.zeros((CAP, 1), dtype=np.float32)
    ptr, size = 0, 0

    val_tasks = build_val_tasks(n_per_task=8)
    best_score = -1e9
    curve = []
    workers = 48
    ctx = mp.get_context("spawn")
    t0 = time.time()
    print("=== Training Residual TD3 (40 epochs x 64 eps = 2560 eps, GPU 1) ===", flush=True)

    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        for ep in range(1, 41):
            stage = 1 if ep <= 10 else (2 if ep <= 24 else 3)
            dr = (stage == 3)
            aw = actor.export_np()
            noise_std = 0.22 - 0.14 * (ep / 40.0)
            jobs = [(2026 * 10000 + ep * 100 + i, TASK_TYPES[i % 4], stage, dr, aw, noise_std, 810000 + ep * 100 + i) for i in range(64)]
            outs = list(ex.map(_td3_rollout, jobs))

            ep_rows = []
            for res, (o, a, r) in outs:
                ep_rows.append(res)
                T = min(len(o), len(a), len(r))
                if T < 2:
                    continue
                for t in range(T):
                    buf_o[ptr] = o[t]
                    buf_a[ptr] = a[t]
                    buf_r[ptr, 0] = r[t]
                    buf_o2[ptr] = o[min(t + 1, T - 1)]
                    buf_d[ptr, 0] = 1.0 if t == T - 1 else 0.0
                    ptr = (ptr + 1) % CAP
                    size = min(size + 1, CAP)

            if size >= 1024:
                for step_i in range(250):
                    bi = np.random.randint(0, size, size=512)
                    bo = torch.from_numpy(buf_o[bi]).to(dev)
                    ba = torch.from_numpy(buf_a[bi]).to(dev)
                    br = torch.from_numpy(buf_r[bi]).to(dev)
                    bo2 = torch.from_numpy(buf_o2[bi]).to(dev)
                    bd = torch.from_numpy(buf_d[bi]).to(dev)

                    with torch.no_grad():
                        eps_n = torch.clamp(torch.randn_like(ba) * 0.15, -0.35, 0.35)
                        a2 = torch.clamp(actor_t(bo2) + eps_n, -1.0, 1.0)
                        qt1, qt2 = critic_t(bo2, a2)
                        q_targ = br + 0.99 * (1.0 - bd) * torch.min(qt1, qt2)
                    q1, q2 = critic(bo, ba)
                    loss_c = F.mse_loss(q1, q_targ) + F.mse_loss(q2, q_targ)
                    opt_c.zero_grad()
                    loss_c.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), 2.0)
                    opt_c.step()

                    if step_i % 2 == 0:
                        loss_a = -critic.q1_only(bo, actor(bo)).mean()
                        opt_a.zero_grad()
                        loss_a.backward()
                        nn.utils.clip_grad_norm_(actor.parameters(), 2.0)
                        opt_a.step()
                        with torch.no_grad():
                            for p, pt in zip(actor.parameters(), actor_t.parameters()):
                                pt.data.mul_(0.995).add_(p.data, alpha=0.005)
                            for p, pt in zip(critic.parameters(), critic_t.parameters()):
                                pt.data.mul_(0.995).add_(p.data, alpha=0.005)

            tr_score, tr_st = composite_score(ep_rows)
            rec = dict(epoch=ep, stage=stage, train=tr_st)
            if ep in (1, 10, 20, 24, 30, 35, 40):
                aw_val = actor.export_np()
                vjobs = [(s, tk, stg, dr_v, aw_val, 0.0, None) for (s, tk, stg, dr_v) in val_tasks]
                vouts = list(ex.map(_td3_rollout, vjobs))
                vrows = [r for r, _ in vouts]
                vscore, vst = composite_score(vrows)
                rec["val"] = vst
                if vscore > best_score:
                    best_score = vscore
                    save_policy(TD3_DIR / "best_policy.npz", aw_val)
                print(f"  [TD3 ep {ep:2d}/40 stg={stage}] tr_SR={tr_st['sr']*100:5.1f}% | val_SR={vst['sr']*100:5.1f}% tilt={vst['peak_tilt']:.3f} az={vst['peak_az']:.2f} ({time.time()-t0:.0f}s)", flush=True)
            curve.append(rec)

    (TD3_DIR / "learning_curve.json").write_text(json.dumps(curve, indent=2))
    held = build_heldout_specs(n_per_task=32)
    pol_path = str(TD3_DIR / "best_policy.npz")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        rows = list(ex.map(_eval_saved, [(s.__dict__, pol_path) for s in held]))
    summ = summarize(rows)
    print(f"  Residual TD3 Held-Out 128: SR={summ.get('overall', summ).get('sr', 0)*100:.2f}% | tilt={summ.get('overall', summ).get('peak_tilt', summ.get('overall', summ).get('peak_tilt_mean', 0)):.3f}deg | az={summ.get('overall', summ).get('peak_az', summ.get('overall', summ).get('peak_az_mean', 0)):.3f} | work={summ.get('overall', summ).get('work_kJ', summ.get('overall', summ).get('work_kJ_mean', 0)):.1f}kJ", flush=True)

    stress_out = {}
    for cond, specs in build_stress_specs().items():
        with ProcessPoolExecutor(max_workers=min(32, workers), mp_context=ctx) as ex:
            srows = list(ex.map(_eval_saved, [(s.__dict__, pol_path) for s in specs]))
        stress_out[cond] = summarize(srows)

    p = OUT_DIR / "extra_td3.json"
    p.write_text(json.dumps(dict(Residual_TD3=dict(heldout=summ, stress=stress_out, curve=curve)), indent=2))
    print(f"\nALL PART-B TD3 BASELINE SAVED -> {p}", flush=True)


if __name__ == "__main__":
    main()
