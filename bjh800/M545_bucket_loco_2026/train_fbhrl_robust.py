"""
Multi-Seed Robust FB-HRL (Expanded Residual PPO) Trainer on the Balanced
Nominal + 1.20 m Cliff + 4-Regime Hard Field-Uncertainty Curriculum.
Validation set uses strictly held-out seeds (8000-8035): 12 clean/1.20m + 24 field-uncertainty.
"""
from __future__ import annotations
import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from scenarios import ScenarioSpec, TASK_TYPES, sample_scenario
from hard_stress_suite import sample_field_stress_scenario
from controller import OBS_DIM, ACT_DIM, run_episode
from policy_net import forward_np, save_policy


def _rollout_worker(args):
    spec_dict, weights, sample_seed = args
    spec = ScenarioSpec(**spec_dict)
    if weights is None:
        res = run_episode(spec, policy=None, nominal_model_ff=True, expanded_residual=True)
        return res, None

    rng = np.random.default_rng(sample_seed) if sample_seed is not None else None
    raw_actions = []
    std = np.exp(weights["log_std"]).astype(np.float32) if sample_seed is not None else None

    def policy_fn(obs: np.ndarray) -> np.ndarray:
        mu = forward_np(obs, weights).astype(np.float32)
        raw = mu if rng is None else (mu + std * rng.standard_normal(ACT_DIM).astype(np.float32))
        raw_actions.append(raw)
        return np.tanh(raw).astype(np.float32)

    res = run_episode(
        spec,
        policy=policy_fn,
        training_mode=(sample_seed is not None),
        nominal_model_ff=True,
        expanded_residual=True,
    )
    obs_arr, _, rew_arr = res.pop("traj")
    raw_arr = np.asarray(raw_actions, dtype=np.float32).reshape(-1, ACT_DIM)
    return res, (obs_arr, raw_arr, rew_arr)


def build_val_specs_36() -> tuple[list[ScenarioSpec], list[ScenarioSpec]]:
    clean12 = [sample_scenario(8000 + i, task=TASK_TYPES[i % 4], stage=2, domain_rand=False) for i in range(12)]
    stress24 = []
    for i in range(24):
        s = sample_field_stress_scenario(8200 + i, task=TASK_TYPES[i % 4])
        if s.mass_scale == 1.0 and s.ground_solref <= 0.03 and s.cross_slope_deg == 0.0:
            s.mass_scale = 1.26
            s.com_shift_x = 0.50 if (i % 2 == 0) else -0.45
            s.friction = 0.34
            s.torque_scale = 0.80
            s.ground_solref = 0.070
            s.imu_bias_deg = 2.8 if (i % 2 == 0) else -2.8
            s.cross_slope_deg = 4.0 if (i % 3 == 0) else -4.0
        stress24.append(s)
    return clean12, stress24


def eval_val(rows_clean: list[dict], rows_stress: list[dict]) -> tuple[float, dict]:
    sr_c = float(np.mean([r["ok"] for r in rows_clean]))
    sr_s = float(np.mean([r["ok"] for r in rows_stress]))
    tilt_c = float(np.mean([r["peak_tilt"] for r in rows_clean]))
    tilt_s = float(np.mean([r["peak_tilt"] for r in rows_stress]))
    uwur_all = float(np.mean([r["uwur_total_pct"] for r in (rows_clean + rows_stress)]))
    # Strongly reward BOTH 100% clean SR + high stress SR + low tilt on both!
    score = 150.0 * sr_c + 120.0 * sr_s - 4.5 * tilt_c - 3.5 * tilt_s - 2.0 * uwur_all
    return score, dict(
        clean_sr=round(100.0 * sr_c, 1),
        clean_tilt=round(tilt_c, 3),
        stress_sr=round(100.0 * sr_s, 1),
        stress_ok=int(sum(r["ok"] for r in rows_stress)),
        stress_tilt=round(tilt_s, 3),
        uwur_pct=round(uwur_all, 3),
        score=round(score, 2),
    )


def train(out_dir: Path, seed: int, gpu_id: int, epochs: int = 40, batch: int = 64, workers: int = 44):
    import torch
    from torch import nn

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    dev = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)

    class ActorCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.actor = nn.Sequential(
                nn.Linear(OBS_DIM, 128), nn.Tanh(),
                nn.Linear(128, 128), nn.Tanh(),
                nn.Linear(128, ACT_DIM),
            )
            self.critic = nn.Sequential(
                nn.Linear(OBS_DIM, 128), nn.Tanh(),
                nn.Linear(128, 128), nn.Tanh(),
                nn.Linear(128, 1),
            )
            nn.init.zeros_(self.actor[-1].weight)
            nn.init.zeros_(self.actor[-1].bias)
            self.log_std = nn.Parameter(torch.full((ACT_DIM,), np.log(0.42), dtype=torch.float32))

        def act_mean(self, x):
            return self.actor(x)

        def value(self, x):
            return self.critic(x).squeeze(-1)

    net = ActorCritic().to(dev)
    opt = torch.optim.Adam([
        {"params": list(net.actor.parameters()) + [net.log_std], "lr": 4.5e-4},
        {"params": net.critic.parameters(), "lr": 1e-3},
    ])

    obs_mean = np.zeros(OBS_DIM, dtype=np.float32)
    obs_var = np.ones(OBS_DIM, dtype=np.float32)
    obs_count = 1e-4

    def export_weights():
        layers = [m for m in net.actor if isinstance(m, nn.Linear)]
        return dict(
            w1=layers[0].weight.detach().cpu().numpy().T.copy(),
            b1=layers[0].bias.detach().cpu().numpy().copy(),
            w2=layers[1].weight.detach().cpu().numpy().T.copy(),
            b2=layers[1].bias.detach().cpu().numpy().copy(),
            w3=layers[2].weight.detach().cpu().numpy().T.copy(),
            b3=layers[2].bias.detach().cpu().numpy().copy(),
            log_std=net.log_std.detach().cpu().numpy().copy(),
            obs_mean=obs_mean.copy(),
            obs_std=np.sqrt(obs_var + 1e-4).astype(np.float32),
        )

    val_clean, val_stress = build_val_specs_36()
    t0 = time.monotonic()
    best_score = -1e9
    history = []

    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        bc = [r[0] for r in pool.map(_rollout_worker, [(s.to_dict(), None, None) for s in val_clean])]
        bs = [r[0] for r in pool.map(_rollout_worker, [(s.to_dict(), None, None) for s in val_stress])]
        b_sc, b_st = eval_val(bc, bs)
        print(f"[s{seed} VAL BASELINE WBC-Force] {b_st}", flush=True)

        for ep in range(epochs):
            w_cur = export_weights()
            jobs = []
            for bi in range(batch):
                task = TASK_TYPES[bi % 4]
                sc_seed = 400000 + seed * 10000 + ep * batch + bi
                smp_seed = 9000000 + seed * 10000 + ep * batch + bi
                sp = sample_field_stress_scenario(sc_seed, task=task)
                jobs.append((sp.to_dict(), w_cur, smp_seed))

            results = list(pool.map(_rollout_worker, jobs))
            rows = [r[0] for r in results]
            trajs = [r[1] for r in results if r[1] is not None and len(r[1][0]) > 0]
            obs_all = np.concatenate([t[0] for t in trajs], axis=0)
            act_all = np.concatenate([t[1] for t in trajs], axis=0)
            rew_all = np.concatenate([t[2] for t in trajs], axis=0)
            lens = [len(t[0]) for t in trajs]

            if ep < 12:
                b_mean = obs_all.mean(axis=0)
                b_var = obs_all.var(axis=0)
                b_n = float(len(obs_all))
                delta = b_mean - obs_mean
                tot = obs_count + b_n
                obs_mean = obs_mean + delta * (b_n / tot)
                obs_var = (obs_var * obs_count + b_var * b_n + delta * delta * obs_count * b_n / tot) / tot
                obs_count = tot

            obs_std = np.sqrt(obs_var + 1e-4).astype(np.float32)
            x_old = np.clip((obs_all - w_cur["obs_mean"]) / w_cur["obs_std"], -6.0, 6.0)
            x_new = np.clip((obs_all - obs_mean) / obs_std, -6.0, 6.0)
            X_old = torch.as_tensor(x_old, dtype=torch.float32, device=dev)
            X_new = torch.as_tensor(x_new, dtype=torch.float32, device=dev)
            A = torch.as_tensor(act_all, dtype=torch.float32, device=dev)

            with torch.no_grad():
                std_t = net.log_std.exp().clamp(0.08, 0.60)
                old_logp = torch.distributions.Normal(net.act_mean(X_old), std_t).log_prob(A).sum(dim=1)
                vals = net.value(X_new).cpu().numpy()

            adv = np.empty(len(rew_all), dtype=np.float32)
            offset = 0
            for n_ep in lens:
                nxt = 0.0
                gae = 0.0
                for j in range(offset + n_ep - 1, offset - 1, -1):
                    delta = rew_all[j] + 0.99 * nxt - vals[j]
                    gae = delta + 0.99 * 0.95 * gae
                    adv[j] = gae
                    nxt = vals[j]
                offset += n_ep

            ret_t = torch.as_tensor(adv + vals, dtype=torch.float32, device=dev)
            adv_t = torch.as_tensor(adv, dtype=torch.float32, device=dev)
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-6)

            mb_size = min(512, max(64, len(X_new) // 6))
            for _ in range(6):
                perm = torch.randperm(len(X_new), device=dev)
                for idx_mb in perm.split(mb_size):
                    std_cur = net.log_std.exp().clamp(0.08, 0.60)
                    dist = torch.distributions.Normal(net.act_mean(X_new[idx_mb]), std_cur)
                    logp = dist.log_prob(A[idx_mb]).sum(dim=1)
                    ratio = (logp - old_logp[idx_mb]).exp()
                    ga = adv_t[idx_mb]
                    pg_loss = -torch.minimum(ratio * ga, ratio.clamp(0.82, 1.18) * ga).mean()
                    v_loss = nn.functional.smooth_l1_loss(net.value(X_new[idx_mb]), ret_t[idx_mb])
                    ent = dist.entropy().sum(dim=1).mean()
                    loss = pg_loss + 0.5 * v_loss - 0.004 * ent
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 0.8)
                    opt.step()

            tr_sr = 100.0 * float(np.mean([r["ok"] for r in rows]))
            rec = dict(epoch=ep + 1, train_sr=round(tr_sr, 1), elapsed_s=round(time.monotonic() - t0, 1))

            if (ep + 1) % 4 == 0 or ep == epochs - 1:
                w_val = export_weights()
                vc = [r[0] for r in pool.map(_rollout_worker, [(s.to_dict(), w_val, None) for s in val_clean])]
                vs = [r[0] for r in pool.map(_rollout_worker, [(s.to_dict(), w_val, None) for s in val_stress])]
                v_sc, v_st = eval_val(vc, vs)
                rec["val"] = v_st
                print(f"[s{seed} ep={ep+1:02d}/{epochs}] tr_sr={tr_sr:5.1f}% | VAL={v_st} ({rec['elapsed_s']:.0f}s)", flush=True)
                if v_sc > best_score:
                    best_score = v_sc
                    save_policy(out_dir / "best_policy.npz", w_val)
            else:
                print(f"[s{seed} ep={ep+1:02d}/{epochs}] tr_sr={tr_sr:5.1f}% ({rec['elapsed_s']:.0f}s)", flush=True)
            history.append(rec)

        save_policy(out_dir / "final_policy.npz", export_weights())
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        print(f"[s{seed}] DONE! best_score={best_score:.2f} -> {out_dir / 'best_policy.npz'}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=44)
    args = ap.parse_args()
    train(
        Path(__file__).resolve().parent / "results" / f"ppo_robust_v4_s{args.seed}",
        seed=args.seed, gpu_id=args.gpu, epochs=args.epochs, batch=args.batch, workers=args.workers,
    )
