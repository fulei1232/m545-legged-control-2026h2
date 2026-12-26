"""
3-Stage Curriculum On-Policy PPO Trainer for the Unified Multi-Task M545 Bucket-Back Controller.
Trains ONE 45D -> 128 -> 128 -> 6D policy across all 4 extreme scenarios:
  - Gap (trench crossing)
  - Step-Up (ledge climb)
  - Step-Down (vertical drop-off descent)
  - Obstacle (narrow wall, cylinder log/pipe, wide flat-top wall)
Uses 64-worker parallel MuJoCo rollouts + GPU PPO updates on H800.
"""
from __future__ import annotations
import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from scenarios import TASK_TYPES, sample_scenario
from controller import OBS_DIM, ACT_DIM, run_episode
from policy_net import forward_np, save_policy, load_policy

ROOT = Path(__file__).resolve().parent / "results" / "ppo_multitask"


def _rollout_worker(args):
    seed, task, stage, dr, weights, sample_seed, ablation_scalar_obs = args
    spec = sample_scenario(seed, task=task, stage=stage, domain_rand=dr)
    if weights is None:
        res = run_episode(spec, policy=None, ablation_scalar_obs=ablation_scalar_obs)
        return res, None

    rng = np.random.default_rng(sample_seed) if sample_seed is not None else None
    raw_actions = []
    std = np.exp(weights["log_std"]).astype(np.float32) if sample_seed is not None else None

    def policy_fn(obs: np.ndarray) -> np.ndarray:
        mu = forward_np(obs, weights).astype(np.float32)
        if rng is None:
            raw = mu
        else:
            raw = mu + std * rng.standard_normal(ACT_DIM).astype(np.float32)
        raw_actions.append(raw)
        return np.tanh(raw).astype(np.float32)

    res = run_episode(spec, policy=policy_fn, ablation_scalar_obs=ablation_scalar_obs, training_mode=(sample_seed is not None))
    obs_arr, _, rew_arr = res.pop("traj")
    raw_arr = np.asarray(raw_actions, dtype=np.float32).reshape(-1, ACT_DIM)
    return res, (obs_arr, raw_arr, rew_arr)


def composite_score(rows: list[dict]) -> tuple[float, dict]:
    """Unified stability-first validation metric: SR, low tilt, low peak_az, efficiency."""
    n = len(rows)
    ok_rows = [r for r in rows if r["ok"]]
    sr = len(ok_rows) / max(1, n)
    if ok_rows:
        mean_tilt = float(np.mean([r["peak_tilt"] for r in ok_rows]))
        mean_az = float(np.mean([r["peak_az"] for r in ok_rows]))
        mean_s = float(np.mean([r["seconds"] for r in ok_rows]))
        mean_kj = float(np.mean([r["work_kJ"] for r in ok_rows]))
        mean_slip = float(np.mean([r["slip_rms"] for r in ok_rows]))
        mean_back = float(np.mean([r["back_contact_ratio"] for r in ok_rows]))
    else:
        mean_tilt, mean_az, mean_s, mean_kj, mean_slip, mean_back = 20.0, 10.0, 200.0, 2000.0, 1.0, 0.0

    # Higher is better: strongly reward success rate, stability (low tilt), smoothness (low az), efficiency
    score = 100.0 * sr - 2.5 * mean_tilt - 3.5 * mean_az - 0.04 * mean_s - 0.004 * mean_kj - 4.0 * mean_slip
    stats = dict(
        sr=round(sr, 4),
        ok=len(ok_rows),
        n=n,
        peak_tilt=round(mean_tilt, 3),
        peak_az=round(mean_az, 3),
        seconds=round(mean_s, 2),
        work_kJ=round(mean_kj, 1),
        slip_rms=round(mean_slip, 4),
        back_ratio=round(mean_back, 4),
        score=round(score, 3),
    )
    return score, stats


def build_val_tasks(n_per_task: int = 8) -> list[tuple[int, str, int, bool]]:
    tasks = []
    for ti, task in enumerate(TASK_TYPES):
        for i in range(n_per_task):
            # Half clean Stage-2 hard, half Stage-3 with domain randomization
            dr = (i >= n_per_task // 2)
            seed = 900000 + ti * 1000 + i
            tasks.append((seed, task, 3 if dr else 2, dr))
    return tasks


def train(
    out_dir: Path,
    epochs: int = 40,
    batch: int = 64,
    workers: int = 64,
    gpu_id: int = 0,
    seed: int = 2026,
    ablation_scalar_obs: bool = False,
):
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
            # Zero-init final actor layer so initial policy matches the verified analytical baseline!
            nn.init.zeros_(self.actor[-1].weight)
            nn.init.zeros_(self.actor[-1].bias)
            self.log_std = nn.Parameter(torch.full((ACT_DIM,), np.log(0.28), dtype=torch.float32))

        def act_mean(self, x):
            return self.actor(x)

        def value(self, x):
            return self.critic(x).squeeze(-1)

    net = ActorCritic().to(dev)
    opt = torch.optim.Adam([
        {"params": list(net.actor.parameters()) + [net.log_std], "lr": 3e-4},
        {"params": net.critic.parameters(), "lr": 1e-3},
    ])

    obs_mean = np.zeros(OBS_DIM, dtype=np.float32)
    obs_var = np.ones(OBS_DIM, dtype=np.float32)
    obs_count = 1e-4

    def export_weights() -> dict[str, np.ndarray]:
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

    val_specs = build_val_tasks(n_per_task=8)  # 32 validation scenarios (8 per task)
    t0 = time.monotonic()
    history = []
    best_score = -1e9
    total_episodes = 0
    total_decisions = 0

    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        # Evaluate analytical baseline (B2) on validation set first!
        base_out = list(pool.map(_rollout_worker, [(s, t, stg, dr, None, None, ablation_scalar_obs) for s, t, stg, dr in val_specs]))
        base_score, base_stats = composite_score([r[0] for r in base_out])
        print(f"[VAL BASELINE B2] {json.dumps(base_stats)}", flush=True)
        (out_dir / "val_baseline.json").write_text(json.dumps(dict(stats=base_stats, rows=[r[0] for r in base_out]), indent=2))

        for ep in range(epochs):
            # 3-Stage Curriculum schedule
            if ep < int(0.30 * epochs):
                stage, dr = 1, False
            elif ep < int(0.70 * epochs):
                stage, dr = 2, False
            else:
                stage, dr = 3, True

            w_cur = export_weights()
            # Stratified balanced sampling across all 4 extreme tasks every epoch!
            jobs = []
            for bi in range(batch):
                task = TASK_TYPES[bi % len(TASK_TYPES)]
                sc_seed = 100000 + seed * 10000 + ep * batch + bi
                smp_seed = 5000000 + seed * 10000 + ep * batch + bi
                jobs.append((sc_seed, task, stage, dr, w_cur, smp_seed, ablation_scalar_obs))

            results = list(pool.map(_rollout_worker, jobs))
            rows = [r[0] for r in results]
            trajs = [r[1] for r in results if r[1] is not None and len(r[1][0]) > 0]

            obs_all = np.concatenate([t[0] for t in trajs], axis=0)
            act_all = np.concatenate([t[1] for t in trajs], axis=0)
            rew_all = np.concatenate([t[2] for t in trajs], axis=0)
            lens = [len(t[0]) for t in trajs]

            # Update running obs normalization stats (first 15 epochs, then freeze for stability)
            if ep < 15:
                b_mean = obs_all.mean(axis=0)
                b_var = obs_all.var(axis=0)
                b_n = float(len(obs_all))
                delta = b_mean - obs_mean
                tot = obs_count + b_n
                obs_mean = obs_mean + delta * (b_n / tot)
                obs_var = (obs_var * obs_count + b_var * b_n + delta * delta * obs_count * b_n / tot) / tot
                obs_count = tot

            obs_std = np.sqrt(obs_var + 1e-4).astype(np.float32)
            # Normalize using the EXACT stats that collected the rollout for old_logp consistency!
            x_old = np.clip((obs_all - w_cur["obs_mean"]) / w_cur["obs_std"], -6.0, 6.0)
            x_new = np.clip((obs_all - obs_mean) / obs_std, -6.0, 6.0)

            X_old = torch.as_tensor(x_old, dtype=torch.float32, device=dev)
            X_new = torch.as_tensor(x_new, dtype=torch.float32, device=dev)
            A = torch.as_tensor(act_all, dtype=torch.float32, device=dev)

            with torch.no_grad():
                std_t = net.log_std.exp().clamp(0.05, 0.50)
                old_logp = torch.distributions.Normal(net.act_mean(X_old), std_t).log_prob(A).sum(dim=1)
                vals = net.value(X_new).cpu().numpy()

            # Compute GAE (gamma=0.99, lam=0.95)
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

            # PPO Clipped Surrogate updates
            mb_size = min(512, max(64, len(X_new) // 6))
            for _ in range(6):
                perm = torch.randperm(len(X_new), device=dev)
                for idx_mb in perm.split(mb_size):
                    std_cur = net.log_std.exp().clamp(0.05, 0.50)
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
                    nn.utils.clip_grad_norm_(net.parameters(), 0.7)
                    opt.step()

            # Clamp log_std cleanly
            with torch.no_grad():
                net.log_std.clamp_(np.log(0.07), np.log(0.35))

            total_episodes += len(rows)
            total_decisions += len(obs_all)
            _, tr_stats = composite_score(rows)
            entry = dict(
                epoch=ep + 1,
                stage=stage,
                dr=dr,
                total_episodes=total_episodes,
                total_decisions=total_decisions,
                train=tr_stats,
                std=round(float(net.log_std.exp().mean().item()), 4),
                elapsed_s=round(time.monotonic() - t0, 1),
            )

            # Periodic validation & checkpointing
            if (ep + 1) in {1, 8, 16, 24, 32, epochs} or (ep + 1) % 8 == 0:
                w_val = export_weights()
                val_out = list(pool.map(_rollout_worker, [(s, t, stg, dr_v, w_val, None, ablation_scalar_obs) for s, t, stg, dr_v in val_specs]))
                v_score, v_stats = composite_score([r[0] for r in val_out])
                entry["val"] = v_stats
                save_policy(out_dir / f"policy_ep{ep+1:03d}.npz", w_val)
                if v_score > best_score:
                    best_score = v_score
                    save_policy(out_dir / "best_policy.npz", w_val)
                    (out_dir / "val_best.json").write_text(json.dumps(dict(epoch=ep + 1, stats=v_stats, rows=[r[0] for r in val_out]), indent=2))
                    entry["is_best"] = True

            history.append(entry)
            (out_dir / "training_log.json").write_text(json.dumps(history, indent=2))
            print(json.dumps(entry), flush=True)

    print(f"TRAINING COMPLETE in {time.monotonic() - t0:.1f}s! Best val score={best_score:.3f} (baseline={base_score:.3f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--scalar-obs", action="store_true")
    args = ap.parse_args()
    train(args.out, args.epochs, args.batch, args.workers, args.gpu, args.seed, args.scalar_obs)

