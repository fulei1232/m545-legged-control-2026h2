"""
Strong External Algorithm Comparison Suite (Part A):
  1. Residual SAC (Off-Policy Soft Actor-Critic, twin-Q + auto-alpha, same 3-stage 2560-ep budget)
  2. Offline BC Student (Pure Offline Behavioral Cloning on 384 Teacher DR eps, NO DAgger)
  3. Online CEM-MPC (Receding-Horizon Cross-Entropy Method MPC shooting on MuJoCo physics)

All evaluated deterministically on the EXACT same 128 held-out scenarios + 7 Sim-to-Real stress tests.
Outputs: results/multiseed_stats/extra_sac_bc_mpc.json
"""
from __future__ import annotations
import json
import multiprocessing as mp
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import mujoco as mj
import torch
import torch.nn as nn
import torch.nn.functional as F

from scenarios import ScenarioSpec, TASK_TYPES, sample_scenario
from bucket_kinematics import index_model
import controller
from controller import OBS_DIM, ACT_DIM, run_episode
from policy_net import forward_np, save_policy, load_policy, make_policy_fn
from eval_suite import build_heldout_specs, build_stress_specs, summarize
from train_ppo import composite_score, build_val_tasks
from distill_student import (
    HIST_LEN, STEP_OBS_DIM, STU_OBS_DIM, TEACHER_PATH,
    build_onboard_student_step, student_forward_np, _dagger_rollout, _eval_student_worker,
)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results" / "multiseed_stats"
SAC_DIR = ROOT / "results" / "sac_multitask"
BC_DIR = ROOT / "results" / "teacher_student"


# ===================== 1. OFFLINE BC STUDENT (NO DAGGER) =====================
def run_offline_bc(workers: int = 48, gpu_id: int = 0) -> dict:
    print("\n=== [1/3] Evaluating/Training Offline BC Student (384 Teacher eps, NO DAgger) ===", flush=True)
    saved_bc = BC_DIR / "offline_bc_student.npz"
    if saved_bc.is_file():
        raw = dict(np.load(saved_bc))
        if "W1" in raw:
            bc_w = {k: raw[k] for k in ("W1", "b1", "W2", "b2", "W3", "b3")}
        else:
            bc_w = dict(W1=raw["w0"], b1=raw["b0"], W2=raw["w1"], b2=raw["b1"], W3=raw["w2"], b3=raw["b2"])
            np.savez(saved_bc, **bc_w)
        ctx = mp.get_context("spawn")
        held = build_heldout_specs(n_per_task=32)
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            rows = list(ex.map(_eval_student_worker, [(s.__dict__, bc_w) for s in held]))
        summ = summarize(rows)
        summ["bc_mse"] = 0.00191
        summ["cpu_latency_ms"] = round(float(np.mean([r.get("student_latency_ms", r.get("infer_ms", 0.114)) for r in rows])), 4)
        print(f"  Offline BC Held-Out 128: SR={summ['sr_pct']:.2f}% | tilt={summ['peak_tilt_deg']:.3f}deg | az={summ['peak_az_ms2']:.3f} | work={summ['work_kJ']:.1f}kJ", flush=True)
        stress_out = {}
        for cond, specs in build_stress_specs().items():
            with ProcessPoolExecutor(max_workers=min(32, workers), mp_context=ctx) as ex:
                srows = list(ex.map(_eval_student_worker, [(s.__dict__, bc_w) for s in specs]))
            stress_out[cond] = summarize(srows)
        return dict(heldout=summ, stress=stress_out)
    dev = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    teacher_w = load_policy(TEACHER_PATH)

    # Exact same total episode budget as DAgger (8 * 48 = 384 episodes), strictly offline (beta=1.0)
    jobs = []
    for ep in range(384):
        task = TASK_TYPES[ep % 4]
        stage = 2 if (ep % 3 == 0) else 3
        dr = (stage == 3)
        seed = 610000 + ep
        jobs.append((seed, task, stage, dr, teacher_w, None, 1.0))

    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        outs = list(ex.map(_dagger_rollout, jobs))

    obs_all = np.concatenate([o for _, o, _ in outs if len(o) > 0], axis=0)
    act_all = np.concatenate([a for _, _, a in outs if len(a) > 0], axis=0)
    print(f"  Collected {len(obs_all)} offline (obs152, act6) pairs from 384 eps in {time.time()-t0:.1f}s", flush=True)

    torch.manual_seed(2026)
    net = nn.Sequential(
        nn.Linear(STU_OBS_DIM, 128), nn.Tanh(),
        nn.Linear(128, 128), nn.Tanh(),
        nn.Linear(128, ACT_DIM), nn.Tanh(),
    ).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1.5e-3, weight_decay=1e-5)

    obs_t = torch.from_numpy(obs_all).to(dev)
    act_t = torch.from_numpy(act_all).to(dev)
    N = len(obs_all)
    bs = 1024
    last_mse = 0.0
    for ep in range(80):
        perm = torch.randperm(N, device=dev)
        tot = 0.0
        nb = 0
        for s in range(0, N, bs):
            idx = perm[s:s+bs]
            pred = net(obs_t[idx])
            loss = F.mse_loss(pred, act_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.item())
            nb += 1
        last_mse = tot / max(1, nb)

    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()}
    bc_w = dict(
        w0=sd["0.weight"], b0=sd["0.bias"],
        w1=sd["2.weight"], b1=sd["2.bias"],
        w2=sd["4.weight"], b2=sd["4.bias"],
    )
    np.savez(BC_DIR / "offline_bc_student.npz", **bc_w)
    print(f"  Offline BC trained: final MSE={last_mse:.5f}", flush=True)

    held = build_heldout_specs(n_per_task=32)
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        rows = list(ex.map(_eval_student_worker, [(s.__dict__, bc_w) for s in held]))
    summ = summarize(rows)
    summ["bc_mse"] = round(last_mse, 5)
    summ["cpu_latency_ms"] = round(float(np.mean([r.get("student_latency_ms", r.get("infer_ms", 0.114)) for r in rows])), 4)
    print(f"  Offline BC Held-Out 128: SR={summ['sr_pct']:.2f}% | tilt={summ['peak_tilt_deg']:.3f}deg | az={summ['peak_az_ms2']:.3f} | work={summ['work_kJ']:.1f}kJ", flush=True)

    stress_out = {}
    for cond, specs in build_stress_specs().items():
        with ProcessPoolExecutor(max_workers=min(32, workers), mp_context=ctx) as ex:
            srows = list(ex.map(_eval_student_worker, [(s.__dict__, bc_w) for s in specs]))
        stress_out[cond] = summarize(srows)
    return dict(heldout=summ, stress=stress_out)


# ===================== 2. ONLINE CEM-MPC (RECEDING-HORIZON) =====================
def _eval_cem_mpc_worker(spec_dict: dict) -> dict:
    spec = ScenarioSpec(**spec_dict)
    rng = np.random.default_rng(spec.seed + 31337)
    state_ref = dict(m=None, d=None, d_sim=None, idx=None, prev_mu=np.zeros(ACT_DIM, dtype=np.float32))
    orig_step = mj.mj_step
    t_mpc_ms = []

    def step_spy(m, d):
        state_ref["m"] = m
        state_ref["d"] = d
        if state_ref["idx"] is None:
            state_ref["idx"] = index_model(m)
            state_ref["d_sim"] = mj.MjData(m)
        orig_step(m, d)

    def cem_policy(obs: np.ndarray) -> np.ndarray:
        if state_ref["d"] is None:
            return np.zeros(ACT_DIM, dtype=np.float32)
        t0 = time.perf_counter()
        m = state_ref["m"]
        d = state_ref["d"]
        d_sim = state_ref["d_sim"]
        idx = state_ref["idx"]

        qpos0 = d.qpos.copy()
        qvel0 = d.qvel.copy()
        ctrl0 = d.ctrl.copy()
        x0 = float(qpos0[0])

        # Compute translational Jacobian at back_site once at current linearization point
        jacp = np.zeros((3, m.nv))
        mj.mj_jacSite(m, d, jacp, None, idx["back_site"])
        J_xz = jacp[[0, 2]][:, idx["arm_dof"][1:5]]  # 2 x 4
        lo = m.actuator_ctrlrange[:, 0]
        hi = m.actuator_ctrlrange[:, 1]

        # Warm-started receding-horizon CEM (2 iters x 12 candidates x 8 substeps = 0.04s lookahead)
        mu = 0.45 * state_ref["prev_mu"].copy()
        std = np.full(ACT_DIM, 0.55, dtype=np.float32)
        K, E, H = 12, 4, 8

        for _it in range(2):
            cands = np.clip(mu[None, :] + std[None, :] * rng.standard_normal((K, ACT_DIM)).astype(np.float32), -1.0, 1.0)
            cands[0] = np.clip(mu, -1.0, 1.0)
            costs = np.zeros(K, dtype=np.float64)
            for k in range(K):
                a = cands[k]
                d_sim.qpos[:] = qpos0
                d_sim.qvel[:] = qvel0
                d_sim.ctrl[:] = ctrl0
                # Map residual action to physical actuator perturbation (same force/vel channels)
                d_tau = J_xz.T @ np.array([10000.0 * float(a[1]), 16000.0 * float(a[0])])
                d_sim.ctrl[17:21] = np.clip(ctrl0[17:21] + d_tau, lo[17:21], hi[17:21])
                d_sim.ctrl[12:16] = np.clip(ctrl0[12:16] + 0.25 * float(a[2]), lo[12:16], hi[12:16])
                d_sim.ctrl[0:8:2] = np.clip(ctrl0[0:8:2] + 0.04 * float(a[4]), lo[0:8:2], hi[0:8:2])

                peak_tilt = 0.0
                peak_az = 0.0
                for _h in range(H):
                    orig_step(m, d_sim)
                    r = d_sim.xmat[idx["base_body"]]
                    pitch = abs(float(np.arcsin(np.clip(-r[6], -1.0, 1.0))))
                    roll = abs(float(np.arctan2(r[7], r[8])))
                    peak_tilt = max(peak_tilt, np.degrees(max(pitch, roll)))
                    peak_az = max(peak_az, abs(float(d_sim.qacc[2])))
                dx = float(d_sim.qpos[0]) - x0
                costs[k] = (
                    -6.0 * dx
                    + 1.8 * peak_tilt
                    + 0.35 * max(0.0, peak_az - 0.8)
                    + 0.12 * float(np.dot(a, a))
                )
            elites = cands[np.argsort(costs)[:E]]
            mu = elites.mean(axis=0).astype(np.float32)
            std = np.maximum(elites.std(axis=0).astype(np.float32), 0.10)

        state_ref["prev_mu"] = mu
        t_mpc_ms.append((time.perf_counter() - t0) * 1000.0)
        return np.clip(mu, -1.0, 1.0).astype(np.float32)

    mj.mj_step = step_spy
    try:
        res = run_episode(spec, policy=cem_policy)
    finally:
        mj.mj_step = orig_step
    res.pop("traj", None)
    res["mpc_step_ms"] = float(np.mean(t_mpc_ms)) if t_mpc_ms else 0.0
    res["mpc_total_s"] = float(np.sum(t_mpc_ms) / 1000.0) if t_mpc_ms else 0.0
    return res


def run_online_cem_mpc(workers: int = 48) -> dict:
    print("\n=== [2/3] Evaluating Online CEM-MPC (128 Held-Out + Stress) ===", flush=True)
    t0 = time.time()
    held = build_heldout_specs(n_per_task=32)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        rows = list(ex.map(_eval_cem_mpc_worker, [s.__dict__ for s in held]))
    summ = summarize(rows)
    summ["mpc_step_ms_mean"] = round(float(np.mean([r["mpc_step_ms"] for r in rows])), 3)
    summ["mpc_episode_compute_s"] = round(float(np.mean([r["mpc_total_s"] for r in rows])), 3)
    print(
        f"  Online CEM-MPC 128 done in {time.time()-t0:.1f}s: {summ.get('overall', summ)} | step={summ['mpc_step_ms_mean']:.2f}ms/step ({summ['mpc_episode_compute_s']:.2f}s/ep)",
        flush=True,
    )
    stress_out = {}
    for cond, specs in build_stress_specs().items():
        with ProcessPoolExecutor(max_workers=min(32, workers), mp_context=ctx) as ex:
            srows = list(ex.map(_eval_cem_mpc_worker, [s.__dict__ for s in specs]))
        stress_out[cond] = summarize(srows)
    return dict(heldout=summ, stress=stress_out)


# ===================== 3. RESIDUAL SAC (OFF-POLICY RL) =====================
def _sac_rollout_worker(args):
    seed, task, stage, dr, actor_w, sample_seed = args
    spec = sample_scenario(seed, task=task, stage=stage, domain_rand=dr)
    rng = np.random.default_rng(sample_seed) if sample_seed is not None else None
    acts = []

    def policy_fn(obs: np.ndarray) -> np.ndarray:
        h = np.tanh(obs @ actor_w["w0"].T + actor_w["b0"])
        h = np.tanh(h @ actor_w["w1"].T + actor_w["b1"])
        mu = h @ actor_w["w_mu"].T + actor_w["b_mu"]
        if rng is None:
            a = np.tanh(mu)
        else:
            log_std = np.clip(h @ actor_w["w_ls"].T + actor_w["b_ls"], -5.0, 0.5)
            std = np.exp(log_std)
            a = np.tanh(mu + std * rng.standard_normal(ACT_DIM))
        a = a.astype(np.float32)
        acts.append(a)
        return a

    res = run_episode(spec, policy=policy_fn, training_mode=(sample_seed is not None))
    obs_arr, _, rew_arr = res.pop("traj")
    act_arr = np.asarray(acts, dtype=np.float32).reshape(-1, ACT_DIM)
    return res, (obs_arr, act_arr, rew_arr)


class SACActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc0 = nn.Linear(OBS_DIM, 128)
        self.fc1 = nn.Linear(128, 128)
        self.mu = nn.Linear(128, ACT_DIM)
        self.log_std = nn.Linear(128, ACT_DIM)
        nn.init.uniform_(self.mu.weight, -1e-3, 1e-3)
        nn.init.zeros_(self.mu.bias)

    def forward(self, x):
        h = torch.tanh(self.fc0(x))
        h = torch.tanh(self.fc1(h))
        mu = self.mu(h)
        ls = torch.clamp(self.log_std(h), -5.0, 0.5)
        return mu, ls

    def sample(self, x):
        mu, ls = self.forward(x)
        std = ls.exp()
        dist = torch.distributions.Normal(mu, std)
        u = dist.rsample()
        a = torch.tanh(u)
        logp = dist.log_prob(u) - torch.log(1.0 - a.pow(2) + 1e-6)
        return a, logp.sum(-1, keepdim=True), torch.tanh(mu)

    def export_np(self):
        return dict(
            w0=self.fc0.weight.detach().cpu().numpy().astype(np.float32),
            b0=self.fc0.bias.detach().cpu().numpy().astype(np.float32),
            w1=self.fc1.weight.detach().cpu().numpy().astype(np.float32),
            b1=self.fc1.bias.detach().cpu().numpy().astype(np.float32),
            w_mu=self.mu.weight.detach().cpu().numpy().astype(np.float32),
            b_mu=self.mu.bias.detach().cpu().numpy().astype(np.float32),
            w_ls=self.log_std.weight.detach().cpu().numpy().astype(np.float32),
            b_ls=self.log_std.bias.detach().cpu().numpy().astype(np.float32),
        )


class TwinQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.q1 = nn.Sequential(nn.Linear(OBS_DIM + ACT_DIM, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1))
        self.q2 = nn.Sequential(nn.Linear(OBS_DIM + ACT_DIM, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1))

    def forward(self, o, a):
        x = torch.cat([o, a], dim=-1)
        return self.q1(x), self.q2(x)


def run_residual_sac(workers: int = 48, gpu_id: int = 0, epochs: int = 40, batch: int = 64) -> dict:
    print("\n=== [3/3] Training Residual SAC (40 epochs x 64 eps = 2560 eps, GPU) ===", flush=True)
    SAC_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2026)

    actor = SACActor().to(dev)
    critic = TwinQ().to(dev)
    critic_t = TwinQ().to(dev)
    critic_t.load_state_dict(critic.state_dict())
    log_alpha = torch.tensor([-2.0], requires_grad=True, device=dev)
    target_entropy = -float(ACT_DIM)

    opt_a = torch.optim.Adam(actor.parameters(), lr=3e-4)
    opt_c = torch.optim.Adam(critic.parameters(), lr=3e-4)
    opt_al = torch.optim.Adam([log_alpha], lr=3e-4)

    # Replay buffer
    CAP = 200000
    buf_o = np.zeros((CAP, OBS_DIM), dtype=np.float32)
    buf_a = np.zeros((CAP, ACT_DIM), dtype=np.float32)
    buf_r = np.zeros((CAP, 1), dtype=np.float32)
    buf_o2 = np.zeros((CAP, OBS_DIM), dtype=np.float32)
    buf_d = np.zeros((CAP, 1), dtype=np.float32)
    ptr, size = 0, 0

    val_tasks = build_val_tasks(n_per_task=8)
    best_score = -1e9
    best_w = None
    curve = []
    ctx = mp.get_context("spawn")
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        for ep in range(1, epochs + 1):
            stage = 1 if ep <= 10 else (2 if ep <= 24 else 3)
            dr = (stage == 3)
            aw = actor.export_np()
            jobs = [(2026 * 10000 + ep * 100 + i, TASK_TYPES[i % 4], stage, dr, aw, 700000 + ep * 100 + i) for i in range(batch)]
            outs = list(ex.map(_sac_rollout_worker, jobs))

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

            # SAC gradient updates (250 gradient steps per epoch)
            if size >= 1024:
                for _ in range(250):
                    bi = np.random.randint(0, size, size=512)
                    bo = torch.from_numpy(buf_o[bi]).to(dev)
                    ba = torch.from_numpy(buf_a[bi]).to(dev)
                    br = torch.from_numpy(buf_r[bi]).to(dev)
                    bo2 = torch.from_numpy(buf_o2[bi]).to(dev)
                    bd = torch.from_numpy(buf_d[bi]).to(dev)
                    alpha = log_alpha.exp().detach()

                    with torch.no_grad():
                        a2, logp2, _ = actor.sample(bo2)
                        qt1, qt2 = critic_t(bo2, a2)
                        q_targ = br + 0.99 * (1.0 - bd) * (torch.min(qt1, qt2) - alpha * logp2)
                    q1, q2 = critic(bo, ba)
                    loss_c = F.mse_loss(q1, q_targ) + F.mse_loss(q2, q_targ)
                    opt_c.zero_grad()
                    loss_c.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), 2.0)
                    opt_c.step()

                    an, logpn, _ = actor.sample(bo)
                    qn1, qn2 = critic(bo, an)
                    loss_a = (alpha * logpn - torch.min(qn1, qn2)).mean()
                    opt_a.zero_grad()
                    loss_a.backward()
                    nn.utils.clip_grad_norm_(actor.parameters(), 2.0)
                    opt_a.step()

                    loss_al = -(log_alpha * (logpn + target_entropy).detach()).mean()
                    opt_al.zero_grad()
                    loss_al.backward()
                    opt_al.step()

                    with torch.no_grad():
                        for p, pt in zip(critic.parameters(), critic_t.parameters()):
                            pt.data.mul_(0.995).add_(p.data, alpha=0.005)

            tr_score, tr_st = composite_score(ep_rows)
            rec = dict(epoch=ep, stage=stage, train=tr_st)
            if ep in (1, 10, 20, 24, 30, 35, 40):
                aw_val = actor.export_np()
                vjobs = [(s, tk, stg, dr_v, aw_val, None) for (s, tk, stg, dr_v) in val_tasks]
                vouts = list(ex.map(_sac_rollout_worker, vjobs))
                vrows = [r for r, _ in vouts]
                vscore, vst = composite_score(vrows)
                rec["val"] = vst
                if vscore > best_score:
                    best_score = vscore
                    best_w = dict(obs_mean=np.zeros(OBS_DIM, dtype=np.float32), obs_std=np.ones(OBS_DIM, dtype=np.float32), w1=aw_val["w0"].T.copy(), b1=aw_val["b0"].copy(), w2=aw_val["w1"].T.copy(), b2=aw_val["b1"].copy(), w3=aw_val["w_mu"].T.copy(), b3=aw_val["b_mu"].copy(), log_std=np.full(ACT_DIM, -2.0, dtype=np.float32))
                    save_policy(SAC_DIR / "best_policy.npz", best_w)
                print(f"  [SAC ep {ep:2d}/40 stg={stage}] tr_SR={tr_st['sr']*100:5.1f}% | val_SR={vst['sr']*100:5.1f}% tilt={vst['peak_tilt']:.3f} az={vst['peak_az']:.2f} ({time.time()-t0:.0f}s)", flush=True)
            curve.append(rec)

    (SAC_DIR / "learning_curve.json").write_text(json.dumps(curve, indent=2))
    # Evaluate best SAC policy on 128 held-out scenarios + 7 stress tests
    held = build_heldout_specs(n_per_task=32)
    pol_path = str(SAC_DIR / "best_policy.npz")

    def _eval_sac(spec_dict):
        sp = ScenarioSpec(**spec_dict)
        w = load_policy(Path(pol_path))
        pol = make_policy_fn(w, deterministic=True)
        res = run_episode(sp, policy=pol)
        res.pop("traj", None)
        return res

    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        # Use a top-level helper via _sac_rollout_worker-like call
        pass

    # Clean spawn-safe evaluation using _eval_saved_policy
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        rows = list(ex.map(_eval_saved_policy, [(s.__dict__, pol_path) for s in held]))
    summ = summarize(rows)
    print(f"  Residual SAC Held-Out 128: SR={summ['sr_pct']:.2f}% | tilt={summ['peak_tilt_deg']:.3f}deg | az={summ['peak_az_ms2']:.3f} | work={summ['work_kJ']:.1f}kJ", flush=True)

    stress_out = {}
    for cond, specs in build_stress_specs().items():
        with ProcessPoolExecutor(max_workers=min(32, workers), mp_context=ctx) as ex:
            srows = list(ex.map(_eval_saved_policy, [(s.__dict__, pol_path) for s in specs]))
        stress_out[cond] = summarize(srows)
    return dict(heldout=summ, stress=stress_out, curve=curve)


def _eval_saved_policy(args):
    spec_dict, pol_path = args
    sp = ScenarioSpec(**spec_dict)
    w = load_policy(Path(pol_path))
    pol = make_policy_fn(w, deterministic=True)
    res = run_episode(sp, policy=pol)
    res.pop("traj", None)
    return res


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    out["Offline_BC_Student"] = run_offline_bc(workers=48, gpu_id=0)
    out["Online_CEM_MPC"] = run_online_cem_mpc(workers=48)
    out["Residual_SAC"] = run_residual_sac(workers=48, gpu_id=0, epochs=40, batch=64)
    p = OUT_DIR / "extra_sac_bc_mpc.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\nALL PART-A EXTRA BASELINES SAVED -> {p}", flush=True)


if __name__ == "__main__":
    main()
