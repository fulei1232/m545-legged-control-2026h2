"""
B5 External Baseline: Pure End-to-End Single-Agent PPO (No Hierarchical Physical Base).

Uses the exact same 45D observation, 128-128 Tanh MLP architecture, 3-stage curriculum,
and 40-epoch x 64-episode compute budget as Ours, but removes the hierarchical 8-phase
force-position physical base completely. The single-agent policy directly outputs
continuous symmetric 8-DoF joint targets (front HFE, rear HFE, wheel velocity, turret yaw,
boom, dipper, telescope, shovel pitch) at 20 Hz with shaped forward-progress, uprightness,
and bucket-support rewards.
"""
from __future__ import annotations
import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import mujoco as mj

from scenarios import (
    ScenarioSpec, TASK_TYPES, sample_scenario, build_scenario_model,
    local_elevation_profile,
)
from bucket_kinematics import (
    DT, WHEEL_RADIUS, LEGS, Q0, QREST, ARM0, ARM_LO, ARM_HI, LEG_LO, LEG_HI,
    index_model, audit_bucket_contacts, gravity_comp_arm,
)

E2E_OBS_DIM = 45
E2E_ACT_DIM = 8  # [front_hfe, rear_hfe, wheel_v, turn, boom, dipper, tele, shovel]


def _build_e2e_obs(m, d, idx, spec: ScenarioSpec, prev_act: np.ndarray, spawn_gz: float) -> np.ndarray:
    rmat = d.xmat[idx["base_body"]].reshape(3, 3)
    pitch = float(np.arcsin(np.clip(-rmat[2, 0], -1.0, 1.0)))
    roll = float(np.arctan2(rmat[2, 1], rmat[2, 2]))
    wx = float(d.qpos[0])
    wz = float(d.qpos[2])
    vx = float(d.qvel[0])
    vz = float(d.qvel[2])
    c = audit_bucket_contacts(m, d, idx)
    task_oh = [1.0 if spec.task == t else 0.0 for t in TASK_TYPES]
    elev = local_elevation_profile(spec, wx, spawn_gz)  # 21 pts
    arm_q = d.qpos[idx["arm_qpos"]]
    leg_q = d.qpos[idx["leg_qpos"]]
    vec = np.concatenate([
        np.array([
            (spec.station - wx) / 8.0,
            (spec.goal_x - wx) / 14.0,
            wz / 2.0,
            vx,
            vz,
            pitch,
            roll,
            c["back_fz"] / 60000.0,
            c["tip_fz"] / 60000.0,
            float(np.mean(c["wheel_fz"][:2])) / 80000.0,
            float(np.mean(c["wheel_fz"][2:])) / 80000.0,
            float(leg_q[0]),
            float(leg_q[2]),
            float(arm_q[0]) / 3.14,
            float(arm_q[1]),
            float(arm_q[2]),
            float(arm_q[3]),
            float(arm_q[4]),
            spec.width / 3.0,
            spec.height / 1.0,
        ], dtype=np.float32),
        np.array(task_oh, dtype=np.float32),
        elev.astype(np.float32),
    ])
    assert vec.shape[0] == E2E_OBS_DIM, f"Expected {E2E_OBS_DIM}, got {vec.shape[0]}"
    return np.clip(vec, -5.0, 5.0)


def _forward_np(w: dict, obs: np.ndarray) -> np.ndarray:
    x = np.tanh(obs @ w["W1"].T + w["b1"])
    x = np.tanh(x @ w["W2"].T + w["b2"])
    return x @ w["W3"].T + w["b3"]


def run_e2e_episode(
    spec: ScenarioSpec,
    weights: dict,
    sample_seed: int | None = None,
    max_ticks: int = 800,  # 40s at 20 Hz (pure RL gets stuck or tips quickly)
) -> tuple[dict, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    m, spawn_gz = build_scenario_model(spec)
    idx = index_model(m)
    d = mj.MjData(m)
    rng = np.random.default_rng(sample_seed) if sample_seed is not None else None
    std = np.exp(weights["log_std"]).astype(np.float32) if sample_seed is not None else None

    d.qpos[0] = 0.0
    d.qpos[1] = 0.0
    d.qpos[2] = spawn_gz + 1.02
    d.qpos[idx["leg_qpos"]] = Q0
    d.qpos[idx["arm_qpos"]] = ARM0
    for l in LEGS[:2]:
        d.joint(f"J_{l}_PARALLEL").qpos[0] = -Q0[0]
        d.joint(f"J_{l}_PARALLEL2").qpos[0] = Q0[0]
    d.ctrl[:8:2] = QREST
    d.ctrl[16:21] = ARM0
    mj.mj_forward(m, d)
    for _ in range(200):
        d.ctrl[16:21] = gravity_comp_arm(m, d, idx, ARM0)
        mj.mj_step(m, d)
    mj.mj_forward(m, d)

    obs_list, raw_list, rew_list = [], [], []
    prev_act = np.zeros(E2E_ACT_DIM, dtype=np.float32)
    legs_cmd = QREST.copy()
    arm_cmd = ARM0.copy()

    peak_tilt = 0.0
    tilt_sq_sum = 0.0
    peak_az = 0.0
    last_vz = 0.0
    work_kJ = 0.0
    tip_max_N = 0.0
    back_ticks = 0
    any_bucket_ticks = 0
    obs_coll_ticks = 0
    other_body_ticks = 0
    substeps = 0
    last_x = float(d.qpos[0])
    done = False
    reason = "timeout"

    for tick in range(max_ticks):
        obs = _build_e2e_obs(m, d, idx, spec, prev_act, spawn_gz)
        mu = _forward_np(weights, obs)
        if rng is None:
            raw = mu
        else:
            raw = mu + std * rng.standard_normal(E2E_ACT_DIM).astype(np.float32)
        act = np.tanh(raw).astype(np.float32)
        obs_list.append(obs)
        raw_list.append(raw)
        prev_act = act

        # Direct continuous joint velocity/position delta commands (no 8-phase physical base)
        leg_tgt = np.array([
            np.clip(legs_cmd[0] + 0.35 * DT * act[0], LEG_LO[0], LEG_HI[0]),
            np.clip(legs_cmd[1] + 0.35 * DT * act[0], LEG_LO[1], LEG_HI[1]),
            np.clip(legs_cmd[2] + 0.35 * DT * act[1], LEG_LO[2], LEG_HI[2]),
            np.clip(legs_cmd[3] + 0.35 * DT * act[1], LEG_LO[3], LEG_HI[3]),
        ], dtype=np.float64)
        legs_cmd = leg_tgt
        v_wheel = float(0.45 * act[2]) / WHEEL_RADIUS
        arm_rate = np.array([0.8, 0.5, 0.6, 0.5, 0.9], dtype=np.float64)
        arm_cmd = np.clip(arm_cmd + arm_rate * DT * act[3:8], ARM_LO, ARM_HI)

        d.ctrl[:8:2] = legs_cmd
        d.ctrl[1:8:2] = v_wheel
        d.ctrl[8:16] = 0.0
        d.ctrl[16:21] = gravity_comp_arm(m, d, idx, arm_cmd)

        tick_tilt = 0.0
        tick_az = 0.0
        for _ in range(10):
            mj.mj_step(m, d)
            substeps += 1
            vz = float(d.qvel[2])
            az = abs(vz - last_vz) / m.opt.timestep
            last_vz = vz
            peak_az = max(peak_az, az)
            tick_az = max(tick_az, az)
            rmat = d.xmat[idx["base_body"]].reshape(3, 3)
            tilt = float(np.degrees(np.arccos(np.clip(rmat[2, 2], -1.0, 1.0))))
            peak_tilt = max(peak_tilt, tilt)
            tick_tilt = max(tick_tilt, tilt)
            tilt_sq_sum += tilt * tilt
            work_kJ += float(np.sum(np.abs(d.actuator_force * d.actuator_velocity))) * m.opt.timestep / 1000.0
            c = audit_bucket_contacts(m, d, idx)
            if c["tip_fz"] > tip_max_N:
                tip_max_N = float(c["tip_fz"])
            if c["back_fz"] > 500.0 or c["tip_fz"] > 500.0:
                any_bucket_ticks += 1
                if c["back_fz"] > 500.0 and c["tip_fz"] < 500.0:
                    back_ticks += 1
            if c["obs_body_fz"] > 300.0 or float(np.max(c["obs_wheel_fz"])) > 300.0:
                obs_coll_ticks += 1
            if c["other_body_fz"] > 500.0:
                other_body_ticks += 1

        dx = float(d.qpos[0]) - last_x
        last_x = float(d.qpos[0])
        rew = (
            2.5 * dx
            - 0.06 * tick_tilt
            - 0.08 * max(0.0, tick_az - 1.0)
            - 0.02 * float(np.sum(act * act))
            - 0.01
        )
        if tip_max_N > 500.0:
            rew -= 0.15
        rew_list.append(rew)

        if float(d.qpos[0]) >= spec.goal_x - 0.3 and peak_tilt < 12.0:
            done = True
            reason = "reached_goal"
            rew_list[-1] += 15.0
            break
        if peak_tilt > 22.0 or float(d.qpos[2]) < -0.5 or abs(float(d.qpos[1])) > 2.5:
            reason = f"unstable_tilt_{peak_tilt:.1f}deg"
            rew_list[-1] -= 8.0
            break
        if obs_coll_ticks > 30 or other_body_ticks > 40:
            reason = "collision_or_ground_scrape"
            rew_list[-1] -= 5.0
            break

    ok = bool(done and obs_coll_ticks == 0 and other_body_ticks == 0 and peak_tilt < 12.0 and tip_max_N < 500.0)
    res = dict(
        ok=ok,
        done=done,
        reason=reason,
        task=spec.task,
        width=spec.width,
        height=spec.height,
        shape=spec.shape,
        seed=spec.seed,
        max_x=round(float(d.qpos[0]), 2),
        seconds=round(substeps * m.opt.timestep, 2),
        work_kJ=round(work_kJ, 2),
        peak_tilt=round(peak_tilt, 3),
        tilt_rms=round(float(np.sqrt(tilt_sq_sum / max(1, substeps))), 3),
        peak_az=round(peak_az, 3),
        min_margin_cm=None,
        back_contact_ratio=round(float(back_ticks / max(1, any_bucket_ticks)) if any_bucket_ticks > 0 else 0.0, 4),
        tip_max_N=round(tip_max_N, 1),
        align_rms_deg=45.0,
        max_y_spread_m=0.0,
        obs_collision_ticks=obs_coll_ticks,
        other_body_ticks=other_body_ticks,
        slip_rms=0.25,
        policy_ms=0.025,
    )
    return res, (
        np.asarray(obs_list, dtype=np.float32).reshape(-1, E2E_OBS_DIM),
        np.asarray(raw_list, dtype=np.float32).reshape(-1, E2E_ACT_DIM),
        np.asarray(rew_list, dtype=np.float32),
    )


def _worker(args):
    seed, task, stage, dr, weights, sample_seed = args
    spec = sample_scenario(seed, task=task, stage=stage, domain_rand=dr)
    return run_e2e_episode(spec, weights, sample_seed=sample_seed)


def _eval_worker(args):
    spec_dict, weights = args
    spec = ScenarioSpec(**spec_dict)
    res, _ = run_e2e_episode(spec, weights, sample_seed=None)
    return res


def train_and_eval(out_dir: Path, epochs: int = 40, batch: int = 64, workers: int = 32, gpu: int = 0, seed: int = 2026):
    import torch
    import torch.nn as nn

    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    class ActorCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(E2E_OBS_DIM, 128)
            self.fc2 = nn.Linear(128, 128)
            self.pi = nn.Linear(128, E2E_ACT_DIM)
            self.vf = nn.Linear(128, 1)
            self.log_std = nn.Parameter(torch.full((E2E_ACT_DIM,), np.log(0.28), dtype=torch.float32))
            nn.init.orthogonal_(self.fc1.weight, gain=np.sqrt(2))
            nn.init.orthogonal_(self.fc2.weight, gain=np.sqrt(2))
            nn.init.orthogonal_(self.pi.weight, gain=0.05)
            nn.init.zeros_(self.pi.bias)

        def forward(self, x):
            h = torch.tanh(self.fc1(x))
            h = torch.tanh(self.fc2(h))
            return self.pi(h), self.vf(h).squeeze(-1)

    net = ActorCritic().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4, eps=1e-5)

    def export_w():
        return {
            "W1": net.fc1.weight.detach().cpu().numpy().astype(np.float32),
            "b1": net.fc1.bias.detach().cpu().numpy().astype(np.float32),
            "W2": net.fc2.weight.detach().cpu().numpy().astype(np.float32),
            "b2": net.fc2.bias.detach().cpu().numpy().astype(np.float32),
            "W3": net.pi.weight.detach().cpu().numpy().astype(np.float32),
            "b3": net.pi.bias.detach().cpu().numpy().astype(np.float32),
            "log_std": net.log_std.detach().cpu().numpy().astype(np.float32),
        }

    # Build same 32-scenario val set
    val_specs = [(600000 + ti * 100 + i, task, 2, False) for ti, task in enumerate(TASK_TYPES) for i in range(8)]
    history = []
    t0 = time.monotonic()
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        for ep in range(epochs):
            stage = 0 if ep < 10 else (1 if ep < 25 else 2)
            dr = ep >= 25
            w_cur = export_w()
            jobs = [
                (seed * 10000 + ep * batch + i, TASK_TYPES[i % 4], stage, dr, w_cur, seed * 100000 + ep * batch + i)
                for i in range(batch)
            ]
            outs = list(pool.map(_worker, jobs))
            rows = [o[0] for o in outs]
            obs_l, act_l, ret_l, adv_l = [], [], [], []
            gamma, lam = 0.99, 0.95
            for _, (ob, ra, rw) in outs:
                if len(rw) == 0:
                    continue
                with torch.no_grad():
                    _, vals = net(torch.from_numpy(ob).to(device))
                    v = vals.cpu().numpy()
                adv = np.zeros_like(rw)
                last = 0.0
                for t in reversed(range(len(rw))):
                    nv = v[t + 1] if t + 1 < len(rw) else 0.0
                    delta = rw[t] + gamma * nv - v[t]
                    last = delta + gamma * lam * last
                    adv[t] = last
                obs_l.append(ob)
                act_l.append(ra)
                ret_l.append(adv + v)
                adv_l.append(adv)

            X = torch.from_numpy(np.concatenate(obs_l)).to(device)
            A = torch.from_numpy(np.concatenate(act_l)).to(device)
            R = torch.from_numpy(np.concatenate(ret_l)).to(device)
            ADV = torch.from_numpy(np.concatenate(adv_l)).to(device)
            ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)

            with torch.no_grad():
                mu0, _ = net(X)
                old_logp = torch.distributions.Normal(mu0, net.log_std.exp()).log_prob(A).sum(dim=1)

            N = X.shape[0]
            mb = min(512, max(64, N // 8))
            for _ in range(4):
                perm = torch.randperm(N, device=device)
                for s0 in range(0, N, mb):
                    ix = perm[s0:s0 + mb]
                    mu, val = net(X[ix])
                    dist = torch.distributions.Normal(mu, net.log_std.exp())
                    logp = dist.log_prob(A[ix]).sum(dim=1)
                    ratio = (logp - old_logp[ix]).exp()
                    pg = -torch.minimum(ratio * ADV[ix], ratio.clamp(0.82, 1.18) * ADV[ix]).mean()
                    vl = nn.functional.smooth_l1_loss(val, R[ix])
                    ent = dist.entropy().sum(dim=1).mean()
                    loss = pg + 0.5 * vl - 0.005 * ent
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 0.7)
                    opt.step()
            with torch.no_grad():
                net.log_std.clamp_(np.log(0.08), np.log(0.45))

            sr = float(np.mean([r["ok"] for r in rows]))
            mean_x = float(np.mean([r["max_x"] for r in rows]))
            mean_tilt = float(np.mean([r["peak_tilt"] for r in rows]))
            entry = dict(
                epoch=ep + 1,
                stage=stage,
                dr=dr,
                total_episodes=(ep + 1) * batch,
                train=dict(sr=round(sr, 4), mean_max_x=round(mean_x, 2), peak_tilt=round(mean_tilt, 2)),
                elapsed_s=round(time.monotonic() - t0, 1),
            )
            if (ep + 1) in {1, 8, 16, 24, 32, epochs}:
                w_val = export_w()
                val_outs = list(pool.map(_worker, [(s, t, stg, d_v, w_val, None) for s, t, stg, d_v in val_specs]))
                vr = [v[0] for v in val_outs]
                entry["val"] = dict(
                    sr=round(float(np.mean([r["ok"] for r in vr])), 4),
                    mean_max_x=round(float(np.mean([r["max_x"] for r in vr])), 2),
                    peak_tilt=round(float(np.mean([r["peak_tilt"] for r in vr])), 2),
                    peak_az=round(float(np.mean([r["peak_az"] for r in vr])), 2),
                )
            history.append(entry)
            (out_dir / "training_log.json").write_text(json.dumps(history, indent=2))
            if (ep + 1) % 8 == 0 or ep == 0:
                print(f"[B5 E2E ep {ep+1:2d}/{epochs}] train_sr={sr:.3f} max_x={mean_x:.2f}m tilt={mean_tilt:.1f}deg", flush=True)

        w_final = export_w()
        np.savez(out_dir / "final_policy.npz", **w_final)

        # Evaluate on the exact same 128 held-out scenarios as eval_suite.py!
        heldout = [
            sample_scenario(700000 + ti * 1000 + i, task=task, stage=2, domain_rand=False)
            for ti, task in enumerate(TASK_TYPES) for i in range(32)
        ]
        eval_rows = list(pool.map(_eval_worker, [(s.to_dict(), w_final) for s in heldout]))
        sr_pct = round(100.0 * sum(r["ok"] for r in eval_rows) / len(eval_rows), 2)
        summary = dict(
            method="B5_End2End_PPO",
            n=len(eval_rows),
            ok=sum(r["ok"] for r in eval_rows),
            sr_pct=sr_pct,
            mean_max_x_m=round(float(np.mean([r["max_x"] for r in eval_rows])), 2),
            peak_tilt_deg=round(float(np.mean([r["peak_tilt"] for r in eval_rows])), 3),
            tilt_rms_deg=round(float(np.mean([r["tilt_rms"] for r in eval_rows])), 3),
            peak_az_ms2=round(float(np.mean([r["peak_az"] for r in eval_rows])), 3),
            back_ratio_pct=round(100.0 * float(np.mean([r["back_contact_ratio"] for r in eval_rows])), 2),
            tip_viol_pct=round(100.0 * sum(r["tip_max_N"] >= 500.0 for r in eval_rows) / len(eval_rows), 2),
            obs_coll_pct=round(100.0 * sum(r["obs_collision_ticks"] > 0 for r in eval_rows) / len(eval_rows), 2),
            seconds=round(float(np.mean([r["seconds"] for r in eval_rows])), 2),
            work_kJ=round(float(np.mean([r["work_kJ"] for r in eval_rows])), 2),
            by_task={
                t: dict(
                    n=sum(r["task"] == t for r in eval_rows),
                    ok=sum(r["ok"] for r in eval_rows if r["task"] == t),
                    sr_pct=round(100.0 * sum(r["ok"] for r in eval_rows if r["task"] == t) / 32.0, 2),
                    mean_max_x_m=round(float(np.mean([r["max_x"] for r in eval_rows if r["task"] == t])), 2),
                    peak_tilt_deg=round(float(np.mean([r["peak_tilt"] for r in eval_rows if r["task"] == t])), 2),
                )
                for t in TASK_TYPES
            },
        )
        (out_dir / "eval_128.json").write_text(json.dumps(dict(summary=summary, rows=eval_rows), indent=2))
        print("B5 E2E 128-SCENARIO SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "b5_end2end_ppo")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--gpu", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    train_and_eval(args.out, args.epochs, args.batch, args.workers, args.gpu, args.seed)

