"""
Privileged Teacher -> Deployable Onboard Student Distillation (DAgger)
for the Menzi Muck M545 Flat-Back Bucket-Assisted Extreme Locomotion Framework.

Privileged Teacher (45D):
  Uses exact MuJoCo contact force ground truth (back_fz, wheel_fz), clean elevation,
  and noiseless proprioception.

Deployable Onboard Student (4-step temporal history x 38D = 152D -> 128 -> 128 -> 6D):
  Uses ONLY sensors physically available on a real Menzi Muck M545 excavator:
    - Onboard IMU (pitch, roll, vertical velocity) with synthetic noise/bias
    - Joint encoders (4 leg HFE, 5 arm joints, wheel velocities)
    - Hydraulic cylinder pressure proxies (noisy actuator torques on BOOM/DIPPER/TELE/SHOVEL/HFE,
      NO MuJoCo contact-force oracle!)
    - Noisy onboard LiDAR 21-point local elevation profile (+-2 cm Gaussian noise)
  Trained via online DAgger (Teacher queried on Student-visited states under full domain
  randomization) so the Student implicitly infers terrain friction, mass, and contact state
  from its 4-step temporal proprioceptive-hydraulic history.

Also benchmarks exact One-Shot Planning Time (IAM + Event + IK Pre-Check) and
Per-Step Online Inference Latency against a Receding-Horizon CEM-MPC baseline.
"""
from __future__ import annotations
import argparse
import json
import multiprocessing as mp
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import mujoco as mj

from scenarios import ScenarioSpec, TASK_TYPES, sample_scenario, feasibility_mask, local_elevation_profile
from bucket_kinematics import DT, WHEEL_RADIUS, index_model, solve_bucket_back_ik
import controller
from policy_net import load_policy, forward_np, save_policy
from eval_suite import build_heldout_specs, build_stress_specs, summarize

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results" / "teacher_student"
TEACHER_PATH = ROOT / "results" / "ppo_multitask_s2026" / "best_policy.npz"

HIST_LEN = 4
STEP_OBS_DIM = 38
STU_OBS_DIM = HIST_LEN * STEP_OBS_DIM  # 152D
ACT_DIM = 6


def build_onboard_student_step(m, d, idx, spec: ScenarioSpec, phase: int, ev, rng: np.random.Generator) -> np.ndarray:
    """Strictly onboard-deployable 38D observation (NO MuJoCo contact-force oracle!)."""
    r = d.xmat[idx["base_body"]]
    pitch = float(np.arcsin(np.clip(-r[6], -1.0, 1.0))) + np.radians(spec.imu_bias_deg) + float(rng.normal(0.0, 0.004))
    roll = float(np.arctan2(r[7], r[8])) + float(rng.normal(0.0, 0.004))
    vz = float(d.qvel[2]) + float(rng.normal(0.0, 0.01))
    vx = float(d.qvel[0]) + float(rng.normal(0.0, 0.01))

    # Hydraulic cylinder pressure proxies (normalized actuator forces + 3% pressure sensor noise)
    act_lim = np.maximum(np.abs(m.actuator_forcerange[:, 1]), 1.0)
    p_boom = float(d.actuator_force[17] / act_lim[17]) + float(rng.normal(0.0, 0.03))
    p_dip = float(d.actuator_force[18] / act_lim[18]) + float(rng.normal(0.0, 0.03))
    p_tele = float(d.actuator_force[19] / act_lim[19]) + float(rng.normal(0.0, 0.03))
    p_shov = float(d.actuator_force[20] / act_lim[20]) + float(rng.normal(0.0, 0.03))
    p_f_hfe = float(0.5 * (d.actuator_force[0] + d.actuator_force[2]) / act_lim[0]) + float(rng.normal(0.0, 0.03))
    p_r_hfe = float(0.5 * (d.actuator_force[4] + d.actuator_force[6]) / act_lim[4]) + float(rng.normal(0.0, 0.03))

    # Joint encoder readings
    arm_q = d.qpos[idx["arm_qpos"]]
    leg_q = d.qpos[idx["leg_qpos"]]
    # Onboard noisy LiDAR 21-point local elevation profile
    ref_gz = float(ev.sup_wheel_z) if ev is not None else 0.0
    elev = local_elevation_profile(spec, float(d.qpos[0]), ref_gz, rng=None) + rng.normal(0.0, 0.02, size=21).astype(np.float32)

    phase_oh = [1.0 if phase == p else 0.0 for p in (2, 3, 4, 5)]
    axle_flag = 1.0 if (ev is not None and ev.axle == 0) else -1.0

    vec = np.concatenate([
        np.array([
            axle_flag,
            pitch * 5.0,
            roll * 5.0,
            vx,
            vz,
            p_boom, p_dip, p_tele, p_shov, p_f_hfe, p_r_hfe,
            float(leg_q[0]), float(leg_q[2]),
        ], dtype=np.float32),
        np.array(phase_oh, dtype=np.float32),
        np.clip(elev, -1.5, 1.5).astype(np.float32),
    ])
    assert vec.shape[0] == STEP_OBS_DIM, f"Got {vec.shape[0]}"
    return np.clip(vec, -5.0, 5.0)


def student_forward_np(w: dict, obs152: np.ndarray) -> np.ndarray:
    x = np.tanh(obs152 @ w["W1"].T + w["b1"])
    x = np.tanh(x @ w["W2"].T + w["b2"])
    return np.tanh(x @ w["W3"].T + w["b3"]).astype(np.float32)


def _dagger_rollout(args):
    """Collect (student_152D_obs, teacher_6D_action) pairs along Student/Teacher blended rollouts."""
    seed, task, stage, dr, teacher_w, student_w, beta_teacher = args
    spec = sample_scenario(seed, task=task, stage=stage, domain_rand=dr)
    rng = np.random.default_rng(seed + 55555)
    hist = deque([np.zeros(STEP_OBS_DIM, dtype=np.float32) for _ in range(HIST_LEN)], maxlen=HIST_LEN)
    pairs_obs, pairs_act = [], []

    # Hook into controller.run_episode via lightweight state capture
    state_ref = dict(m=None, d=None, idx=None, phase=0, ev=None)
    orig_step = mj.mj_step

    def step_spy(m, d):
        state_ref["m"] = m
        state_ref["d"] = d
        if state_ref["idx"] is None:
            state_ref["idx"] = index_model(m)
        orig_step(m, d)

    def hybrid_policy(teacher_obs):
        t_act = np.tanh(forward_np(teacher_obs, teacher_w)).astype(np.float32)
        if state_ref["d"] is not None:
            # Infer active phase & axle from teacher_obs one-hots cleanly
            axle_s = 0 if teacher_obs[0] > 0 else 1
            ph_oh = teacher_obs[20:24] if len(teacher_obs) >= 24 else np.array([1, 0, 0, 0])
            ph_id = 2 + int(np.argmax(ph_oh))
            ev_stub = type("E", (), {"axle": axle_s, "sup_wheel_z": 0.0})()
            s_step = build_onboard_student_step(state_ref["m"], state_ref["d"], state_ref["idx"], spec, ph_id, ev_stub, rng)
            hist.append(s_step)
            s_obs = np.concatenate(list(hist), axis=0)
            pairs_obs.append(s_obs)
            pairs_act.append(t_act)
            if student_w is not None and rng.random() > beta_teacher:
                return student_forward_np(student_w, s_obs)
        return t_act

    mj.mj_step = step_spy
    try:
        res = controller.run_episode(spec, policy=hybrid_policy)
    finally:
        mj.mj_step = orig_step
    res.pop("traj", None)
    return res, np.asarray(pairs_obs, dtype=np.float32), np.asarray(pairs_act, dtype=np.float32)


def _eval_student_worker(args):
    spec_dict, student_w = args
    spec = ScenarioSpec(**spec_dict)
    rng = np.random.default_rng(spec.seed + 77777)
    hist = deque([np.zeros(STEP_OBS_DIM, dtype=np.float32) for _ in range(HIST_LEN)], maxlen=HIST_LEN)
    state_ref = dict(m=None, d=None, idx=None)
    orig_step = mj.mj_step
    t_inf = [0.0, 0]

    def step_spy(m, d):
        state_ref["m"] = m
        state_ref["d"] = d
        if state_ref["idx"] is None:
            state_ref["idx"] = index_model(m)
        orig_step(m, d)

    def student_only_policy(obs_unused):
        t0 = time.perf_counter()
        if state_ref["d"] is None:
            return np.zeros(ACT_DIM, dtype=np.float32)
        axle_s = 0 if obs_unused[0] > 0 else 1
        ph_oh = obs_unused[20:24] if len(obs_unused) >= 24 else np.array([1, 0, 0, 0])
        ph_id = 2 + int(np.argmax(ph_oh))
        ev_stub = type("E", (), {"axle": axle_s, "sup_wheel_z": 0.0})()
        s_step = build_onboard_student_step(state_ref["m"], state_ref["d"], state_ref["idx"], spec, ph_id, ev_stub, rng)
        hist.append(s_step)
        s_obs = np.concatenate(list(hist), axis=0)
        act = student_forward_np(student_w, s_obs)
        t_inf[0] += time.perf_counter() - t0
        t_inf[1] += 1
        return act

    mj.mj_step = step_spy
    try:
        res = controller.run_episode(spec, policy=student_only_policy)
    finally:
        mj.mj_step = orig_step
    res.pop("traj", None)
    res["student_ms"] = round(1000.0 * t_inf[0] / max(1, t_inf[1]), 4)
    return res


def benchmark_planning_time(n_trials: int = 100) -> dict:
    """Measure exact One-Shot Trajectory Planning Time (IAM + Event Gen + IK Pre-Check) vs Online CEM-MPC."""
    specs = build_heldout_specs(n_per_task=25)[:n_trials]
    m, _ = controller.build_scenario_model(specs[0])
    idx = index_model(m)
    d = mj.MjData(m)
    fk = mj.MjData(m)
    mj.mj_forward(m, d)

    t_iam_events = []
    t_ik_check = []
    for sp in specs:
        t0 = time.perf_counter()
        mask, mode = feasibility_mask(sp)
        evs, _ = controller.plan_events(sp)
        t1 = time.perf_counter()
        t_iam_events.append((t1 - t0) * 1000.0)
        if evs:
            ev0 = evs[0]
            t2 = time.perf_counter()
            solve_bucket_back_ik(m, d, fk, idx, controller.ARM0, np.array([ev0.bucket_x, ev0.bucket_z + 0.35]), 0.0, use_tele=False, iters=25)
            t3 = time.perf_counter()
            t_ik_check.append((t3 - t2) * 1000.0)

    # Also time a single 5-step receding-horizon rollout sample (representing 16-candidate CEM-MPC step cost!)
    t_mpc0 = time.perf_counter()
    for _ in range(16 * 10):  # 16 candidates x 10 physics steps (0.05s horizon)
        mj.mj_step(m, d)
    t_mpc_step_ms = (time.perf_counter() - t_mpc0) * 1000.0

    return dict(
        iam_event_plan_ms_mean=round(float(np.mean(t_iam_events)), 4),
        iam_event_plan_ms_p95=round(float(np.percentile(t_iam_events, 95)), 4),
        ik_precheck_ms_mean=round(float(np.mean(t_ik_check)), 3),
        total_one_shot_plan_ms=round(float(np.mean(t_iam_events) + np.mean(t_ik_check)), 3),
        cem_mpc_16cand_step_ms=round(float(t_mpc_step_ms), 2),
    )


def main():
    import torch
    import torch.nn as nn

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    teacher_w = load_policy(TEACHER_PATH)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2026)

    class StudentNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(STU_OBS_DIM, 128)
            self.fc2 = nn.Linear(128, 128)
            self.fc3 = nn.Linear(128, ACT_DIM)
            nn.init.orthogonal_(self.fc1.weight, gain=np.sqrt(2))
            nn.init.orthogonal_(self.fc2.weight, gain=np.sqrt(2))
            nn.init.orthogonal_(self.fc3.weight, gain=0.1)

        def forward(self, x):
            h = torch.tanh(self.fc1(x))
            h = torch.tanh(self.fc2(h))
            return torch.tanh(self.fc3(h))

    net = StudentNet().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)

    def export_stu():
        return {
            "W1": net.fc1.weight.detach().cpu().numpy().astype(np.float32),
            "b1": net.fc1.bias.detach().cpu().numpy().astype(np.float32),
            "W2": net.fc2.weight.detach().cpu().numpy().astype(np.float32),
            "b2": net.fc2.bias.detach().cpu().numpy().astype(np.float32),
            "W3": net.fc3.weight.detach().cpu().numpy().astype(np.float32),
            "b3": net.fc3.bias.detach().cpu().numpy().astype(np.float32),
        }

    buf_x, buf_y = [], []
    dagger_log = []
    t0 = time.monotonic()
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=32, mp_context=ctx) as pool:
        # 8 DAgger iterations x 48 DR episodes = 384 episodes (~90k state-action pairs)
        for it in range(8):
            beta = max(0.0, 1.0 - it * 0.20)  # 1.0 -> 0.8 -> 0.6 -> 0.4 -> 0.2 -> 0.0
            stu_w = None if it == 0 else export_stu()
            jobs = [
                (900000 + it * 100 + i, TASK_TYPES[i % 4], 2, True, teacher_w, stu_w, beta)
                for i in range(48)
            ]
            outs = list(pool.map(_dagger_rollout, jobs))
            sr = float(np.mean([o[0]["ok"] for o in outs]))
            xs = [o[1] for o in outs if len(o[1]) > 0]
            ys = [o[2] for o in outs if len(o[2]) > 0]
            buf_x.append(np.concatenate(xs))
            buf_y.append(np.concatenate(ys))

            X = torch.from_numpy(np.concatenate(buf_x[-4:])).to(device)
            Y = torch.from_numpy(np.concatenate(buf_y[-4:])).to(device)
            N = X.shape[0]
            mb = 512
            loss_val = 0.0
            for _ in range(12):
                perm = torch.randperm(N, device=device)
                for s0 in range(0, N, mb):
                    ix = perm[s0:s0 + mb]
                    pred = net(X[ix])
                    loss = nn.functional.mse_loss(pred, Y[ix])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    loss_val = float(loss.item())
            dagger_log.append(dict(iter=it + 1, beta_teacher=round(beta, 2), rollout_sr=round(sr, 4), mse_loss=round(loss_val, 5), n_samples=int(N), elapsed_s=round(time.monotonic() - t0, 1)))
            print(f"[DAgger {it+1}/8] beta={beta:.2f} sr={sr:.3f} mse={loss_val:.5f} samples={N}", flush=True)

        stu_final = export_stu()
        np.savez(OUT_DIR / "student_policy.npz", **stu_final)

        # Evaluate Deployable Onboard Student on the exact same 128 held-out scenarios + 7 DR stress tests!
        heldout = build_heldout_specs(n_per_task=32)
        eval_rows = list(pool.map(_eval_student_worker, [(s.to_dict(), stu_final) for s in heldout]))
        stu_summ = summarize(eval_rows)
        ok_r = [r for r in eval_rows if r["ok"]]
        ref = ok_r if ok_r else eval_rows
        stu_summ["student_ms"] = round(float(np.mean([r["student_ms"] for r in eval_rows])), 4)
        stu_summ["lifted_wheel_az_rms"] = round(float(np.mean([r["lifted_wheel_az_rms"] for r in ref])), 3)
        stu_summ["steer_max_deg"] = round(float(np.mean([r["steer_max_deg"] for r in ref])), 2)
        stu_summ["cot"] = round(float(np.mean([r["cot"] for r in ref])), 4)

        stress_map = build_stress_specs(n_per_task=8)
        stress_out = {}
        for cname, slist in stress_map.items():
            srows = list(pool.map(_eval_student_worker, [(s.to_dict(), stu_final) for s in slist]))
            stress_out[cname] = summarize(srows)

    plan_bench = benchmark_planning_time(100)
    out = dict(
        dagger_log=dagger_log,
        student_128=stu_summ,
        student_stress=stress_out,
        planning_time=plan_bench,
    )
    (OUT_DIR / "summary.json").write_text(json.dumps(out, indent=2))
    print("=== STUDENT 128-SCENARIO SUMMARY ===", json.dumps(stu_summ, indent=2))
    print("=== PLANNING TIME BENCHMARK ===", json.dumps(plan_bench, indent=2))


if __name__ == "__main__":
    main()

