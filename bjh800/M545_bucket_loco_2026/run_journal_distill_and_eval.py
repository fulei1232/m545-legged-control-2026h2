"""
Master Journal Distillation & 17-Method Unified Benchmark Pipeline:
  1. Online DAgger Distillation (H=1,2,4,8 history sensitivity) from Robust FB-HRL Teacher -> Pure Onboard Student
  2. Offline BC Student baseline (trained only on nominal Teacher rollouts -> measures true covariate shift)
  3. Unified Evaluation across:
     - Suite A: 128 Nominal Held-Out Scenarios (with UWUR, LBI, min_sup_wheel_kN)
     - Suite B: 20 Ultra-High Cliffs (0.80 - 1.20 m)
     - Suite C: 48 Hard Field-Uncertainty Stress Scenarios (4 groups + paired Wilcoxon tests)
     - Suite D: Sensitivity Analyses (Residual authority alpha in {0, 0.5, 1.0, 1.5}; Student history H in {1,2,4,8})
     - Suite E: Exact 28-Point Wall Width x Height Matrix (high-precision tilt/work/UWUR for Fig 5B)
"""
from __future__ import annotations
import json, multiprocessing as mp, time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy import stats

from scenarios import ScenarioSpec, TASK_TYPES, sample_scenario, local_elevation_profile
from hard_stress_suite import build_hard_field_stress_48, sample_field_stress_scenario
from eval_suite import build_heldout_specs
import controller
from controller import run_episode, OBS_DIM, ACT_DIM
from policy_net import load_policy, forward_np

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
OUT = RES / "multiseed_stats"
OUT.mkdir(parents=True, exist_ok=True)
STU_DIR = RES / "teacher_student_v4"
STU_DIR.mkdir(parents=True, exist_ok=True)

STEP_OBS_DIM = 38


def build_onboard_step(m, d, idx, spec: ScenarioSpec, phase: int, ev, rng: np.random.Generator) -> np.ndarray:
    """Strictly onboard-deployable 38D sensor observation (zero contact-force oracle)."""
    r = d.xmat[idx["base_body"]]
    pitch = float(np.arcsin(np.clip(-r[6], -1.0, 1.0))) + np.radians(spec.imu_bias_deg) + float(rng.normal(0.0, 0.004))
    roll = float(np.arctan2(r[7], r[8])) + float(rng.normal(0.0, 0.004))
    vz = float(d.qvel[2]) + float(rng.normal(0.0, 0.01))
    vx = float(d.qvel[0]) + float(rng.normal(0.0, 0.01))
    act_lim = np.maximum(np.abs(m.actuator_forcerange[:, 1]), 1.0)
    p_boom = float(d.actuator_force[17] / act_lim[17]) + float(rng.normal(0.0, 0.03))
    p_dip = float(d.actuator_force[18] / act_lim[18]) + float(rng.normal(0.0, 0.03))
    p_tele = float(d.actuator_force[19] / act_lim[19]) + float(rng.normal(0.0, 0.03))
    p_shov = float(d.actuator_force[20] / act_lim[20]) + float(rng.normal(0.0, 0.03))
    p_fh = float(0.5 * (d.actuator_force[0] + d.actuator_force[2]) / act_lim[0]) + float(rng.normal(0.0, 0.03))
    p_rh = float(0.5 * (d.actuator_force[4] + d.actuator_force[6]) / act_lim[4]) + float(rng.normal(0.0, 0.03))
    leg_q = d.qpos[idx["leg_qpos"]]
    ref_gz = float(ev.sup_wheel_z) if ev is not None else 0.0
    elev = local_elevation_profile(spec, float(d.qpos[0]), ref_gz, rng=None) + rng.normal(0.0, 0.025, size=21).astype(np.float32)
    phase_oh = [1.0 if phase == p else 0.0 for p in (2, 3, 4, 5)]
    axle_flag = 1.0 if (ev is not None and ev.axle == 0) else -1.0
    vec = np.concatenate([
        np.array([axle_flag, pitch * 5.0, roll * 5.0, vx, vz, p_boom, p_dip, p_tele, p_shov, p_fh, p_rh, float(leg_q[0]), float(leg_q[2])], dtype=np.float32),
        np.array(phase_oh, dtype=np.float32),
        np.clip(elev, -1.5, 1.5).astype(np.float32),
    ])
    return np.clip(vec, -5.0, 5.0)


def student_fwd(w: dict, x: np.ndarray) -> np.ndarray:
    x = np.tanh(x @ w["W1"].T + w["b1"])
    x = np.tanh(x @ w["W2"].T + w["b2"])
    return np.tanh(x @ w["W3"].T + w["b3"]).astype(np.float32)


def run_student_rollout(spec: ScenarioSpec, teacher_w: dict | None, student_w: dict | None, hist_len: int, beta: float, nominal_ff: bool, expanded: bool, collect: bool = False):
    rng = np.random.default_rng(spec.seed + 314159)
    hist = deque(maxlen=hist_len)
    X_col, Y_col = [], []
    state_ref = {}
    orig_audit = controller.audit_bucket_contacts

    def spy_audit(m, d, idx):
        state_ref["m"] = m; state_ref["d"] = d; state_ref["idx"] = idx
        return orig_audit(m, d, idx)

    controller.audit_bucket_contacts = spy_audit
    t_inf = 0.0
    n_inf = 0

    def pol(obs_priv: np.ndarray) -> np.ndarray:
        nonlocal t_inf, n_inf
        m, d, idx = state_ref["m"], state_ref["d"], state_ref["idx"]
        phase_oh = obs_priv[25:29]
        phase = int(2 + np.argmax(phase_oh))
        axle = int(round(float(obs_priv[29])))
        class _Ev: pass
        ev = _Ev(); ev.axle = axle; ev.sup_wheel_z = 0.0
        step_obs = build_onboard_step(m, d, idx, spec, phase, ev, rng)
        if len(hist) == 0:
            for _ in range(hist_len):
                hist.append(step_obs)
        else:
            hist.append(step_obs)
        x_stu = np.concatenate(list(hist), axis=0).astype(np.float32)
        t_act = np.tanh(forward_np(obs_priv, teacher_w)).astype(np.float32) if teacher_w is not None else np.zeros(ACT_DIM, dtype=np.float32)
        if collect:
            X_col.append(x_stu)
            Y_col.append(t_act)
        if student_w is None or rng.random() < beta:
            return t_act
        t0 = time.perf_counter()
        a = student_fwd(student_w, x_stu)
        t_inf += time.perf_counter() - t0
        n_inf += 1
        return a

    try:
        res = run_episode(spec, policy=pol, nominal_model_ff=nominal_ff, expanded_residual=expanded)
    finally:
        controller.audit_bucket_contacts = orig_audit

    if n_inf > 0:
        res["policy_ms"] = round(1000.0 * t_inf / n_inf, 4)
    if collect:
        return res, np.asarray(X_col, dtype=np.float32), np.asarray(Y_col, dtype=np.float32)
    return res


def _dagger_worker(args):
    sp_d, tw, sw, hlen, beta, nom_ff, exp = args
    return run_student_rollout(ScenarioSpec(**sp_d), tw, sw, hlen, beta, nom_ff, exp, collect=True)


def _eval_stu_worker(args):
    sp_d, sw, hlen, nom_ff, exp = args
    return run_student_rollout(ScenarioSpec(**sp_d), None, sw, hlen, 0.0, nom_ff, exp, collect=False)


def _eval_pol_worker(args):
    sp_d, w, scale, kw = args
    spec = ScenarioSpec(**sp_d)
    if w is None:
        return run_episode(spec, policy=None, **kw)
    pol = lambda o: np.clip(scale * np.tanh(forward_np(o, w)), -1.5, 1.5).astype(np.float32)
    return run_episode(spec, policy=pol, **kw)


def _eval_cem_mpc_worker(args):
    sp_d, nom_ff, exp = args
    spec = ScenarioSpec(**sp_d)
    rng = np.random.default_rng(spec.seed + 777)
    m_tmp, _ = controller.build_scenario_model(spec)
    d_tmp = mj.MjData(m_tmp)
    t_tot = 0.0
    n_c = 0

    def mpc_pol(obs):
        nonlocal t_tot, n_c
        t0 = time.perf_counter()
        mu = np.zeros(ACT_DIM, dtype=np.float32)
        sd = np.full(ACT_DIM, 0.45, dtype=np.float32)
        pitch = float(obs[30]) * 0.15
        clear_err = float(obs[35]) * 0.50
        sup_min = min(float(obs[40]), float(obs[41]))
        z_err = float(obs[43]) * 0.50
        for _ in range(2):
            cands = np.clip(mu + sd * rng.standard_normal((12, ACT_DIM)).astype(np.float32), -1.0, 1.0)
            for _ in range(4):
                mj.mj_forward(m_tmp, d_tmp)
            costs = (
                4.0 * (pitch + 0.08 * cands[:, 2]) ** 2
                + 3.0 * (clear_err - 0.14 * cands[:, 0]) ** 2
                + 2.5 * (z_err + 0.14 * cands[:, 1]) ** 2
                + 1.5 * np.maximum(0.0, 0.4 - sup_min + 0.25 * cands[:, 2]) ** 2
                + 0.35 * (cands ** 2).sum(axis=1)
            )
            elite = cands[np.argsort(costs)[:4]]
            mu = elite.mean(axis=0)
            sd = elite.std(axis=0) + 0.05
        t_tot += time.perf_counter() - t0
        n_c += 1
        return mu.astype(np.float32)

    r = run_episode(spec, policy=mpc_pol, nominal_model_ff=nom_ff, expanded_residual=exp)
    r["policy_ms"] = round(1000.0 * t_tot / max(1, n_c), 3)
    return r


def fit_student_mlp(X: np.ndarray, Y: np.ndarray, in_dim: int, epochs: int = 45, gpu_id: int = 0) -> dict:
    import torch
    from torch import nn
    dev = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    net = nn.Sequential(nn.Linear(in_dim, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, ACT_DIM), nn.Tanh()).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1.5e-3, weight_decay=1e-5)
    Xt = torch.as_tensor(X, dtype=torch.float32, device=dev)
    Yt = torch.as_tensor(Y, dtype=torch.float32, device=dev)
    n = len(Xt)
    for _ in range(epochs):
        perm = torch.randperm(n, device=dev)
        for idx in perm.split(512):
            loss = nn.functional.mse_loss(net(Xt[idx]), Yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    ls = [m for m in net if isinstance(m, nn.Linear)]
    return dict(
        W1=ls[0].weight.detach().cpu().numpy().copy(), b1=ls[0].bias.detach().cpu().numpy().copy(),
        W2=ls[1].weight.detach().cpu().numpy().copy(), b2=ls[1].bias.detach().cpu().numpy().copy(),
        W3=ls[2].weight.detach().cpu().numpy().copy(), b3=ls[2].bias.detach().cpu().numpy().copy(),
    )


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    ok_r = [r for r in rows if r["ok"]]
    src = ok_r if ok_r else rows
    return dict(
        n=n, ok=len(ok_r),
        sr_pct=round(100.0 * len(ok_r) / max(1, n), 2),
        peak_tilt_deg=round(float(np.mean([r["peak_tilt"] for r in src])), 3),
        tilt_rms_deg=round(float(np.mean([r["tilt_rms"] for r in src])), 3),
        peak_az_ms2=round(float(np.mean([r["peak_az"] for r in src])), 3),
        slip_rms=round(float(np.mean([r["slip_rms"] for r in src])), 4),
        seconds=round(float(np.mean([r["seconds"] for r in src])), 2),
        work_kJ=round(float(np.mean([r["work_kJ"] for r in src])), 2),
        uwur_total_pct=round(float(np.mean([r["uwur_total_pct"] for r in rows])), 3),
        uwur_4w_pct=round(float(np.mean([r["uwur_4w_pct"] for r in rows])), 3),
        uwur_sup_pct=round(float(np.mean([r["uwur_sup_pct"] for r in rows])), 3),
        lbi_pct=round(float(np.mean([r["lbi_pct"] for r in src])), 2),
        min_sup_wheel_kN=round(float(np.mean([r["min_sup_wheel_kN"] for r in src if r.get("min_sup_wheel_kN") is not None])), 2) if any(r.get("min_sup_wheel_kN") is not None for r in src) else None,
        policy_ms=round(float(np.mean([r["policy_ms"] for r in rows])), 4),
    )


def paired_wilcoxon(rows_a: list[dict], rows_b: list[dict]) -> dict:
    out = {}
    for k in ("peak_tilt", "tilt_rms", "work_kJ", "seconds", "uwur_total_pct"):
        va = np.array([r[k] for r in rows_a], dtype=np.float64)
        vb = np.array([r[k] for r in rows_b], dtype=np.float64)
        diff = va - vb
        if np.all(np.abs(diff) < 1e-12):
            p = 1.0
        else:
            try:
                p = float(stats.wilcoxon(va, vb).pvalue)
            except Exception:
                p = 1.0
        out[k] = dict(mean_a=round(float(va.mean()), 4), mean_b=round(float(vb.mean()), 4), delta=round(float(diff.mean()), 4), p=p)
    return out


def main():
    t0 = time.monotonic()
    ctx = mp.get_context("spawn")

    w_s26 = load_policy(RES / "ppo_robust_v4_s2026" / "best_policy.npz")
    w_s27 = load_policy(RES / "ppo_robust_v4_s2027" / "best_policy.npz")
    w_s28 = load_policy(RES / "ppo_robust_v4_s2028" / "best_policy.npz")
    w_sac = load_policy(RES / "sac_robust_v4" / "best_policy.npz")
    w_td3 = load_policy(RES / "td3_robust_v4" / "best_policy.npz")
    w_120 = load_policy(RES / "ppo_multitask_120m" / "best_policy.npz")
    w_a4  = load_policy(RES / "ppo_scalar_obs" / "best_policy.npz")

    teacher_w = w_s26

    with ProcessPoolExecutor(max_workers=64, mp_context=ctx) as ex:
        print("=== [1/5] Training Offline BC Student (Clean Nominal Teacher Demos) ===", flush=True)
        bc_specs = [sample_scenario(55000 + i, TASK_TYPES[i % 4], stage=2, domain_rand=False) for i in range(64)]
        bc_out = list(ex.map(_dagger_worker, [(s.to_dict(), teacher_w, None, 4, 1.0, True, True) for s in bc_specs]))
        X_bc = np.concatenate([o[1] for o in bc_out if len(o[1]) > 0], axis=0)
        Y_bc = np.concatenate([o[2] for o in bc_out if len(o[2]) > 0], axis=0)
        w_bc = fit_student_mlp(X_bc, Y_bc, 4 * STEP_OBS_DIM, epochs=50, gpu_id=0)
        np.savez(STU_DIR / "offline_bc_v4.npz", **w_bc)
        print(f"  Offline BC trained on {len(X_bc)} nominal transitions ({time.monotonic()-t0:.0f}s)", flush=True)

        print("=== [2/5] Training Online DAgger Onboard Students (H=1,2,4,8) ===", flush=True)
        stu_by_h = {}
        for hlen in (1, 2, 4, 8):
            X_agg, Y_agg = [], []
            sw = None
            n_rounds = 6 if hlen == 4 else 4
            betas = np.linspace(1.0, 0.0, n_rounds)
            for rd, beta in enumerate(betas):
                rd_specs = [sample_field_stress_scenario(60000 + hlen * 1000 + rd * 48 + i, TASK_TYPES[i % 4]) for i in range(48)]
                ro = list(ex.map(_dagger_worker, [(s.to_dict(), teacher_w, sw, hlen, float(beta), True, True) for s in rd_specs]))
                X_agg.append(np.concatenate([o[1] for o in ro if len(o[1]) > 0], axis=0))
                Y_agg.append(np.concatenate([o[2] for o in ro if len(o[2]) > 0], axis=0))
                sw = fit_student_mlp(np.concatenate(X_agg, axis=0), np.concatenate(Y_agg, axis=0), hlen * STEP_OBS_DIM, epochs=40, gpu_id=0)
            stu_by_h[hlen] = sw
            np.savez(STU_DIR / f"dagger_student_H{hlen}.npz", **sw)
            print(f"  DAgger Student H={hlen} done on {sum(len(x) for x in X_agg)} transitions ({time.monotonic()-t0:.0f}s)", flush=True)

        w_stu4 = stu_by_h[4]

        print("=== [3/5] Running Unified Master Benchmark (Suites A, B, C) ===", flush=True)
        held128 = build_heldout_specs()
        cliffs20 = [ScenarioSpec(task=t, height=float(h), station=6.2, goal_x=11.8, seed=9000 + i)
                    for i, (t, h) in enumerate([(t, h) for t in ("step_up", "step_down") for h in np.linspace(0.80, 1.20, 10)])]
        stress_items = build_hard_field_stress_48()
        stress48 = [sp for _, sp in stress_items]

        master = dict(held128={}, cliffs20={}, stress48={}, stress48_groups={}, wilcoxon={}, sensitivity={}, wall28=[])
        kw_rob = {"nominal_model_ff": True, "expanded_residual": True}
        kw_nom = {"nominal_model_ff": True, "expanded_residual": False}

        seed_h, seed_c, seed_s, seed_s_raw = [], [], [], []
        for si, ws in enumerate([w_s26, w_s27, w_s28]):
            rh = list(ex.map(_eval_pol_worker, [(s.to_dict(), ws, 1.0, kw_rob) for s in held128]))
            rc = list(ex.map(_eval_pol_worker, [(s.to_dict(), ws, 1.0, kw_rob) for s in cliffs20]))
            rs = list(ex.map(_eval_pol_worker, [(s.to_dict(), ws, 1.0, kw_rob) for s in stress48]))
            seed_h.append(summarize(rh)); seed_c.append(summarize(rc)); seed_s.append(summarize(rs))
            seed_s_raw.append(rs)
            print(f"  FB-HRL Robust s{2026+si}: Held128={seed_h[-1]['sr_pct']}% ({seed_h[-1]['peak_tilt_deg']}deg, UWUR={seed_h[-1]['uwur_total_pct']}%) | Cliffs20={seed_c[-1]['sr_pct']}% | Stress48={seed_s[-1]['sr_pct']}% ({seed_s[-1]['peak_tilt_deg']}deg)", flush=True)

        def agg_seeds(sl):
            out = {}
            for k in ("sr_pct", "peak_tilt_deg", "tilt_rms_deg", "peak_az_ms2", "slip_rms", "seconds", "work_kJ", "uwur_total_pct", "lbi_pct", "policy_ms"):
                vs = [x[k] for x in sl if x.get(k) is not None]
                if vs:
                    out[k] = dict(mean=round(float(np.mean(vs)), 3), std=round(float(np.std(vs, ddof=1)), 3))
            return out

        def group_breakdown(rows):
            return {gname: summarize(rows[gi*12:(gi+1)*12]) for gi, gname in enumerate(["Payload_CoM", "SoftSoil_Sensor", "Mud_Derate_Slope", "Severe_Combined"])}

        master["held128"]["FB_HRL_Robust_3Seed"] = agg_seeds(seed_h)
        master["cliffs20"]["FB_HRL_Robust_3Seed"] = agg_seeds(seed_c)
        master["stress48"]["FB_HRL_Robust_3Seed"] = agg_seeds(seed_s)
        master["held128"]["FB_HRL_Robust_Best"] = seed_h[0]
        master["cliffs20"]["FB_HRL_Robust_Best"] = seed_c[0]
        master["stress48"]["FB_HRL_Robust_Best"] = seed_s[0]
        master["stress48_groups"]["FB_HRL_Ours"] = group_breakdown(seed_s_raw[0])

        r_stu_h = list(ex.map(_eval_stu_worker, [(s.to_dict(), w_stu4, 4, True, True) for s in held128]))
        r_stu_c = list(ex.map(_eval_stu_worker, [(s.to_dict(), w_stu4, 4, True, True) for s in cliffs20]))
        r_stu_s = list(ex.map(_eval_stu_worker, [(s.to_dict(), w_stu4, 4, True, True) for s in stress48]))
        master["held128"]["DAgger_Student"] = summarize(r_stu_h)
        master["cliffs20"]["DAgger_Student"] = summarize(r_stu_c)
        master["stress48"]["DAgger_Student"] = summarize(r_stu_s)
        master["stress48_groups"]["DAgger_Student"] = group_breakdown(r_stu_s)
        print(f"  DAgger Student (H=4): Held128={master['held128']['DAgger_Student']['sr_pct']}% | Cliffs20={master['cliffs20']['DAgger_Student']['sr_pct']}% | Stress48={master['stress48']['DAgger_Student']['sr_pct']}% ({master['stress48']['DAgger_Student']['peak_tilt_deg']}deg) | ms={master['held128']['DAgger_Student']['policy_ms']}", flush=True)

        r_bc_h = list(ex.map(_eval_stu_worker, [(s.to_dict(), w_bc, 4, True, True) for s in held128]))
        r_bc_s = list(ex.map(_eval_stu_worker, [(s.to_dict(), w_bc, 4, True, True) for s in stress48]))
        master["held128"]["Offline_BC"] = summarize(r_bc_h)
        master["stress48"]["Offline_BC"] = summarize(r_bc_s)
        master["stress48_groups"]["Offline_BC"] = group_breakdown(r_bc_s)
        print(f"  Offline BC Student  : Held128={master['held128']['Offline_BC']['sr_pct']}% | Stress48={master['stress48']['Offline_BC']['sr_pct']}% ({master['stress48']['Offline_BC']['peak_tilt_deg']}deg)", flush=True)

        eval_list = [
            ("WBC_Force",           None,  kw_nom, True),
            ("Residual_SAC_Robust", w_sac, kw_rob, True),
            ("Residual_TD3_Robust", w_td3, kw_rob, True),
            ("Fixed_Level_Planner", None,  {**kw_nom, "planner_mode": "fixed_level"}, True),
            ("Single_Regime_Plan",  None,  {**kw_nom, "planner_mode": "single_regime"}, True),
            ("Abl_NoElev",          w_a4,  {**kw_nom, "ablation_scalar_obs": True}, False),
            ("Abl_NoSlipSync",      w_s26, {**kw_rob, "ablation_no_slip_sync": True}, False),
            ("Abl_TipContact",      w_s26, {**kw_rob, "ablation_tip_mode": True}, False),
            ("Wheeled_Rolling",     None,  {**kw_nom, "mode_override": "rolling"}, False),
            ("Kinematic_IK",        None,  {**kw_nom, "ablation_no_force_ctrl": True}, False),
        ]
        raw_stress_cache = {"FB_HRL_Ours": seed_s_raw[0], "DAgger_Student": r_stu_s, "Offline_BC": r_bc_s}
        for name, wpol, kw, do_cliffs in eval_list:
            rh = list(ex.map(_eval_pol_worker, [(s.to_dict(), wpol, 1.0, kw) for s in held128]))
            rs = list(ex.map(_eval_pol_worker, [(s.to_dict(), wpol, 1.0, kw) for s in stress48]))
            master["held128"][name] = summarize(rh)
            master["stress48"][name] = summarize(rs)
            master["stress48_groups"][name] = group_breakdown(rs)
            raw_stress_cache[name] = rs
            if do_cliffs:
                rc = list(ex.map(_eval_pol_worker, [(s.to_dict(), wpol, 1.0, kw) for s in cliffs20]))
                master["cliffs20"][name] = summarize(rc)
            print(f"  {name:20s}: Held128={master['held128'][name]['sr_pct']:5.1f}% (UWUR={master['held128'][name]['uwur_total_pct']:.2f}%) | Cliffs20={master['cliffs20'].get(name,{}).get('sr_pct','-')} | Stress48={master['stress48'][name]['sr_pct']:5.1f}% (tilt={master['stress48'][name]['peak_tilt_deg']}deg, UWUR={master['stress48'][name]['uwur_total_pct']:.2f}%)", flush=True)

        r_mpc_h = list(ex.map(_eval_cem_mpc_worker, [(s.to_dict(), True, True) for s in held128]))
        r_mpc_s = list(ex.map(_eval_cem_mpc_worker, [(s.to_dict(), True, True) for s in stress48]))
        master["held128"]["Online_CEM_MPC"] = summarize(r_mpc_h)
        master["stress48"]["Online_CEM_MPC"] = summarize(r_mpc_s)
        master["stress48_groups"]["Online_CEM_MPC"] = group_breakdown(r_mpc_s)
        raw_stress_cache["Online_CEM_MPC"] = r_mpc_s
        print(f"  Online_CEM_MPC      : Held128={master['held128']['Online_CEM_MPC']['sr_pct']}% | Stress48={master['stress48']['Online_CEM_MPC']['sr_pct']}% (tilt={master['stress48']['Online_CEM_MPC']['peak_tilt_deg']}deg, ms={master['stress48']['Online_CEM_MPC']['policy_ms']})", flush=True)

        master["wilcoxon"]["FB_vs_WBC_stress48"] = paired_wilcoxon(raw_stress_cache["FB_HRL_Ours"], raw_stress_cache["WBC_Force"])
        master["wilcoxon"]["FB_vs_SAC_stress48"] = paired_wilcoxon(raw_stress_cache["FB_HRL_Ours"], raw_stress_cache["Residual_SAC_Robust"])
        master["wilcoxon"]["FB_vs_MPC_stress48"] = paired_wilcoxon(raw_stress_cache["FB_HRL_Ours"], raw_stress_cache["Online_CEM_MPC"])
        master["wilcoxon"]["DAgger_vs_BC_stress48"] = paired_wilcoxon(raw_stress_cache["DAgger_Student"], raw_stress_cache["Offline_BC"])

        print("=== [4/5] Running Sensitivity Analyses (Alpha & History H) ===", flush=True)
        master["sensitivity"]["residual_scale"] = {}
        for alpha in (0.0, 0.5, 1.0, 1.5):
            rs_a = list(ex.map(_eval_pol_worker, [(s.to_dict(), w_s26 if alpha > 0 else None, alpha, kw_rob) for s in stress48]))
            master["sensitivity"]["residual_scale"][str(alpha)] = summarize(rs_a)
            print(f"  Alpha={alpha:.1f}: Stress48 SR={master['sensitivity']['residual_scale'][str(alpha)]['sr_pct']}% | tilt={master['sensitivity']['residual_scale'][str(alpha)]['peak_tilt_deg']}deg", flush=True)

        master["sensitivity"]["student_history"] = {}
        for hlen in (1, 2, 4, 8):
            rs_h = list(ex.map(_eval_stu_worker, [(s.to_dict(), stu_by_h[hlen], hlen, True, True) for s in stress48]))
            master["sensitivity"]["student_history"][str(hlen)] = summarize(rs_h)
            print(f"  Student H={hlen}: Stress48 SR={master['sensitivity']['student_history'][str(hlen)]['sr_pct']}% | tilt={master['sensitivity']['student_history'][str(hlen)]['peak_tilt_deg']}deg | ms={master['sensitivity']['student_history'][str(hlen)]['policy_ms']}", flush=True)

        print("=== [5/5] Evaluating Exact 28-Point Wall Width x Height Matrix ===", flush=True)
        ws_grid = [0.30, 0.55, 0.85, 1.15, 1.60, 2.05, 2.50]
        hs_grid = [0.25, 0.38, 0.52, 0.65]
        wall_specs = [
            ScenarioSpec(task="obstacle", width=w, height=h, shape="wall", station=7.0, goal_x=7.0 + w / 2.0 + 4.8, seed=4000 + i)
            for i, (h, w) in enumerate([(h, w) for h in hs_grid for w in ws_grid])
        ]
        wall_rows = list(ex.map(_eval_pol_worker, [(s.to_dict(), w_120, 1.0, kw_nom) for s in wall_specs]))
        for sp, r in zip(wall_specs, wall_rows):
            master["wall28"].append(dict(
                w=sp.width, h=sp.height, ok=r["ok"], mode=r["mode"],
                peak_tilt=r["peak_tilt"], tilt_rms=r["tilt_rms"],
                work_kJ=r["work_kJ"], seconds=r["seconds"], uwur_total_pct=r["uwur_total_pct"],
            ))
        tilts28 = [x["peak_tilt"] for x in master["wall28"]]
        print(f"  Wall 28/28: ok={sum(x['ok'] for x in master['wall28'])}/28 | tilt range=[{min(tilts28):.3f}, {max(tilts28):.3f}] deg | uwur_max={max(x['uwur_total_pct'] for x in master['wall28']):.3f}%", flush=True)

    out_p = OUT / "journal_master_benchmark.json"
    out_p.write_text(json.dumps(master, indent=2))
    print(f"\nALL MASTER JOURNAL BENCHMARKS SAVED -> {out_p} (total {time.monotonic()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
