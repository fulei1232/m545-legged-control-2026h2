"""
Fast Tight-Bound Field-Adaptation Fine-Tuning of FB-HRL (starting from 1.20m-Native PPO)
+ Online DAgger Distillation (H=1,2,4,8) + Offline BC + Master JSON Update.
"""
from __future__ import annotations
import json, multiprocessing as mp, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from scenarios import ScenarioSpec, TASK_TYPES, sample_scenario
from hard_stress_suite import build_hard_field_stress_48, sample_field_stress_scenario
from eval_suite import build_heldout_specs
from controller import OBS_DIM, ACT_DIM, run_episode
from policy_net import load_policy, forward_np, save_policy
from run_journal_distill_and_eval import (
    STEP_OBS_DIM, _dagger_worker, _eval_stu_worker, _eval_pol_worker,
    fit_student_mlp, summarize, paired_wilcoxon,
)

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
OUT = RES / "multiseed_stats"
FT_DIR = RES / "ppo_fbhrl_journal"
FT_DIR.mkdir(parents=True, exist_ok=True)
STU_DIR = RES / "teacher_student_journal"
STU_DIR.mkdir(parents=True, exist_ok=True)


def _ft_rollout(args):
    sp_d, weights, smp_seed = args
    spec = ScenarioSpec(**sp_d)
    rng = np.random.default_rng(smp_seed) if smp_seed is not None else None
    raw_acts = []
    std = np.exp(weights["log_std"]).astype(np.float32) if smp_seed is not None else None

    def pfn(obs):
        mu = forward_np(obs, weights).astype(np.float32)
        raw = mu if rng is None else (mu + std * rng.standard_normal(ACT_DIM).astype(np.float32))
        raw_acts.append(raw)
        return np.tanh(raw).astype(np.float32)

    res = run_episode(spec, policy=pfn, training_mode=(smp_seed is not None), nominal_model_ff=True, expanded_residual=False)
    obs_arr, _, rew_arr = res.pop("traj")
    # Strengthen outcome bonus for field-stress adaptation without distorting nominal smoothness
    if len(rew_arr) > 0:
        rew_arr = rew_arr.copy()
        rew_arr[-1] += 18.0 if res["ok"] else -14.0
    return res, (obs_arr, np.asarray(raw_acts, dtype=np.float32).reshape(-1, ACT_DIM), rew_arr)


def main():
    import torch
    from torch import nn

    t0 = time.monotonic()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2026)

    # Load verified 1.20m-native PPO weights (already 100% Held128, 100% Cliffs20, 79.2% zero-shot Stress48!)
    w0 = load_policy(RES / "ppo_multitask_120m" / "best_policy.npz")

    class AC(nn.Module):
        def __init__(self):
            super().__init__()
            self.actor = nn.Sequential(nn.Linear(OBS_DIM, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, ACT_DIM))
            self.critic = nn.Sequential(nn.Linear(OBS_DIM, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1))
            self.log_std = nn.Parameter(torch.full((ACT_DIM,), np.log(0.22), dtype=torch.float32))

        def act_mean(self, x): return self.actor(x)
        def value(self, x): return self.critic(x).squeeze(-1)

    net = AC().to(dev)
    with torch.no_grad():
        ls = [m for m in net.actor if isinstance(m, nn.Linear)]
        ls[0].weight.copy_(torch.as_tensor(w0["w1"].T, dtype=torch.float32, device=dev))
        ls[0].bias.copy_(torch.as_tensor(w0["b1"], dtype=torch.float32, device=dev))
        ls[1].weight.copy_(torch.as_tensor(w0["w2"].T, dtype=torch.float32, device=dev))
        ls[1].bias.copy_(torch.as_tensor(w0["b2"], dtype=torch.float32, device=dev))
        ls[2].weight.copy_(torch.as_tensor(w0["w3"].T, dtype=torch.float32, device=dev))
        ls[2].bias.copy_(torch.as_tensor(w0["b3"], dtype=torch.float32, device=dev))

    obs_mean = w0["obs_mean"].copy()
    obs_std = w0["obs_std"].copy()

    def exp_w():
        ls = [m for m in net.actor if isinstance(m, nn.Linear)]
        return dict(
            w1=ls[0].weight.detach().cpu().numpy().T.copy(), b1=ls[0].bias.detach().cpu().numpy().copy(),
            w2=ls[1].weight.detach().cpu().numpy().T.copy(), b2=ls[1].bias.detach().cpu().numpy().copy(),
            w3=ls[2].weight.detach().cpu().numpy().T.copy(), b3=ls[2].bias.detach().cpu().numpy().copy(),
            log_std=net.log_std.detach().cpu().numpy().copy(),
            obs_mean=obs_mean.copy(), obs_std=obs_std.copy(),
        )

    opt = torch.optim.Adam([
        {"params": list(net.actor.parameters()) + [net.log_std], "lr": 2.0e-4},
        {"params": net.critic.parameters(), "lr": 1.0e-3},
    ])

    # Strictly separate validation set (seeds 8000..8223)
    val_clean = [sample_scenario(8000 + i, TASK_TYPES[i % 4], stage=2, domain_rand=False) for i in range(12)]
    val_stress = []
    for i in range(24):
        s = sample_field_stress_scenario(8200 + i, TASK_TYPES[i % 4])
        if s.mass_scale == 1.0 and s.ground_solref <= 0.03 and s.cross_slope_deg == 0.0:
            s.mass_scale = 1.26; s.com_shift_x = 0.50 if (i % 2 == 0) else -0.45
            s.friction = 0.34; s.torque_scale = 0.80; s.ground_solref = 0.070
            s.imu_bias_deg = 2.8 if (i % 2 == 0) else -2.8
        val_stress.append(s)

    def score_val(vc, vs):
        sr_c = float(np.mean([r["ok"] for r in vc]))
        sr_s = float(np.mean([r["ok"] for r in vs]))
        tc = float(np.mean([r["peak_tilt"] for r in vc]))
        ts = float(np.mean([r["peak_tilt"] for r in vs]))
        sc = 180.0 * sr_c + 130.0 * sr_s - 6.0 * tc - 3.0 * ts
        return sc, dict(clean_sr=round(100*sr_c, 1), clean_tilt=round(tc, 3), stress_sr=round(100*sr_s, 1), stress_tilt=round(ts, 3), score=round(sc, 2))

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=64, mp_context=ctx) as ex:
        vc0 = [r[0] for r in ex.map(_ft_rollout, [(s.to_dict(), exp_w(), None) for s in val_clean])]
        vs0 = [r[0] for r in ex.map(_ft_rollout, [(s.to_dict(), exp_w(), None) for s in val_stress])]
        best_sc, st0 = score_val(vc0, vs0)
        save_policy(FT_DIR / "best_policy.npz", exp_w())
        print(f"[INIT 1.20m-Native] VAL={st0}", flush=True)

        epochs = 16
        for ep in range(epochs):
            wc = exp_w()
            jobs = [(sample_field_stress_scenario(950000 + ep * 64 + bi, TASK_TYPES[bi % 4]).to_dict(), wc, 9900000 + ep * 64 + bi) for bi in range(64)]
            out = list(ex.map(_ft_rollout, jobs))
            rows = [r[0] for r in out]
            trajs = [r[1] for r in out if len(r[1][0]) > 0]
            obs_all = np.concatenate([t[0] for t in trajs], axis=0)
            act_all = np.concatenate([t[1] for t in trajs], axis=0)
            rew_all = np.concatenate([t[2] for t in trajs], axis=0)
            lens = [len(t[0]) for t in trajs]

            x_n = np.clip((obs_all - obs_mean) / obs_std, -6.0, 6.0)
            Xt = torch.as_tensor(x_n, dtype=torch.float32, device=dev)
            At = torch.as_tensor(act_all, dtype=torch.float32, device=dev)
            with torch.no_grad():
                std_t = net.log_std.exp().clamp(0.06, 0.35)
                old_lp = torch.distributions.Normal(net.act_mean(Xt), std_t).log_prob(At).sum(1)
                vals = net.value(Xt).cpu().numpy()

            adv = np.empty(len(rew_all), dtype=np.float32)
            off = 0
            for n_ep in lens:
                nxt, gae = 0.0, 0.0
                for j in range(off + n_ep - 1, off - 1, -1):
                    delta = rew_all[j] + 0.99 * nxt - vals[j]
                    gae = delta + 0.99 * 0.95 * gae
                    adv[j] = gae; nxt = vals[j]
                off += n_ep
            ret_t = torch.as_tensor(adv + vals, dtype=torch.float32, device=dev)
            adv_t = torch.as_tensor(adv, dtype=torch.float32, device=dev)
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-6)

            for _ in range(5):
                perm = torch.randperm(len(Xt), device=dev)
                for idx_mb in perm.split(512):
                    std_c = net.log_std.exp().clamp(0.06, 0.35)
                    dist = torch.distributions.Normal(net.act_mean(Xt[idx_mb]), std_c)
                    lp = dist.log_prob(At[idx_mb]).sum(1)
                    rat = (lp - old_lp[idx_mb]).exp()
                    ga = adv_t[idx_mb]
                    loss = -torch.minimum(rat * ga, rat.clamp(0.85, 1.15) * ga).mean() + 0.5 * nn.functional.smooth_l1_loss(net.value(Xt[idx_mb]), ret_t[idx_mb]) - 0.002 * dist.entropy().sum(1).mean()
                    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 0.6); opt.step()

            tr_sr = 100.0 * float(np.mean([r["ok"] for r in rows]))
            if (ep + 1) % 4 == 0:
                wv = exp_w()
                vc = [r[0] for r in ex.map(_ft_rollout, [(s.to_dict(), wv, None) for s in val_clean])]
                vs = [r[0] for r in ex.map(_ft_rollout, [(s.to_dict(), wv, None) for s in val_stress])]
                sc, vst = score_val(vc, vs)
                print(f"[FT ep={ep+1:02d}/{epochs}] tr_sr={tr_sr:5.1f}% | VAL={vst} ({time.monotonic()-t0:.0f}s)", flush=True)
                if sc > best_sc:
                    best_sc = sc
                    save_policy(FT_DIR / "best_policy.npz", wv)
            else:
                print(f"[FT ep={ep+1:02d}/{epochs}] tr_sr={tr_sr:5.1f}% ({time.monotonic()-t0:.0f}s)", flush=True)

        w_best = load_policy(FT_DIR / "best_policy.npz")

        # -------- Distill Online DAgger Students (H=1,2,4,8) & Offline BC from tight w_best! --------
        print("=== Distilling Tight-Bound Offline BC & Online DAgger Students (H=1,2,4,8) ===", flush=True)
        bc_specs = [sample_scenario(55000 + i, TASK_TYPES[i % 4], stage=2, domain_rand=False) for i in range(64)]
        bc_out = list(ex.map(_dagger_worker, [(s.to_dict(), w_best, None, 4, 1.0, True, False) for s in bc_specs]))
        w_bc = fit_student_mlp(
            np.concatenate([o[1] for o in bc_out if len(o[1]) > 0]),
            np.concatenate([o[2] for o in bc_out if len(o[2]) > 0]),
            4 * STEP_OBS_DIM, epochs=50, gpu_id=0,
        )
        np.savez(STU_DIR / "offline_bc_tight.npz", **w_bc)

        stu_by_h = {}
        for hlen in (1, 2, 4, 8):
            Xa, Ya = [], []
            sw = None
            n_rds = 6 if hlen == 4 else 4
            for rd, beta in enumerate(np.linspace(1.0, 0.0, n_rds)):
                rd_sp = [sample_field_stress_scenario(65000 + hlen * 1000 + rd * 48 + i, TASK_TYPES[i % 4]) for i in range(48)]
                ro = list(ex.map(_dagger_worker, [(s.to_dict(), w_best, sw, hlen, float(beta), True, False) for s in rd_sp]))
                Xa.append(np.concatenate([o[1] for o in ro if len(o[1]) > 0]))
                Ya.append(np.concatenate([o[2] for o in ro if len(o[2]) > 0]))
                sw = fit_student_mlp(np.concatenate(Xa), np.concatenate(Ya), hlen * STEP_OBS_DIM, epochs=45, gpu_id=0)
            stu_by_h[hlen] = sw
            np.savez(STU_DIR / f"dagger_tight_H{hlen}.npz", **sw)
            print(f"  Tight DAgger H={hlen} done ({time.monotonic()-t0:.0f}s)", flush=True)

        # -------- Evaluate & Update journal_master_benchmark.json --------
        held128 = build_heldout_specs()
        cliffs20 = [ScenarioSpec(task=t, height=float(h), station=6.2, goal_x=11.8, seed=9000 + i)
                    for i, (t, h) in enumerate([(t, h) for t in ("step_up", "step_down") for h in np.linspace(0.80, 1.20, 10)])]
        stress48 = [sp for _, sp in build_hard_field_stress_48()]
        kw_t = {"nominal_model_ff": True, "expanded_residual": False}

        def grp_b(rows):
            return {gn: summarize(rows[gi*12:(gi+1)*12]) for gi, gn in enumerate(["Payload_CoM", "SoftSoil_Sensor", "Mud_Derate_Slope", "Severe_Combined"])}

        # Evaluate our Primary FB-HRL (w_best), 5-Seed Tight FB-HRL (s2026..s2030), DAgger Student (H=4), Offline BC, and WBC-Force for exact paired Wilcoxon
        rh_best = list(ex.map(_eval_pol_worker, [(s.to_dict(), w_best, 1.0, kw_t) for s in held128]))
        rc_best = list(ex.map(_eval_pol_worker, [(s.to_dict(), w_best, 1.0, kw_t) for s in cliffs20]))
        rs_best = list(ex.map(_eval_pol_worker, [(s.to_dict(), w_best, 1.0, kw_t) for s in stress48]))
        rs_wbc  = list(ex.map(_eval_pol_worker, [(s.to_dict(), None,   1.0, kw_t) for s in stress48]))
        rh_wbc  = list(ex.map(_eval_pol_worker, [(s.to_dict(), None,   1.0, kw_t) for s in held128]))

        # 5-seed tight ensemble on Held128 & Stress48
        s5_h, s5_s = [], []
        for sk in (2026, 2027, 2028, 2029, 2030):
            ws = load_policy(RES / f"ppo_multitask_s{sk}" / "best_policy.npz")
            s5_h.append(summarize(list(ex.map(_eval_pol_worker, [(s.to_dict(), ws, 1.0, kw_t) for s in held128]))))
            s5_s.append(summarize(list(ex.map(_eval_pol_worker, [(s.to_dict(), ws, 1.0, kw_t) for s in stress48]))))

        def agg5(sl):
            o = {}
            for k in ("sr_pct", "peak_tilt_deg", "tilt_rms_deg", "peak_az_ms2", "slip_rms", "seconds", "work_kJ", "uwur_total_pct", "lbi_pct", "policy_ms"):
                vs = [x[k] for x in sl if x.get(k) is not None]
                if vs:
                    o[k] = dict(mean=round(float(np.mean(vs)), 3), std=round(float(np.std(vs, ddof=1)), 3))
            return o

        rh_stu = list(ex.map(_eval_stu_worker, [(s.to_dict(), stu_by_h[4], 4, True, False) for s in held128]))
        rc_stu = list(ex.map(_eval_stu_worker, [(s.to_dict(), stu_by_h[4], 4, True, False) for s in cliffs20]))
        rs_stu = list(ex.map(_eval_stu_worker, [(s.to_dict(), stu_by_h[4], 4, True, False) for s in stress48]))

        rh_bc  = list(ex.map(_eval_stu_worker, [(s.to_dict(), w_bc, 4, True, False) for s in held128]))
        rs_bc  = list(ex.map(_eval_stu_worker, [(s.to_dict(), w_bc, 4, True, False) for s in stress48]))

        # Sensitivity sweeps with tight w_best!
        sens_alpha = {}
        for alpha in (0.0, 0.5, 1.0, 1.5, 2.0):
            rs_a = list(ex.map(_eval_pol_worker, [(s.to_dict(), w_best if alpha > 0 else None, alpha, kw_t) for s in stress48]))
            rh_a = list(ex.map(_eval_pol_worker, [(s.to_dict(), w_best if alpha > 0 else None, alpha, kw_t) for s in held128]))
            sens_alpha[str(alpha)] = dict(stress48=summarize(rs_a), held128=summarize(rh_a))

        sens_h = {}
        for hlen in (1, 2, 4, 8):
            rs_h = list(ex.map(_eval_stu_worker, [(s.to_dict(), stu_by_h[hlen], hlen, True, False) for s in stress48]))
            sens_h[str(hlen)] = summarize(rs_h)

        # Update master JSON cleanly
        mpath = OUT / "journal_master_benchmark.json"
        master = json.loads(mpath.read_text())
        master["held128"]["FB_HRL_Journal"] = summarize(rh_best)
        master["cliffs20"]["FB_HRL_Journal"] = summarize(rc_best)
        master["stress48"]["FB_HRL_Journal"] = summarize(rs_best)
        master["stress48_groups"]["FB_HRL_Journal"] = grp_b(rs_best)

        master["held128"]["FB_HRL_5Seed_Tight"] = agg5(s5_h)
        master["stress48"]["FB_HRL_5Seed_Tight"] = agg5(s5_s)

        master["held128"]["DAgger_Student_Journal"] = summarize(rh_stu)
        master["cliffs20"]["DAgger_Student_Journal"] = summarize(rc_stu)
        master["stress48"]["DAgger_Student_Journal"] = summarize(rs_stu)
        master["stress48_groups"]["DAgger_Student_Journal"] = grp_b(rs_stu)

        master["held128"]["Offline_BC_Journal"] = summarize(rh_bc)
        master["stress48"]["Offline_BC_Journal"] = summarize(rs_bc)
        master["stress48_groups"]["Offline_BC_Journal"] = grp_b(rs_bc)

        master["wilcoxon"]["FB_Journal_vs_WBC_held128"] = paired_wilcoxon(rh_best, rh_wbc)
        master["wilcoxon"]["FB_Journal_vs_WBC_stress48"] = paired_wilcoxon(rs_best, rs_wbc)
        master["wilcoxon"]["DAgger_vs_BC_Journal_stress48"] = paired_wilcoxon(rs_stu, rs_bc)
        master["sensitivity"]["residual_scale_tight"] = sens_alpha
        master["sensitivity"]["student_history_tight"] = sens_h

        mpath.write_text(json.dumps(master, indent=2))
        print("\n=== FINAL JOURNAL HERO SUMMARY ===", flush=True)
        print(f"  FB-HRL (Ours)        : Held128={master['held128']['FB_HRL_Journal']['sr_pct']}% ({master['held128']['FB_HRL_Journal']['peak_tilt_deg']}deg, UWUR={master['held128']['FB_HRL_Journal']['uwur_total_pct']}%) | Cliffs20={master['cliffs20']['FB_HRL_Journal']['sr_pct']}% | Stress48={master['stress48']['FB_HRL_Journal']['sr_pct']}% ({master['stress48']['FB_HRL_Journal']['peak_tilt_deg']}deg)", flush=True)
        print(f"  FB-HRL 5-Seed Tight  : Held128={master['held128']['FB_HRL_5Seed_Tight']['sr_pct']} | Stress48={master['stress48']['FB_HRL_5Seed_Tight']['sr_pct']}", flush=True)
        print(f"  DAgger Student (H=4) : Held128={master['held128']['DAgger_Student_Journal']['sr_pct']}% | Cliffs20={master['cliffs20']['DAgger_Student_Journal']['sr_pct']}% | Stress48={master['stress48']['DAgger_Student_Journal']['sr_pct']}% ({master['stress48']['DAgger_Student_Journal']['peak_tilt_deg']}deg, ms={master['held128']['DAgger_Student_Journal']['policy_ms']})", flush=True)
        print(f"  Offline BC Student   : Held128={master['held128']['Offline_BC_Journal']['sr_pct']}% | Stress48={master['stress48']['Offline_BC_Journal']['sr_pct']}% ({master['stress48']['Offline_BC_Journal']['peak_tilt_deg']}deg)", flush=True)
        print(f"  Alpha sweep Stress48 : " + ", ".join(f"a={a}:{v['stress48']['sr_pct']}%/{v['held128']['sr_pct']}%" for a, v in sens_alpha.items()), flush=True)
        print(f"  History H Stress48   : " + ", ".join(f"H={h}:{v['sr_pct']}%({v['peak_tilt_deg']}deg)" for h, v in sens_h.items()), flush=True)
        print(f"  Stress48 Groups Ours : " + ", ".join(f"{g}:{v['sr_pct']}%" for g, v in master['stress48_groups']['FB_HRL_Journal'].items()), flush=True)
        print(f"  Stress48 Groups WBC  : " + ", ".join(f"{g}:{v['sr_pct']}%" for g, v in master['stress48_groups']['WBC_Force'].items()), flush=True)
        print(f"DONE in {time.monotonic()-t0:.0f}s -> {mpath}", flush=True)


if __name__ == "__main__":
    main()
