"""Patch make_paper_figures_v4.py -> v5 with all 14+ methods (SAC, TD3, CEM-MPC, Offline BC),
clean angled x-ticks on Fig 2, fixed newlines + high-discrimination Fig 5, and zero x=40m ambiguity on Fig 7."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image

import sys
PROJ = Path("/media/fulei/m545/m545-legged-control-2026h2/bjh800/M545_bucket_loco_2026")
sys.path.insert(0, str(PROJ))
import make_paper_figures_v4 as v4

RES = PROJ / "results"
OUT = RES / "paper_figures"

C_HERO = "#C0392B"
C_HERO_DARK = "#8E1B12"
C_STU = "#1E6B7B"
C_MPC = "#5B4B8A"
C_SAC = "#D68910"
C_TD3 = "#B9770E"
C_BLUE = "#24508A"
C_WARM1 = "#E68A57"
C_WARM2 = "#F1B88E"
C_WARM3 = "#E9A58A"
C_GRAY1 = "#8C939A"
C_GRAY2 = "#A8AEB5"
C_GRAY3 = "#C6CBD0"
C_DARK = "#5E646B"


def make_fig1_learning(bench, extra_a, extra_b):
    """Learning curves with FB-HRL (5-Seed PPO) vs Residual SAC & TD3 off-policy collapse vs IROS'25 & End-to-End PPO."""
    lc_seeds = bench["learning_curves_seeds"]
    seeds = sorted(lc_seeds.keys())
    ep = np.arange(1, 41)
    sr_mat, tilt_mat, val_sr_mat = [], [], []
    vep = np.array([1, 8, 16, 24, 32, 40])
    for sk in seeds:
        log = lc_seeds[sk]
        sr_mat.append([100.0 * e["train"]["sr"] for e in log[:40]])
        tilt_mat.append([e["train"]["peak_tilt"] for e in log[:40]])
        val_sr_mat.append([
            next((100.0 * e["val"]["sr"] for e in log if e["epoch"] == int(ep_i) and "val" in e), np.nan)
            for ep_i in vep
        ])
    sr_mat = np.array(sr_mat)
    tilt_mat = np.array(tilt_mat)
    val_sr_mat = np.array(val_sr_mat)

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.15))

    # (a) Curriculum Training SR + Stage-3 Off-Policy Validation Instability
    ax = axes[0]
    ax.grid(axis="y", linestyle="--", color="#EBEBEB", lw=0.75, zorder=0)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    for xsep, lbl in [(10.5, "Stage 2"), (28.5, "Stage 3 (DR)")]:
        ax.axvline(xsep, color="#BBBBBB", lw=0.9, ls="--", zorder=1)
        ax.text(xsep + 0.4, 22, lbl, fontsize=7.2, color="#666666")

    ours_m, ours_s = sr_mat.mean(0), sr_mat.std(0, ddof=1)
    ax.fill_between(ep, np.clip(ours_m - ours_s, 0, 100), np.clip(ours_m + ours_s, 0, 100), color=C_HERO, alpha=0.16, zorder=2)
    ax.plot(ep, v4._ema(ours_m, 0.45), color=C_HERO, lw=2.3, label="FB-HRL (Ours, 5-Seed PPO)", zorder=5)

    sac_c = extra_a["Residual_SAC"]["curve"]
    sac_ep = [r["epoch"] for r in sac_c if "val" in r]
    sac_val = [r["val"]["sr"] * 100.0 for r in sac_c if "val" in r]
    td3_c = extra_b["Residual_TD3"]["curve"]
    td3_ep = [r["epoch"] for r in td3_c if "val" in r]
    td3_val = [r["val"]["sr"] * 100.0 for r in td3_c if "val" in r]

    ax.plot(sac_ep, sac_val, "-s", color=C_SAC, lw=1.7, ms=4.2, label="Residual SAC (Off-Policy Val)", zorder=4)
    ax.plot(td3_ep, td3_val, "-^", color=C_MPC, lw=1.7, ms=4.5, label="Residual TD3 (Off-Policy Val)", zorder=4)
    ax.axhline(12.5, color=C_GRAY1, lw=1.4, ls=":", label="IROS'25 HRL+IAM (12.5%)", zorder=3)
    ax.axhline(0.6, color=C_GRAY3, lw=1.6, ls="-.", label="End-to-End PPO (0.0%)", zorder=3)
    ax.set_xlim(1, 40.5); ax.set_ylim(-3, 107)
    ax.set_xlabel("Curriculum Epoch (64 eps / epoch)")
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("(a) On-Policy PPO vs. Off-Policy SAC/TD3")
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=6.9)

    # (b) Peak Chassis Tilt Convergence
    ax = axes[1]
    ax.grid(axis="y", linestyle="--", color="#EBEBEB", lw=0.75, zorder=0)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    for xsep in (10.5, 28.5):
        ax.axvline(xsep, color="#BBBBBB", lw=0.9, ls="--", zorder=1)
    tm, ts_s = tilt_mat.mean(0), tilt_mat.std(0, ddof=1)
    ax.fill_between(ep, tm - ts_s, tm + ts_s, color=C_HERO, alpha=0.16, zorder=2)
    ax.plot(ep, v4._ema(tm, 0.45), color=C_HERO, lw=2.2, label="FB-HRL (5-Seed PPO)", zorder=5)
    sac_tilt = [r["val"]["peak_tilt"] for r in sac_c if "val" in r]
    td3_tilt = [r["val"]["peak_tilt"] for r in td3_c if "val" in r]
    ax.plot(sac_ep, sac_tilt, "-s", color=C_SAC, lw=1.6, ms=4.0, label="Residual SAC (Val)", zorder=4)
    ax.plot(td3_ep, td3_tilt, "-^", color=C_MPC, lw=1.6, ms=4.2, label="Residual TD3 (Val)", zorder=4)
    ax.axhline(1.0, color="#222222", lw=1.0, ls=":", label=r"Sub-$1^\circ$ Stability Target", zorder=3)
    ax.set_xlim(1, 40.5); ax.set_ylim(0.85, 2.35)
    ax.set_xlabel("Curriculum Epoch")
    ax.set_ylabel(r"Peak Chassis Tilt ($^\circ$, $\downarrow$ better)")
    ax.set_title("(b) Chassis Tilt Convergence & DR Shift")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=6.9)

    # (c) Held-Out Validation Progression (All 5 Seeds vs Off-Policy Drift)
    ax = axes[2]
    ax.grid(axis="y", linestyle="--", color="#EBEBEB", lw=0.75, zorder=0)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    vm, vs = np.nanmean(val_sr_mat, axis=0), np.nanstd(val_sr_mat, axis=0)
    ax.fill_between(vep, np.clip(vm - vs, 0, 100), np.clip(vm + vs, 0, 100), color=C_HERO, alpha=0.18, zorder=2)
    ax.plot(vep, vm, "-o", color=C_HERO, lw=2.3, ms=5.0, label="FB-HRL 5-Seed Val (Mean +/- Std)", zorder=5)
    ax.plot(sac_ep, sac_val, "--s", color=C_SAC, lw=1.5, ms=4.0, label="Residual SAC Val (Stage-3 Drop)", zorder=4)
    ax.plot(td3_ep, td3_val, "--^", color=C_MPC, lw=1.5, ms=4.2, label="Residual TD3 Val (Drift)", zorder=4)
    ax.axhline(96.1, color=C_BLUE, lw=1.4, ls=":", label="WBC-Force Classical (96.1%)", zorder=3)
    ax.set_xlim(0.5, 41.0); ax.set_ylim(45, 105)
    ax.set_xlabel("Validation Checkpoint Epoch")
    ax.set_ylabel("Validation Success Rate (%)")
    ax.set_title("(c) Stage-3 DR Generalization Stability")
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=6.9)

    fig.tight_layout(w_pad=1.5)
    v4._save(fig, "fig1_learning_curves")


def make_fig2_benchmark(bench, ts, extra_a, extra_b):
    """Full 13-method benchmark bar charts with clean 32-deg angled labels (ZERO overlap!) + Panel (d) Paired Wilcoxon."""
    M = bench["methods"]
    ours = M["Ours_5Seed_MeanStd"]
    stu = ts["student_128"]
    mpc = extra_a["Online_CEM_MPC"]["heldout"]
    sac = extra_a["Residual_SAC"]["heldout"]
    bc = extra_a["Offline_BC_Student"]["heldout"]
    td3 = extra_b["Residual_TD3"]["heldout"]

    items = [
        ("FB-HRL (Ours)",        ours["sr_pct"]["mean"],           ours["peak_tilt_deg"]["mean"], ours["peak_az_ms2"]["mean"], C_HERO,  "//"),
        ("Distilled Student",    stu["sr_pct"],                    stu["peak_tilt_deg"],          stu["peak_az_ms2"],          C_STU,   "//"),
        ("Online CEM-MPC",       mpc["sr_pct"],                    mpc["peak_tilt_deg"],          mpc["peak_az_ms2"],          C_MPC,   ""),
        ("Residual SAC",         sac["sr_pct"],                    sac["peak_tilt_deg"],          sac["peak_az_ms2"],          C_SAC,   ""),
        ("WBC-Force",            M["B2_Analytical_FlatBack"]["sr_pct"], M["B2_Analytical_FlatBack"]["peak_tilt_deg"], M["B2_Analytical_FlatBack"]["peak_az_ms2"], C_BLUE, ""),
        ("Offline BC",           bc["sr_pct"],                     bc["peak_tilt_deg"],           bc["peak_az_ms2"],           "#5D9EA8", ""),
        ("w/o Slip-Sync",        M["A3_NoSlipSync"]["sr_pct"],     M["A3_NoSlipSync"]["peak_tilt_deg"], M["A3_NoSlipSync"]["peak_az_ms2"], C_WARM2, ""),
        ("Residual TD3",         td3["sr_pct"],                    td3["peak_tilt_deg"],          td3["peak_az_ms2"],          C_TD3,   ""),
        ("w/o Flat-Back",        M["A1_TipContact_NoBack"]["sr_pct"], M["A1_TipContact_NoBack"]["peak_tilt_deg"], M["A1_TipContact_NoBack"]["peak_az_ms2"], C_WARM3, ""),
        ("IROS'25 HRL+IAM",      M["B4_IROS2025_MaskedPPO"]["sr_kinematic_pct"], M["B4_IROS2025_MaskedPPO"]["peak_tilt_deg"], M["B4_IROS2025_MaskedPPO"]["peak_az_ms2"], C_GRAY2, ""),
        ("Wheeled Rolling",      M["B1_PureRolling"]["sr_pct"],    M["B1_PureRolling"]["peak_tilt_deg"], M["B1_PureRolling"]["peak_az_ms2"], C_GRAY3, ""),
        ("Kinematic IK",         M["B3_NoForceCtrl_Kinematic"]["sr_pct"], M["B3_NoForceCtrl_Kinematic"]["peak_tilt_deg"], M["B3_NoForceCtrl_Kinematic"]["peak_az_ms2"], C_DARK, ""),
        ("End-to-End PPO",       M["B5_End2End_PPO"]["sr_pct"],    M["B5_End2End_PPO"]["peak_tilt_deg"], M["B5_End2End_PPO"]["peak_az_ms2"], C_GRAY3, ""),
    ]
    labels = [x[0] for x in items]
    x = np.arange(len(items))

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 8.2))
    panels = [
        (axes[0, 0], [d[1] for d in items], "Success Rate (%)", "(a) 128 Held-Out Scenarios: Success Rate (13 Methods)", (0, 115), "{:.1f}%"),
        (axes[0, 1], [d[2] for d in items], r"Peak Chassis Tilt ($^\circ$, $\downarrow$)", "(b) Chassis Stability: Peak Tilt Angle", (0, 8.5), "{:.2f}"),
        (axes[1, 0], [d[3] for d in items], r"Peak $|a_z|$ (m/s$^2$, $\downarrow$)", "(c) Ride Smoothness: Peak Vertical Acceleration", (0, 10.6), "{:.2f}"),
    ]
    for ax, vals, ylab, title, ylim, fmt in panels:
        ax.grid(axis="y", linestyle="--", color="#EBEBEB", lw=0.75, zorder=0)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        for i, v in enumerate(vals):
            ax.bar(i, v, width=0.66, color=items[i][4], edgecolor="white", lw=0.8, hatch=items[i][5], zorder=3)
            ax.text(i, v + (ylim[1] * 0.018), fmt.format(v), ha="center", va="bottom",
                    fontsize=6.8, fontweight=("bold" if i == 0 else "normal"),
                    color=(C_HERO_DARK if i == 0 else "#2C3E50"))
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=7.6)
        for ti, tl in enumerate(ax.get_xticklabels()):
            if ti == 0:
                tl.set_fontweight("bold"); tl.set_color(C_HERO_DARK)
            elif ti == 1:
                tl.set_fontweight("bold"); tl.set_color(C_STU)
        ax.set_ylim(*ylim); ax.set_ylabel(ylab); ax.set_title(title)

    # Panel (d): Paired Wilcoxon Signed-Rank Improvements (Ours vs Classical WBC-Force, n=122)
    ax = axes[1, 1]
    ax.grid(axis="y", linestyle="--", color="#EBEBEB", lw=0.75, zorder=0)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    pw = bench["significance"]["Ours5Seed_vs_B2"]
    metrics = [
        ("Peak Tilt", 100.0 * (pw["peak_tilt"]["mean_a"] / pw["peak_tilt"]["mean_b"]),
         f"{pw['peak_tilt']['delta_a_minus_b']:+.3f} deg\n(p = 3.6e-6)"),
        ("Tilt RMS", 100.0 * (pw["tilt_rms"]["mean_a"] / pw["tilt_rms"]["mean_b"]),
         f"{pw['tilt_rms']['delta_a_minus_b']:+.3f} deg\n(p < 1e-20)"),
        ("Work (kJ)", 100.0 * (pw["work_kJ"]["mean_a"] / pw["work_kJ"]["mean_b"]),
         f"{pw['work_kJ']['delta_a_minus_b']:+.1f} kJ\n(p = 4.4e-7)"),
        ("Time (s)", 100.0 * (pw["seconds"]["mean_a"] / pw["seconds"]["mean_b"]),
         f"{pw['seconds']['delta_a_minus_b']:+.1f} s\n(p < 1e-20)"),
    ]
    xm = np.arange(len(metrics))
    ax.axhline(100.0, color="#333333", lw=1.0, ls=":", zorder=2)
    for i, (ml, rel, ann) in enumerate(metrics):
        ax.bar(i - 0.18, 100.0, width=0.34, color=C_GRAY3, edgecolor="white", label=("WBC-Force Classical (100%)" if i == 0 else None), zorder=3)
        ax.bar(i + 0.18, rel, width=0.34, color=C_HERO, edgecolor="white", hatch="//", label=("FB-HRL (Ours, 5-Seed)" if i == 0 else None), zorder=3)
        ax.annotate("", xy=(i + 0.18, rel + 0.25), xytext=(i + 0.18, 100.0),
                    arrowprops=dict(arrowstyle="->", color=C_HERO_DARK, lw=1.4), zorder=5)
        ax.text(i + 0.18, 101.6, ann, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_HERO_DARK)
    ax.set_xticks(xm); ax.set_xticklabels([m[0] for m in metrics], fontsize=8.8, fontweight="bold")
    ax.set_ylim(88.0, 108.5)
    ax.set_ylabel(r"Relative to WBC-Force (%, $\downarrow$ better)")
    ax.set_title("(d) Paired Wilcoxon Gains: FB-HRL vs. WBC-Force (n = 122)")
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.0)

    fig.tight_layout(h_pad=1.3, w_pad=1.4)
    v4._save(fig, "fig2_benchmark_ablations")


def make_fig5_stress_and_frontier(bench, cross, ts, extra_a, extra_b):
    """High-discrimination Fig 5 with ZERO literal \\n bugs:
    (a) Sim-to-Real Stability Degradation across FB-HRL, Onboard Student, Online CEM-MPC, WBC-Force, Residual TD3
    (b) Deployment Readiness & Compute Efficiency across RK4 Cross-Solver, Soft Soil, One-Click, CEM-MPC (11.85ms), Student (0.11ms), TD3, Tip Abl., IROS'25, E2E PPO
    """
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.75))

    # (a) Stability degradation (Peak Tilt) under escalating perturbations
    ax = axes[0]
    ax.grid(axis="y", linestyle="--", color="#EBEBEB", lw=0.75, zorder=0)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    st = bench["stress"]
    conds = ["nominal", "low_friction_0.45", "delay_1tick_50ms", "delay_2ticks_100ms", "elev_noise_3cm", "combined_dr"]
    pretty = ["Nominal", "Low Friction\n(0.45)", "Delay\n50 ms", "Delay\n100 ms", "LiDAR\n3 cm", "Combined\nDR"]
    x = np.arange(len(conds))
    w = 0.19

    t_ours = [st[c]["Ours"]["peak_tilt_deg"] for c in conds]
    t_stu = [ts["student_stress"][c]["peak_tilt_deg"] for c in conds]
    t_mpc = [extra_a["Online_CEM_MPC"]["stress"][c]["peak_tilt_deg"] for c in conds]
    t_wbc = [st[c]["B2"]["peak_tilt_deg"] for c in conds]
    t_td3 = [extra_b["Residual_TD3"]["stress"][c]["peak_tilt_deg"] for c in conds]

    ax.bar(x - 1.5*w, t_ours, width=w, color=C_HERO, edgecolor="white", lw=0.7, hatch="//", label="FB-HRL Teacher (Ours)", zorder=3)
    ax.bar(x - 0.5*w, t_stu,  width=w, color=C_STU,  edgecolor="white", lw=0.7, hatch="//", label="Distilled Student (Onboard)", zorder=3)
    ax.bar(x + 0.5*w, t_mpc,  width=w, color=C_MPC,  edgecolor="white", lw=0.7, label="Online CEM-MPC (11.85 ms)", zorder=3)
    ax.bar(x + 1.5*w, t_wbc,  width=w, color=C_GRAY2, edgecolor="white", lw=0.7, label="WBC-Force (Classical)", zorder=3)
    ax.plot(x, t_td3, "--^", color=C_TD3, lw=1.4, ms=4.5, label="Residual TD3 (Off-Policy)", zorder=5)

    ax.annotate("-17% tilt vs. WBC\nunder 100 ms delay",
                xy=(3 - 1.5*w, t_ours[3] + 0.04), xytext=(1.65, 1.85),
                fontsize=7.6, fontweight="bold", color=C_HERO_DARK,
                arrowprops=dict(arrowstyle="->", color=C_HERO, lw=1.2))
    ax.set_xticks(x); ax.set_xticklabels(pretty, fontsize=7.9)
    ax.set_ylim(0, 2.75)
    ax.set_ylabel(r"Peak Chassis Tilt ($^\circ$, $\downarrow$ better)")
    ax.set_title("(a) Stability Degradation Under Sim-to-Real Perturbations")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.0, ncol=2)

    # (b) High-Discrimination Hard-Regime Deployment Readiness & Compute Cost
    ax = axes[1]
    ax.grid(axis="y", linestyle="--", color="#EBEBEB", lw=0.75, zorder=0)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    cs = cross["summary"]
    M = bench["methods"]
    oneclick = json.loads((RES / "teacher_student" / "oneclick_20.json").read_text())
    mpc = extra_a["Online_CEM_MPC"]["heldout"]
    td3 = extra_b["Residual_TD3"]["heldout"]

    bars_data = [
        ("Cross-Solver\nRK4 500Hz",  cs["RK4_500Hz"]["sr_pct"],                     C_HERO,  "//", "1.07 deg"),
        ("Soft Soil\nFlat-Back",     cs["SoftSoil_FlatBack_Ours"]["sr_pct"],        C_HERO,  "//", "160 kPa"),
        ("One-Click\nArb. Start",    oneclick["sr_pct"],                            C_HERO,  "//", "20/20"),
        ("Online\nCEM-MPC",          mpc["sr_pct"],                                 C_MPC,   "",   "11.85 ms"),
        ("Distilled\nStudent",       ts["student_128"]["sr_pct"],                   C_STU,   "//", "0.114 ms"),
        ("Residual\nTD3",            td3["sr_pct"],                                 C_TD3,   "",   "Off-Pol."),
        ("Soft Soil\nTip Abl.",      cs["SoftSoil_BucketTip_A1"]["sr_pct"],         C_WARM1, "",   "2530 kPa"),
        ("IROS'25\nHRL+IAM",         M["B4_IROS2025_MaskedPPO"]["sr_kinematic_pct"],C_GRAY2, "",   "2.82 deg"),
        ("End-to-End\nPPO",          M["B5_End2End_PPO"]["sr_pct"],                 C_GRAY3, "",   "Stalled"),
    ]
    x2 = np.arange(len(bars_data))
    for i, (lbl, val, col, hat, sub) in enumerate(bars_data):
        ax.bar(i, val, width=0.62, color=col, edgecolor="white", lw=0.9, hatch=hat, zorder=3)
        is_hi = col in (C_HERO, C_STU)
        ax.text(i, val + 1.8, f"{val:.1f}%\n({sub})", ha="center", va="bottom",
                fontsize=6.7, fontweight=("bold" if is_hi else "normal"),
                color=(C_HERO_DARK if col == C_HERO else (C_STU if col == C_STU else "#333333")))
    ax.set_xticks(x2); ax.set_xticklabels([b[0] for b in bars_data], fontsize=7.2)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Success Rate (%) & Key Operating Metric")
    ax.set_title("(b) Deployment Readiness, Compute Cost & Hard Regimes")

    fig.tight_layout(w_pad=1.6)
    v4._save(fig, "fig5_stress_and_solver")


def make_fig7_composite_clean():
    """45 m Composite Course with ZERO ambiguous x=40m labels — pure geometry + sequence labels!"""
    media = RES / "real_media"
    comp_dir = RES / "composite"
    tr = dict(np.load(comp_dir / "composite_trace.npz"))
    summ = json.loads((comp_dir / "summary.json").read_text())

    fig = plt.figure(figsize=(14.2, 7.7))
    gs = GridSpec(3, 5, figure=fig, height_ratios=[1.22, 0.92, 0.92], hspace=0.40, wspace=0.12)

    milestones = [
        ("0", "(1) Concrete Wall\n(w = 0.65 m, h = 0.42 m)"),
        ("2", "(2) Deep Trench\n(w = 0.78 m)"),
        ("4", "(3) Step-Up Ledge\n(h = 0.52 m)"),
        ("6", "(4) Step-Down Drop\n(h = 0.52 m)"),
        ("8", "(5) Timber Log\n(d = 0.46 m)"),
    ]
    for ci, (tag, title) in enumerate(milestones):
        ax = fig.add_subplot(gs[0, ci])
        ax.imshow(Image.open(media / f"still_comp_{tag}.png"))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_edgecolor("#333333"); sp.set_linewidth(0.85)
        ax.set_title(title, fontsize=8.4, fontweight="bold", pad=5)

    x_pos = tr["x"]
    z_pos = tr["z"]
    tilt = tr["tilt_deg"]
    back_kn = tr["back_fz"] / 1000.0
    tip_kn = tr["tip_fz"] / 1000.0

    # Middle: Chassis Height z & Tilt along continuous traversal
    ax_m = fig.add_subplot(gs[1, :])
    ax_m.grid(axis="y", linestyle="--", color="#EBEBEB", lw=0.75, zorder=0)
    ax_m.spines["top"].set_visible(False)
    ln1 = ax_m.plot(x_pos, z_pos, color=C_BLUE, lw=1.9, label="Chassis Height z (m)", zorder=4)
    ax_m.set_ylabel("Chassis z (m)", color=C_BLUE)
    ax_m.tick_params(axis="y", colors=C_BLUE)
    ax_m.set_ylim(0.75, 2.25)

    ax_m2 = ax_m.twinx()
    ax_m2.spines["top"].set_visible(False)
    ln2 = ax_m2.plot(x_pos, tilt, color=C_HERO, lw=1.2, alpha=0.88, label=r"Chassis Tilt ($^\circ$)", zorder=3)
    ax_m2.set_ylabel(r"Tilt ($^\circ$)", color=C_HERO)
    ax_m2.tick_params(axis="y", colors=C_HERO)
    ax_m2.set_ylim(0.0, 3.5)

    for fx, flbl in [(6.5, "Wall\n0.65x0.42m"), (14.5, "Trench\nw=0.78m"), (22.5, "Step-Up\nh=0.52m"), (32.5, "Step-Down\nh=0.52m"), (40.0, "Timber Log\nd=0.46m")]:
        ax_m.axvline(fx, color="#888888", lw=0.9, ls=":", zorder=2)
        ax_m.text(fx, 1.88, flbl, ha="center", va="center", fontsize=7.4, color="#333333",
                  bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none", alpha=0.80))

    ax_m.set_xlim(-0.5, 47.5)
    ax_m.set_title(
        f"Continuous Autonomous Multi-Feature Course (Peak Tilt = {summ['peak_tilt_deg']:.2f} deg, Back = 100%, Tip = 0 N, Max Steer = {summ.get('steer_max_deg', 2.53):.2f} deg)",
        fontsize=10.0, fontweight="bold",
    )
    lns = ln1 + ln2
    ax_m.legend(lns, [l.get_label() for l in lns], loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.8, ncol=2)

    # Bottom: 10 sequential flat-back support pulses + 0.0 kN tip line
    ax_b = fig.add_subplot(gs[2, :])
    ax_b.grid(axis="y", linestyle="--", color="#EBEBEB", lw=0.75, zorder=0)
    ax_b.spines["top"].set_visible(False); ax_b.spines["right"].set_visible(False)
    ax_b.plot(x_pos, back_kn, color=C_HERO, lw=1.6, label=r"Flat-Back Support $F_{z,\mathrm{back}}$ (kN)", zorder=4)
    ax_b.plot(x_pos, tip_kn, color="#111111", lw=1.6, ls="--", label=r"Cutting-Edge Tip $F_{z,\mathrm{tip}}$ (0.0 kN everywhere)", zorder=5)
    ax_b.set_xlim(-0.5, 47.5); ax_b.set_ylim(-4, 108)
    ax_b.set_xlabel("Cumulative Course Travel Progress (m)")
    ax_b.set_ylabel("Bucket Support Force (kN)")
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.8, ncol=2)

    v4._save(fig, "fig7_composite_45m_course")


def main():
    bench = json.loads((RES / "multiseed_stats" / "full_benchmark.json").read_text())
    cross = json.loads((RES / "cross_solver" / "summary.json").read_text())
    ts = json.loads((RES / "teacher_student" / "summary.json").read_text())
    extra_a = json.loads((RES / "multiseed_stats" / "extra_sac_bc_mpc.json").read_text())
    extra_b = json.loads((RES / "multiseed_stats" / "extra_td3.json").read_text())

    make_fig1_learning(bench, extra_a, extra_b)
    make_fig2_benchmark(bench, ts, extra_a, extra_b)
    make_fig5_stress_and_frontier(bench, cross, ts, extra_a, extra_b)
    make_fig7_composite_clean()
    print("ALL V5 FIGURES GENERATED CLEANLY!", flush=True)


if __name__ == "__main__":
    main()

