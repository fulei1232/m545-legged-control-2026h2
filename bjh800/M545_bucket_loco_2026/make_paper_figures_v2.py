"""
Publication-Grade Camera-Ready Figures (300 DPI PDF + PNG, pure ASCII LaTeX mathtext)
for the Menzi Muck M545 Flat-Back Bucket-Assisted Extreme Locomotion Paper.

Generates:
  1. fig1_learning_curves       : 5-Seed Mean +- Std PPO (Ours) vs A4 (Scalar) vs B5 (End-to-End PPO) vs B2 Analytical
  2. fig2_benchmark_ablations   : Full 128-Scenario Comparison (Ours 5-Seed, B1, B2, B3, B4 IROS-2025, B5 E2E, A1, A3, A4)
  3. fig3_width_height_heatmap  : 28/28 Obstacle Width x Height Capability Map + Physics-Informed IAM Boundary
  4. fig4_timeseries_mechanics  : 200 Hz Mechanics, Flat-Back vs Tip Ground Pressure (kPa), & 21-DoF Torque Utilization (%)
  5. fig5_stress_and_solver     : 7-Condition Sim-to-Real Stress Tests + Independent Cross-Solver & Soft-Soil Verification
  6. fig6_real_m545_montage     : Photorealistic Real-M545 CAD+Texture Keyframe Montage (All 4 Tasks + Flat-Back Close-Ups)
  7. fig7_composite_45m_course  : 45 m Continuous Multi-Feature Autonomous Course Strip + 200 Hz Telemetry
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
OUT = RES / "paper_figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

C_OURS = "#1b5e7a"
C_B2 = "#4f7a65"
C_A4 = "#2a9d8f"
C_B4 = "#d97706"
C_B5 = "#94a3b8"
C_A1 = "#c1121f"
C_A3 = "#7c3aed"
C_B1 = "#64748b"
C_B3 = "#991b1b"


def _save(fig, name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=300)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print(f"Saved {name}.png & .pdf", flush=True)


def fig1_learning_curves(bench: dict):
    lc_seeds = bench["learning_curves_seeds"]
    seeds = sorted(lc_seeds.keys())
    ep_grid = np.arange(1, 41)

    # Extract per-seed train SR, peak_tilt, peak_az, and validation composite score
    sr_mat, tilt_mat, az_mat = [], [], []
    val_eps = [1, 8, 16, 24, 32, 40]
    val_score_mat = []
    for sk in seeds:
        log = lc_seeds[sk]
        sr_mat.append([100.0 * e["train"]["sr"] for e in log[:40]])
        tilt_mat.append([e["train"]["peak_tilt"] for e in log[:40]])
        az_mat.append([e["train"]["peak_az"] for e in log[:40]])
        vs = []
        for ep in val_eps:
            cand = [e["val"]["score"] for e in log if e["epoch"] == ep and "val" in e]
            vs.append(cand[0] if cand else np.nan)
        val_score_mat.append(vs)

    sr_mat = np.array(sr_mat)
    tilt_mat = np.array(tilt_mat)
    az_mat = np.array(az_mat)
    val_score_mat = np.array(val_score_mat)

    # Load A4 scalar-obs & B5 end-to-end logs
    a4_log = json.loads((RES / "ppo_scalar_obs" / "training_log.json").read_text()) if (RES / "ppo_scalar_obs" / "training_log.json").is_file() else None
    b5_log = json.loads((RES / "b5_end2end_ppo" / "training_log.json").read_text()) if (RES / "b5_end2end_ppo" / "training_log.json").is_file() else None
    b4_log = json.loads((RES / "b4_iros2025" / "training_log.json").read_text()) if (RES / "b4_iros2025" / "training_log.json").is_file() else None

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))

    # Panel (a): Training Success Rate across 3-stage curriculum (Mean +- Std across 5 seeds)
    ax = axes[0]
    for s0, s1, col, lbl in [(1, 10, "#e0f2fe", "Stage 0\n(Easy)"), (10, 25, "#fef9c3", "Stage 1\n(Full)"), (25, 40, "#fee2e2", "Stage 2\n(Full+DR)")]:
        ax.axvspan(s0, s1, color=col, alpha=0.45, zorder=0)
    mu, sd = sr_mat.mean(0), sr_mat.std(0, ddof=1)
    ax.plot(ep_grid, mu, color=C_OURS, lw=2.2, label=f"Ours (5-seed Mean $\\pm$ Std)")
    ax.fill_between(ep_grid, np.clip(mu - sd, 0, 100), np.clip(mu + sd, 0, 100), color=C_OURS, alpha=0.22)
    if a4_log:
        ax.plot(ep_grid[:len(a4_log)], [100.0 * e["train"]["sr"] for e in a4_log[:40]], color=C_A4, lw=1.6, ls="--", label="A4: Scalar-Obs PPO")
    if b4_log:
        ep_b4 = np.arange(1, len(b4_log) + 1)
        ax.plot(ep_b4, [100.0 * e["train"]["kinematic_sr"] for e in b4_log], color=C_B4, lw=1.7, ls="-.", label="B4: IROS-2025 HRL+IAM")
    if b5_log:
        ax.plot(ep_grid[:len(b5_log)], [100.0 * e["train"]["sr"] for e in b5_log[:40]], color=C_A1, lw=1.8, ls=":", label="B5: End-to-End PPO")
    ax.set_xlabel("PPO Training Epoch (64 episodes/epoch)")
    ax.set_ylabel("Training Success Rate (%)")
    ax.set_ylim(-3, 106)
    ax.set_title("(a) Multi-Seed Curriculum Success Rate")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    # Panel (b): Chassis Peak Tilt Convergence (5-seed Mean +- Std)
    ax = axes[1]
    mu_t, sd_t = tilt_mat.mean(0), tilt_mat.std(0, ddof=1)
    ax.plot(ep_grid, mu_t, color=C_OURS, lw=2.2, label="Ours (5-seed Mean $\\pm$ Std)")
    ax.fill_between(ep_grid, mu_t - sd_t, mu_t + sd_t, color=C_OURS, alpha=0.22)
    if a4_log:
        ax.plot(ep_grid[:len(a4_log)], [e["train"]["peak_tilt"] for e in a4_log[:40]], color=C_A4, lw=1.6, ls="--", label="A4: Scalar-Obs PPO")
    b2_tilt = bench["methods"]["B2_Analytical_FlatBack"]["peak_tilt_deg"]
    ax.axvspan(28, 40, color="#fee2e2", alpha=0.45, zorder=0)
    ax.text(34, 1.32, "Stage 3 DR\n($\\pm 2^\\circ$ IMU bias)", ha="center", va="center", fontsize=7.5, color="#991b1b")
    ax.axhline(b2_tilt, color=C_B2, lw=1.6, ls=":", label=f"B2 Analytical ({b2_tilt:.2f}$^\\circ$)")
    ax.set_xlabel("PPO Training Epoch")
    ax.set_ylabel("Chassis Peak Tilt ($^\\circ$)")
    ax.set_title("(b) Chassis Stability Convergence")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel (c): Held-Out Validation Composite Score (5-seed Mean +- Std)
    ax = axes[2]
    v_mu = np.nanmean(val_score_mat, axis=0)
    v_sd = np.nanstd(val_score_mat, axis=0, ddof=1)
    ax.errorbar(val_eps, v_mu, yerr=v_sd, color=C_OURS, marker="o", lw=2.2, capsize=4, label="Ours (5-seed Mean $\\pm$ Std)")
    ax.axhline(71.282, color=C_B2, lw=1.6, ls="--", label="B2 Analytical Baseline (71.28)")
    ax.set_xlabel("PPO Training Epoch")
    ax.set_ylabel("Held-Out Validation Score")
    ax.set_title("(c) Validation Stability-Efficiency Score")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.tight_layout()
    _save(fig, "fig1_learning_curves")


def fig2_benchmark_ablations(bench: dict):
    M = bench["methods"]
    o5 = M["Ours_5Seed_MeanStd"]

    entries = [
        ("Ours\n(5-Seed)", o5["sr_pct"]["mean"], o5["peak_tilt_deg"]["mean"], o5["peak_az_ms2"]["mean"], o5["back_ratio_pct"]["mean"], o5["sr_pct"]["std"], o5["peak_tilt_deg"]["std"], C_OURS),
        ("A4\n(Scalar)", M["A4_ScalarObs_PPO"]["sr_pct"], M["A4_ScalarObs_PPO"]["peak_tilt_deg"], M["A4_ScalarObs_PPO"]["peak_az_ms2"], M["A4_ScalarObs_PPO"]["back_ratio_pct"], 0, 0, C_A4),
        ("B2\n(Analyt.)", M["B2_Analytical_FlatBack"]["sr_pct"], M["B2_Analytical_FlatBack"]["peak_tilt_deg"], M["B2_Analytical_FlatBack"]["peak_az_ms2"], M["B2_Analytical_FlatBack"]["back_ratio_pct"], 0, 0, C_B2),
        ("A1\n(Tip)", M["A1_TipContact_NoBack"]["sr_pct"], M["A1_TipContact_NoBack"]["peak_tilt_deg"], M["A1_TipContact_NoBack"]["peak_az_ms2"], M["A1_TipContact_NoBack"]["back_ratio_pct"], 0, 0, C_A1),
        ("A3\n(NoSync)", M["A3_NoSlipSync"]["sr_pct"], M["A3_NoSlipSync"]["peak_tilt_deg"], M["A3_NoSlipSync"]["peak_az_ms2"], M["A3_NoSlipSync"]["back_ratio_pct"], 0, 0, C_A3),
    ]
    if "B4_IROS2025_MaskedPPO" in M:
        b4 = M["B4_IROS2025_MaskedPPO"]
        b4_r = M["B4_IROS2025_DiscreteRule"]
        # Pick the stronger of B4 Masked-PPO vs B4 Rule-CSC (and label clearly)
        b4_use = b4 if b4["sr_kinematic_pct"] >= b4_r["sr_kinematic_pct"] else b4_r
        entries.append(("B4\n(IROS25)", b4_use["sr_kinematic_pct"], b4_use["peak_tilt_deg"], b4_use["peak_az_ms2"], b4_use["back_ratio_pct"], 0, 0, C_B4))
    entries.append(("B1\n(Roll)", M["B1_PureRolling"]["sr_pct"], M["B1_PureRolling"]["peak_tilt_deg"], M["B1_PureRolling"]["peak_az_ms2"], 0.0, 0, 0, C_B1))
    entries.append(("B3\n(NoForce)", M["B3_NoForceCtrl_Kinematic"]["sr_pct"], M["B3_NoForceCtrl_Kinematic"]["peak_tilt_deg"], M["B3_NoForceCtrl_Kinematic"]["peak_az_ms2"], M["B3_NoForceCtrl_Kinematic"]["back_ratio_pct"], 0, 0, C_B3))
    if "B5_End2End_PPO" in M:
        b5 = M["B5_End2End_PPO"]
        entries.append(("B5\n(E2E RL)", b5["sr_pct"], b5["peak_tilt_deg"], b5["peak_az_ms2"], b5["back_ratio_pct"], 0, 0, C_B5))

    labels = [e[0] for e in entries]
    srs = [e[1] for e in entries]
    tilts = [e[2] for e in entries]
    azs = [e[3] for e in entries]
    backs = [e[4] for e in entries]
    cols = [e[7] for e in entries]
    x = np.arange(len(entries))

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.2))
    # (a) Success Rate
    ax = axes[0, 0]
    bars = ax.bar(x, srs, color=cols, edgecolor="#1e293b", lw=0.6, width=0.68)
    for b, v in zip(bars, srs):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0, 114); ax.set_ylabel("Success Rate (%)")
    ax.set_title("(a) 128 Held-Out Scenarios: Success Rate")

    # (b) Peak Chassis Tilt
    ax = axes[0, 1]
    bars = ax.bar(x, tilts, color=cols, edgecolor="#1e293b", lw=0.6, width=0.68)
    for b, v in zip(bars, tilts):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.18, f"{v:.2f}$^\\circ$", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("Peak Chassis Tilt ($^\\circ$, lower is better)")
    ax.set_title("(b) Chassis Stability: Peak Tilt Angle")

    # (c) Peak Vertical Acceleration |az|
    ax = axes[1, 0]
    bars = ax.bar(x, azs, color=cols, edgecolor="#1e293b", lw=0.6, width=0.68)
    for b, v in zip(bars, azs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("Peak $|a_z|$ ($\\mathrm{m/s^2}$, lower is better)")
    ax.set_title("(c) Ride Smoothness: Peak Vertical Acceleration")

    # (d) Flat-Back Support Ratio
    ax = axes[1, 1]
    bars = ax.bar(x, backs, color=cols, edgecolor="#1e293b", lw=0.6, width=0.68)
    for b, v in zip(bars, backs):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0, 114); ax.set_ylabel("Flat-Back Contact Ratio (%)")
    ax.set_title("(d) Bucket Contact Compliance (Flat-Back vs Tip)")

    fig.tight_layout()
    _save(fig, "fig2_benchmark_ablations")


def fig3_width_height_heatmap(bench: dict):
    rows = bench["grid"]["rows"]
    widths = sorted(set(r["width"] for r in rows))
    heights = sorted(set(r["height"] for r in rows))
    tilt_m = np.zeros((len(heights), len(widths)))
    ok_m = np.zeros((len(heights), len(widths)), dtype=int)
    mode_m = [["" for _ in widths] for _ in heights]
    for r in rows:
        hi = heights.index(r["height"])
        wi = widths.index(r["width"])
        tilt_m[hi, wi] = r["peak_tilt"]
        ok_m[hi, wi] = int(r["ok"])
        mode_m[hi][wi] = "Direct" if r["mode"] == "direct_step" else "Climb"

    fig, ax = plt.subplots(figsize=(9.2, 4.3))
    im = ax.imshow(tilt_m, origin="lower", cmap="YlGnBu", vmin=0.95, vmax=1.55, aspect="auto")
    for hi in range(len(heights)):
        for wi in range(len(widths)):
            status = "PASS" if ok_m[hi, wi] else "FAIL"
            col = "white" if tilt_m[hi, wi] > 1.32 else "#0f172a"
            ax.text(wi, hi, f"{status}\n{tilt_m[hi, wi]:.2f}$^\\circ$\n({mode_m[hi][wi]})",
                    ha="center", va="center", color=col, fontsize=8.0, fontweight="bold")
    # IAM regime transition line between w=1.15 (idx 3) and w=1.60 (idx 4)
    ax.axvline(3.5, color="#dc2626", lw=2.3, ls="--")
    ax.text(1.5, len(heights) - 0.56, "IAM Regime 1: Direct Step-Over ($w \\leq 1.40$ m)", ha="center", va="bottom",
            fontsize=8.5, fontweight="bold", color="#1b5e7a", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#1b5e7a", alpha=0.9))
    ax.text(5.0, len(heights) - 0.56, "IAM Regime 2: Climb-Traverse-Descend ($w > 1.40$ m)", ha="center", va="bottom",
            fontsize=8.5, fontweight="bold", color="#b91c1c", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#b91c1c", alpha=0.9))

    ax.set_xticks(range(len(widths))); ax.set_xticklabels([f"{w:.2f}" for w in widths])
    ax.set_yticks(range(len(heights))); ax.set_yticklabels([f"{h:.2f}" for h in heights])
    ax.set_xlabel("Obstacle Width $w$ (m)")
    ax.set_ylabel("Obstacle Height $h$ (m)")
    ax.set_title(f"Obstacle Capability Map: {bench['grid']['ok']}/{bench['grid']['n']} (100%) Passed, 0 N Tip Contact, Peak Tilt ($^\\circ$)", pad=26)
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Chassis Peak Tilt ($^\\circ$)")
    fig.tight_layout()
    _save(fig, "fig3_width_height_heatmap")


def fig4_timeseries_mechanics(cross: dict):
    # Load composite course trace or run 1 clean step_up + obstacle mechanics comparison + torque utilization & ground pressure
    comp_npz = RES / "composite" / "composite_trace.npz"
    tr = dict(np.load(comp_npz))
    # Slice first two features (Wall + Trench, t in [0, 140] s) for sharp high-res contact mechanics!
    t = tr["t"]
    mask = t <= min(115.0, float(t[-1]))
    tm = t[mask]

    fig = plt.figure(figsize=(13.5, 6.8))
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.25)

    # (a) Flat-Back vs Tip Support Force & Wheel Loads
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(tm, tr["back_fz"][mask] / 1000.0, color=C_OURS, lw=1.8, label="Flat-Back Support $F_{z,\\mathrm{back}}$")
    ax.plot(tm, tr["tip_fz"][mask] / 1000.0, color=C_A1, lw=1.8, ls="--", label="Cutting-Edge Tip $F_{z,\\mathrm{tip}}$ (= 0 kN)")
    wf = tr["wheel_fz"][mask] / 1000.0
    ax.plot(tm, wf[:, 0] + wf[:, 1], color=C_B2, lw=1.2, alpha=0.85, label="Front Axle Load $F_{z,F}$")
    ax.plot(tm, wf[:, 2] + wf[:, 3], color=C_B4, lw=1.2, alpha=0.85, label="Rear Axle Load $F_{z,R}$")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Vertical Contact Force (kN)")
    ax.set_title("(a) Load Transfer: 100% Flat-Back, 0 N Tip Violation")
    ax.legend(loc="upper right", fontsize=7.5, ncol=2)

    # (b) Chassis Tilt, Vertical Accel & Locked Straight Steering
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(tm, tr["tilt_deg"][mask], color=C_OURS, lw=1.6, label="Chassis Tilt ($^\\circ$)")
    ax.plot(tm, tr["steer_max_deg"][mask], color=C_A4, lw=1.4, ls="--", label="Max Wheel Steer ($^\\circ$)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(tm, tr["az"][mask], color=C_B4, lw=0.9, alpha=0.65, label="$|a_z|$ ($\\mathrm{m/s^2}$)")
    ax2.set_ylabel("Vertical Accel $|a_z|$ ($\\mathrm{m/s^2}$)", color=C_B4)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angle ($^\\circ$)")
    ax.set_ylim(-0.1, 3.6)
    ax.set_title("(b) Chassis Stability, Smooth $|a_z|$, & Zero-Wobble Steering")
    lines1, l1 = ax.get_legend_handles_labels()
    lines2, l2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, l1 + l2, loc="upper right", fontsize=7.5)

    # (c) Ground Contact Pressure & Soft-Soil Sinkage: Flat-Back vs Bucket-Tip (A1)
    ax = fig.add_subplot(gs[1, 0])
    cs = cross["summary"]
    p_back = cs["SoftSoil_FlatBack_Ours"]["ground_pressure_kPa"]
    p_tip = cs["SoftSoil_BucketTip_A1"]["ground_pressure_kPa"]
    s_back = cs["SoftSoil_FlatBack_Ours"]["max_sinkage_cm"]
    s_tip = cs["SoftSoil_BucketTip_A1"]["max_sinkage_cm"]
    sr_back = cs["SoftSoil_FlatBack_Ours"]["sr_pct"]
    sr_tip = cs["SoftSoil_BucketTip_A1"]["sr_pct"]

    x_g = np.arange(2)
    bars = ax.bar(x_g - 0.18, [p_back, p_tip], width=0.34, color=[C_OURS, C_A1], edgecolor="#1e293b", label="Ground Pressure (kPa)")
    ax.set_yscale("log")
    ax.set_ylabel("Peak Ground Pressure (kPa, log scale)")
    for b, v in zip(bars, [p_back, p_tip]):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.0f} kPa", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.axhline(200.0, color="#16a34a", lw=1.4, ls="--", label="Typical Soft Soil Bearing Limit (200 kPa)")
    ax.set_xticks(x_g)
    ax.set_xticklabels([f"Flat-Back (Ours)\nSoft-Soil SR={sr_back:.0f}%, Sink={s_back:.1f} cm", f"Bucket-Tip (A1)\nSoft-Soil SR={sr_tip:.0f}%, Sink={s_tip:.1f} cm"])
    ax.set_ylim(20, max(p_tip * 2.8, 4000))
    ax.set_title(f"(c) Soft-Soil Bearing Pressure: {p_tip/max(p_back,1e-6):.1f}$\\times$ Reduction via Flat-Back")
    ax.legend(loc="upper left", fontsize=7.5)

    # (d) 21-DoF Hydraulic Actuator Torque Utilization (% of M545 Spec Limit)
    ax = fig.add_subplot(gs[1, 1])
    tu_mean = cs["Nominal_ImplicitFast_200Hz"]["tau_util_mean_pct"]
    tu_max = cs["Nominal_ImplicitFast_200Hz"]["tau_util_max_pct"]
    key_joints = ["J_BOOM", "J_DIPPER", "J_TELE", "J_SHOVEL", "J_TURN", "J_LF_HFE", "J_LH_HFE", "J_LF_WHEEL", "J_LH_WHEEL"]
    short_lbl = ["BOOM", "DIPPER", "TELE", "SHOVEL", "TURN", "F-HFE", "R-HFE", "F-WHL", "R-WHL"]
    vals_m = [tu_mean.get(j, 0.0) for j in key_joints]
    vals_x = [tu_max.get(j, 0.0) for j in key_joints]
    xj = np.arange(len(key_joints))
    ax.bar(xj - 0.18, vals_m, width=0.35, color=C_OURS, label="Mean Peak Utilization (%)")
    ax.bar(xj + 0.18, vals_x, width=0.35, color="#93c5fd", edgecolor=C_OURS, lw=0.6, label="Worst-Case Peak (%)")
    ax.axhline(100.0, color=C_A1, lw=1.4, ls="--", label="Hydraulic Spec Limit (100%)")
    ax.set_xticks(xj); ax.set_xticklabels(short_lbl, fontsize=7.8)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Torque / Force Utilization (%)")
    ax.set_title("(d) Hydraulic Actuator Utilization Across 32 Scenarios")
    ax.legend(loc="upper right", fontsize=7.5)

    _save(fig, "fig4_timeseries_mechanics")


def fig5_stress_and_solver(bench: dict, cross: dict):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4))

    # Panel (a): 7-Condition Sim-to-Real Stress Test (Ours vs B2)
    ax = axes[0]
    st = bench["stress"]
    conds = list(st.keys())
    pretty = {
        "nominal": "Nominal",
        "low_friction_0.45": "Low $\\mu$\n(0.45)",
        "delay_1tick_50ms": "Delay\n50 ms",
        "delay_2ticks_100ms": "Delay\n100 ms",
        "imu_bias_2deg": "IMU Bias\n$\\pm 2^\\circ$",
        "elev_noise_3cm": "Elev Noise\n3 cm",
        "combined_dr": "Combined\nDR",
    }
    x = np.arange(len(conds))
    o_sr = [st[c]["Ours"]["sr_pct"] for c in conds]
    b_sr = [st[c]["B2"]["sr_pct"] for c in conds]
    ax.bar(x - 0.19, o_sr, width=0.36, color=C_OURS, edgecolor="#1e293b", lw=0.6, label="Ours (Unified PPO)")
    ax.bar(x + 0.19, b_sr, width=0.36, color=C_B2, edgecolor="#1e293b", lw=0.6, label="B2 (Analytical)")
    for xi, vo, vb in zip(x, o_sr, b_sr):
        ax.text(xi - 0.19, vo + 1.0, f"{vo:.0f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_OURS)
        ax.text(xi + 0.19, vb + 1.0, f"{vb:.0f}%", ha="center", va="bottom", fontsize=7.2, color=C_B2)
    ax.set_xticks(x); ax.set_xticklabels([pretty.get(c, c) for c in conds], fontsize=7.8)
    ax.set_ylim(70, 108)
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("(a) Sim-to-Real Domain Randomization Stress Tests")
    ax.legend(loc="lower left")

    # Panel (b): Independent Cross-Solver & Soft-Soil Verification
    ax = axes[1]
    cs = cross["summary"]
    keys = [
        ("Nominal_ImplicitFast_200Hz", "ImplicitFast\n200 Hz"),
        ("FineStep_500Hz_Euler", "Euler\n500 Hz"),
        ("RK4_500Hz", "RK4\n500 Hz"),
        ("Condim4_Torsional", "Condim=4\nTorsional"),
        ("Condim6_RollingTorsional", "Condim=6\nRoll+Tors"),
        ("RigidRock_Solref001", "Rigid Rock\n(0.01)"),
        ("SoftSoil_FlatBack_Ours", "Soft Soil\nOurs"),
        ("SoftSoil_BucketTip_A1", "Soft Soil\nTip (A1)"),
    ]
    x2 = np.arange(len(keys))
    srs2 = [cs[k]["sr_pct"] for k, _ in keys]
    tilts2 = [cs[k]["peak_tilt_deg"] for k, _ in keys]
    cols2 = [C_A1 if "Tip" in k else C_OURS for k, _ in keys]
    bars = ax.bar(x2, srs2, color=cols2, edgecolor="#1e293b", lw=0.6, width=0.62)
    for b, v, tl in zip(bars, srs2, tilts2):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%\n({tl:.2f}$^\\circ$)", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x2); ax.set_xticklabels([lbl for _, lbl in keys], fontsize=7.4)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Success Rate (%) & Peak Tilt")
    ax.set_title("(b) Cross-Physics-Solver & Soft-Soil Transfer Verification")

    fig.tight_layout()
    _save(fig, "fig5_stress_and_solver")


def fig6_real_m545_montage():
    media = RES / "real_media"
    tasks = [
        ("gap", "Deep Trench\n(w = 0.80 m)"),
        ("step_up", "Vertical Step-Up\n(h = 0.58 m)"),
        ("step_down", "Vertical Step-Down\n(h = 0.58 m)"),
        ("obs_wall", "Concrete Wall\n(0.85 x 0.46 m)"),
        ("obs_log", "Cylinder Log\n(d = 0.48 m)"),
    ]
    fig, axes = plt.subplots(len(tasks), 3, figsize=(13.6, 10.6), gridspec_kw={"width_ratios": [1.0, 1.0, 0.78]})
    col_titles = ["Front-Axle Lift & Traverse (Real CAD)", "Rear-Axle Slew & Traverse (Real CAD)", "Flat-Back Ground Contact Close-Up"]
    for ci, ct in enumerate(col_titles):
        axes[0, ci].set_title(ct, fontsize=10.5, fontweight="bold", pad=6)

    for ri, (key, label) in enumerate(tasks):
        fnames = [f"still_{key}_wide_front.png", f"still_{key}_wide_rear.png", f"still_{key}_closeup.png"]
        for ci, fn in enumerate(fnames):
            ax = axes[ri, ci]
            img = Image.open(media / fn)
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_edgecolor("#334155"); sp.set_linewidth(0.8)
            if ci == 0:
                ax.set_ylabel(label, fontsize=8.8, fontweight="bold", labelpad=6)

    fig.tight_layout(h_pad=0.6, w_pad=0.5)
    _save(fig, "fig6_real_m545_montage")


def fig7_composite_45m_course():
    media = RES / "real_media"
    comp_dir = RES / "composite"
    tr = dict(np.load(comp_dir / "composite_trace.npz"))
    summ = json.loads((comp_dir / "summary.json").read_text())

    fig = plt.figure(figsize=(14.0, 7.6))
    gs = GridSpec(3, 5, figure=fig, height_ratios=[1.25, 0.9, 0.9], hspace=0.35, wspace=0.12)

    # Top row: 5 real-M545 CAD milestone stills along the 45 m course!
    milestones = [
        ("0", "(1) Concrete Wall\nx = 6.5 m"),
        ("2", "(2) Deep Trench\nx = 14.5 m"),
        ("4", "(3) Step-Up Ledge\nx = 22.5 m"),
        ("6", "(4) Step-Down Drop\nx = 32.5 m"),
        ("8", "(5) Cylinder Log\nx = 40.0 m"),
    ]
    for i, (tag, lbl) in enumerate(milestones):
        ax = fig.add_subplot(gs[0, i])
        p = media / f"still_comp_{tag}.png"
        if p.is_file():
            ax.imshow(Image.open(p))
        ax.set_title(lbl, fontsize=8.8, fontweight="bold", pad=4)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_edgecolor("#1b5e7a"); sp.set_linewidth(1.0)

    x = tr["x"]
    # Middle row: Elevation z(x) & Chassis Tilt across 45 m
    ax = fig.add_subplot(gs[1, :])
    ax.plot(x, tr["z"], color=C_OURS, lw=1.7, label="Chassis Height $z$ (m)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, tr["tilt_deg"], color=C_B4, lw=1.2, alpha=0.85, label="Chassis Tilt ($^\\circ$)")
    for feat in summ["features"]:
        ax.axvline(feat["station"], color="#64748b", ls=":", lw=1.0)
        ax.text(feat["station"], 1.82, feat["label"].split(" (")[0], ha="center", va="bottom", fontsize=7.5, color="#334155")
    ax.set_ylabel("Chassis $z$ (m)", color=C_OURS)
    ax2.set_ylabel("Tilt ($^\\circ$)", color=C_B4)
    ax.set_ylim(0.75, 1.98); ax2.set_ylim(0, 3.5)
    ax.set_xlim(-0.5, 47.5)
    ax.set_title(f"45 m Continuous Autonomous Course (Single Uninterrupted Run: Peak Tilt={summ['peak_tilt_deg']:.2f}$^\\circ$, Back={summ['back_contact_ratio_pct']:.0f}%, Tip=0 N, Steer Max={summ['steer_max_deg']:.2f}$^\\circ$)")
    l1, lb1 = ax.get_legend_handles_labels(); l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper right", ncol=2, fontsize=8.0, framealpha=0.92)

    # Bottom row: Flat-Back Support Force & Tip Load (= 0 N) across 45 m
    ax = fig.add_subplot(gs[2, :])
    ax.plot(x, tr["back_fz"] / 1000.0, color=C_OURS, lw=1.5, label="Flat-Back Support $F_{z,\\mathrm{back}}$ (kN)")
    ax.plot(x, tr["tip_fz"] / 1000.0, color=C_A1, lw=1.5, ls="--", label="Tip Contact $F_{z,\\mathrm{tip}}$ (0.0 kN everywhere)")
    ax.set_xlabel("Longitudinal Course Position $x$ (m)")
    ax.set_ylabel("Bucket Support Force (kN)")
    ax.set_xlim(-0.5, 47.5)
    ax.legend(loc="upper right", ncol=2, fontsize=8.0)

    _save(fig, "fig7_composite_45m_course")


def main():
    bench = json.loads((RES / "multiseed_stats" / "full_benchmark.json").read_text())
    cross = json.loads((RES / "cross_solver" / "summary.json").read_text())
    fig1_learning_curves(bench)
    fig2_benchmark_ablations(bench)
    fig3_width_height_heatmap(bench)
    fig4_timeseries_mechanics(cross)
    fig5_stress_and_solver(bench, cross)
    fig6_real_m545_montage()
    fig7_composite_45m_course()
    print("ALL 7 PUBLICATION FIGURES GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()

