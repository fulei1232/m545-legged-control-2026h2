"""
Top-Venue Algorithmic Principle & Architecture Diagram (Fig. 1, EgoMME-pi0.5 publication style).

Visual Architecture Layout (16:9.6 high-DPI vector+CAD hybrid):
  - Top Runtime Banner:   ONBOARD-SENSOR RUNTIME  |  Zero Simulator Ground-Truth Oracle at Deployment
  - Left Column (a):      Terrain Perception, Feasibility IAM Operator & Basin Expansion (Phase -1)
                          (embeds real M545 CAD perception still + 21-pt LiDAR elevation profile)
  - Center Hero Core:     FB-HRL Multi-Rate Hierarchical Control Core
                          * Online Onboard Inputs (IMU + Encoders + 6x Cylinder Pressure + 4-Frame LiDAR)
                          * Left Engine:  5 Hz Asymmetric Teacher -> Onboard Student Distillation (DAgger)
                          * Right Engine: 200 Hz Whole-Body Flat-Back Force Manifold (IK + Jacobian + Hold)
                          * Bottom Strip: Real M545 CAD Ghosted Motion-Overlay Execution Sequence!
  - Right Column (b):     Planar-Contact Wrench Manifold & Multi-Rate Stability Theory (orange-dashed panel)
                          (Surface-Normal Manifold, 4-Joint Jacobian Allocation, Multi-Rate Lyapunov Coupling,
                           Runtime Safety & One-Click Basin Recovery)
  - Bottom Referee Bar:   Referee-only evaluation · post-episode | MuJoCo physics ground truth
                          (strict success · tip veto <500 N · 160 kPa bearing · 21-DoF limits) | Never accessed by Student

Outputs:
  results/paper_figures/fig1_architecture.{png,pdf}
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

ROOT = Path(__file__).resolve().parent
MEDIA_DIR = ROOT / "results" / "real_media"
FIG_DIR = ROOT / "results" / "paper_figures"


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec="#2C3E50", lw=1.1, ls="-", r=0.012, alpha=1.0, zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def arrow(ax, x1, y1, x2, y2, color="#2C3E50", lw=1.4, ls="-", rad=0.0, zorder=8):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.4",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(a)


def embed_img(ax, img_path: Path, x, y, w, h, crop=None, border_color="#34495E", lw=1.0, zorder=5):
    im = Image.open(img_path).convert("RGB")
    if crop is not None:
        W, H = im.size
        im = im.crop((int(crop[0]*W), int(crop[1]*H), int(crop[2]*W), int(crop[3]*H)))
    arr = np.asarray(im)
    ax.imshow(arr, extent=[x, x + w, y, y + h], aspect="auto", zorder=zorder)
    rect = patches.Rectangle((x, y), w, h, fill=False, edgecolor=border_color, linewidth=lw, zorder=zorder + 1)
    ax.add_patch(rect)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "stix",
    })

    fig = plt.figure(figsize=(16.5, 9.8), dpi=240)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # ================= TOP RUNTIME HEADER BAR =================
    rbox(ax, 0.008, 0.946, 0.984, 0.044, fc="#F4F7FA", ec="#C8D4E0", lw=1.0, r=0.006, zorder=1)
    ax.text(0.020, 0.968, "ONBOARD-SENSOR RUNTIME   ·   FB-HRL HIERARCHICAL ARCHITECTURE",
            fontsize=11.5, fontweight="bold", color="#111A24", va="center", ha="left")
    ax.text(0.980, 0.968, "Zero Simulator Ground-Truth Force Oracle at Deployment  |  1.67 ms Planning · 0.114 ms Onboard Inference",
            fontsize=9.3, fontweight="bold", color="#1E6B7B", va="center", ha="right")

    # ================= BOTTOM REFEREE EVALUATION BAR =================
    rbox(ax, 0.008, 0.010, 0.984, 0.046, fc="#F2F4F7", ec="#B8C4D0", lw=1.0, r=0.006, zorder=1)
    ax.text(0.020, 0.033, "[Referee-Only Post-Episode Audit]",
            fontsize=9.2, fontweight="bold", color="#1C2833", va="center", ha="left")
    ax.text(0.245, 0.033, "MuJoCo physics ground truth  →  strict task success · cutting-edge tip veto (<500 N) · soil bearing (160 kPa) · 21-DoF hydraulic limits",
            fontsize=8.6, color="#2C3E50", va="center", ha="left")
    ax.text(0.980, 0.033, "Never accessed by Onboard Student",
            fontsize=8.8, style="italic", fontweight="bold", color="#922B21", va="center", ha="right")

    # ================= LEFT COLUMN (a): PERCEPTION & IAM =================
    rbox(ax, 0.012, 0.072, 0.228, 0.858, fc="#F7FBFE", ec="#2E86C1", lw=1.4, r=0.012, zorder=1)
    ax.text(0.024, 0.916, "a  Terrain Perception & IAM",
            fontsize=11.0, fontweight="bold", color="#154360", va="center", ha="left",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#F7FBFE", edgecolor="none"), zorder=4)

    # Box a1: Real M545 Terrain Observation Thumbnail
    rbox(ax, 0.022, 0.720, 0.208, 0.174, fc="#FFFFFF", ec="#85C1E9", lw=1.0, r=0.008, zorder=2)
    ax.text(0.126, 0.880, "Onboard LiDAR & Terrain Scan", fontsize=8.8, fontweight="bold", color="#1B4F72", ha="center", va="center", zorder=4)
    p_wall = MEDIA_DIR / "still_ms_wall_tall.png"
    if p_wall.is_file():
        embed_img(ax, p_wall, 0.030, 0.730, 0.192, 0.136, crop=(0.12, 0.12, 0.88, 0.88), border_color="#5DADE2", lw=0.9)

    # Box a2: 21-Point Longitudinal Elevation Profile (mini real plot!)
    rbox(ax, 0.022, 0.548, 0.208, 0.150, fc="#FFFFFF", ec="#85C1E9", lw=1.0, r=0.008, zorder=2)
    ax.text(0.126, 0.684, "21-Pt Elevation Profile  z(Δx)", fontsize=8.6, fontweight="bold", color="#1B4F72", ha="center", va="center", zorder=4)
    ax_lid = fig.add_axes([0.042, 0.586, 0.172, 0.080], zorder=6)
    xs = np.linspace(-4, 6, 21)
    zs = np.where((xs >= 0.8) & (xs <= 2.2), 0.55, 0.0) + np.random.default_rng(7).normal(0, 0.015, 21)
    ax_lid.fill_between(xs, 0, np.maximum(zs, 0), color="#AED6F1", alpha=0.65)
    ax_lid.plot(xs, zs, "-o", color="#1F618D", lw=1.4, ms=2.6)
    ax_lid.set_xlim(-4.2, 6.2); ax_lid.set_ylim(-0.08, 0.72)
    ax_lid.set_xticks([-4, 0, 6]); ax_lid.set_yticks([0, 0.6])
    ax_lid.tick_params(labelsize=6.8, length=2, pad=1)
    ax_lid.spines["top"].set_visible(False); ax_lid.spines["right"].set_visible(False)
    ax_lid.set_xlabel("")
    ax_lid.set_ylabel("z (m)", fontsize=6.8, labelpad=1)
    ax.text(0.126, 0.558, "Δx ∈ [-4,+6] m · (w, h, Δz_bank) ± 2 cm", fontsize=7.4, color="#34495E", ha="center", va="center", zorder=4)

    # Box a3: Physics-Informed IAM Feasibility Gate
    rbox(ax, 0.022, 0.352, 0.208, 0.172, fc="#EBF5FB", ec="#2874A6", lw=1.1, r=0.008, zorder=2)
    ax.text(0.126, 0.506, "Physics-Informed IAM Gate", fontsize=8.9, fontweight="bold", color="#154360", ha="center", va="center", zorder=4)
    ax.text(0.126, 0.474, r"$\mathbf{m}(w,h,\Delta z_{\mathrm{bank}})\in\{0,1\}^6$", fontsize=9.2, color="#1A5276", ha="center", va="center", zorder=4)
    iam_lines = [
        "• w ≤ 1.40 m  →  2-Ev Direct Step",
        "• 1.40 < w ≤ 3.5 m  →  4-Ev Climb-Over",
        "• Step-Up / Down  →  2-Ev Ledge Mode",
        "• OOD Chasm/Cliff  →  Safe Stop Veto",
    ]
    for i, ln in enumerate(iam_lines):
        ax.text(0.030, 0.440 - i * 0.024, ln, fontsize=7.5, color="#1F2D3D", ha="left", va="center", zorder=4)

    # Box a4: Analytical Event-Graph & One-Click Pre-Staging (Phase -1)
    rbox(ax, 0.022, 0.088, 0.208, 0.240, fc="#FEF9E7", ec="#D68910", lw=1.1, r=0.008, zorder=2)
    ax.text(0.126, 0.310, "One-Click Basin Expansion", fontsize=8.8, fontweight="bold", color="#7E5109", ha="center", va="center", zorder=4)
    ax.text(0.126, 0.285, "& Event-Graph Compiler", fontsize=8.8, fontweight="bold", color="#7E5109", ha="center", va="center", zorder=4)
    p1_lines = [
        "1. Phase -1 Auto-Staging (20/20):",
        "   Raise boom clear → fold ARM0",
        "   Reverse Ackermann if close/yawed",
        "2. Analytical Event Graph:",
        "   Stop pts, bucket (x_b, z_b),",
        "   Adaptive clearance z_clr = h+0.11m",
        "3. One-Shot Planning: 1.67 ms",
        "   (280× lower compute vs CEM-MPC)",
    ]
    for i, ln in enumerate(p1_lines):
        fw = "bold" if ln.startswith(("1.", "2.", "3.")) else "normal"
        col = "#7E5109" if fw == "bold" else "#2C3E50"
        ax.text(0.030, 0.256 - i * 0.022, ln, fontsize=7.3, fontweight=fw, color=col, ha="left", va="center", zorder=4)

    arrow(ax, 0.126, 0.720, 0.126, 0.700, color="#2874A6", lw=1.3)
    arrow(ax, 0.126, 0.548, 0.126, 0.526, color="#2874A6", lw=1.3)
    arrow(ax, 0.126, 0.352, 0.126, 0.330, color="#B7950B", lw=1.3)

    # ================= CENTER HERO MODULE: FB-HRL CORE =================
    # Top Online Onboard Inputs Bar
    rbox(ax, 0.254, 0.818, 0.474, 0.112, fc="#FFFFFF", ec="#2E86C1", lw=1.2, r=0.010, zorder=2)
    ax.text(0.268, 0.916, "Online Onboard Inputs (Strict Real-M545 Sensor Suite)",
            fontsize=9.2, fontweight="bold", color="#154360", va="center", ha="left",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFFFFF", edgecolor="none"), zorder=4)

    in_boxes = [
        (0.264, "IMU & Joint Encoders", "Pitch, roll, vx, vz\n4x HFE, 5x Arm q, q̇", "#EBF5FB", "#2E86C1"),
        (0.418, "Hydraulic Pressures", "6x Cylinder force proxies\n(+3% sensor noise)", "#FEF5E7", "#D68910"),
        (0.572, "4-Frame LiDAR History", "H=4 × 38D = 152D\nNo contact-force oracle", "#E8F8F5", "#1E6B7B"),
    ]
    for bx, bt, bsub, bfc, bec in in_boxes:
        rbox(ax, bx, 0.830, 0.146, 0.072, fc=bfc, ec=bec, lw=0.95, r=0.007, zorder=3)
        ax.text(bx + 0.073, 0.884, bt, fontsize=7.9, fontweight="bold", color="#1B2631", ha="center", va="center", zorder=4)
        ax.text(bx + 0.073, 0.852, bsub, fontsize=7.1, color="#2C3E50", ha="center", va="center", zorder=4)

    # Main FB-HRL Dual-Engine Core Container
    rbox(ax, 0.254, 0.432, 0.474, 0.362, fc="#F8FAFC", ec="#1C2833", lw=1.6, r=0.014, zorder=2)
    ax.text(0.491, 0.774, "FB-HRL  Multi-Rate Hierarchical Control Core",
            fontsize=11.6, fontweight="bold", color="#922B21", ha="center", va="center", zorder=5)

    # Left Sub-Engine: 5 Hz Asymmetric Teacher -> Onboard Student Residual Policy
    rbox(ax, 0.266, 0.514, 0.218, 0.240, fc="#FEF9E7", ec="#C0392B", lw=1.2, ls="--", r=0.010, zorder=3)
    ax.text(0.375, 0.738, "5 Hz Residual RL & Distillation", fontsize=8.9, fontweight="bold", color="#922B21", ha="center", va="center", zorder=4)

    rbox(ax, 0.276, 0.664, 0.198, 0.056, fc="#FDEDEC", ec="#C0392B", lw=0.9, r=0.006, zorder=4)
    ax.text(0.375, 0.702, "Privileged Teacher π_T (Training)", fontsize=7.7, fontweight="bold", color="#78281F", ha="center", va="center", zorder=5)
    ax.text(0.375, 0.680, "5-Seed Clipped PPO · 45D priv · 0.024 ms", fontsize=6.9, color="#4A235A", ha="center", va="center", zorder=5)

    rbox(ax, 0.276, 0.580, 0.198, 0.056, fc="#E8F8F5", ec="#1E6B7B", lw=1.0, r=0.006, zorder=4)
    ax.text(0.375, 0.618, "Onboard Student π_S (Deployable)", fontsize=7.7, fontweight="bold", color="#114B5F", ha="center", va="center", zorder=5)
    ax.text(0.375, 0.596, "152D→128→128→6D · 0.114 ms CPU", fontsize=6.9, color="#1B4F72", ha="center", va="center", zorder=5)

    arrow(ax, 0.375, 0.664, 0.375, 0.638, color="#C0392B", lw=1.3)
    ax.text(0.422, 0.651, "DAgger\n(β: 1→0)", fontsize=6.7, fontweight="bold", color="#922B21", ha="center", va="center", zorder=5)

    rbox(ax, 0.276, 0.524, 0.198, 0.044, fc="#FFFFFF", ec="#B7950B", lw=0.9, r=0.006, zorder=4)
    ax.text(0.375, 0.546, r"$\Delta\mathbf{a}_t = [\Delta F_z, \Delta F_x, \Delta v, \Delta z_{\mathrm{clr}}, \Delta z_b, \Delta\dot{z}]$",
            fontsize=7.3, color="#1F2D3D", ha="center", va="center", zorder=5)

    # Right Sub-Engine: 200 Hz Whole-Body Flat-Back Force Manifold
    rbox(ax, 0.498, 0.514, 0.218, 0.240, fc="#EBF5FB", ec="#1F618D", lw=1.2, ls="--", r=0.010, zorder=3)
    ax.text(0.607, 0.738, "200 Hz Whole-Body Force Manifold", fontsize=8.9, fontweight="bold", color="#154360", ha="center", va="center", zorder=4)

    wb_boxes = [
        (0.672, "3-DoF Normal-Aligned Flat-Back IK", "Gauss-Newton (50/50 conv, <3°, <3 cm)"),
        (0.602, "4-Joint Jacobian Wrench Allocation", r"$\boldsymbol{\tau}_4=\mathbf{g}_4+\mathbf{J}_{xz}^\top\mathbf{f}_d+\mathbf{J}_\theta^\top\tau_{\theta,d}$"),
        (0.528, "Hydraulic Hold & C² S-Curve Servo", "Lift-Hold Lock (38×) · 200 Hz Interp (15.4×)"),
    ]
    for by, bt, bsub in wb_boxes:
        rbox(ax, 0.508, by, 0.198, 0.056, fc="#FFFFFF", ec="#2E86C1", lw=0.9, r=0.006, zorder=4)
        ax.text(0.607, by + 0.039, bt, fontsize=7.5, fontweight="bold", color="#154360", ha="center", va="center", zorder=5)
        ax.text(0.607, by + 0.016, bsub, fontsize=7.0, color="#2C3E50", ha="center", va="center", zorder=5)

    # Arrow connecting 5 Hz Residual -> 200 Hz Force Manifold
    arrow(ax, 0.474, 0.546, 0.506, 0.625, color="#C0392B", lw=1.6, rad=-0.14)
    # Bottom Fusion Bar inside Core
    rbox(ax, 0.266, 0.444, 0.450, 0.056, fc="#FDFEFE", ec="#2C3E50", lw=1.0, r=0.007, zorder=4)
    ax.text(0.491, 0.482, "21-DoF Synchronized Hydraulic Output  (Wheel-Arm Slip Sync + Locked-Straight Steer + Chassis Pitch-Roll Leveling)",
            fontsize=7.6, fontweight="bold", color="#1C2833", ha="center", va="center", zorder=5)
    ax.text(0.491, 0.458, "Authentic M545 Valve Bounds:  Boom ≤0.28 · Dipper ≤0.34 · Tele ≤0.28 m/s · Shovel ≤0.50 rad/s  |  All 21 Actuators ≤ 70% Rated Limit",
            fontsize=7.1, color="#566573", ha="center", va="center", zorder=5)

    arrow(ax, 0.491, 0.818, 0.491, 0.796, color="#1F618D", lw=1.5)
    arrow(ax, 0.240, 0.240, 0.266, 0.470, color="#D68910", lw=1.5, rad=0.12)
    arrow(ax, 0.240, 0.440, 0.266, 0.605, color="#2874A6", lw=1.4)

    # Bottom Center Panel: Real M545 CAD Ghosted Motion Execution Sequence!
    rbox(ax, 0.254, 0.072, 0.474, 0.340, fc="#FFFFFF", ec="#2C3E50", lw=1.3, r=0.012, zorder=2)
    ax.text(0.268, 0.396, "Closed-Loop Execution: Real M545 CAD Ghosted Motion-Overlay Sequence",
            fontsize=9.2, fontweight="bold", color="#1C2833", va="center", ha="left", zorder=4)
    ax.text(0.716, 0.396, "0.98° Tilt · 0 N Tip",
            fontsize=8.2, fontweight="bold", color="#C0392B", va="center", ha="right", zorder=4)

    p_ghost = MEDIA_DIR / "ghosted_m545_clean.png"
    if p_ghost.is_file():
        embed_img(ax, p_ghost, 0.264, 0.118, 0.454, 0.260, crop=(0.06, 0.09, 0.94, 0.91), border_color="#7F8C8D", lw=0.9)

    # Phase pipeline chips directly under ghosted render
    phases = [
        ("Phase -1", "Auto-Stage", "#D68910"),
        ("Phase 1-2", "Flat Preload", "#C0392B"),
        ("Phase 3", "Adaptive Lift", "#1E6B7B"),
        ("Phase 4", "Slip-Sync Cross", "#1F618D"),
        ("Phase 5-6", "Land & Fold", "#5B4B8A"),
    ]
    pw = 0.084
    gap = 0.008
    x0 = 0.265
    for k, (pt, ps, pc) in enumerate(phases):
        px = x0 + k * (pw + gap)
        rbox(ax, px, 0.080, pw, 0.032, fc=pc, ec="none", r=0.005, alpha=0.92, zorder=5)
        ax.text(px + pw/2, 0.096, f"{pt}: {ps}", fontsize=6.3, fontweight="bold", color="white", ha="center", va="center", zorder=6)
        if k < len(phases) - 1:
            arrow(ax, px + pw, 0.096, px + pw + gap, 0.096, color="#2C3E50", lw=1.0)

    arrow(ax, 0.491, 0.432, 0.491, 0.413, color="#1C2833", lw=1.5)

    # ================= RIGHT COLUMN (b): PRINCIPLED ALGORITHMIC THEORY =================
    rbox(ax, 0.744, 0.072, 0.244, 0.858, fc="#FFFBF7", ec="#D35400", lw=1.5, ls="--", r=0.012, zorder=1)
    ax.text(0.756, 0.916, "b  Architectural Principles",
            fontsize=11.0, fontweight="bold", color="#A04000", va="center", ha="left",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFBF7", edgecolor="none"), zorder=4)

    # Card b1: Planar-Contact Surface-Normal Manifold
    rbox(ax, 0.756, 0.710, 0.220, 0.182, fc="#FFFFFF", ec="#E59866", lw=1.0, r=0.008, zorder=2)
    ax.text(0.866, 0.876, "1. Planar-Contact Manifold", fontsize=8.9, fontweight="bold", color="#922B21", ha="center", va="center", zorder=4)
    ax.text(0.866, 0.844, r"$\mathbf{n}_b(\mathbf{q}) = \mathbf{R}_{\mathrm{sh}}[\cos\alpha,\,0,\,\sin\alpha]^\top$",
            fontsize=8.3, color="#1C2833", ha="center", va="center", zorder=4)
    ax.text(0.866, 0.810, r"$e_{\mathrm{align}} = \arccos(\mathbf{n}_b^\top(-\mathbf{n}_s)) \approx 0.21^\circ$",
            fontsize=8.0, color="#1C2833", ha="center", va="center", zorder=4)
    rbox(ax, 0.766, 0.722, 0.200, 0.068, fc="#FDEDEC", ec="#C0392B", lw=0.8, r=0.006, zorder=3)
    ax.text(0.866, 0.768, "Bearing Pressure Drop: 15.8×", fontsize=7.9, fontweight="bold", color="#922B21", ha="center", va="center", zorder=4)
    ax.text(0.866, 0.740, "Flat-Back: 160 kPa (100% soft-soil SR)\nTip Edge: 2,530 kPa (75% SR, failure)", fontsize=7.0, color="#2C3E50", ha="center", va="center", zorder=4)

    # Card b2: Moment-Equilibrium Jacobian Force Allocation
    rbox(ax, 0.756, 0.502, 0.220, 0.188, fc="#FFFFFF", ec="#E59866", lw=1.0, r=0.008, zorder=2)
    ax.text(0.866, 0.674, "2. Contact-Jacobian Allocation", fontsize=8.9, fontweight="bold", color="#154360", ha="center", va="center", zorder=4)
    ax.text(0.866, 0.638, r"$F_{\mathrm{grav}} = mg\,\frac{x_{\mathrm{CoM}} - x_{\mathrm{sup}}}{x_{\mathrm{back}} - x_{\mathrm{sup}}}$",
            fontsize=8.7, color="#1C2833", ha="center", va="center", zorder=4)
    ax.text(0.866, 0.594, r"$F_{z,d} = F_{\mathrm{grav}} + \mathrm{PID}(\phi, z_b) + \Delta F_z$",
            fontsize=8.0, color="#1C2833", ha="center", va="center", zorder=4)
    ax.text(0.866, 0.556, r"$\boldsymbol{\tau}_4 = \mathbf{g}_4 + \mathbf{J}_{xz}^\top\mathbf{f}_d + \mathbf{J}_\theta^\top\tau_{\theta,d}$",
            fontsize=8.2, color="#154360", ha="center", va="center", zorder=4)
    ax.text(0.866, 0.520, "Continuous 60–95 kN load transfer\nvs. discrete velocity stepping (IROS'25)",
            fontsize=7.2, color="#424949", ha="center", va="center", zorder=4)

    # Card b3: Multi-Rate Stability & Smoothness
    rbox(ax, 0.756, 0.292, 0.220, 0.190, fc="#FFFFFF", ec="#E59866", lw=1.0, r=0.008, zorder=2)
    ax.text(0.866, 0.466, "3. Multi-Rate Lyapunov Coupling", fontsize=8.9, fontweight="bold", color="#114B5F", ha="center", va="center", zorder=4)
    ax.text(0.866, 0.432, "5 Hz Bounded Task-Space Residual\n+ 200 Hz Passive Hold & S-Curve", fontsize=7.6, fontweight="bold", color="#1F2D3D", ha="center", va="center", zorder=4)
    mr_lines = [
        "• Eliminates 2.2/17.8 Hz lift limit cycle",
        "  (Lifted-wheel jitter: 3.13 → 0.083 m/s²)",
        "• Removes 20 Hz ZOH wrist hammer",
        "  (Shovel accel RMS: 141.7 → 9.2 °/s²)",
        "• Avoids flat-RL & off-policy replay drift",
    ]
    for i, ln in enumerate(mr_lines):
        ax.text(0.764, 0.394 - i * 0.022, ln, fontsize=7.1, color="#2C3E50", ha="left", va="center", zorder=4)

    # Card b4: Asymmetric Privileged -> Onboard Inference
    rbox(ax, 0.756, 0.088, 0.220, 0.184, fc="#FFFFFF", ec="#E59866", lw=1.0, r=0.008, zorder=2)
    ax.text(0.866, 0.256, "4. Privileged → Onboard Inference", fontsize=8.9, fontweight="bold", color="#5B4B8A", ha="center", va="center", zorder=4)
    ax.text(0.866, 0.220, r"$\min_\psi\ \mathbb{E}_{\tau\sim\pi_{\mathrm{mix}}}\!\left[\|\pi_S(\mathbf{o}_{t-3:t}^{\mathrm{onb}}) - \pi_T(\mathbf{o}_t^{\mathrm{priv}})\|_2^2\right]$",
            fontsize=7.6, color="#1C2833", ha="center", va="center", zorder=4)
    ts_lines = [
        "• Infers contact wrench & friction from",
        "  4-step pressure + IMU + LiDAR history",
        "• Student retains 95.3% SR at 0.985° tilt",
        "• 104× faster than Online CEM-MPC",
    ]
    for i, ln in enumerate(ts_lines):
        ax.text(0.764, 0.180 - i * 0.023, ln, fontsize=7.2, color="#2C3E50", ha="left", va="center", zorder=4)

    # Dashed orange zoom connectors from Center Core to Right Theory Panel (just like EgoMME-pi0.5!)
    arrow(ax, 0.716, 0.650, 0.754, 0.790, color="#D35400", lw=1.3, ls="--")
    arrow(ax, 0.716, 0.560, 0.754, 0.390, color="#D35400", lw=1.3, ls="--")

    fig.savefig(FIG_DIR / "fig1_architecture.png", dpi=240)
    fig.savefig(FIG_DIR / "fig1_architecture.pdf")
    plt.close(fig)
    print("SAVED fig1_architecture.{png,pdf}!", flush=True)


if __name__ == "__main__":
    main()
