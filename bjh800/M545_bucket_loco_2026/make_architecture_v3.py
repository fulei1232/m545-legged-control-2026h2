"""
Nature Machine Intelligence / IEEE T-RO Cover-Quality Vector Architecture Diagram (Fig. 2).

Highest editorial aesthetic:
  - Subtle soft drop shadows under top spine cards & inner visual modules (Adobe Illustrator look)
  - Refined Morandi/Nature-Robotics 3-stage color harmony:
      Stage I   (Slate Blue  #2C5E8A / #F3F8FC): Terrain Perception, IAM & Dual-Mode Trajectory Compilation
      Stage II  (Deep Teal   #1B7A78 / #F1F9F8): Asymmetric Multi-Rate Residual Distillation (DAgger)
      Stage III (Terracotta  #B63B2E / #FCF5F4): 200 Hz Whole-Body Contact-Force & Trajectory Manifold
  - ZERO walls of text — pure schematic visual richness:
      * 21-pt LiDAR cross-section + Dual-Mode Level/Pitch-Assisted (up to 1.20 m) trajectory bifurcation
      * 4-Frame Onboard Tensor stack + Red Oracle Cut-Off slash + Temporal MLP with skip connection
      * Vector 5-Contact Free-Body Force Schematic showing ALL FOUR WHEELS (LF/RF lifted 0 kN, LH/RH grounded ~35 kN)
        + Flat-Back Bucket Support (60-96 kN, 160 kPa constraint)
      * 21-DoF Hydraulic Channel Allocation Matrix with color-coded residual modulation rows
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle, Circle

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "results" / "paper_figures"


def shadow_rbox(ax, x, y, w, h, fc="#FFFFFF", ec="#8C99A6", lw=1.0, ls="-", r=0.011, shadow=True, zorder=3):
    if shadow:
        sh = FancyBboxPatch(
            (x + 0.0022, y - 0.0038), w, h,
            boxstyle=f"round,pad=0.0,rounding_size={r}",
            facecolor="#1A2530", edgecolor="none", alpha=0.055, zorder=zorder - 1,
        )
        ax.add_patch(sh)
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def block_arrow(ax, x1, y1, x2, y2, shaft_w=0.013, head_w=0.028, head_l=0.012, fc="#FFFFFF", ec="#263238", lw=1.05, zorder=8):
    dx, dy = x2 - x1, y2 - y1
    L = np.hypot(dx, dy)
    if L < 1e-6:
        return
    ux, uy = dx / L, dy / L
    px, py = -uy, ux
    hl = min(head_l, 0.48 * L)
    pts = [
        (x1 + px * shaft_w * 0.5, y1 + py * shaft_w * 0.5),
        (x2 - ux * hl + px * shaft_w * 0.5, y2 - uy * hl + py * shaft_w * 0.5),
        (x2 - ux * hl + px * head_w * 0.5, y2 - uy * hl + py * head_w * 0.5),
        (x2, y2),
        (x2 - ux * hl - px * head_w * 0.5, y2 - uy * hl - py * head_w * 0.5),
        (x2 - ux * hl - px * shaft_w * 0.5, y2 - uy * hl - py * shaft_w * 0.5),
        (x1 - px * shaft_w * 0.5, y1 - py * shaft_w * 0.5),
    ]
    ax.add_patch(Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder))


def thin_arrow(ax, x1, y1, x2, y2, color="#263238", lw=1.1, ls="-", rad=0.0, zorder=8):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=4.6,head_width=2.9",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder,
    ))


def plus_node(ax, cx, cy, r=0.0085, zorder=9):
    ax.add_patch(Circle((cx, cy), r, facecolor="#FFFFFF", edgecolor="#263238", lw=1.05, zorder=zorder))
    ax.plot([cx - r * 0.55, cx + r * 0.55], [cy, cy], color="#263238", lw=1.05, zorder=zorder + 1)
    ax.plot([cx, cx], [cy - r * 0.55, cy + r * 0.55], color="#263238", lw=1.05, zorder=zorder + 1)


def draw_grid(ax, x, y, w, h, rows, cols, cell_colors, ec="#FFFFFF", lw=0.65, outer_ec="#8D9BA8", zorder=6):
    cw, ch = w / cols, h / rows
    for r in range(rows):
        for c in range(cols):
            fc = cell_colors[r][c] if isinstance(cell_colors, list) and isinstance(cell_colors[0], list) else (
                cell_colors[r] if isinstance(cell_colors, list) and len(cell_colors) == rows else cell_colors
            )
            ax.add_patch(Rectangle((x + c * cw, y + (rows - 1 - r) * ch), cw, ch, facecolor=fc, edgecolor=ec, lw=lw, zorder=zorder))
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=outer_ec, lw=0.85, zorder=zorder + 1))


def draw_excavator_fbd(ax, x0, y0, w, h):
    """Minimalist vector 5-contact free-body force diagram: 4 wheels (LF/RF lifted, LH/RH grounded) + Flat-Back Bucket."""
    # Ground & concrete wall silhouette
    gy = y0 + 0.19 * h
    ax.plot([x0 + 0.04 * w, x0 + 0.96 * w], [gy, gy], color="#7F8C8D", lw=1.2, zorder=5)
    # Concrete obstacle block in center-right
    ax.add_patch(Rectangle((x0 + 0.51 * w, gy), 0.13 * w, 0.21 * h, facecolor="#D5D8DC", edgecolor="#566573", lw=0.9, zorder=5))
    # Rear grounded wheel pair (LH/RH)
    rw_x, rw_y = x0 + 0.20 * w, gy + 0.105 * h
    ax.add_patch(Circle((rw_x, rw_y), 0.055 * w, facecolor="#34495E", edgecolor="#1C2833", lw=0.9, zorder=6))
    ax.add_patch(Circle((rw_x, rw_y), 0.025 * w, facecolor="#F4D03F", edgecolor="#1C2833", lw=0.6, zorder=7))
    # Front lifted wheel pair (LF/RF) cleanly above obstacle!
    fw_x, fw_y = x0 + 0.56 * w, gy + 0.36 * h
    ax.add_patch(Circle((fw_x, fw_y), 0.055 * w, facecolor="#34495E", edgecolor="#1C2833", lw=0.9, zorder=6))
    ax.add_patch(Circle((fw_x, fw_y), 0.025 * w, facecolor="#F4D03F", edgecolor="#1C2833", lw=0.6, zorder=7))
    # Chassis & cab
    cx, cy = x0 + 0.36 * w, gy + 0.38 * h
    ax.plot([rw_x, cx, fw_x], [rw_y, cy, fw_y], color="#7F8C8D", lw=2.6, solid_capstyle="round", zorder=5)
    ax.add_patch(FancyBboxPatch((cx - 0.08 * w, cy + 0.02 * h), 0.17 * w, 0.18 * h,
                                boxstyle="round,pad=0.0,rounding_size=0.004", facecolor="#F4D03F", edgecolor="#9A7D0A", lw=0.9, zorder=6))
    # Articulated boom -> dipper -> flat-back bucket flush on far deck
    b_x, b_y = x0 + 0.57 * w, cy + 0.26 * h
    e_x, e_y = x0 + 0.78 * w, gy + 0.08 * h
    ax.plot([cx + 0.06 * w, b_x, e_x], [cy + 0.09 * h, b_y, e_y], color="#D4AC0D", lw=2.8, solid_capstyle="round", zorder=6)
    # Flat-back bucket polygon resting flush on ground
    bkt = [(e_x - 0.06 * w, gy + 0.01 * h), (e_x + 0.06 * w, gy + 0.01 * h),
           (e_x + 0.07 * w, gy + 0.11 * h), (e_x - 0.02 * w, gy + 0.13 * h)]
    ax.add_patch(Polygon(bkt, closed=True, facecolor="#2C3E50", edgecolor="#111111", lw=0.9, zorder=7))
    # Force vectors: Rear wheels (green up), Bucket flat-back (crimson up), Front wheels (teal 0 kN badge)
    thin_arrow(ax, rw_x, gy - 0.13 * h, rw_x, gy - 0.005 * h, color="#1E8449", lw=1.6, zorder=9)
    ax.text(rw_x, gy - 0.165 * h, r"$F_{\mathrm{LH,RH}}\!\approx\!35$ kN", fontsize=6.4, fontweight="bold", color="#1E8449", ha="center", va="center", zorder=9)
    thin_arrow(ax, e_x, gy - 0.13 * h, e_x, gy - 0.005 * h, color="#B63B2E", lw=1.9, zorder=9)
    ax.text(e_x, gy - 0.165 * h, r"$F_{\mathrm{back}}\!=\!86$ kN", fontsize=6.5, fontweight="bold", color="#B63B2E", ha="center", va="center", zorder=9)
    ax.text(fw_x + 0.02 * w, fw_y + 0.145 * h, r"$F_{\mathrm{LF,RF}}\!=\!0$ kN", fontsize=6.2, fontweight="bold", color="#1B7A78",
            ha="left", va="center", bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="#A3D5D3", lw=0.6, alpha=0.95), zorder=10)
    ax.text(x0 + 0.50 * w, y0 + 0.92 * h, "5-Contact Free-Body Force Balance (4 Wheels + Flat-Back)", fontsize=7.0, fontweight="bold", color="#5D2A0C", ha="center", va="center", zorder=9)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "stix",
    })

    fig = plt.figure(figsize=(16.6, 8.0), dpi=300)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Outer gallery card
    shadow_rbox(ax, 0.008, 0.014, 0.984, 0.972, fc="#FFFFFF", ec="#D5DCE4", lw=1.2, r=0.018, shadow=False, zorder=0)

    # ================= TOP HEADER & SYMBOL LEGEND =================
    # Input pill (warm cream)
    shadow_rbox(ax, 0.022, 0.900, 0.336, 0.064, fc="#FDF6E2", ec="#D6B56E", lw=1.05, r=0.010, shadow=True, zorder=4)
    ax.text(0.190, 0.942, "Onboard Sensor Stream (Zero Contact-Force Oracle)", fontsize=7.8, fontweight="bold", color="#7D5A12", ha="center", va="center", zorder=5)
    ax.text(0.190, 0.916, r"IMU $(\phi,\theta,\dot{\mathbf{p}})$  ·  Encoders $(\mathbf{q},\dot{\mathbf{q}})$  ·  6$\times$ Pressures $\mathbf{p}_{\mathrm{cyl}}$  ·  LiDAR $z(\Delta x)$",
            fontsize=7.3, color="#2C3E50", ha="center", va="center", zorder=5)

    # Top-right visual symbol legend
    shadow_rbox(ax, 0.376, 0.900, 0.602, 0.064, fc="#FAFBFD", ec="#CFD8E3", lw=0.95, r=0.010, shadow=False, zorder=4)
    # 1. Oracle Cut-Off
    thin_arrow(ax, 0.390, 0.932, 0.428, 0.932, color="#263238", lw=1.15)
    ax.plot([0.405, 0.413], [0.920, 0.944], color="#B63B2E", lw=1.6, zorder=9)
    ax.text(0.434, 0.932, "Oracle Cut-Off", fontsize=7.9, color="#1E293B", va="center", ha="left", zorder=5)
    # 2. Onboard 4-frame Tensor
    draw_grid(ax, 0.542, 0.916, 0.044, 0.032, 2, 4, ["#D6EAF8", "#D1F2EB"], ec="#FFFFFF", outer_ec="#7F8C8D", zorder=5)
    ax.text(0.592, 0.932, "Onboard History", fontsize=7.9, color="#1E293B", va="center", ha="left", zorder=5)
    # 3. Residual Tensor
    draw_grid(ax, 0.716, 0.912, 0.044, 0.040, 3, 5, ["#F7DC6F", "#A9DFBF", "#AED6F1"], ec="#FFFFFF", outer_ec="#7F8C8D", zorder=5)
    ax.text(0.766, 0.932, "6D Residual", fontsize=7.9, color="#1E293B", va="center", ha="left", zorder=5)
    # 4. 5-Contact Forces
    ax.add_patch(Circle((0.864, 0.932), 0.006, facecolor="#1E8449", edgecolor="none", zorder=5))
    ax.add_patch(Circle((0.878, 0.932), 0.006, facecolor="#B63B2E", edgecolor="none", zorder=5))
    ax.text(0.890, 0.932, "4-Wheel + Back", fontsize=7.9, color="#1E293B", va="center", ha="left", zorder=5)

    # ================= THREE STAGE CONTAINERS (MORANDI PALETTE) =================
    stages = [
        (0.020, 0.032, 0.332, 0.848, "#2C5E8A", "Stage I · Perception, IAM & Dual-Mode Trajectory Compilation"),
        (0.362, 0.032, 0.256, 0.848, "#1B7A78", "Stage II · Asymmetric Residual Distillation"),
        (0.628, 0.032, 0.352, 0.848, "#B63B2E", "Stage III · 200 Hz Whole-Body Contact-Force Manifold"),
    ]
    for sx, sy, sw, sh, scol, stitle in stages:
        shadow_rbox(ax, sx, sy, sw, sh, fc="none", ec=scol, lw=1.2, ls="--", r=0.010, shadow=False, zorder=1)
        # Bottom clean stage ribbon
        ax.text(sx + sw * 0.5, sy + 0.020, stitle, fontsize=8.8, fontweight="bold", color=scol, ha="center", va="center", zorder=5)

    # ================= HIGH-LEVEL TOP PIPELINE SPINE =================
    thin_arrow(ax, 0.186, 0.900, 0.186, 0.842, color="#263238", lw=1.25)

    # Stage I Top Modules
    shadow_rbox(ax, 0.112, 0.752, 0.148, 0.088, fc="#D6EAF8", ec="#2C5E8A", lw=1.15, r=0.011, zorder=4)
    ax.text(0.186, 0.810, "Physics-Informed IAM", fontsize=8.3, fontweight="bold", color="#153754", ha="center", va="center", zorder=5)
    ax.text(0.186, 0.780, "& Dual-Mode Compiler", fontsize=8.3, fontweight="bold", color="#153754", ha="center", va="center", zorder=5)

    block_arrow(ax, 0.262, 0.796, 0.284, 0.796, shaft_w=0.012, head_w=0.025, head_l=0.009)
    shadow_rbox(ax, 0.286, 0.752, 0.058, 0.088, fc="#FFFFFF", ec="#2C5E8A", lw=1.05, ls="--", r=0.009, shadow=False, zorder=4)
    ax.text(0.315, 0.818, r"Mode $\mathbf{m}$", fontsize=7.3, fontweight="bold", color="#153754", ha="center", va="center", zorder=5)
    ax.text(0.315, 0.795, r"$z_d,\phi_{\mathrm{ref}}$", fontsize=7.5, color="#1E293B", ha="center", va="center", zorder=5)
    ax.text(0.315, 0.771, r"$(x_b,z_b)$", fontsize=7.3, color="#1E293B", ha="center", va="center", zorder=5)

    # Stage I -> Stage II
    block_arrow(ax, 0.346, 0.796, 0.376, 0.796, shaft_w=0.013, head_w=0.027, head_l=0.010)
    ax.text(0.357, 0.832, r"$\mathcal{G}_{\mathrm{ev}}$", fontsize=9.2, fontweight="bold", color="#111111",
            ha="center", va="center", bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec="none", alpha=0.92), zorder=10)

    # Stage II Top Modules
    shadow_rbox(ax, 0.378, 0.752, 0.090, 0.088, fc="#D5EFEA", ec="#1B7A78", lw=1.15, r=0.011, zorder=4)
    ax.text(0.423, 0.814, "Privileged", fontsize=8.0, fontweight="bold", color="#0F4C4B", ha="center", va="center", zorder=5)
    ax.text(0.423, 0.792, "Teacher", fontsize=8.0, fontweight="bold", color="#0F4C4B", ha="center", va="center", zorder=5)
    ax.text(0.423, 0.770, r"$\pi_T$ (PPO)", fontsize=7.7, color="#0F4C4B", ha="center", va="center", zorder=5)

    block_arrow(ax, 0.470, 0.796, 0.502, 0.796, shaft_w=0.012, head_w=0.025, head_l=0.009)
    ax.plot([0.481, 0.487], [0.782, 0.810], color="#B63B2E", lw=1.7, zorder=9)
    ax.text(0.485, 0.826, "DAgger", fontsize=7.4, fontweight="bold", color="#B63B2E", ha="center", va="center", zorder=9)

    shadow_rbox(ax, 0.504, 0.752, 0.102, 0.088, fc="#D5EFEA", ec="#1B7A78", lw=1.15, r=0.011, zorder=4)
    ax.text(0.555, 0.810, "Onboard Student", fontsize=8.0, fontweight="bold", color="#0F4C4B", ha="center", va="center", zorder=5)
    ax.text(0.555, 0.780, r"$\pi_S$ (5 Hz, 0.13 ms)", fontsize=7.4, color="#0F4C4B", ha="center", va="center", zorder=5)

    # Stage II -> Stage III
    block_arrow(ax, 0.608, 0.796, 0.640, 0.796, shaft_w=0.013, head_w=0.027, head_l=0.010)
    ax.text(0.623, 0.832, r"$\Delta\mathbf{a}_t$", fontsize=9.2, fontweight="bold", color="#111111",
            ha="center", va="center", bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec="none", alpha=0.92), zorder=10)

    # Stage III Top Modules
    shadow_rbox(ax, 0.642, 0.752, 0.106, 0.088, fc="#FADFD8", ec="#B63B2E", lw=1.15, r=0.011, zorder=4)
    ax.text(0.695, 0.810, "Contact-Jacobian", fontsize=8.0, fontweight="bold", color="#641E16", ha="center", va="center", zorder=5)
    ax.text(0.695, 0.780, "Force Manifold", fontsize=8.0, fontweight="bold", color="#641E16", ha="center", va="center", zorder=5)

    block_arrow(ax, 0.750, 0.796, 0.772, 0.796, shaft_w=0.011, head_w=0.024, head_l=0.008)
    shadow_rbox(ax, 0.774, 0.752, 0.072, 0.088, fc="#FADFD8", ec="#B63B2E", lw=1.15, r=0.011, zorder=4)
    ax.text(0.810, 0.810, r"$C^2$ S-Curve", fontsize=7.7, fontweight="bold", color="#641E16", ha="center", va="center", zorder=5)
    ax.text(0.810, 0.780, "& Lift-Hold", fontsize=7.7, fontweight="bold", color="#641E16", ha="center", va="center", zorder=5)

    block_arrow(ax, 0.848, 0.796, 0.868, 0.796, shaft_w=0.011, head_w=0.024, head_l=0.008)
    shadow_rbox(ax, 0.870, 0.752, 0.056, 0.088, fc="#FADFD8", ec="#B63B2E", lw=1.15, r=0.011, zorder=4)
    ax.text(0.898, 0.810, "200 Hz", fontsize=7.7, fontweight="bold", color="#641E16", ha="center", va="center", zorder=5)
    ax.text(0.898, 0.780, "Servo", fontsize=7.7, fontweight="bold", color="#641E16", ha="center", va="center", zorder=5)

    block_arrow(ax, 0.928, 0.796, 0.944, 0.796, shaft_w=0.010, head_w=0.021, head_l=0.007)
    ax.text(0.961, 0.845, "21-DoF", fontsize=7.5, fontweight="bold", color="#1E293B", ha="center", va="center", zorder=5)
    ax.text(0.961, 0.824, r"$\mathbf{u}_{\mathrm{hyd}}$", fontsize=8.4, fontweight="bold", color="#1E293B", ha="center", va="center", zorder=5)
    shadow_rbox(ax, 0.945, 0.766, 0.030, 0.044, fc="#FFFFFF", ec="#8C99A6", lw=0.9, r=0.010, shadow=False, zorder=4)
    ax.add_patch(Circle((0.954, 0.788), 0.0052, facecolor="#A9DFBF", edgecolor="#1E8449", lw=0.7, zorder=5))
    ax.add_patch(Circle((0.966, 0.788), 0.0052, facecolor="#F5B7B1", edgecolor="#B63B2E", lw=0.7, zorder=5))

    # ================= DOTTED ZOOM TRAPEZOIDS =================
    ax.plot([0.114, 0.036], [0.752, 0.692], color="#2C5E8A", lw=0.95, ls=":", zorder=2)
    ax.plot([0.258, 0.336], [0.752, 0.692], color="#2C5E8A", lw=0.95, ls=":", zorder=2)
    ax.plot([0.506, 0.376], [0.752, 0.648], color="#1B7A78", lw=0.95, ls=":", zorder=2)
    ax.plot([0.604, 0.604], [0.752, 0.648], color="#1B7A78", lw=0.95, ls=":", zorder=2)
    ax.plot([0.644, 0.640], [0.752, 0.692], color="#B63B2E", lw=0.95, ls=":", zorder=2)
    ax.plot([0.746, 0.966], [0.752, 0.692], color="#B63B2E", lw=0.95, ls=":", zorder=2)

    # ================= STAGE I DETAIL (SLATE BLUE) =================
    shadow_rbox(ax, 0.030, 0.068, 0.312, 0.624, fc="#F3F8FC", ec="#D2E3F1", lw=0.9, r=0.018, shadow=False, zorder=2)

    # 1A: 21-pt LiDAR + IAM Feasibility Gate + Dual-Mode Trajectory Bifurcation
    shadow_rbox(ax, 0.046, 0.494, 0.280, 0.180, fc="#E4F0FA", ec="none", r=0.014, shadow=False, zorder=3)
    ax.text(0.186, 0.509, "LiDAR Feature Extraction & Dual-Mode IAM Gate", fontsize=8.0, fontweight="bold", color="#153754", ha="center", va="center", zorder=5)
    # Mini LiDAR cross-section box
    shadow_rbox(ax, 0.056, 0.530, 0.102, 0.130, fc="#FFFFFF", ec="#8CB4D8", lw=0.9, r=0.009, shadow=False, zorder=4)
    xs = np.linspace(0.064, 0.150, 17)
    ys = np.where((xs >= 0.095) & (xs <= 0.128), 0.622, 0.562)
    ax.fill_between(xs, 0.556, ys, color="#AED6F1", alpha=0.65, zorder=5)
    ax.plot(xs, ys, "-o", color="#2C5E8A", lw=1.3, ms=2.1, zorder=6)
    ax.text(0.107, 0.644, r"$(w,\, h,\, \Delta z_{\mathrm{bank}})$", fontsize=7.2, color="#153754", ha="center", va="center", zorder=6)
    ax.text(0.107, 0.542, "21-pt LiDAR", fontsize=6.8, color="#4A6075", ha="center", va="center", zorder=6)
    # Arrow -> 6-slot IAM Mask -> Dual-Mode Bifurcation (Level vs 1.20 m Pitch-Assisted!)
    thin_arrow(ax, 0.159, 0.595, 0.178, 0.595, color="#263238", lw=1.05)
    draw_grid(ax, 0.180, 0.536, 0.015, 0.118, 6, 1, [["#D6EAF8"], ["#2C5E8A"], ["#85C1E9"], ["#D6EAF8"], ["#D6EAF8"], ["#F5B7B1"]], ec="#FFFFFF", outer_ec="#2C5E8A", zorder=5)
    ax.text(0.187, 0.663, r"$\mathbf{m}$", fontsize=7.8, fontweight="bold", color="#153754", ha="center", va="center", zorder=6)
    thin_arrow(ax, 0.196, 0.620, 0.214, 0.630, color="#2C5E8A", lw=1.0)
    thin_arrow(ax, 0.196, 0.570, 0.214, 0.560, color="#B63B2E", lw=1.0)
    # Two crisp trajectory mode pills
    shadow_rbox(ax, 0.216, 0.602, 0.102, 0.056, fc="#FFFFFF", ec="#2C5E8A", lw=0.9, r=0.008, shadow=False, zorder=4)
    ax.text(0.267, 0.640, r"$h \leq 0.75$ m: Level", fontsize=7.0, fontweight="bold", color="#153754", ha="center", va="center", zorder=5)
    ax.plot([0.228, 0.306], [0.616, 0.616], color="#2C5E8A", lw=1.6, zorder=5)
    ax.text(0.267, 0.623, r"$\phi_{\mathrm{ref}}\equiv 0^\circ$", fontsize=6.5, color="#2C5E8A", ha="center", va="bottom", zorder=6)

    shadow_rbox(ax, 0.216, 0.532, 0.102, 0.058, fc="#FEF5E7", ec="#D35400", lw=0.9, r=0.008, shadow=False, zorder=4)
    ax.text(0.267, 0.574, r"$0.75\text{--}1.20$ m: Pitch", fontsize=7.0, fontweight="bold", color="#935116", ha="center", va="center", zorder=5)
    xp = np.linspace(0.228, 0.306, 25)
    yp = 0.546 + 0.011 * np.sin(np.pi * (xp - 0.228) / 0.078)
    ax.plot(xp, yp, color="#D35400", lw=1.6, zorder=5)
    ax.text(0.267, 0.544, r"$\pm 6.7^\circ$ smooth", fontsize=6.4, color="#935116", ha="center", va="center", zorder=6)

    # 1B: One-Click Attraction Basin Expansion (Phase -1)
    shadow_rbox(ax, 0.046, 0.296, 0.280, 0.174, fc="#E4F0FA", ec="none", r=0.014, shadow=False, zorder=3)
    ax.text(0.186, 0.312, "One-Click Basin Expansion (Phase -1, 20/20)", fontsize=8.0, fontweight="bold", color="#153754", ha="center", va="center", zorder=5)
    shadow_rbox(ax, 0.056, 0.340, 0.078, 0.112, fc="#FDF6E2", ec="#D6B56E", lw=0.9, r=0.009, shadow=False, zorder=4)
    ax.text(0.095, 0.422, "Arbitrary Start", fontsize=7.1, fontweight="bold", color="#7D5A12", ha="center", va="center", zorder=5)
    ax.text(0.095, 0.390, r"$(x_0, y_0, \psi_0)$", fontsize=7.1, color="#5D4037", ha="center", va="center", zorder=5)
    ax.text(0.095, 0.360, "0.25m / ±10°", fontsize=6.6, color="#7F8C8D", ha="center", va="center", zorder=5)
    thin_arrow(ax, 0.135, 0.396, 0.152, 0.396, color="#263238", lw=1.05)
    shadow_rbox(ax, 0.154, 0.340, 0.088, 0.112, fc="#FFFFFF", ec="#8CB4D8", lw=0.9, r=0.009, shadow=False, zorder=4)
    ax.text(0.198, 0.422, "Safe Contraction", fontsize=7.1, fontweight="bold", color="#153754", ha="center", va="center", zorder=5)
    ax.text(0.198, 0.390, "Boom Up → Fold", fontsize=6.8, color="#2C3E50", ha="center", va="center", zorder=5)
    ax.text(0.198, 0.360, "Rev. Ackermann", fontsize=6.8, color="#2C3E50", ha="center", va="center", zorder=5)
    thin_arrow(ax, 0.243, 0.396, 0.259, 0.396, color="#263238", lw=1.05)
    shadow_rbox(ax, 0.261, 0.340, 0.056, 0.112, fc="#D5EFEA", ec="#1B7A78", lw=0.9, r=0.009, shadow=False, zorder=4)
    ax.text(0.289, 0.414, "Feasible", fontsize=7.1, fontweight="bold", color="#0F4C4B", ha="center", va="center", zorder=5)
    ax.text(0.289, 0.382, "Runway", fontsize=7.1, fontweight="bold", color="#0F4C4B", ha="center", va="center", zorder=5)

    # 1C: Analytical Contact-Event Trajectory Compiler (1.67 ms)
    shadow_rbox(ax, 0.046, 0.098, 0.280, 0.174, fc="#E4F0FA", ec="none", r=0.014, shadow=False, zorder=3)
    ax.text(0.186, 0.114, "Analytical Event-Graph Compiler (1.67 ms One-Shot)", fontsize=8.0, fontweight="bold", color="#153754", ha="center", va="center", zorder=5)
    ev_nodes = [
        (0.056, "Stop\nPose", "#FFFFFF", "#2C5E8A"),
        (0.125, "Flat-Back\nAnchor", "#FADFD8", "#B63B2E"),
        (0.194, "Lift Arc\nh+0.11m", "#D5EFEA", "#1B7A78"),
        (0.263, "Soft Land\n& Slew", "#FFFFFF", "#2C5E8A"),
    ]
    for k, (nx, nl, nfc, nec) in enumerate(ev_nodes):
        shadow_rbox(ax, nx, 0.146, 0.055, 0.104, fc=nfc, ec=nec, lw=0.95, r=0.008, shadow=False, zorder=4)
        ax.text(nx + 0.0275, 0.198, nl, fontsize=6.8, fontweight="bold", color="#1E293B", ha="center", va="center", zorder=5)
        if k < 3:
            thin_arrow(ax, nx + 0.055, 0.198, nx + 0.069, 0.198, color="#263238", lw=1.0)

    # ================= STAGE II DETAIL (DEEP TEAL) =================
    shadow_rbox(ax, 0.372, 0.068, 0.236, 0.580, fc="#F1F9F8", ec="#C8E6E2", lw=0.9, r=0.018, shadow=False, zorder=2)
    block_arrow(ax, 0.490, 0.650, 0.490, 0.708, shaft_w=0.013, head_w=0.027, head_l=0.011)

    # Top 6D Residual Output Strip
    ax.text(0.422, 0.612, "Task-Space\nResidual", fontsize=7.9, style="italic", fontweight="bold", color="#0F4C4B", ha="center", va="center", zorder=5)
    draw_grid(ax, 0.464, 0.584, 0.078, 0.056, 3, 6, ["#F7DC6F", "#A9DFBF", "#AED6F1"], ec="#FFFFFF", outer_ec="#1B7A78", zorder=5)
    ax.text(0.562, 0.612, r"$\Delta\mathbf{a}_t$", fontsize=11.0, fontweight="bold", color="#111111", ha="center", va="center", zorder=5)

    # Inner dashed network card
    shadow_rbox(ax, 0.386, 0.270, 0.208, 0.292, fc="#E2F4F1", ec="#1B7A78", lw=1.05, ls="--", r=0.010, shadow=False, zorder=3)

    plus_node(ax, 0.503, 0.540, r=0.0085)
    thin_arrow(ax, 0.503, 0.549, 0.503, 0.582, color="#263238", lw=1.1)

    shadow_rbox(ax, 0.448, 0.472, 0.110, 0.044, fc="#EAE0F8", ec="#7D5BA6", lw=1.0, r=0.008, shadow=False, zorder=5)
    ax.text(0.503, 0.494, "Bounded Tanh Head", fontsize=7.4, fontweight="bold", color="#3A1F5D", ha="center", va="center", zorder=6)
    thin_arrow(ax, 0.503, 0.516, 0.503, 0.531, color="#263238", lw=1.05)

    plus_node(ax, 0.503, 0.442, r=0.0085)
    thin_arrow(ax, 0.503, 0.451, 0.503, 0.471, color="#263238", lw=1.05)

    shadow_rbox(ax, 0.410, 0.366, 0.168, 0.048, fc="#EAE0F8", ec="#7D5BA6", lw=1.0, r=0.008, shadow=False, zorder=5)
    ax.text(0.494, 0.390, r"Temporal MLP ($128 \to 128$)", fontsize=7.6, fontweight="bold", color="#3A1F5D", ha="center", va="center", zorder=6)
    thin_arrow(ax, 0.503, 0.414, 0.503, 0.433, color="#263238", lw=1.05)

    # Skip connection arc
    ax.plot([0.503, 0.585, 0.585, 0.512], [0.442, 0.442, 0.540, 0.540], color="#263238", lw=0.95, zorder=5)
    thin_arrow(ax, 0.520, 0.540, 0.512, 0.540, color="#263238", lw=0.95)

    # DAgger Loss Pill
    shadow_rbox(ax, 0.398, 0.284, 0.184, 0.048, fc="#FDF6E2", ec="#D6B56E", lw=0.95, r=0.008, shadow=False, zorder=5)
    ax.text(0.490, 0.308, r"$\mathcal{L}_{\mathrm{DAgger}}=\|\pi_S(\mathbf{o}_{t-3:t}^{\mathrm{onb}})-\pi_T(\mathbf{o}_t^{\mathrm{priv}})\|_2^2$",
            fontsize=6.9, color="#5D4037", ha="center", va="center", zorder=6)
    thin_arrow(ax, 0.490, 0.332, 0.490, 0.365, color="#8D6E63", lw=1.0, ls="--")

    # Bottom Tensor Inputs (4-frame Onboard vs Privileged Train-Only with Red Cut-Off!)
    draw_grid(ax, 0.386, 0.158, 0.092, 0.072, 4, 6, ["#D6EAF8", "#E5E8E8", "#FDEBD0", "#D1F2EB"], ec="#FFFFFF", outer_ec="#1B7A78", zorder=5)
    ax.text(0.432, 0.138, r"$\mathbf{o}_{t-3:t}^{\mathrm{onb}}$ ($4\times 38$D)", fontsize=7.4, fontweight="bold", color="#0F4C4B", ha="center", va="center", zorder=5)
    thin_arrow(ax, 0.432, 0.230, 0.432, 0.282, color="#263238", lw=1.05)

    draw_grid(ax, 0.506, 0.158, 0.088, 0.072, 3, 5, "#FADBD8", ec="#FFFFFF", outer_ec="#B63B2E", zorder=5)
    ax.text(0.550, 0.138, r"$\mathbf{o}_t^{\mathrm{priv}}$ (Train Only)", fontsize=7.2, fontweight="bold", color="#B63B2E", ha="center", va="center", zorder=5)
    thin_arrow(ax, 0.550, 0.230, 0.550, 0.282, color="#B63B2E", lw=1.05)
    ax.plot([0.541, 0.559], [0.248, 0.262], color="#B63B2E", lw=1.7, zorder=9)

    block_arrow(ax, 0.432, 0.078, 0.432, 0.120, shaft_w=0.010, head_w=0.022, head_l=0.009)
    ax.text(0.520, 0.098, "Onboard IMU, Encoders,\nPressures & LiDAR", fontsize=7.2, style="italic", color="#0F4C4B", ha="center", va="center", zorder=5)

    # ================= STAGE III DETAIL (TERRACOTTA CRIMSON) =================
    shadow_rbox(ax, 0.638, 0.068, 0.332, 0.624, fc="#FCF5F4", ec="#F1D5D0", lw=0.9, r=0.018, shadow=False, zorder=2)
    block_arrow(ax, 0.876, 0.694, 0.876, 0.742, shaft_w=0.012, head_w=0.026, head_l=0.010)

    # Top-spanning 5-Contact Free-Body Force Schematic (4 WHEELS + FLAT-BACK BUCKET!)
    shadow_rbox(ax, 0.650, 0.470, 0.308, 0.206, fc="#FFFFFF", ec="#E2B4AC", lw=1.0, r=0.012, shadow=False, zorder=4)
    draw_excavator_fbd(ax, 0.654, 0.474, 0.300, 0.198)

    # Bottom-left control chain inside Stage III
    shadow_rbox(ax, 0.650, 0.338, 0.132, 0.106, fc="#FADFD8", ec="#C97C6D", lw=1.0, r=0.010, shadow=False, zorder=4)
    ax.text(0.716, 0.422, "4-Joint Jacobian Force", fontsize=7.6, fontweight="bold", color="#641E16", ha="center", va="center", zorder=5)
    ax.text(0.716, 0.390, r"$\boldsymbol{\tau}_4 = \mathbf{g}_4 + \mathbf{J}_{xz}^\top\mathbf{f}_d$", fontsize=7.7, color="#1E293B", ha="center", va="center", zorder=5)
    ax.text(0.716, 0.358, r"$+\,\mathbf{J}_\theta^\top\tau_{\theta,d}$ (160 kPa)", fontsize=7.3, color="#641E16", ha="center", va="center", zorder=5)
    thin_arrow(ax, 0.716, 0.444, 0.716, 0.469, color="#B63B2E", lw=1.1)

    shadow_rbox(ax, 0.650, 0.214, 0.132, 0.096, fc="#FDF6E2", ec="#D6B56E", lw=1.0, r=0.010, shadow=False, zorder=4)
    ax.text(0.716, 0.288, "Multi-Rate Fusion", fontsize=7.6, fontweight="bold", color="#7D5A12", ha="center", va="center", zorder=5)
    ax.text(0.716, 0.258, r"5 Hz $\Delta\mathbf{a}_t \to$ 200 Hz", fontsize=7.2, color="#1E293B", ha="center", va="center", zorder=5)
    ax.text(0.716, 0.232, "4-Wheel Load Balance", fontsize=7.0, fontweight="bold", color="#1E8449", ha="center", va="center", zorder=5)
    thin_arrow(ax, 0.716, 0.310, 0.716, 0.337, color="#263238", lw=1.05)

    # Bottom Residual Grid feeding into Multi-Rate Fusion
    draw_grid(ax, 0.680, 0.122, 0.072, 0.052, 3, 6, ["#F7DC6F", "#A9DFBF", "#AED6F1"], ec="#FFFFFF", outer_ec="#1B7A78", zorder=5)
    ax.text(0.662, 0.148, r"$\Delta\mathbf{a}_t$", fontsize=9.5, fontweight="bold", color="#111111", ha="center", va="center", zorder=5)
    thin_arrow(ax, 0.716, 0.174, 0.716, 0.213, color="#263238", lw=1.05)
    block_arrow(ax, 0.716, 0.078, 0.716, 0.114, shaft_w=0.010, head_w=0.021, head_l=0.008)

    # Bottom-right: 21-DoF Actuator Allocation Matrix
    thin_arrow(ax, 0.783, 0.262, 0.799, 0.262, color="#263238", lw=1.1)
    mat_x, mat_y, mat_w, mat_h = 0.801, 0.094, 0.157, 0.352
    rows_spec = [
        ("Boom / Dipper", "#F7DC6F", "#1E293B", True),
        ("Shovel Flat",   "#F7DC6F", "#1E293B", True),
        ("Tele / Turret", "#D9DDE2", "#334155", False),
        ("LF / RF HFE",   "#A9DFBF", "#1E293B", True),
        ("LH / RH HFE",   "#A9DFBF", "#1E293B", True),
        ("4x Wheel Drive","#AED6F1", "#1E293B", True),
        ("4x Steer (0°)", "#D9DDE2", "#334155", False),
        ("4x HAA/Fix",    "#D9DDE2", "#334155", False),
    ]
    n_r = len(rows_spec)
    rh = mat_h / n_r
    gw = 0.072
    lw_box = mat_w - gw
    for i, (rlbl, rcol, tcol, is_mod) in enumerate(rows_spec):
        ry = mat_y + (n_r - 1 - i) * rh
        cw = gw / 4.0
        for c in range(4):
            ax.add_patch(Rectangle((mat_x + c * cw, ry), cw, rh, facecolor=rcol, edgecolor="#FFFFFF", lw=0.65, zorder=5))
        ax.add_patch(Rectangle((mat_x + gw, ry), lw_box, rh, facecolor="#FFFFFF", edgecolor="#DCE1E6", lw=0.65, zorder=5))
        ax.text(mat_x + gw + lw_box * 0.5, ry + rh * 0.5, rlbl,
                fontsize=6.9, fontweight=("bold" if is_mod else "normal"), color=tcol, ha="center", va="center", zorder=6)
    ax.add_patch(Rectangle((mat_x, mat_y), mat_w, mat_h, fill=False, edgecolor="#9EA7B0", lw=0.95, zorder=7))
    ax.text(mat_x + mat_w * 0.5, mat_y + mat_h + 0.012, "21-DoF Allocation", fontsize=7.5, fontweight="bold", color="#641E16", ha="center", va="center", zorder=6)

    fig.savefig(FIG_DIR / "fig1_architecture.png", dpi=300)
    fig.savefig(FIG_DIR / "fig1_architecture.pdf")
    plt.close(fig)
    print("SAVED MASTERPIECE v3 fig1_architecture.{png,pdf}!", flush=True)


if __name__ == "__main__":
    main()
