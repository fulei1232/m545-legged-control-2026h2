"""
CVPR / ACL / IEEE T-RO Publication-Grade Visual Architecture Diagram (Fig. 1).

Strictly follows top-venue vector architecture aesthetics (zero walls of bullet prose):
  - Clean rounded outer card on pure white background with generous whitespace
  - Top-left input pill + Top-right visual symbol/tensor legend (Oracle Cut-Off, Onboard Tensor, Task-Space Residual)
  - Left-to-right high-level pipeline spine with crisp hollow white block arrows (=>) & math symbols on links
  - Three clean dashed stage columns:
      Stage 1 (Sky Blue):   Terrain Perception & Feasibility IAM
      Stage 2 (Mint Green): Asymmetric Residual Distillation
      Stage 3 (Soft Peach): 200 Hz Flat-Back Force Manifold
  - Each top module opens downward via a crisp dotted zoom-trapezoid into a PURE VISUAL diagram
    (colored feature grids, binary mask strip, neural blocks, summing junctions, and a 21-DoF actuator
     allocation matrix with color-coded residual injection rows).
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


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec="#7F8C8D", lw=1.0, ls="-", r=0.012, alpha=1.0, zorder=3):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def block_arrow(ax, x1, y1, x2, y2, shaft_w=0.015, head_w=0.032, head_l=0.015, fc="white", ec="#222222", lw=1.1, zorder=7):
    """Crisp hollow white block arrow (horizontal or vertical), exact ACL/CVPR style."""
    dx, dy = x2 - x1, y2 - y1
    L = np.hypot(dx, dy)
    if L < 1e-6:
        return
    ux, uy = dx / L, dy / L
    px, py = -uy, ux
    hl = min(head_l, 0.45 * L)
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


def thin_arrow(ax, x1, y1, x2, y2, color="#222222", lw=1.1, ls="-", rad=0.0, zorder=8):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=4.8,head_width=3.0",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder,
    ))


def plus_node(ax, cx, cy, r=0.0095, zorder=9):
    ax.add_patch(Circle((cx, cy), r, facecolor="white", edgecolor="#222222", lw=1.05, zorder=zorder))
    ax.plot([cx - r * 0.58, cx + r * 0.58], [cy, cy], color="#222222", lw=1.05, zorder=zorder + 1)
    ax.plot([cx, cx], [cy - r * 0.58, cy + r * 0.58], color="#222222", lw=1.05, zorder=zorder + 1)


def draw_grid(ax, x, y, w, h, rows, cols, cell_colors, ec="#FFFFFF", lw=0.65, outer_ec="#B0B8C1", zorder=6):
    cw, ch = w / cols, h / rows
    for r in range(rows):
        for c in range(cols):
            fc = cell_colors[r][c] if isinstance(cell_colors, list) and isinstance(cell_colors[0], list) else (
                cell_colors[r] if isinstance(cell_colors, list) and len(cell_colors) == rows else cell_colors
            )
            ax.add_patch(Rectangle((x + c * cw, y + (rows - 1 - r) * ch), cw, ch, facecolor=fc, edgecolor=ec, lw=lw, zorder=zorder))
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=outer_ec, lw=0.8, zorder=zorder + 1))


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "stix",
    })

    fig = plt.figure(figsize=(16.0, 7.35), dpi=300)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Outer soft-gray rounded frame
    rbox(ax, 0.008, 0.016, 0.984, 0.968, fc="#FFFFFF", ec="#D5DBE1", lw=1.2, r=0.020, zorder=0)

    # ================= TOP ROW: INPUT PILL & SYMBOL LEGEND =================
    rbox(ax, 0.068, 0.896, 0.296, 0.064, fc="#FFF5D6", ec="#D9B76C", lw=1.0, r=0.010, zorder=3)
    ax.text(0.216, 0.928, r"Onboard Sensors: IMU, $\mathbf{q}, \dot{\mathbf{q}}, \mathbf{p}_{\mathrm{cyl}}$, LiDAR $z(\Delta x)$",
            fontsize=8.5, color="#1C2833", ha="center", va="center", fontweight="bold", zorder=4)

    rbox(ax, 0.396, 0.896, 0.580, 0.064, fc="#FFFFFF", ec="#C5CDD6", lw=0.9, r=0.010, zorder=3)
    # 1. Oracle cut-off legend
    thin_arrow(ax, 0.412, 0.928, 0.452, 0.928, color="#222222", lw=1.15)
    ax.plot([0.427, 0.435], [0.916, 0.940], color="#C0392B", lw=1.5, zorder=9)
    ax.text(0.458, 0.928, "Oracle Cut-Off (Deploy)", fontsize=8.3, color="#1C2833", va="center", ha="left", zorder=5)

    # 2. Onboard state tensor swatch
    draw_grid(ax, 0.616, 0.914, 0.052, 0.028, 1, 5, "#D9DDE2", ec="#FFFFFF", outer_ec="#9EA7B0", zorder=5)
    ax.text(0.675, 0.928, "Onboard Tensor", fontsize=8.3, color="#1C2833", va="center", ha="left", zorder=5)

    # 3. Task-space residual swatch
    draw_grid(ax, 0.788, 0.907, 0.052, 0.042, 3, 5, ["#F7DC6F", "#ABEBC6", "#AED6F1"], ec="#FFFFFF", outer_ec="#8E9AA6", zorder=5)
    ax.text(0.847, 0.928, "Task-Space Residual", fontsize=8.3, color="#1C2833", va="center", ha="left", zorder=5)

    # ================= THREE CLEAN DASHED STAGE COLUMNS =================
    stage_boxes = [
        (0.020, 0.036, 0.368, 0.838, "Terrain Perception & Feasibility IAM"),
        (0.398, 0.036, 0.244, 0.838, "Asymmetric Residual Distillation"),
        (0.652, 0.036, 0.328, 0.838, "200 Hz Flat-Back Force Manifold"),
    ]
    for sx, sy, sw, sh, stitle in stage_boxes:
        rbox(ax, sx, sy, sw, sh, fc="none", ec="#5C85B5", lw=1.15, ls="--", r=0.008, zorder=1)
        ax.text(sx + sw * 0.5, sy + 0.022, stitle, fontsize=9.8, fontweight="bold", color="#1A2530", ha="center", va="center", zorder=4)

    # ================= HIGH-LEVEL TOP PIPELINE SPINE =================
    thin_arrow(ax, 0.216, 0.896, 0.216, 0.836, color="#222222", lw=1.2)

    # Stage 1 Top Module
    rbox(ax, 0.145, 0.742, 0.142, 0.092, fc="#CBE5FB", ec="#74A9D8", lw=1.1, r=0.012, zorder=4)
    ax.text(0.216, 0.802, "Physics-Informed", fontsize=8.8, fontweight="bold", color="#15314B", ha="center", va="center", zorder=5)
    ax.text(0.216, 0.772, "IAM & Event Compiler", fontsize=8.8, fontweight="bold", color="#15314B", ha="center", va="center", zorder=5)

    # Dashed pill for Event Graph output
    rbox(ax, 0.318, 0.742, 0.060, 0.092, fc="#FFFFFF", ec="#5C85B5", lw=1.05, ls="--", r=0.010, zorder=4)
    ax.text(0.348, 0.812, "Mode m", fontsize=7.6, fontweight="bold", color="#1C2833", ha="center", va="center", zorder=5)
    ax.text(0.348, 0.788, r"Stop $x_s$", fontsize=7.5, color="#1C2833", ha="center", va="center", zorder=5)
    ax.text(0.348, 0.764, r"Anchor $x_b$", fontsize=7.5, color="#1C2833", ha="center", va="center", zorder=5)
    block_arrow(ax, 0.289, 0.788, 0.316, 0.788, shaft_w=0.013, head_w=0.028, head_l=0.010)

    # Stage 1 -> Stage 2
    block_arrow(ax, 0.380, 0.788, 0.410, 0.788, shaft_w=0.013, head_w=0.028, head_l=0.010)
    ax.text(0.394, 0.818, r"$\mathcal{G}_{\mathrm{ev}}$", fontsize=9.8, fontweight="bold", color="#111111", ha="center", va="center", zorder=8)

    # Stage 2 Top Modules (Mint Green)
    rbox(ax, 0.412, 0.742, 0.088, 0.092, fc="#DFF0D8", ec="#8BB883", lw=1.1, r=0.012, zorder=4)
    ax.text(0.456, 0.806, "Privileged", fontsize=8.3, fontweight="bold", color="#1E4220", ha="center", va="center", zorder=5)
    ax.text(0.456, 0.784, "Teacher", fontsize=8.3, fontweight="bold", color="#1E4220", ha="center", va="center", zorder=5)
    ax.text(0.456, 0.762, r"$\pi_T$ (PPO)", fontsize=8.0, color="#1E4220", ha="center", va="center", zorder=5)

    block_arrow(ax, 0.502, 0.788, 0.530, 0.788, shaft_w=0.012, head_w=0.026, head_l=0.009)
    ax.plot([0.511, 0.517], [0.774, 0.802], color="#C0392B", lw=1.5, zorder=9)
    ax.text(0.515, 0.818, "DAgger", fontsize=7.6, fontweight="bold", color="#922B21", ha="center", va="center", zorder=8)

    rbox(ax, 0.532, 0.742, 0.098, 0.092, fc="#DFF0D8", ec="#8BB883", lw=1.1, r=0.012, zorder=4)
    ax.text(0.581, 0.802, "Onboard Student", fontsize=8.3, fontweight="bold", color="#1E4220", ha="center", va="center", zorder=5)
    ax.text(0.581, 0.772, r"$\pi_S$ (5 Hz)", fontsize=8.3, fontweight="bold", color="#1E4220", ha="center", va="center", zorder=5)

    # Stage 2 -> Stage 3
    block_arrow(ax, 0.632, 0.788, 0.664, 0.788, shaft_w=0.013, head_w=0.028, head_l=0.010)
    ax.text(0.648, 0.818, r"$\Delta\mathbf{a}_t$", fontsize=9.8, fontweight="bold", color="#111111", ha="center", va="center", zorder=8)

    # Stage 3 Top Modules (Soft Peach)
    rbox(ax, 0.666, 0.742, 0.098, 0.092, fc="#FCE2CE", ec="#DDA178", lw=1.1, r=0.012, zorder=4)
    ax.text(0.715, 0.802, "Whole-Body", fontsize=8.4, fontweight="bold", color="#5D2A0C", ha="center", va="center", zorder=5)
    ax.text(0.715, 0.772, "Force Manifold", fontsize=8.4, fontweight="bold", color="#5D2A0C", ha="center", va="center", zorder=5)

    block_arrow(ax, 0.766, 0.788, 0.788, 0.788, shaft_w=0.012, head_w=0.026, head_l=0.009)
    rbox(ax, 0.790, 0.742, 0.062, 0.092, fc="#FCE2CE", ec="#DDA178", lw=1.1, r=0.012, zorder=4)
    ax.text(0.821, 0.802, r"$C^2$ S-Curve", fontsize=7.9, fontweight="bold", color="#5D2A0C", ha="center", va="center", zorder=5)
    ax.text(0.821, 0.772, "& Hold", fontsize=7.9, fontweight="bold", color="#5D2A0C", ha="center", va="center", zorder=5)

    block_arrow(ax, 0.854, 0.788, 0.875, 0.788, shaft_w=0.012, head_w=0.026, head_l=0.009)
    rbox(ax, 0.877, 0.742, 0.050, 0.092, fc="#FCE2CE", ec="#DDA178", lw=1.1, r=0.012, zorder=4)
    ax.text(0.902, 0.802, "200 Hz", fontsize=7.8, fontweight="bold", color="#5D2A0C", ha="center", va="center", zorder=5)
    ax.text(0.902, 0.772, "Servo", fontsize=7.8, fontweight="bold", color="#5D2A0C", ha="center", va="center", zorder=5)

    block_arrow(ax, 0.929, 0.788, 0.945, 0.788, shaft_w=0.011, head_w=0.022, head_l=0.008)
    ax.text(0.961, 0.842, "21-DoF", fontsize=7.8, fontweight="bold", color="#1C2833", ha="center", va="center", zorder=5)
    ax.text(0.961, 0.820, r"$\mathbf{u}_{\mathrm{hyd}}$", fontsize=8.6, fontweight="bold", color="#1C2833", ha="center", va="center", zorder=5)
    rbox(ax, 0.946, 0.760, 0.030, 0.046, fc="#FFFFFF", ec="#95A5A6", lw=0.9, r=0.012, zorder=4)
    ax.add_patch(Circle((0.955, 0.783), 0.0055, facecolor="#F5B7B1", edgecolor="#C0392B", lw=0.7, zorder=5))
    ax.add_patch(Circle((0.967, 0.783), 0.0055, facecolor="#ABEBC6", edgecolor="#1E8449", lw=0.7, zorder=5))

    # ================= DOTTED ZOOM TRAPEZOIDS =================
    ax.plot([0.148, 0.044], [0.742, 0.674], color="#74A9D8", lw=1.0, ls=":", zorder=2)
    ax.plot([0.286, 0.366], [0.742, 0.674], color="#74A9D8", lw=1.0, ls=":", zorder=2)
    ax.plot([0.534, 0.412], [0.742, 0.630], color="#8BB883", lw=1.0, ls=":", zorder=2)
    ax.plot([0.628, 0.626], [0.742, 0.630], color="#8BB883", lw=1.0, ls=":", zorder=2)
    ax.plot([0.668, 0.664], [0.742, 0.674], color="#DDA178", lw=1.0, ls=":", zorder=2)
    ax.plot([0.762, 0.968], [0.742, 0.674], color="#DDA178", lw=1.0, ls=":", zorder=2)

    # ================= STAGE 1 DETAIL PANEL (SKY BLUE) =================
    rbox(ax, 0.034, 0.072, 0.342, 0.602, fc="#EBF5FD", ec="none", r=0.022, zorder=2)

    # Strip 1A: Geometry-Parametric IAM Masking
    rbox(ax, 0.068, 0.496, 0.274, 0.160, fc="#D6EBFC", ec="none", r=0.016, zorder=3)
    ax.text(0.205, 0.511, "Geometry-Parametric IAM Masking", fontsize=8.4, fontweight="bold", color="#15314B", ha="center", va="center", zorder=5)
    rbox(ax, 0.078, 0.530, 0.118, 0.114, fc="#FFFFFF", ec="#8FBCE0", lw=0.9, r=0.010, zorder=4)
    xs = np.linspace(0.088, 0.186, 17)
    ys = np.where((xs >= 0.118) & (xs <= 0.156), 0.614, 0.556)
    ax.fill_between(xs, 0.552, ys, color="#AED6F1", alpha=0.65, zorder=5)
    ax.plot(xs, ys, "-o", color="#1F618D", lw=1.3, ms=2.2, zorder=6)
    ax.text(0.137, 0.631, r"$z(\Delta x) \rightarrow (w, h, \Delta z)$", fontsize=7.4, color="#154360", ha="center", va="center", zorder=6)
    ax.text(0.137, 0.541, "21-pt LiDAR", fontsize=7.0, color="#4A6075", ha="center", va="center", zorder=6)
    thin_arrow(ax, 0.197, 0.587, 0.222, 0.587, color="#222222", lw=1.05)
    mask_cols = [["#AED6F1"], ["#2874A6"], ["#D6EAF8"], ["#D6EAF8"], ["#D6EAF8"], ["#F5B7B1"]]
    draw_grid(ax, 0.224, 0.536, 0.015, 0.102, 6, 1, mask_cols, ec="#FFFFFF", outer_ec="#5D8AA8", zorder=5)
    ax.text(0.231, 0.646, r"$\mathbf{m}$", fontsize=8.0, fontweight="bold", color="#15314B", ha="center", va="center", zorder=6)
    thin_arrow(ax, 0.240, 0.587, 0.264, 0.587, color="#222222", lw=1.05)
    rbox(ax, 0.266, 0.534, 0.066, 0.106, fc="#B9DDF9", ec="#74A9D8", lw=0.9, r=0.012, zorder=4)
    ax.text(0.299, 0.618, "2-Ev", fontsize=7.6, fontweight="bold", color="#15314B", ha="center", va="center", zorder=5)
    ax.text(0.299, 0.594, "4-Ev", fontsize=7.6, color="#15314B", ha="center", va="center", zorder=5)
    ax.text(0.299, 0.570, "Ledge", fontsize=7.6, color="#15314B", ha="center", va="center", zorder=5)
    ax.text(0.299, 0.548, "Veto", fontsize=7.6, color="#922B21", ha="center", va="center", zorder=5)

    # Strip 1B: One-Click Basin Expansion (Phase -1)
    rbox(ax, 0.068, 0.304, 0.274, 0.160, fc="#D6EBFC", ec="none", r=0.016, zorder=3)
    ax.text(0.205, 0.319, "One-Click Basin Expansion (Phase -1)", fontsize=8.4, fontweight="bold", color="#15314B", ha="center", va="center", zorder=5)
    rbox(ax, 0.078, 0.344, 0.078, 0.098, fc="#FEF9E7", ec="#D9B76C", lw=0.9, r=0.010, zorder=4)
    ax.text(0.117, 0.409, "Arbitrary Pose", fontsize=7.4, fontweight="bold", color="#7E5109", ha="center", va="center", zorder=5)
    ax.text(0.117, 0.376, r"$(x_0, y_0, \psi_0, \mathbf{q}_0)$", fontsize=7.4, color="#5D4037", ha="center", va="center", zorder=5)
    thin_arrow(ax, 0.157, 0.393, 0.175, 0.393, color="#222222", lw=1.05)
    rbox(ax, 0.177, 0.344, 0.078, 0.098, fc="#FFFFFF", ec="#74A9D8", lw=0.9, r=0.010, zorder=4)
    ax.text(0.216, 0.409, "Lift & Fold", fontsize=7.4, fontweight="bold", color="#15314B", ha="center", va="center", zorder=5)
    ax.text(0.216, 0.376, "Rev. Ackermann", fontsize=7.1, color="#2C3E50", ha="center", va="center", zorder=5)
    thin_arrow(ax, 0.256, 0.393, 0.272, 0.393, color="#222222", lw=1.05)
    rbox(ax, 0.274, 0.344, 0.058, 0.098, fc="#B9DDF9", ec="#74A9D8", lw=0.9, r=0.010, zorder=4)
    ax.text(0.303, 0.409, "Staged", fontsize=7.5, fontweight="bold", color="#15314B", ha="center", va="center", zorder=5)
    ax.text(0.303, 0.376, "20/20", fontsize=7.8, fontweight="bold", color="#1E8449", ha="center", va="center", zorder=5)

    # Strip 1C: Analytical Event-Graph Compiler
    rbox(ax, 0.068, 0.112, 0.274, 0.160, fc="#D6EBFC", ec="none", r=0.016, zorder=3)
    ax.text(0.205, 0.127, "Analytical Event-Graph Compiler (1.67 ms)", fontsize=8.4, fontweight="bold", color="#15314B", ha="center", va="center", zorder=5)
    rbox(ax, 0.078, 0.152, 0.088, 0.096, fc="#EBF5FB", ec="#74A9D8", lw=0.9, r=0.010, zorder=4)
    ax.text(0.122, 0.216, "Kinematics", fontsize=7.4, fontweight="bold", color="#15314B", ha="center", va="center", zorder=5)
    ax.text(0.122, 0.184, r"$z_{\mathrm{clr}} = h + 0.11$", fontsize=7.4, color="#15314B", ha="center", va="center", zorder=5)
    thin_arrow(ax, 0.167, 0.200, 0.184, 0.200, color="#222222", lw=1.05)
    plus_node(ax, 0.194, 0.200, r=0.0085)
    thin_arrow(ax, 0.203, 0.200, 0.219, 0.200, color="#222222", lw=1.05)
    ev_cols = [["#FADBD8"], ["#F1948A"], ["#E74C3C"], ["#922B21"]]
    draw_grid(ax, 0.221, 0.152, 0.015, 0.096, 4, 1, ev_cols, ec="#FFFFFF", outer_ec="#922B21", zorder=5)
    thin_arrow(ax, 0.237, 0.200, 0.264, 0.200, color="#222222", lw=1.05)
    rbox(ax, 0.266, 0.152, 0.066, 0.096, fc="#B9DDF9", ec="#74A9D8", lw=0.9, r=0.012, zorder=4)
    ax.text(0.299, 0.220, "Front", fontsize=7.5, fontweight="bold", color="#15314B", ha="center", va="center", zorder=5)
    ax.text(0.299, 0.198, "Rear", fontsize=7.5, fontweight="bold", color="#15314B", ha="center", va="center", zorder=5)
    ax.text(0.299, 0.174, r"$\mathcal{G}_{\mathrm{ev}}$", fontsize=8.4, color="#15314B", ha="center", va="center", zorder=5)

    # Branching brackets
    block_arrow(ax, 0.025, 0.384, 0.046, 0.384, shaft_w=0.010, head_w=0.022, head_l=0.008)
    for y_br in (0.576, 0.384, 0.192):
        ax.plot([0.048, 0.056, 0.056, 0.066], [0.384, 0.384, y_br, y_br], color="#2C3E50", lw=1.0, zorder=5)
        ax.plot([0.343, 0.351, 0.351, 0.358], [y_br, y_br, 0.384, 0.384], color="#2C3E50", lw=1.0, zorder=5)
    block_arrow(ax, 0.359, 0.384, 0.381, 0.384, shaft_w=0.010, head_w=0.022, head_l=0.008)

    # ================= STAGE 2 DETAIL PANEL (MINT GREEN) =================
    rbox(ax, 0.408, 0.072, 0.224, 0.560, fc="#EBF7EE", ec="none", r=0.022, zorder=2)
    block_arrow(ax, 0.520, 0.634, 0.520, 0.692, shaft_w=0.013, head_w=0.028, head_l=0.012)

    ax.text(0.454, 0.594, "Task-Space\nResidual", fontsize=8.2, style="italic", fontweight="bold", color="#1E4220", ha="center", va="center", zorder=5)
    draw_grid(ax, 0.494, 0.566, 0.074, 0.056, 3, 6, ["#F7DC6F", "#ABEBC6", "#AED6F1"], ec="#FFFFFF", outer_ec="#7D9B7E", zorder=5)
    ax.text(0.588, 0.594, r"$\Delta\mathbf{a}_t$", fontsize=11.0, fontweight="bold", color="#111111", ha="center", va="center", zorder=5)

    rbox(ax, 0.422, 0.258, 0.196, 0.284, fc="#D7EEDB", ec="#5C9464", lw=1.05, ls="--", r=0.010, zorder=3)

    plus_node(ax, 0.531, 0.524, r=0.0085)
    thin_arrow(ax, 0.531, 0.533, 0.531, 0.564, color="#222222", lw=1.1)

    rbox(ax, 0.478, 0.456, 0.106, 0.044, fc="#EADAF6", ec="#9B7BB5", lw=1.0, r=0.008, zorder=5)
    ax.text(0.531, 0.478, "Bounded Tanh Head", fontsize=7.6, fontweight="bold", color="#3E2152", ha="center", va="center", zorder=6)
    thin_arrow(ax, 0.531, 0.500, 0.531, 0.515, color="#222222", lw=1.05)

    plus_node(ax, 0.531, 0.426, r=0.0085)
    thin_arrow(ax, 0.531, 0.435, 0.531, 0.455, color="#222222", lw=1.05)

    rbox(ax, 0.440, 0.352, 0.162, 0.048, fc="#EADAF6", ec="#9B7BB5", lw=1.0, r=0.008, zorder=5)
    ax.text(0.521, 0.376, r"Temporal MLP ($128 \to 128$)", fontsize=7.8, fontweight="bold", color="#3E2152", ha="center", va="center", zorder=6)
    thin_arrow(ax, 0.531, 0.400, 0.531, 0.417, color="#222222", lw=1.05)

    ax.plot([0.531, 0.608, 0.608, 0.540], [0.426, 0.426, 0.524, 0.524], color="#222222", lw=0.95, zorder=5)
    thin_arrow(ax, 0.548, 0.524, 0.540, 0.524, color="#222222", lw=0.95)

    rbox(ax, 0.434, 0.272, 0.172, 0.044, fc="#FFF5D6", ec="#D9B76C", lw=0.9, r=0.008, zorder=5)
    ax.text(0.520, 0.294, r"$\mathcal{L}_{\mathrm{DAgger}} = \|\pi_S(\mathbf{o}_{t-3:t}^{\mathrm{onb}}) - \pi_T(\mathbf{o}_t^{\mathrm{priv}})\|_2^2$",
            fontsize=7.0, color="#5D4037", ha="center", va="center", zorder=6)
    thin_arrow(ax, 0.520, 0.316, 0.520, 0.351, color="#8D6E63", lw=1.0, ls="--")

    draw_grid(ax, 0.422, 0.156, 0.088, 0.068, 4, 6, ["#D6EAF8", "#E5E8E8", "#FDEBD0", "#D1F2EB"], ec="#FFFFFF", outer_ec="#7F8C8D", zorder=5)
    ax.text(0.466, 0.136, r"$\mathbf{o}_{t-3:t}^{\mathrm{onb}}$ ($4\times 38$D)", fontsize=7.6, fontweight="bold", color="#1C2833", ha="center", va="center", zorder=5)
    thin_arrow(ax, 0.466, 0.224, 0.466, 0.270, color="#222222", lw=1.05)

    draw_grid(ax, 0.534, 0.156, 0.084, 0.068, 3, 5, "#FADBD8", ec="#FFFFFF", outer_ec="#C0392B", zorder=5)
    ax.text(0.576, 0.136, r"$\mathbf{o}_t^{\mathrm{priv}}$ (Train Only)", fontsize=7.4, fontweight="bold", color="#922B21", ha="center", va="center", zorder=5)
    thin_arrow(ax, 0.576, 0.224, 0.576, 0.270, color="#C0392B", lw=1.05)
    ax.plot([0.568, 0.584], [0.240, 0.252], color="#C0392B", lw=1.6, zorder=9)

    block_arrow(ax, 0.466, 0.080, 0.466, 0.120, shaft_w=0.011, head_w=0.024, head_l=0.010)
    ax.text(0.546, 0.098, "Onboard IMU, Encoders,\nPressures & LiDAR", fontsize=7.4, style="italic", color="#1E4220", ha="center", va="center", zorder=5)

    # ================= STAGE 3 DETAIL PANEL (SOFT PEACH) =================
    rbox(ax, 0.662, 0.072, 0.308, 0.602, fc="#FDF1EC", ec="none", r=0.022, zorder=2)
    block_arrow(ax, 0.862, 0.674, 0.862, 0.728, shaft_w=0.013, head_w=0.028, head_l=0.011)

    rbox(ax, 0.674, 0.544, 0.108, 0.098, fc="#FFF5D6", ec="#D9B76C", lw=1.0, r=0.010, zorder=4)
    ax.text(0.728, 0.618, "Flat-Back IK", fontsize=8.0, fontweight="bold", color="#7E5109", ha="center", va="center", zorder=5)
    ax.text(0.728, 0.588, r"$\mathbf{n}_b \perp$ Ground", fontsize=7.7, color="#1C2833", ha="center", va="center", zorder=5)
    ax.text(0.728, 0.560, r"160 kPa ($15.8\times\downarrow$)", fontsize=7.0, fontweight="bold", color="#922B21", ha="center", va="center", zorder=5)

    thin_arrow(ax, 0.728, 0.544, 0.728, 0.494, color="#222222", lw=1.1)

    rbox(ax, 0.674, 0.382, 0.108, 0.110, fc="#FAD9C4", ec="#D6946B", lw=1.0, r=0.010, zorder=4)
    ax.text(0.728, 0.468, "Jacobian Force", fontsize=8.0, fontweight="bold", color="#5D2A0C", ha="center", va="center", zorder=5)
    ax.text(0.728, 0.438, r"$\mathbf{g}_4 + \mathbf{J}_{xz}^\top\mathbf{f}_d$", fontsize=7.9, color="#1C2833", ha="center", va="center", zorder=5)
    ax.text(0.728, 0.406, r"$+\,\mathbf{J}_\theta^\top\tau_{\theta,d}$", fontsize=7.9, color="#1C2833", ha="center", va="center", zorder=5)

    thin_arrow(ax, 0.728, 0.382, 0.728, 0.332, color="#222222", lw=1.1)

    rbox(ax, 0.674, 0.228, 0.108, 0.102, fc="#FAD9C4", ec="#D6946B", lw=1.0, r=0.010, zorder=4)
    ax.text(0.728, 0.304, "Multi-Rate Fusion", fontsize=7.9, fontweight="bold", color="#5D2A0C", ha="center", va="center", zorder=5)
    ax.text(0.728, 0.274, r"5 Hz Residual $\to$", fontsize=7.4, color="#1C2833", ha="center", va="center", zorder=5)
    ax.text(0.728, 0.248, "200 Hz Manifold", fontsize=7.4, fontweight="bold", color="#154360", ha="center", va="center", zorder=5)

    draw_grid(ax, 0.692, 0.128, 0.072, 0.054, 3, 6, ["#F7DC6F", "#ABEBC6", "#AED6F1"], ec="#FFFFFF", outer_ec="#7D9B7E", zorder=5)
    ax.text(0.676, 0.155, r"$\Delta\mathbf{a}_t$", fontsize=9.8, fontweight="bold", color="#111111", ha="center", va="center", zorder=5)
    thin_arrow(ax, 0.728, 0.184, 0.728, 0.226, color="#222222", lw=1.1)
    block_arrow(ax, 0.728, 0.080, 0.728, 0.118, shaft_w=0.010, head_w=0.022, head_l=0.009)
    ax.text(0.848, 0.098, "Task-Space Residual\nModulation (5 Hz to 200 Hz)", fontsize=7.4, style="italic", color="#5D2A0C", ha="center", va="center", zorder=5)

    thin_arrow(ax, 0.783, 0.279, 0.802, 0.279, color="#222222", lw=1.1)
    mat_x, mat_y, mat_w, mat_h = 0.804, 0.140, 0.154, 0.502
    rows_spec = [
        ("Turret (1)",     "#D9DDE2", "#2C3E50", False),
        ("Boom Force",     "#F7DC6F", "#1C2833", True),
        ("Dipper Force",   "#F7DC6F", "#1C2833", True),
        ("Telescope",      "#D9DDE2", "#2C3E50", False),
        ("Shovel Flat",    "#F7DC6F", "#1C2833", True),
        ("Front HFE (2)",  "#ABEBC6", "#1C2833", True),
        ("Rear HFE (2)",   "#ABEBC6", "#1C2833", True),
        ("Wheels (4)",     "#AED6F1", "#1C2833", True),
        ("Steer 0 deg (4)", "#D9DDE2", "#2C3E50", False),
        ("HAA/Fix (4)",    "#D9DDE2", "#2C3E50", False),
    ]
    n_rows = len(rows_spec)
    rh = mat_h / n_rows
    grid_w = 0.082
    lbl_w = mat_w - grid_w
    for i, (rlbl, rcol, tcol, is_mod) in enumerate(rows_spec):
        ry = mat_y + (n_rows - 1 - i) * rh
        cw = grid_w / 4.0
        for c in range(4):
            ax.add_patch(Rectangle((mat_x + c * cw, ry), cw, rh, facecolor=rcol, edgecolor="#FFFFFF", lw=0.7, zorder=5))
        ax.add_patch(Rectangle((mat_x + grid_w, ry), lbl_w, rh, facecolor="#FFFFFF", edgecolor="#DCE1E6", lw=0.7, zorder=5))
        ax.text(mat_x + grid_w + lbl_w * 0.5, ry + rh * 0.5, rlbl,
                fontsize=7.1, fontweight=("bold" if is_mod else "normal"), color=tcol, ha="center", va="center", zorder=6)
    ax.add_patch(Rectangle((mat_x, mat_y), mat_w, mat_h, fill=False, edgecolor="#9EA7B0", lw=0.95, zorder=7))
    ax.text(mat_x + mat_w * 0.5, mat_y + mat_h + 0.015, "21-DoF Allocation", fontsize=7.8, fontweight="bold", color="#5D2A0C", ha="center", va="center", zorder=6)

    fig.savefig(FIG_DIR / "fig1_architecture.png", dpi=300)
    fig.savefig(FIG_DIR / "fig1_architecture.pdf")
    plt.close(fig)
    print("SAVED CVPR/TRO-GRADE fig1_architecture.{png,pdf}!", flush=True)


if __name__ == "__main__":
    main()

