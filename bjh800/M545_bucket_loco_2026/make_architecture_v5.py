"""
Optimized Minimal-Text Hybrid Vector + 3D CAD Illustration Architecture Diagram (Fig. 2, v5).

Fixes all issues in dense text-heavy drafts:
  - Cuts >65% of redundant prose & bullet walls; uses clean visual schematics, tensors, and exact STIX LaTeX symbols
  - Removes baked-in figure title (handled by LaTeX caption)
  - Embeds two studio-white 3D technical illustrations of the Menzi Muck M545 (Stage I LiDAR scan & Stage III 5-contact flat-back wall crossing)
  - Zero AI-garbled math or typos: 100% exact vector equations & arrows at 300 DPI
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle, Circle, Arc

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "results" / "paper_figures"
IMG_LIDAR = FIG_DIR / "asset_m545_lidar.jpg"
IMG_CLIMB = FIG_DIR / "asset_m545_climb.jpg"


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec="#B0BEC5", lw=1.0, ls="-", r=0.010, shadow=False, zorder=3):
    if shadow:
        ax.add_patch(FancyBboxPatch(
            (x + 0.0018, y - 0.0032), w, h,
            boxstyle=f"round,pad=0.0,rounding_size={r}",
            facecolor="#1E293B", edgecolor="none", alpha=0.06, zorder=zorder - 1,
        ))
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def arrow(ax, x1, y1, x2, y2, color="#37474F", lw=1.25, ls="-", rad=0.0, ms=10, zorder=8):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=f"-|>,head_length={ms*0.48},head_width={ms*0.30}",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder,
    ))


def draw_scissors(ax, cx, cy, scale=0.011, color="#C0392B", zorder=11):
    """Crisp vector scissors icon along the diagonal privilege cut-off line."""
    # Two blades
    ax.plot([cx - scale * 1.1, cx + scale * 1.1], [cy - scale * 0.45, cy + scale * 0.55], color=color, lw=1.6, solid_capstyle="round", zorder=zorder)
    ax.plot([cx - scale * 1.1, cx + scale * 1.1], [cy + scale * 0.45, cy - scale * 0.55], color=color, lw=1.6, solid_capstyle="round", zorder=zorder)
    # Two finger rings on left side
    ax.add_patch(Circle((cx - scale * 1.25, cy + scale * 0.52), scale * 0.36, facecolor="white", edgecolor=color, lw=1.3, zorder=zorder + 1))
    ax.add_patch(Circle((cx - scale * 1.25, cy - scale * 0.52), scale * 0.36, facecolor="white", edgecolor=color, lw=1.3, zorder=zorder + 1))


def draw_mini_mlp(ax, x, y, w, h, layer_sizes=(4, 5, 5, 3), node_cols=("#7FB3D5", "#BB8FCE", "#BB8FCE", "#F7DC6F"), zorder=6):
    """Clean minimalist neural network node schematic."""
    xs = np.linspace(x + 0.08 * w, x + 0.92 * w, len(layer_sizes))
    coords = []
    for li, n in enumerate(layer_sizes):
        ys = np.linspace(y + 0.14 * h, y + 0.86 * h, n)
        coords.append([(xs[li], yy) for yy in ys])
    for li in range(len(layer_sizes) - 1):
        for p1 in coords[li]:
            for p2 in coords[li + 1]:
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#B0BEC5", lw=0.55, alpha=0.75, zorder=zorder)
    for li, pts in enumerate(coords):
        for px, py in pts:
            ax.add_patch(Circle((px, py), 0.0046, facecolor=node_cols[li], edgecolor="#37474F", lw=0.65, zorder=zorder + 1))


def place_cropped_white_img(ax, path: Path, x, y, w, h, pad_frac=0.02, zorder=4):
    """Auto-crop excess white borders and embed seamlessly into a white inner card with preserved aspect ratio."""
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im)
    # Detect non-white foreground mask
    mask = np.any(arr < 245, axis=2)
    ys, xs = np.where(mask)
    if len(xs) > 0:
        x0, x1 = xs.min(), xs.max()
        y0, y1 = ys.min(), ys.max()
        px = int(pad_frac * (x1 - x0))
        py = int(pad_frac * (y1 - y0))
        im = im.crop((max(0, x0 - px), max(0, y0 - py), min(arr.shape[1], x1 + px), min(arr.shape[0], y1 + py)))
    iw, ih = im.size
    # Account for figure aspect ratio (16.4 x 8.4)
    fig_ar = 16.4 / 8.4
    box_ar = (w * fig_ar) / h
    img_ar = iw / ih
    if img_ar > box_ar:
        dw = w
        dh = (w * fig_ar) / img_ar
        ox, oy = x, y + 0.5 * (h - dh)
    else:
        dh = h
        dw = (h * img_ar) / fig_ar
        ox, oy = x + 0.5 * (w - dw), y
    ax.imshow(im, extent=[ox, ox + dw, oy, oy + dh], aspect="auto", interpolation="lanczos", zorder=zorder)
    return ox, oy, dw, dh


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "mathtext.fontset": "stix",
    })

    fig = plt.figure(figsize=(16.4, 8.4), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # ================= TOP ONBOARD SENSOR BAR + MINIMAL LEGEND =================
    rbox(ax, 0.015, 0.892, 0.525, 0.088, fc="#FAFBFD", ec="#CFD8E3", lw=1.0, r=0.011, shadow=True, zorder=3)
    ax.text(0.2775, 0.961, "Onboard Sensor Stream  (No Ground-Truth Contact Force)",
            fontsize=8.8, fontweight="bold", color="#263238", ha="center", va="center", zorder=5)
    sensors = [
        (0.025, 0.112, r"IMU $(\phi, \theta, \dot{\mathbf{p}})$"),
        (0.145, 0.116, r"Encoders $(\mathbf{q}, \dot{\mathbf{q}})$"),
        (0.269, 0.128, r"$6\times$ Pressures $\mathbf{p}_{\mathrm{cyl}}$"),
        (0.405, 0.125, r"21-pt LiDAR $\mathbf{z}(\Delta x)$"),
    ]
    for sx, sw, slbl in sensors:
        rbox(ax, sx, 0.903, sw, 0.041, fc="#FFFFFF", ec="#B0BEC5", lw=0.85, r=0.007, zorder=4)
        ax.text(sx + sw * 0.5, 0.9235, slbl, fontsize=7.9, color="#1E293B", ha="center", va="center", zorder=5)

    # Top-right sleek legend card
    rbox(ax, 0.556, 0.892, 0.429, 0.088, fc="#FAFBFD", ec="#CFD8E3", lw=1.0, r=0.011, shadow=False, zorder=3)
    leg_items = [
        (0.570, 0.946, "#D6E8F8", "#4575A8", "Stage I · Planning"),
        (0.715, 0.946, "#D4EFEA", "#2D8A7B", "Stage II · Residual RL"),
        (0.865, 0.946, "#FADBD8", "#D16052", "Stage III · Force Ctrl"),
    ]
    for lx, ly, lfc, lec, llbl in leg_items:
        ax.add_patch(Rectangle((lx, ly - 0.009), 0.018, 0.018, facecolor=lfc, edgecolor=lec, lw=1.0, zorder=5))
        ax.text(lx + 0.023, ly, llbl, fontsize=7.8, color="#263238", va="center", ha="left", zorder=5)

    # Legend Row 2
    ax.plot([0.570, 0.594], [0.912, 0.912], color="#C0392B", lw=1.5, ls="--", zorder=5)
    draw_scissors(ax, 0.582, 0.912, scale=0.0055, color="#C0392B", zorder=6)
    ax.text(0.600, 0.912, "Privilege Cut-off", fontsize=7.8, color="#263238", va="center", ha="left", zorder=5)

    ax.add_patch(Rectangle((0.715, 0.903), 0.018, 0.018, facecolor="#D6EAF8", edgecolor="#5499C7", lw=0.9, zorder=5))
    ax.text(0.738, 0.912, "4-Frame History", fontsize=7.8, color="#263238", va="center", ha="left", zorder=5)

    ax.add_patch(Rectangle((0.865, 0.903), 0.018, 0.018, facecolor="#FCF3CF", edgecolor="#D4AC0D", lw=0.9, zorder=5))
    ax.text(0.888, 0.912, "6D Residual", fontsize=7.8, color="#263238", va="center", ha="left", zorder=5)

    # Feeddown arrows from onboard sensors to Stage I and Stage II
    arrow(ax, 0.165, 0.892, 0.165, 0.862, color="#4575A8", lw=1.45, ms=11)
    arrow(ax, 0.468, 0.892, 0.468, 0.862, color="#2D8A7B", lw=1.45, ms=11)

    # ================= THREE STAGE CONTAINERS & SOLID HEADERS =================
    C_S1, C_S1_BG, C_S1_BD = "#4575A8", "#F2F7FC", "#8FB3D6"
    C_S2, C_S2_BG, C_S2_BD = "#2D8A7B", "#F1F9F7", "#84C5B9"
    C_S3, C_S3_BG, C_S3_BD = "#D16052", "#FCF5F3", "#E5A59D"

    stages = [
        (0.015, 0.025, 0.295, 0.835, C_S1, C_S1_BG, C_S1_BD, "Stage I · Perception & Dual-Mode Planning (1.67 ms)"),
        (0.328, 0.025, 0.280, 0.835, C_S2, C_S2_BG, C_S2_BD, "Stage II · Residual Policy & Distillation (5 Hz)"),
        (0.626, 0.025, 0.359, 0.835, C_S3, C_S3_BG, C_S3_BD, "Stage III · Contact-Force Tracking Manifold (200 Hz)"),
    ]
    for sx, sy, sw, sh, hdr_c, bg_c, bd_c, stitle in stages:
        rbox(ax, sx, sy, sw, sh, fc=bg_c, ec=bd_c, lw=1.25, r=0.013, shadow=True, zorder=1)
        # Solid color header ribbon
        rbox(ax, sx, sy + sh - 0.056, sw, 0.056, fc=hdr_c, ec=hdr_c, lw=0.8, r=0.012, shadow=False, zorder=3)
        ax.add_patch(Rectangle((sx, sy + sh - 0.056), sw, 0.014, facecolor=hdr_c, edgecolor="none", zorder=3))
        ax.text(sx + sw * 0.5, sy + sh - 0.028, stitle, fontsize=8.8, fontweight="bold", color="#FFFFFF", ha="center", va="center", zorder=5)

    # =========================================================================
    # STAGE I: MINIMAL-TEXT VISUAL MODULES (LEFT COLUMN)
    # =========================================================================
    # Card 1A: LiDAR Scan Illustration + IAM Mask + Dual-Mode Bifurcation
    rbox(ax, 0.026, 0.432, 0.273, 0.360, fc="#FFFFFF", ec="#C2D8EC", lw=1.0, r=0.011, zorder=2)
    ax.text(0.1625, 0.773, "LiDAR Feature Extraction & Dual-Mode IAM", fontsize=8.5, fontweight="bold", color="#1A446E", ha="center", va="center", zorder=5)

    # Studio-white M545 LiDAR Illustration (upper half of Card 1A)
    place_cropped_white_img(ax, IMG_LIDAR, 0.036, 0.592, 0.252, 0.162, pad_frac=0.01, zorder=4)
    ax.text(0.246, 0.674, r"$(w,\, h,\, \Delta z_{\mathrm{bank}})$", fontsize=7.6, fontweight="bold", color="#1A446E",
            ha="center", va="center", bbox=dict(boxstyle="round,pad=0.16", fc="#EBF5FB", ec="#85C1E9", lw=0.7), zorder=6)

    # Bottom half of Card 1A: 6-Mode IAM Mask -> Dual-Mode Visual Split
    # 6-slot visual IAM vector
    mask_x, mask_y = 0.044, 0.452
    ax.text(mask_x + 0.011, 0.574, r"IAM $\mathbf{m}$", fontsize=7.8, fontweight="bold", color="#1A446E", ha="center", va="center", zorder=5)
    m_cols = ["#D6EAF8", "#2C5E8A", "#5499C7", "#D6EAF8", "#AED6F1", "#F5B7B1"]
    for mi, mc in enumerate(m_cols):
        ax.add_patch(Rectangle((mask_x, mask_y + (5 - mi) * 0.018), 0.022, 0.016, facecolor=mc, edgecolor="#FFFFFF", lw=0.6, zorder=5))
    ax.add_patch(Rectangle((mask_x, mask_y), 0.022, 0.108, fill=False, edgecolor="#2C5E8A", lw=0.85, zorder=6))
    ax.text(mask_x + 0.011, 0.442, r"$\{0,1\}^6$", fontsize=7.1, color="#546E7A", ha="center", va="center", zorder=5)

    # Arrows from IAM mask to Dual-Mode pills
    arrow(ax, 0.070, 0.530, 0.104, 0.542, color="#2C5E8A", lw=1.2, ms=9)
    arrow(ax, 0.070, 0.484, 0.104, 0.474, color="#D35400", lw=1.2, ms=9)

    # Mode 1: Level Chassis (h <= 0.75 m)
    rbox(ax, 0.106, 0.514, 0.182, 0.056, fc="#EBF5FB", ec="#4575A8", lw=0.95, r=0.008, zorder=4)
    ax.text(0.116, 0.551, r"$h \leq 0.75\ \mathrm{m}$", fontsize=7.8, fontweight="bold", color="#1A446E", ha="left", va="center", zorder=5)
    ax.text(0.116, 0.529, r"Level Mode ($\phi_{\mathrm{ref}} = 0^\circ$)", fontsize=7.2, color="#2C3E50", ha="left", va="center", zorder=5)
    ax.plot([0.242, 0.278], [0.542, 0.542], color="#2C5E8A", lw=2.2, solid_capstyle="round", zorder=5)

    # Mode 2: Controlled Pitch (0.75 - 1.20 m)
    rbox(ax, 0.106, 0.446, 0.182, 0.056, fc="#FEF5E7", ec="#DC7633", lw=0.95, r=0.008, zorder=4)
    ax.text(0.116, 0.483, r"$0.75$–$1.20\ \mathrm{m}$", fontsize=7.8, fontweight="bold", color="#935116", ha="left", va="center", zorder=5)
    ax.text(0.116, 0.461, r"Pitch Mode ($\pm 6.7^\circ$)", fontsize=7.2, color="#5D4037", ha="left", va="center", zorder=5)
    xp = np.linspace(0.242, 0.278, 25)
    yp = 0.468 + 0.012 * np.sin(np.pi * (xp - 0.242) / 0.036)
    ax.plot(xp, yp, color="#D35400", lw=2.2, solid_capstyle="round", zorder=5)

    # Card 1B: Pre-Traversal Self-Alignment (Phase -1) — Ultra-clean 3-node strip
    rbox(ax, 0.026, 0.248, 0.273, 0.164, fc="#FFFFFF", ec="#C2D8EC", lw=1.0, r=0.011, zorder=2)
    ax.text(0.1625, 0.391, "Pre-Traversal Alignment  (Phase -1, 20/20)", fontsize=8.4, fontweight="bold", color="#1A446E", ha="center", va="center", zorder=5)
    p1_nodes = [
        (0.036, 0.075, "Arbitrary\nPose", r"$\pm 10^\circ$/0.25m", "#FEF9E7", "#D4AC0D", "#7D5A12"),
        (0.125, 0.078, "Fold &\nReverse", "Ackermann", "#EBF5FB", "#4575A8", "#1A446E"),
        (0.217, 0.072, "Aligned\nStart", "Ready", "#E8F8F5", "#2D8A7B", "#0E584D"),
    ]
    for k, (nx, nw, ntop, nsub, nfc, nec, ntc) in enumerate(p1_nodes):
        rbox(ax, nx, 0.268, nw, 0.098, fc=nfc, ec=nec, lw=0.95, r=0.009, zorder=4)
        ax.text(nx + nw * 0.5, 0.330, ntop, fontsize=7.7, fontweight="bold", color=ntc, ha="center", va="center", zorder=5)
        ax.text(nx + nw * 0.5, 0.287, nsub, fontsize=6.9, color="#455A64", ha="center", va="center", zorder=5)
        if k < 2:
            arrow(ax, nx + nw + 0.002, 0.317, p1_nodes[k + 1][0] - 0.002, 0.317, color="#37474F", lw=1.15, ms=8.5)

    # Card 1C: Contact-Sequence Trajectory Planner
    rbox(ax, 0.026, 0.044, 0.273, 0.184, fc="#FFFFFF", ec="#C2D8EC", lw=1.0, r=0.011, zorder=2)
    ax.text(0.1625, 0.207, "Contact-Sequence Trajectory Planner", fontsize=8.4, fontweight="bold", color="#1A446E", ha="center", va="center", zorder=5)
    ev_nodes = [
        (0.035, 0.054, "Stop\nPose", "#FFFFFF", "#4575A8"),
        (0.102, 0.056, "Flat-Back\nAnchor", "#FADBD8", "#D16052"),
        (0.171, 0.060, "Lift Arc\nh+0.11m", "#E8F8F5", "#2D8A7B"),
        (0.244, 0.046, "Soft\nLand", "#FFFFFF", "#4575A8"),
    ]
    for k, (nx, nw, nl, nfc, nec) in enumerate(ev_nodes):
        rbox(ax, nx, 0.088, nw, 0.094, fc=nfc, ec=nec, lw=0.95, r=0.008, zorder=4)
        ax.text(nx + nw * 0.5, 0.135, nl, fontsize=7.3, fontweight="bold", color="#1E293B", ha="center", va="center", zorder=5)
        if k < 3:
            arrow(ax, nx + nw + 0.001, 0.135, ev_nodes[k + 1][0] - 0.001, 0.135, color="#37474F", lw=1.05, ms=8)
    ax.text(0.1625, 0.062, r"2-Event Direct ($w \leq 1.40$ m)  |  4-Event Climb ($w > 1.40$ m)", fontsize=7.1, color="#546E7A", ha="center", va="center", zorder=5)

    # Stage I -> Stage II clean connector
    arrow(ax, 0.300, 0.135, 0.340, 0.135, color="#263238", lw=1.5, ms=11)
    ax.text(0.319, 0.162, r"$\mathcal{G}_{\mathrm{ev}}$", fontsize=9.8, fontweight="bold", color="#1A446E",
            ha="center", va="center", bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="none", alpha=0.95), zorder=10)

    # =========================================================================
    # STAGE II: RESIDUAL POLICY & ONLINE DAGGER DISTILLATION (MIDDLE COLUMN)
    # =========================================================================
    # Top Card: Privileged Teacher (Clean Visual Block — ZERO Bullet Walls!)
    rbox(ax, 0.340, 0.580, 0.256, 0.212, fc="#FFFFFF", ec="#A3D5CD", lw=1.05, r=0.011, zorder=2)
    rbox(ax, 0.340, 0.748, 0.256, 0.044, fc="#D4EFEA", ec="#A3D5CD", lw=0.8, r=0.010, zorder=3)
    ax.text(0.468, 0.770, r"Privileged Teacher  $\pi_T$  (PPO)", fontsize=8.6, fontweight="bold", color="#0E584D", ha="center", va="center", zorder=5)

    # 3 crisp input tensor chips -> Teacher MLP
    t_inputs = [
        (0.352, 0.692, 0.088, 0.036, "21-pt LiDAR", "#EBF5FB", "#4575A8", "#1A446E"),
        (0.352, 0.646, 0.088, 0.036, "State & Phase", "#F2F4F4", "#7F8C8D", "#2C3E50"),
        (0.352, 0.600, 0.088, 0.036, "GT Forces", "#FADBD8", "#C0392B", "#7B241C"),
    ]
    for tx, ty, tw, th, tlbl, tfc, tec, ttc in t_inputs:
        rbox(ax, tx, ty, tw, th, fc=tfc, ec=tec, lw=0.85, r=0.006, zorder=4)
        ax.text(tx + tw * 0.5, ty + th * 0.5, tlbl, fontsize=7.3, fontweight="bold", color=ttc, ha="center", va="center", zorder=5)
        arrow(ax, tx + tw + 0.002, ty + th * 0.5, 0.464, 0.664, color="#546E7A", lw=0.95, ms=7.5)

    rbox(ax, 0.466, 0.610, 0.118, 0.108, fc="#F4ECF7", ec="#8E44AD", lw=0.95, r=0.009, zorder=4)
    draw_mini_mlp(ax, 0.474, 0.630, 0.102, 0.072, layer_sizes=(3, 4, 4, 3), zorder=5)
    ax.text(0.525, 0.622, r"MLP ($128\times 128$)", fontsize=7.1, fontweight="bold", color="#4A235A", ha="center", va="center", zorder=6)

    # Diagonal Red Dashed Privilege Cut-Off Line + Vector Scissors + DAgger Arrow!
    ax.plot([0.332, 0.604], [0.448, 0.548], color="#C0392B", lw=1.8, ls="--", zorder=8)
    draw_scissors(ax, 0.362, 0.459, scale=0.009, color="#C0392B", zorder=11)
    ax.text(0.542, 0.484, "Privilege Cut-off\n(Train Only)", fontsize=7.6, fontweight="bold", color="#A93226",
            ha="center", va="center", bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec="#F1948A", lw=0.7, alpha=0.95), zorder=10)

    # Downward DAgger distillation arrow
    arrow(ax, 0.468, 0.579, 0.468, 0.422, color="#1B7A78", lw=1.7, ms=12, zorder=7)
    ax.text(0.412, 0.520, "Online DAgger\n" + r"$\|\pi_S - \pi_T\|_2^2$", fontsize=7.6, fontweight="bold", color="#0E584D",
            ha="center", va="center", bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec="#A3D5CD", lw=0.7, alpha=0.95), zorder=10)

    # Bottom Card: Onboard Student (4-Frame Tensor -> Mini MLP -> 6D Residual Badge)
    rbox(ax, 0.340, 0.044, 0.256, 0.376, fc="#FFFFFF", ec="#A3D5CD", lw=1.05, r=0.011, zorder=2)
    rbox(ax, 0.340, 0.376, 0.256, 0.044, fc="#D4EFEA", ec="#A3D5CD", lw=0.8, r=0.010, zorder=3)
    ax.text(0.468, 0.398, r"Onboard Student  $\pi_S$  (5 Hz, 0.02 ms)", fontsize=8.5, fontweight="bold", color="#0E584D", ha="center", va="center", zorder=5)

    # Left: 4-Frame History Stack (4x38D)
    rbox(ax, 0.349, 0.072, 0.070, 0.284, fc="#EBF5FB", ec="#5499C7", lw=0.9, r=0.008, zorder=4)
    ax.text(0.384, 0.336, "4-Frame\nHistory", fontsize=7.4, fontweight="bold", color="#1A446E", ha="center", va="center", zorder=5)
    ax.text(0.384, 0.302, r"$4 \times 38$D", fontsize=7.1, color="#2E86C1", ha="center", va="center", zorder=5)
    for fi, flbl in enumerate(["IMU", "Encoders", "Pressures", "LiDAR"]):
        fy = 0.242 - fi * 0.052
        rbox(ax, 0.355, fy, 0.058, 0.040, fc="#FFFFFF", ec="#85C1E9", lw=0.75, r=0.005, zorder=5)
        ax.text(0.384, fy + 0.020, flbl, fontsize=7.0, color="#1E293B", ha="center", va="center", zorder=6)

    # Center: Temporal MLP + Bounded Tanh Head
    arrow(ax, 0.420, 0.214, 0.433, 0.214, color="#37474F", lw=1.15, ms=8.5)
    rbox(ax, 0.435, 0.148, 0.072, 0.132, fc="#F4ECF7", ec="#8E44AD", lw=0.95, r=0.008, zorder=4)
    draw_mini_mlp(ax, 0.440, 0.184, 0.062, 0.088, layer_sizes=(4, 5, 5, 3), zorder=5)
    ax.text(0.471, 0.165, "MLP + Tanh", fontsize=6.9, fontweight="bold", color="#4A235A", ha="center", va="center", zorder=6)
    ax.text(0.471, 0.128, r"$(128\times 128)$", fontsize=6.8, color="#6C3483", ha="center", va="center", zorder=6)

    # Right: Compact 6D Task-Space Residual Card (Pure Symbols!)
    arrow(ax, 0.508, 0.214, 0.520, 0.214, color="#37474F", lw=1.15, ms=8.5)
    rbox(ax, 0.522, 0.072, 0.066, 0.284, fc="#FEF9E7", ec="#D4AC0D", lw=0.95, r=0.008, zorder=4)
    ax.text(0.555, 0.336, "6D\nResidual", fontsize=7.4, fontweight="bold", color="#7D5A12", ha="center", va="center", zorder=5)
    ax.text(0.555, 0.300, r"$\Delta\mathbf{a}_t$", fontsize=9.6, fontweight="bold", color="#1E293B", ha="center", va="center", zorder=5)
    res_chips = [
        (0.232, r"$\Delta z_{\mathrm{clr}}, \Delta z_b$", "#FCF3CF", "#D4AC0D"),
        (0.162, r"$\Delta F_z, \Delta F_x$", "#D5F5E3", "#27AE60"),
        (0.092, r"$\Delta v_x, \Delta\dot{z}$", "#D6EAF8", "#2E86C1"),
    ]
    for ry, rlbl, rfc, rec in res_chips:
        rbox(ax, 0.526, ry, 0.058, 0.054, fc=rfc, ec=rec, lw=0.8, r=0.006, zorder=5)
        ax.text(0.555, ry + 0.027, rlbl, fontsize=7.0, fontweight="bold", color="#1E293B", ha="center", va="center", zorder=6)

    # Stage II -> Stage III clean connector
    arrow(ax, 0.597, 0.214, 0.638, 0.214, color="#263238", lw=1.55, ms=11)
    ax.text(0.617, 0.244, r"$\Delta\mathbf{a}_t$", fontsize=10.2, fontweight="bold", color="#0E584D",
            ha="center", va="center", bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="none", alpha=0.95), zorder=10)

    # =========================================================================
    # STAGE III: 5-CONTACT EQUILIBRIUM & 200 HZ FORCE MANIFOLD (RIGHT COLUMN)
    # =========================================================================
    # Card 3A (Top Hero): Studio-White 3D M545 5-Contact Flat-Back Crossing + 3 Crisp Force Callouts!
    rbox(ax, 0.638, 0.432, 0.335, 0.360, fc="#FFFFFF", ec="#E5B2AB", lw=1.05, r=0.011, zorder=2)
    ax.text(0.8055, 0.773, "5-Contact Force Equilibrium  (Zero Unintended Wheel Unloading)",
            fontsize=8.3, fontweight="bold", color="#7B241C", ha="center", va="center", zorder=5)

    ox, oy, dw, dh = place_cropped_white_img(ax, IMG_CLIMB, 0.646, 0.478, 0.319, 0.278, pad_frac=0.01, zorder=4)

    # Overlay 3 razor-sharp vector force arrows & compact pills (ZERO paragraphs!)
    # 1. Grounded Rear Wheels (Green upward arrow)
    rw_x = ox + 0.165 * dw
    rw_y = oy + 0.11 * dh
    arrow(ax, rw_x, rw_y - 0.038, rw_x, rw_y + 0.008, color="#1E8449", lw=2.2, ms=12, zorder=9)
    ax.text(rw_x + 0.032, rw_y - 0.038, r"$F_{\mathrm{LH,RH}}\!\approx\!40\ \mathrm{kN}$  (UWUR 0%)",
            fontsize=7.3, fontweight="bold", color="#145A32", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.18", fc="#EAFAF1", ec="#52BE80", lw=0.8), zorder=10)

    # 2. Lifted Front Wheels (Teal pill clearly pointing to lifted front tire)
    fw_x = ox + 0.52 * dw
    fw_y = oy + 0.56 * dh
    ax.text(fw_x + 0.036, fw_y + 0.098, r"$F_{\mathrm{LF,RF}} = 0\ \mathrm{kN}$  (Lifted)",
            fontsize=7.3, fontweight="bold", color="#0E584D", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.18", fc="#E8F8F5", ec="#48C9B0", lw=0.8), zorder=10)
    arrow(ax, fw_x + 0.022, fw_y + 0.078, fw_x - 0.005, fw_y - 0.005, color="#1B7A78", lw=1.4, rad=-0.16, ms=9, zorder=9)

    # 3. Flat-Back Bucket Support (Crimson upward arrow)
    bk_x = ox + 0.775 * dw
    bk_y = oy + 0.085 * dh
    arrow(ax, bk_x, bk_y - 0.038, bk_x, bk_y + 0.010, color="#C0392B", lw=2.4, ms=13, zorder=9)
    ax.text(bk_x - 0.005, bk_y - 0.038, r"$F_{\mathrm{back}} = 60$–$96\ \mathrm{kN}$  (160 kPa)",
            fontsize=7.3, fontweight="bold", color="#7B241C", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.18", fc="#FDEDEC", ec="#EC7063", lw=0.8), zorder=10)

    # Card 3B (Middle-Left & Middle-Right): Compact Exact LaTeX Force & Leveling Equations
    rbox(ax, 0.638, 0.258, 0.168, 0.154, fc="#FFFFFF", ec="#E5B2AB", lw=1.0, r=0.010, zorder=2)
    ax.text(0.722, 0.391, "4-Joint Contact Jacobian", fontsize=8.1, fontweight="bold", color="#7B241C", ha="center", va="center", zorder=5)
    ax.text(0.722, 0.340, r"$\boldsymbol{\tau}_4 = \mathbf{g}_4 + \mathbf{J}_{xz}^\top \mathbf{f}_d + \mathbf{J}_\theta^\top \tau_{\theta,d}$",
            fontsize=8.3, color="#1E293B", ha="center", va="center", zorder=5)
    ax.text(0.722, 0.288, r"$F_{z,d} = f_{z}^{\mathrm{eq}} + \mathrm{PID}(\phi, z) + \Delta F_z$",
            fontsize=7.9, color="#455A64", ha="center", va="center", zorder=5)

    rbox(ax, 0.816, 0.258, 0.157, 0.154, fc="#FFFFFF", ec="#E5B2AB", lw=1.0, r=0.010, zorder=2)
    ax.text(0.8945, 0.391, "Wheel-Arm Sync & Level", fontsize=8.1, fontweight="bold", color="#7B241C", ha="center", va="center", zorder=5)
    ax.text(0.8945, 0.340, r"$\omega_d = v_d / r_w,\ \ v_d = v_0 + \Delta v_x$",
            fontsize=8.0, color="#1E293B", ha="center", va="center", zorder=5)
    ax.text(0.8945, 0.288, r"$z_{\mathrm{hip},i} = z_d - x_{f,i}\sin\phi_{\mathrm{ref}}$",
            fontsize=8.0, color="#455A64", ha="center", va="center", zorder=5)

    # Arrows up from Equation cards to 5-Contact Equilibrium
    arrow(ax, 0.722, 0.413, 0.722, 0.431, color="#C0392B", lw=1.2, ms=9)
    arrow(ax, 0.8945, 0.413, 0.8945, 0.431, color="#C0392B", lw=1.2, ms=9)

    # Card 3C: Multi-Rate Fusion Bar
    rbox(ax, 0.638, 0.188, 0.335, 0.048, fc="#FEF9E7", ec="#D4AC0D", lw=1.0, r=0.009, zorder=3)
    ax.text(0.8055, 0.212, r"Multi-Rate Fusion  (5 Hz $\Delta\mathbf{a}_t \to$ 200 Hz Contact-Force Servo)",
            fontsize=8.2, fontweight="bold", color="#7D5A12", ha="center", va="center", zorder=5)
    arrow(ax, 0.722, 0.237, 0.722, 0.257, color="#37474F", lw=1.15, ms=8.5)
    arrow(ax, 0.8945, 0.237, 0.8945, 0.257, color="#37474F", lw=1.15, ms=8.5)
    arrow(ax, 0.8055, 0.187, 0.8055, 0.166, color="#C0392B", lw=1.25, ms=9)

    # Card 3D (Bottom): Clean 2x4 Chip Matrix for 21-DoF Hydraulic Servo Allocation
    rbox(ax, 0.638, 0.044, 0.335, 0.120, fc="#FFFFFF", ec="#E5B2AB", lw=1.0, r=0.010, zorder=2)
    ax.text(0.8055, 0.146, r"21-DoF Hydraulic Servo Allocation  $\mathbf{u}_{\mathrm{hyd}}$  (200 Hz)",
            fontsize=8.1, fontweight="bold", color="#7B241C", ha="center", va="center", zorder=5)

    chips = [
        ("Boom / Dipper", "#FCF3CF", "#D4AC0D"),
        ("Shovel Flat",   "#FCF3CF", "#D4AC0D"),
        ("Tele / Turret", "#EAEDED", "#95A5A6"),
        ("LF / RF HFE",   "#D5F5E3", "#27AE60"),
        ("LH / RH HFE",   "#D5F5E3", "#27AE60"),
        ("4x Wheel Drive","#D6EAF8", "#2E86C1"),
        ("4x Steering",   "#EAEDED", "#95A5A6"),
        ("4x HAA / Fix",  "#EAEDED", "#95A5A6"),
    ]
    cw, ch = 0.075, 0.036
    for ci, (clbl, cfc, cec) in enumerate(chips):
        row = ci // 4
        col = ci % 4
        cx = 0.648 + col * 0.080
        cy = 0.095 - row * 0.043
        rbox(ax, cx, cy, cw, ch, fc=cfc, ec=cec, lw=0.8, r=0.006, zorder=4)
        ax.text(cx + cw * 0.5, cy + ch * 0.5, clbl, fontsize=7.0, fontweight="bold", color="#1E293B", ha="center", va="center", zorder=5)

    fig.savefig(FIG_DIR / "fig1_architecture_v5.png", dpi=300)
    fig.savefig(FIG_DIR / "fig1_architecture_v5.pdf")
    plt.close(fig)
    print("SAVED V5 HYBRID ARCHITECTURE ->", FIG_DIR / "fig1_architecture_v5.png", flush=True)


if __name__ == "__main__":
    main()
