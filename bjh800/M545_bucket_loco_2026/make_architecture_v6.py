"""
Publication-Grade 4-Step Waterfall + Right-Hero 3D M545 Architecture Diagram (v6 — Both CN & EN).

Follows the exact compact, dense, zero-waste 4-step editorial rhythm:
  Step ① (Full-width top row, Steel Blue): Our studio-white M545 LiDAR 3D illustration + 4 tight header-bar cards
  Step ② (Middle-left 62%, Deep Teal + Gold): Privileged Teacher -> Diagonal/Vertical Red Scissors Privilege Cut-off -> Onboard Student -> 6D Residual
  Step ③ (Bottom-left 62%, Terracotta Coral): 4-Joint Contact Jacobian -> Wheel-Arm Sync & Leveling -> 21-DoF Hydraulic Servo (200 Hz)
  Step ④ (Right 37% spanning Rows 2-3, Hero 3D M545): Our studio-white M545 5-contact flat-back wall-crossing 3D illustration + 3 status badges + crisp force callouts + closed-loop feedback arrow!

Zero baked-in "方案二" banner, zero AI garble/typos, 100% exact STIX LaTeX math + Noto Sans CJK SC (CN) / DejaVu Sans (EN) at 300 DPI.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, PathPatch
from matplotlib.path import Path as MPath

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "results" / "paper_figures"
IMG_LIDAR = FIG_DIR / "asset_m545_lidar.jpg"
IMG_CLIMB = FIG_DIR / "asset_m545_climb.jpg"


def card(ax, x, y, w, h, hdr_h, hdr_c, body_fc, ec, title, title_fs=9.2, r=0.011, zorder=3):
    """Crisp rounded card with solid-color top header bar and subtle drop shadow."""
    # Soft drop shadow
    ax.add_patch(FancyBboxPatch(
        (x + 0.0020, y - 0.0036), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor="#1E293B", edgecolor="none", alpha=0.065, zorder=zorder - 1,
    ))
    # Main card body
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=body_fc, edgecolor=ec, linewidth=1.15, zorder=zorder,
    ))
    # Header bar (rounded top, flat bottom)
    ax.add_patch(FancyBboxPatch(
        (x, y + h - hdr_h), w, hdr_h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=hdr_c, edgecolor=hdr_c, linewidth=0.6, zorder=zorder + 1,
    ))
    ax.add_patch(Rectangle(
        (x, y + h - hdr_h), w, min(hdr_h * 0.45, 0.012),
        facecolor=hdr_c, edgecolor="none", zorder=zorder + 1,
    ))
    # Re-draw clean outer border on top
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor="none", edgecolor=ec, linewidth=1.15, zorder=zorder + 2,
    ))
    tcol = "#2C2412" if hdr_c == "#E8BE5A" else "#FFFFFF"
    ax.text(x + w * 0.5, y + h - hdr_h * 0.5, title,
            fontsize=title_fs, fontweight="bold", color=tcol, ha="center", va="center", zorder=zorder + 3)


def step_badge(ax, x, y, num, main_title, sub_title, col="#2C3E50"):
    """Crisp circled step number ①/②/③/④ + bold title + subtle English/subtitle tag."""
    ax.add_patch(Circle((x, y), 0.0115, facecolor="#FFFFFF", edgecolor=col, lw=1.45, zorder=6))
    ax.text(x, y - 0.0005, str(num), fontsize=9.5, fontweight="bold", color=col, ha="center", va="center", zorder=7)
    ax.text(x + 0.017, y, main_title, fontsize=11.0, fontweight="bold", color="#1A2530", ha="left", va="center", zorder=6)
    if sub_title:
        # Compute approx offset based on char count
        is_cjk = any("\u4e00" <= c <= "\u9fff" for c in main_title)
        off = 0.017 + len(main_title) * (0.0135 if is_cjk else 0.0076) + 0.008
        ax.text(x + off, y - 0.0008, sub_title, fontsize=8.4, color="#546E7A", ha="left", va="center", zorder=6)


def arrow(ax, x1, y1, x2, y2, color="#37474F", lw=1.55, ls="-", rad=0.0, ms=12, zorder=8):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=f"-|>,head_length={ms*0.48},head_width={ms*0.30}",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder,
    ))


def ortho_arrow(ax, pts, color="#37474F", lw=1.55, ms=12, zorder=7):
    """Clean orthogonal routed polyline ending in a crisp arrowhead."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, solid_joinstyle="round", solid_capstyle="round", zorder=zorder)
    arrow(ax, pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], color=color, lw=lw, ms=ms, zorder=zorder + 1)


def draw_scissors(ax, cx, cy, scale=0.014, color="#C0392B", zorder=11):
    """Vertical/angled red scissors icon matching the Privilege Cut-off reference."""
    # Blades pointing up-right / up-left
    ax.plot([cx - scale * 0.45, cx + scale * 0.72], [cy - scale * 0.40, cy + scale * 1.15], color=color, lw=2.0, solid_capstyle="round", zorder=zorder)
    ax.plot([cx + scale * 0.45, cx - scale * 0.72], [cy - scale * 0.40, cy + scale * 1.15], color=color, lw=2.0, solid_capstyle="round", zorder=zorder)
    ax.add_patch(Circle((cx - scale * 0.62, cy - scale * 0.80), scale * 0.42, facecolor="white", edgecolor=color, lw=1.7, zorder=zorder + 1))
    ax.add_patch(Circle((cx + scale * 0.62, cy - scale * 0.80), scale * 0.42, facecolor="white", edgecolor=color, lw=1.7, zorder=zorder + 1))
    ax.add_patch(Circle((cx, cy + scale * 0.25), scale * 0.14, facecolor=color, edgecolor="none", zorder=zorder + 2))


def place_cropped_white_img(ax, path: Path, x, y, w, h, pad_frac=0.015, fig_ar=16.0/8.8, zorder=4):
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im)
    mask = np.any(arr < 244, axis=2)
    ys, xs = np.where(mask)
    if len(xs) > 0:
        x0, x1 = xs.min(), xs.max()
        y0, y1 = ys.min(), ys.max()
        px = int(pad_frac * (x1 - x0))
        py = int(pad_frac * (y1 - y0))
        im = im.crop((max(0, x0 - px), max(0, y0 - py), min(arr.shape[1], x1 + px), min(arr.shape[0], y1 + py)))
    iw, ih = im.size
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


def render_arch(lang: str = "cn"):
    is_cn = (lang == "cn")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    if is_cn:
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["Noto Sans CJK SC", "DejaVu Sans"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
        })
    else:
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial"],
            "mathtext.fontset": "stix",
        })

    W_IN, H_IN = 16.0, 8.8
    fig = plt.figure(figsize=(W_IN, H_IN), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Palette matching the refined Morandi reference
    C_S1, C_S1_BG, C_S1_EC = "#3B628A", "#F2F6FA", "#5D80A6"
    C_S2, C_S2_BG, C_S2_EC = "#2E857D", "#F1F8F7", "#52A39B"
    C_GLD, C_GLD_BG, C_GLD_EC = "#E8BE5A", "#FEFBF0", "#D4A43C"
    C_S3, C_S3_BG, C_S3_EC = "#D96B59", "#FDF4F2", "#E28B7D"

    # =========================================================================
    # STEP 1 (TOP FULL-WIDTH ROW): TERRAIN PERCEPTION & DUAL-MODE PLANNING
    # =========================================================================
    if is_cn:
        step_badge(ax, 0.024, 0.954, 1, "【第一步：地形感知与双模态规划】", "Terrain Perception & Dual-Mode Planning (1.67 ms)", C_S1)
    else:
        step_badge(ax, 0.024, 0.954, 1, "Step 1: Terrain Perception & Dual-Mode Planning", "(One-Shot Event Compilation · 1.67 ms)", C_S1)

    # Far-left: Our crisp studio-white M545 LiDAR illustration (PRESERVED!)
    lx, ly, lw, lh = place_cropped_white_img(ax, IMG_LIDAR, 0.016, 0.728, 0.214, 0.192, pad_frac=0.01, fig_ar=W_IN/H_IN, zorder=4)
    ax.text(lx + lw * 0.84, ly + lh * 0.62, r"$(w, h, \Delta z_{\mathrm{bank}})$", fontsize=7.6, fontweight="bold",
            color="#1B4F72", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="#EBF5FB", ec="#85C1E9", lw=0.75), zorder=6)
    ax.text(lx + lw * 0.50, 0.716, ("机载 21 点 LiDAR 扫描" if is_cn else "21-pt Onboard LiDAR Scan"),
            fontsize=7.8, fontweight="bold", color="#37474F", ha="center", va="center", zorder=6)

    # 4 tightly-spaced Step 1 cards flowing left -> right
    y1, h1, hh1 = 0.722, 0.198, 0.044
    c1_specs = [
        (0.244, 0.166,
         "多源机载感知" if is_cn else "Onboard Sensing",
         [
             r"• 21 点 LiDAR 高程 $\mathbf{z}(\Delta x)$" if is_cn else r"• 21-pt LiDAR profile $\mathbf{z}(\Delta x)$",
             r"• 机载 IMU $(\phi, \theta, \dot{\mathbf{p}})$" if is_cn else r"• Onboard IMU $(\phi, \theta, \dot{\mathbf{p}})$",
             r"• 关节编码器 $(\mathbf{q}, \dot{\mathbf{q}})$" if is_cn else r"• Joint encoders $(\mathbf{q}, \dot{\mathbf{q}})$",
             r"• $6\times$ 液压缸压力 $\mathbf{p}_{\mathrm{cyl}}$" if is_cn else r"• $6\times$ cylinder press. $\mathbf{p}_{\mathrm{cyl}}$",
         ]),
        (0.428, 0.172,
         r"动作可行性掩码 $\mathbf{m}\in\{0,1\}^6$" if is_cn else r"Action Mask $\mathbf{m}\in\{0,1\}^6$",
         [
             ("• 6 模态物理可行域门控：" if is_cn else "• 6-mode feasibility gate:"),
             r"  {rolling, direct, step_up,",
             r"   step_down, climb, reject}",
             ("• 超限深沟/断崖安全拒止" if is_cn else "• Safe OOD terrain rejection"),
         ]),
        (0.618, 0.178,
         "自适应双模态决策" if is_cn else "Dual-Mode Decision",
         [
             (r"• $h \leq 0.75\ \mathrm{m} \to$ 水平模式 ($\phi=0^\circ$)" if is_cn else r"• $h \leq 0.75\ \mathrm{m} \to$ Level ($\phi=0^\circ$)"),
             (r"• $0.75$–$1.20\ \mathrm{m} \to$ 俯仰 ($\pm 6.7^\circ$)" if is_cn else r"• $0.75$–$1.20\ \mathrm{m} \to$ Pitch ($\pm 6.7^\circ$)"),
             (r"• $w > 1.40\ \mathrm{m} \to$ 4 事件爬越" if is_cn else r"• $w > 1.40\ \mathrm{m} \to$ 4-event climb"),
             ("• Phase -1 任意位姿预对准" if is_cn else "• Phase -1 pre-alignment (20/20)"),
         ]),
        (0.814, 0.170,
         r"事件轨迹生成 $\mathcal{G}_{\mathrm{ev}}$" if is_cn else r"Event Planner $\mathcal{G}_{\mathrm{ev}}$",
         [
             (r"• 自适应抬轮 $z_{\mathrm{clr}} = h + 0.11\ \mathrm{m}$" if is_cn else r"• Lift arc $z_{\mathrm{clr}} = h + 0.11\ \mathrm{m}$"),
             (r"• 一次性编译耗时 $1.67\ \mathrm{ms}$" if is_cn else r"• One-shot latency: $1.67\ \mathrm{ms}$"),
             (r"• 接触事件序列 $\mathcal{G}_{\mathrm{ev}}=\{e_1,\dots,e_K\}$:" if is_cn else r"• Event graph $\mathcal{G}_{\mathrm{ev}}=\{e_1,\dots,e_K\}$:"),
             "  Stop → Flat-Back → Lift → Land",
         ]),
    ]
    arrow(ax, 0.228, 0.820, 0.243, 0.820, color="#37474F", lw=1.6, ms=11)
    for ci, (cx, cw, ctitle, bullets) in enumerate(c1_specs):
        card(ax, cx, y1, cw, h1, hh1, C_S1, C_S1_BG, C_S1_EC, ctitle, title_fs=9.1)
        by = y1 + h1 - hh1 - 0.024
        for bi, b in enumerate(bullets):
            ax.text(cx + 0.008, by - bi * 0.034, b, fontsize=7.65, color="#1E293B", ha="left", va="center", zorder=6)
        if ci < 3:
            arrow(ax, cx + cw + 0.001, y1 + h1 * 0.5, c1_specs[ci + 1][0] - 0.001, y1 + h1 * 0.5, color="#37474F", lw=1.6, ms=11)

    # Routed arrow from Step 1 (Event Planner) down to Step 2
    ortho_arrow(ax, [(0.899, y1), (0.899, 0.678), (0.112, 0.678), (0.112, 0.616)], color="#37474F", lw=1.55, ms=11)
    ax.text(0.505, 0.692, (r"参考接触事件序列 $\mathcal{G}_{\mathrm{ev}}$" if is_cn else r"Reference Contact-Event Sequence $\mathcal{G}_{\mathrm{ev}}$"),
            fontsize=8.0, fontweight="bold", color="#2C5E8A", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="none"), zorder=9)

    # =========================================================================
    # STEP 2 (MIDDLE-LEFT 61%): ASYMMETRIC DAGGER RESIDUAL NETWORK (5 Hz)
    # =========================================================================
    if is_cn:
        step_badge(ax, 0.024, 0.646, 2, "【第二步：非对称 DAgger 蒸馏残差网络】", "Asymmetric Residual Policy (5 Hz)", C_S2)
    else:
        step_badge(ax, 0.024, 0.646, 2, "Step 2: Asymmetric DAgger Residual Network", "(Task-Space Adaptation · 5 Hz)", C_S2)

    y2, h2, hh2 = 0.398, 0.216, 0.046

    # Card 2A: Privileged Teacher
    card(ax, 0.024, y2, 0.168, h2, hh2, C_S2, C_S2_BG, C_S2_EC,
         r"特权教师网络 $\pi_T(\mathbf{o}_t^{\mathrm{priv}})$" if is_cn else r"Privileged Teacher $\pi_T(\mathbf{o}_t^{\mathrm{priv}})$", title_fs=8.9)
    t_b = [
        ("• 剪切型 PPO 三阶段课程训练" if is_cn else "• Clipped PPO (3-stage curric.)"),
        ("• 特权观测 (45D 仅训练期):" if is_cn else "• Privileged obs (45D, train):"),
        r"  $f_{z,\mathrm{back}},\, f_{z,\mathrm{LF,RF,LH,RH}}$",
        (r"• 贴平误差 $e_{\mathrm{align}}$ 与真实高程" if is_cn else r"• Alignment $e_{\mathrm{align}}$ & true terrain"),
    ]
    for bi, b in enumerate(t_b):
        ax.text(0.032, y2 + h2 - hh2 - 0.026 - bi * 0.037, b, fontsize=7.65, color="#1E293B", ha="left", va="center", zorder=6)

    # Gap between Teacher & Student: DAgger arrow + Red Scissors Privilege Cut-off!
    arrow(ax, 0.193, y2 + h2 * 0.62, 0.285, y2 + h2 * 0.62, color="#1E8449", lw=1.75, ms=12, zorder=8)
    ax.text(0.239, y2 + h2 * 0.80,
            ("在线 DAgger 蒸馏\n" if is_cn else "Online DAgger\n") + r"$\min_\psi \|\pi_S - \pi_T\|_2^2$",
            fontsize=7.4, fontweight="bold", color="#0E584D", ha="center", va="center", zorder=9)
    # Red dashed vertical privilege barrier + scissors
    ax.plot([0.239, 0.239], [y2 + 0.008, y2 + h2 * 0.68], color="#C0392B", lw=1.5, ls="--", zorder=7)
    draw_scissors(ax, 0.239, y2 + 0.105, scale=0.0115, color="#C0392B", zorder=11)
    ax.text(0.239, y2 + 0.042,
            ("特权切断\nPrivilege Cut-off\n(零接触力真值)" if is_cn else "Privilege Cut-off\n(Deploy: Zero GT\nContact Force)"),
            fontsize=7.0, fontweight="bold", color="#A93226", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="#F1948A", lw=0.65, alpha=0.95), zorder=10)

    # Card 2B: Onboard Student
    card(ax, 0.287, y2, 0.168, h2, hh2, C_S2, C_S2_BG, C_S2_EC,
         r"纯机载学生网络 $\pi_S(\mathbf{o}_{t-3:t}^{\mathrm{onb}})$" if is_cn else r"Onboard Student $\pi_S(\mathbf{o}_{t-3:t}^{\mathrm{onb}})$", title_fs=8.8)
    s_b = [
        ("• 4 帧机载传感历史 (152D):" if is_cn else "• 4-frame onboard hist (152D):"),
        r"  IMU, Enc, $6\times \mathbf{p}_{\mathrm{cyl}}$, LiDAR",
        (r"• 时序 MLP ($128\times 128$) + Tanh" if is_cn else r"• Temporal MLP ($128\times 128$)"),
        (r"• 纯机载单核推理 $0.019\ \mathrm{ms}$" if is_cn else r"• Pure onboard CPU: $0.019\ \mathrm{ms}$"),
    ]
    for bi, b in enumerate(s_b):
        ax.text(0.295, y2 + h2 - hh2 - 0.026 - bi * 0.037, b, fontsize=7.65, color="#1E293B", ha="left", va="center", zorder=6)

    # Arrow Student -> 6D Residual
    arrow(ax, 0.456, y2 + h2 * 0.50, 0.474, y2 + h2 * 0.50, color="#37474F", lw=1.6, ms=11)

    # Card 2C: 6D Task-Space Residual (Warm Gold Card)
    card(ax, 0.476, y2, 0.156, h2, hh2, C_GLD, C_GLD_BG, C_GLD_EC,
         r"6 维任务空间残差 $\Delta\mathbf{a}_t\in\mathbb{R}^6$" if is_cn else r"6D Residual $\Delta\mathbf{a}_t\in\mathbb{R}^6$", title_fs=8.7)
    r_b = [
        (r"• 轨迹: $\Delta z_{\mathrm{clr}}, \Delta z_b \in \pm 0.08\ \mathrm{m}$" if is_cn else r"• Traj: $\Delta z_{\mathrm{clr}}, \Delta z_b \in \pm 0.08\ \mathrm{m}$"),
        (r"• 垂向力: $\Delta F_z \in \pm 14\ \mathrm{kN}$" if is_cn else r"• Force: $\Delta F_z \in \pm 14\ \mathrm{kN}$"),
        (r"• 切向力: $\Delta F_x \in \pm 12\ \mathrm{kN}$" if is_cn else r"• Shear: $\Delta F_x \in \pm 12\ \mathrm{kN}$"),
        (r"• 时序: $\Delta v_x, \Delta\dot{z}_{\mathrm{land}}$" if is_cn else r"• Speed: $\Delta v_x, \Delta\dot{z}_{\mathrm{land}}$"),
    ]
    for bi, b in enumerate(r_b):
        ax.text(0.483, y2 + h2 - hh2 - 0.026 - bi * 0.037, b, fontsize=7.55, color="#2C2412", ha="left", va="center", zorder=6)

    # Routed arrow Step 2 (6D Residual) -> Step 3 (4-Joint Contact Jacobian)
    ortho_arrow(ax, [(0.554, y2), (0.554, 0.366), (0.120, 0.366), (0.120, 0.282)], color="#37474F", lw=1.55, ms=11)

    # =========================================================================
    # STEP 3 (BOTTOM-LEFT 61%): WHOLE-BODY CONTACT-JACOBIAN FORCE ALLOCATION (200 Hz)
    # =========================================================================
    if is_cn:
        step_badge(ax, 0.024, 0.326, 3, "【第三步：全身接触雅可比力矩分配】", "Contact-Jacobian Force Allocation (200 Hz)", C_S3)
    else:
        step_badge(ax, 0.024, 0.326, 3, "Step 3: Contact-Jacobian Force Allocation", "(Whole-Body Tracking Manifold · 200 Hz)", C_S3)

    y3, h3, hh3 = 0.058, 0.222, 0.045

    # Card 3A: 4-Joint Contact Jacobian
    card(ax, 0.024, y3, 0.200, h3, hh3, C_S3, C_S3_BG, C_S3_EC,
         "4 关节接触雅可比投影" if is_cn else "4-Joint Contact Jacobian", title_fs=9.0)
    ax.text(0.033, y3 + 0.145, r"$\boldsymbol{\tau}_4 = \mathbf{g}_4(\mathbf{q}) + \mathbf{J}_{xz}^\top\![F_{x,d}, F_{z,d}]^\top\! + \mathbf{J}_\theta^\top\tau_{\theta,d}$",
            fontsize=7.65, color="#1E293B", ha="left", va="center", zorder=6)
    ax.text(0.033, y3 + 0.098, ("• 斗背期望法向力:" if is_cn else "• Desired flat-back normal force:"),
            fontsize=7.6, fontweight="bold", color="#7B241C", ha="left", va="center", zorder=6)
    ax.text(0.033, y3 + 0.062, r"$F_{z,d} = f_{z,\mathrm{back}}^{\mathrm{eq}} + I_\phi + k_\phi s_a \Delta\phi$",
            fontsize=7.65, color="#1E293B", ha="left", va="center", zorder=6)
    ax.text(0.033, y3 + 0.026, r"$\quad\quad\ + k_z \Delta z - d_z\dot{z}_b + \Delta F_z$",
            fontsize=7.65, color="#1E293B", ha="left", va="center", zorder=6)

    arrow(ax, 0.225, y3 + h3 * 0.50, 0.243, y3 + h3 * 0.50, color="#37474F", lw=1.6, ms=11)

    # Card 3B: Wheel-Arm Sync & Active Leveling
    card(ax, 0.245, y3, 0.190, h3, hh3, C_S3, C_S3_BG, C_S3_EC,
         "轮-臂同步与主动调平" if is_cn else "Wheel-Arm Sync & Level", title_fs=9.0)
    ax.text(0.253, y3 + 0.148, ("• 轮-臂速度/滑移同步:" if is_cn else "• Wheel-arm slip sync:"),
            fontsize=7.6, fontweight="bold", color="#7B241C", ha="left", va="center", zorder=6)
    ax.text(0.253, y3 + 0.114, r"  $\omega_d = v_d / r_w,\ \ v_d = v_0 + \Delta v_x$",
            fontsize=7.65, color="#1E293B", ha="left", va="center", zorder=6)
    ax.text(0.253, y3 + 0.072, ("• 共形俯仰与抗侧倾调平:" if is_cn else "• Conformal pitch & roll leveling:"),
            fontsize=7.6, fontweight="bold", color="#7B241C", ha="left", va="center", zorder=6)
    ax.text(0.253, y3 + 0.034, r"  $z_{\mathrm{hip},i}^{\mathrm{ref}} = (z_d+\Delta z_b) - x_{f,i}\sin\phi_{\mathrm{ref}} + \delta_{\mathrm{roll},i}$",
            fontsize=7.25, color="#1E293B", ha="left", va="center", zorder=6)

    arrow(ax, 0.436, y3 + h3 * 0.50, 0.453, y3 + h3 * 0.50, color="#37474F", lw=1.6, ms=11)

    # Card 3C: 21-DoF Hydraulic Servo Allocation
    card(ax, 0.455, y3, 0.177, h3, hh3, C_S3, C_S3_BG, C_S3_EC,
         "21 轴执行器分配与伺服" if is_cn else "21-DoF Hydraulic Servo", title_fs=8.9)
    sv_b = [
        r"• Boom / Dipper   • $4\times$ Wheel Drive",
        r"• Shovel Flat       • $4\times$ Leg HFE",
        r"• Tele / Turret     • $4\times$ Steer / HAA",
        (r"• 输出: $\mathbf{u}_{\mathrm{hyd}} \in \mathbb{R}^{21}$ (200 Hz)" if is_cn else r"• Output: $\mathbf{u}_{\mathrm{hyd}} \in \mathbb{R}^{21}$ (200 Hz)"),
    ]
    for bi, b in enumerate(sv_b):
        ax.text(0.462, y3 + h3 - hh3 - 0.028 - bi * 0.039, b,
                fontsize=(7.45 if bi < 3 else 7.65),
                fontweight=("bold" if bi == 3 else "normal"),
                color=("#7B241C" if bi == 3 else "#1E293B"), ha="left", va="center", zorder=6)

    # Arrow Step 3 -> Step 4 (Excavator)
    arrow(ax, 0.633, y3 + h3 * 0.48, 0.662, y3 + h3 * 0.48, color="#37474F", lw=1.8, ms=12)

    # =========================================================================
    # STEP 4 (RIGHT HERO 35%, SPANNING ROWS 2-3): 5-CONTACT PHYSICAL EQUILIBRIUM
    # =========================================================================
    if is_cn:
        step_badge(ax, 0.662, 0.646, 4, "【第四步：五点平衡物理越障】", "5-Contact Equilibrium", "#263238")
    else:
        step_badge(ax, 0.662, 0.646, 4, "Step 4: 5-Contact Equilibrium", "(Zero Wheel Unloading)", "#263238")

    # 3 crisp metric badges along top-right of Step 4 (exact look of user's reference!)
    badges = [
        (0.662, 0.566, 0.106, ("非预期轮腿空载率\nUWUR = 0.00%" if is_cn else "Wheel Unloading\nUWUR = 0.00%"), "#EAFAF1", "#27AE60", "#145A32"),
        (0.776, 0.566, 0.096, ("载荷不均衡度\nLBI < 8.5%" if is_cn else "Load Imbalance\nLBI < 8.5%"), "#EBF5FB", "#3B628A", "#1B4F72"),
        (0.880, 0.566, 0.104, ("软土承载安全\n160 < 200 kPa" if is_cn else "Soft-Soil Safe\n160 < 200 kPa"), "#FDEDEC", "#D96B59", "#7B241C"),
    ]
    for bx, by, bw, blbl, bfc, bec, btc in badges:
        ax.add_patch(FancyBboxPatch((bx, by), bw, 0.052, boxstyle="round,pad=0.0,rounding_size=0.008",
                                    facecolor=bfc, edgecolor=bec, lw=1.0, zorder=5))
        ax.text(bx + bw * 0.5, by + 0.026, blbl, fontsize=7.35, fontweight="bold", color=btc, ha="center", va="center", zorder=6)

    # HUGE prominent studio-white M545 5-contact flat-back wall-crossing illustration (PRESERVED!)
    ox, oy, dw, dh = place_cropped_white_img(ax, IMG_CLIMB, 0.652, 0.158, 0.336, 0.378, pad_frac=0.01, fig_ar=W_IN/H_IN, zorder=4)

    # Clean, non-overlapping engineering callouts around the 3D M545!
    # 1. Vehicle Weight (top-left above cab)
    ax.text(0.708, 0.506, ("整机自重\n" if is_cn else "Vehicle Weight\n") + r"$mg \approx 143.5\ \mathrm{kN}$",
            fontsize=7.6, fontweight="bold", color="#263238", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.16", fc="#F8F9F9", ec="#95A5A6", lw=0.75), zorder=9)
    arrow(ax, 0.742, 0.486, ox + 0.39 * dw, oy + 0.72 * dh, color="#546E7A", lw=1.3, ms=9, zorder=8)

    # 2. Lifted Front Axle (top-right pointing cleanly to lifted front tires)
    ax.text(0.922, 0.506, ("前轮悬空 (100% 卸荷)\n" if is_cn else "Lifted Front Axle\n") + r"$F_{\mathrm{LF,RF}} = 0\ \mathrm{kN}$",
            fontsize=7.6, fontweight="bold", color="#0E584D", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.16", fc="#E8F8F5", ec="#2E857D", lw=0.8), zorder=9)
    arrow(ax, 0.870, 0.482, ox + 0.57 * dw, oy + 0.50 * dh, color="#2E857D", lw=1.45, rad=-0.12, ms=9.5, zorder=8)

    # 3. Grounded Rear Wheels (bottom-left green upward force arrow)
    rw_x, rw_y = ox + 0.175 * dw, oy + 0.12 * dh
    arrow(ax, rw_x, rw_y - 0.068, rw_x, rw_y + 0.005, color="#1E8449", lw=2.5, ms=13, zorder=9)
    ax.text(rw_x + 0.025, 0.088, ("后轮对称承载\n" if is_cn else "Grounded Rear Axle\n") + r"$F_{\mathrm{LH,RH}} \approx 40\ \mathrm{kN}\ (\geq 2\ \mathrm{kN})$",
            fontsize=7.6, fontweight="bold", color="#145A32", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.18", fc="#EAFAF1", ec="#27AE60", lw=0.85), zorder=10)

    # 4. Flat-Back Bucket Support (bottom-right crimson upward force arrow)
    bk_x, bk_y = ox + 0.775 * dw, oy + 0.085 * dh
    arrow(ax, bk_x, bk_y - 0.062, bk_x, bk_y + 0.008, color="#C0392B", lw=2.6, ms=14, zorder=9)
    ax.text(bk_x - 0.015, 0.088, ("斗背平面支撑\n" if is_cn else "Flat-Back Support\n") + r"$F_{\mathrm{back}} = 60$–$96\ \mathrm{kN}\ (160\ \mathrm{kPa})$",
            fontsize=7.6, fontweight="bold", color="#7B241C", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.18", fc="#FDEDEC", ec="#D96B59", lw=0.85), zorder=10)

    # Clean curved closed-loop state-feedback arrow from Step 4 back up to Step 1 (Dual-Mode Decision)
    arrow(ax, 0.808, 0.658, 0.745, 0.720, color="#2C3E50", lw=1.7, rad=0.22, ms=11, zorder=9)
    ax.text(0.812, 0.694, ("闭环状态反馈" if is_cn else "Closed-Loop Feedback"),
            fontsize=7.5, fontweight="bold", color="#37474F", ha="left", va="center", zorder=9)

    out_stem = f"fig1_architecture_v6_{lang}"
    fig.savefig(FIG_DIR / f"{out_stem}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{out_stem}.pdf")
    plt.close(fig)
    print(f"SAVED {out_stem}.png & .pdf", flush=True)


if __name__ == "__main__":
    render_arch("cn")
    render_arch("en")
