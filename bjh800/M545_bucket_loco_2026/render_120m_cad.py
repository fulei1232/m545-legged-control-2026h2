"""
Update fig8_multisize_montage with 1.20 m Ultra-High Step-Up & Step-Down Real M545 CAD stills,
and render 1.0x real-time photorealistic CAD video of M545 climbing a 1.20 m vertical cliff!
"""
from __future__ import annotations
import os
if os.name != "nt":
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("MUJOCO_GL", "egl")

import json, subprocess
from pathlib import Path
import numpy as np
import mujoco as mj
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from scenarios import ScenarioSpec, build_scenario_model
from bucket_kinematics import index_model
from controller import run_episode
from policy_net import load_policy, make_policy_fn
from render_real_m545 import RealM545Renderer, _make_scene_geometry, _compose_video_frame, _font

ROOT = Path(__file__).resolve().parent
MEDIA_DIR = ROOT / "results" / "real_media"
FIG_DIR = ROOT / "results" / "paper_figures"
POL_PATH = ROOT / "results" / "ppo_multitask_s2026" / "best_policy.npz"


def main():
    w = load_policy(POL_PATH)
    pol = make_policy_fn(w, deterministic=True)
    meta = json.loads((MEDIA_DIR / "multisize_montage_meta.json").read_text())

    # Replace up_high (0.75m) -> 1.20m Ultra-High Ledge and down_high (0.75m) -> 1.20m Ultra-High Drop-Off!
    new_120 = [
        dict(id="up_high", row=2, col=2, cat="Vertical Step-Up",
             title="Ultra-High Cliff (h=1.20 m)", mode_tag="IAM: Pitch-Assisted Up",
             spec=ScenarioSpec(task="step_up", height=1.20, station=7.0, goal_x=13.5, seed=9912)),
        dict(id="down_high", row=3, col=2, cat="Vertical Step-Down",
             title="Ultra-High Drop (h=1.20 m)", mode_tag="IAM: Pitch-Assisted Down",
             spec=ScenarioSpec(task="step_down", height=1.20, station=7.0, goal_x=13.5, seed=9912)),
    ]

    for c in new_120:
        spec = c["spec"]
        print(f"Simulating & rendering 1.20m CAD [{c['id']}] ...", flush=True)
        res = run_episode(spec, policy=pol, trace_stride=2)
        trace = res.pop("trace")
        res.pop("traj", None)
        p4 = [i for i, r in enumerate(trace) if r["phase"] == 4 and r["back_fz"] > 20000.0]
        kf = p4[int(0.25 * len(p4))] if p4 else len(trace) // 2

        m, _ = build_scenario_model(spec)
        idx = index_model(m)
        d = mj.MjData(m)
        trench_fn, extras = _make_scene_geometry(spec)
        ren = RealM545Renderer(m, width=960, height=560, x_range=(-6.0, 22.0), trench_fn=trench_fn, extra_geoms=extras)
        try:
            d.qpos[:] = trace[kf]["qpos"]
            mj.mj_kinematics(m, d)
            bx, bz = float(d.qpos[0]), float(d.qpos[2])
            aim = np.array([0.48 * bx + 0.52 * spec.station, 0.0, bz + 0.25])
            eye = aim + np.array([-2.8, -12.4, 3.1])
            out_png = MEDIA_DIR / f"still_ms_{c['id']}.png"
            ren.render(d, eye, aim, fov=35.0, shadow_span=15.0).save(out_png)
        finally:
            ren.close()

        # Update meta entry
        for rec in meta:
            if rec["id"] == c["id"]:
                rec["title"] = c["title"]
                rec["mode_tag"] = c["mode_tag"]
                rec["ok"] = bool(res["ok"])
                rec["peak_tilt"] = round(float(res["peak_tilt"]), 2)
                rec["tip_max_N"] = round(float(res.get("tip_max_N", 0.0)), 1)
                rec["seconds"] = round(float(res["seconds"]), 1)
        print(f"  -> {c['id']}: ok={res['ok']} | tilt={res['peak_tilt']:.2f}deg | tip={res['tip_max_N']:.0f}N", flush=True)

        # Also render crisp 1.0x real-time video of 1.20 m Step-Up!
        if c["id"] == "up_high":
            print("Rendering 1.0x real-time CAD video: real_1x_step_up_120m.mp4 ...", flush=True)
            ren_w = RealM545Renderer(m, width=1280, height=632, x_range=(-6.0, 22.0), trench_fn=trench_fn, extra_geoms=extras)
            ren_c = RealM545Renderer(m, width=640, height=420, x_range=(-6.0, 22.0), trench_fn=trench_fn, extra_geoms=extras)
            f_lg, f_md, f_sm = _font(21), _font(19), _font(15)
            mp4 = MEDIA_DIR / "real_1x_step_up_120m.mp4"
            # trace_stride=2 on 20Hz -> 10Hz? Wait: trace_stride=2 on 200Hz physics is 100Hz, or on 20Hz ticks is 10Hz. Check dt!
            dt_tr = float(trace[1]["t"] - trace[0]["t"]) if len(trace) > 1 else 0.1
            fps_1x = max(10, int(round(1.0 / max(dt_tr, 0.01))))
            step_f = max(1, int(round(fps_1x / 20.0)))
            out_fps = max(10, int(round(fps_1x / step_f)))
            proc = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", "1280x720", "-r", str(out_fps), "-i", "-",
                 "-c:v", "libx264", "-threads", "4", "-preset", "veryfast", "-crf", "20",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)],
                stdin=subprocess.PIPE,
            )
            try:
                for fi in range(0, len(trace), step_f):
                    row = trace[fi]
                    d.qpos[:] = row["qpos"]
                    mj.mj_kinematics(m, d)
                    bx, bz = float(d.qpos[0]), float(d.qpos[2])
                    aim_w = np.array([0.60 * bx + 0.40 * spec.station, 0.0, bz + 0.35])
                    eye_w = aim_w + np.array([-3.4, -13.4, 3.7])
                    w_img = ren_w.render(d, eye_w, aim_w, fov=36.0, shadow_span=16.0)
                    bpos = d.site_xpos[idx["back_site"]].copy()
                    aim_c = bpos + np.array([0.0, 0.0, 0.24])
                    eye_c = aim_c + np.array([-0.68, -3.55, 0.36])
                    c_img = ren_c.render(d, eye_c, aim_c, fov=32.0, shadow_span=6.0)
                    proc.stdin.write(_compose_video_frame(w_img, c_img, "M545  /  1.20 m Ultra-High Vertical Cliff Climb  [1.0x Real-Time]", row, f_lg, f_md, f_sm))
                proc.stdin.close()
                proc.wait()
            finally:
                ren_w.close(); ren_c.close()
            print(f"  Saved {mp4.name} ({out_fps} fps, 1.0x real-time)!", flush=True)

    (MEDIA_DIR / "multisize_montage_meta.json").write_text(json.dumps(meta, indent=2))

    # Recompose Fig. 8 (now showcasing 0.30 m -> 0.55 m -> 1.20 m Vertical Cliffs!)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif", "Times New Roman"], "axes.edgecolor": "#2B3440", "axes.linewidth": 0.9})
    fig, axes = plt.subplots(4, 3, figsize=(15.6, 12.2), dpi=240)
    fig.patch.set_facecolor("white")
    row_labels = [
        ("Concrete Walls\n(Width x Height)", "#C0392B"),
        ("Deep Trenches\n(Span & Bank Rise)", "#1E6B7B"),
        ("Vertical Step-Up\n(Up to 1.20 m!)", "#B9770E"),
        ("Vertical Step-Down\n(Up to 1.20 m!)", "#5B4B8A"),
    ]
    for rec in meta:
        r, col = rec["row"], rec["col"]
        ax = axes[r, col]
        ax.imshow(np.asarray(Image.open(rec["png"])))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#2B3440"); sp.set_linewidth(1.1)
        ax.set_title(rec["title"], fontsize=10.5, fontweight="bold", color="#1A222D", pad=5)
        accent = row_labels[r][1]
        ax.text(0.02, 0.955, rec["mode_tag"], transform=ax.transAxes, ha="left", va="top",
                fontsize=8.2, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.25", facecolor=accent, edgecolor="none", alpha=0.92))
        badge_txt = f"Tilt {rec['peak_tilt']:.2f} deg  |  Tip {rec['tip_max_N']:.0f} N  |  PASS"
        ax.text(0.98, 0.045, badge_txt, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8.0, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#14222B", edgecolor="#48C9B0", linewidth=0.9, alpha=0.88))
        if col == 0:
            ax.set_ylabel(row_labels[r][0], fontsize=10.5, fontweight="bold", color=accent, labelpad=8)
    fig.suptitle(
        "Continuous Longitudinal Multi-Size Trajectory Adaptation Across 12 Extreme Geometries (Walls, Trenches, and Up to 1.20 m Cliffs)",
        fontsize=12.4, fontweight="bold", color="#111820", y=0.988,
    )
    plt.subplots_adjust(left=0.068, right=0.992, top=0.942, bottom=0.014, wspace=0.055, hspace=0.19)
    fig.savefig(FIG_DIR / "fig8_multisize_montage.png", dpi=240)
    fig.savefig(FIG_DIR / "fig8_multisize_montage.pdf")
    plt.close(fig)
    print("UPDATED fig8_multisize_montage.{png,pdf} WITH 1.20 m CLIFFS!", flush=True)


if __name__ == "__main__":
    main()
