import sys, subprocess
from pathlib import Path
import numpy as np, mujoco as mj
from scenarios import ScenarioSpec, build_scenario_model
from bucket_kinematics import index_model
from controller import run_episode
from policy_net import load_policy, make_policy_fn
from render_real_m545 import RealM545Renderer, _make_scene_geometry, _compose_video_frame, _font

OUT_DIR = Path(__file__).resolve().parent / "results" / "real_media"
POL = Path(__file__).resolve().parent / "results" / "ppo_multitask_s2026" / "best_policy.npz"

def render_case(out_name: str, spec: ScenarioSpec, title: str, kw: dict):
    pol = make_policy_fn(load_policy(POL), deterministic=True)
    res = run_episode(spec, policy=pol, trace_stride=10, **kw)
    trace = res.pop("trace")
    print(f"[Smooth 1x {out_name}] ok={res['ok']} dur={res['seconds']}s tilt={res['peak_tilt']}deg lw_az={res['lifted_wheel_az_rms']} steer={res['steer_max_deg']}deg", flush=True)
    m, _ = build_scenario_model(spec)
    idx = index_model(m)
    d = mj.MjData(m)
    trench_fn, extras = _make_scene_geometry(spec)
    ren_wide = RealM545Renderer(m, width=1280, height=632, x_range=(-12.0, 26.0), trench_fn=trench_fn, extra_geoms=extras)
    ren_close = RealM545Renderer(m, width=640, height=420, x_range=(-12.0, 26.0), trench_fn=trench_fn, extra_geoms=extras)
    f_lg, f_md, f_sm = _font(21), _font(19), _font(15)
    mp4_path = OUT_DIR / f"{out_name}.mp4"
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", "20", "-i", "-",
         "-c:v", "libx264", "-threads", "4", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4_path)],
        stdin=subprocess.PIPE,
    )
    try:
        for row in trace:
            d.qpos[:] = row["qpos"]
            mj.mj_kinematics(m, d)
            bx, bz = float(d.qpos[0]), float(d.qpos[2])
            aim_w = np.array([0.62 * bx + 0.38 * spec.station, 0.0, bz + 0.35])
            eye_w = aim_w + np.array([-3.4, -12.8, 3.6])
            wide_img = ren_wide.render(d, eye_w, aim_w, fov=36.0, shadow_span=15.0)
            bpos = d.site_xpos[idx["back_site"]].copy()
            aim_c = bpos + np.array([0.0, 0.0, 0.24])
            eye_c = aim_c + np.array([-0.68, -3.55, 0.36])
            close_img = ren_close.render(d, eye_c, aim_c, fov=32.0, shadow_span=6.0)
            proc.stdin.write(_compose_video_frame(wide_img, close_img, title, row, f_lg, f_md, f_sm))
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {out_name}")
    finally:
        ren_wide.close(); ren_close.close()
        if proc.poll() is None: proc.terminate(); proc.wait()
    print(f"  DONE: {mp4_path.name}", flush=True)

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "wall":
        render_case("real_1x_obs_wall", ScenarioSpec(task="obstacle", width=0.85, height=0.46, shape="wall", station=7.0, goal_x=13.5),
                    "M545  /  Concrete Wall (0.85x0.46 m)  [1.0x Real-Time, S-Curve Smooth]", {})
    elif mode == "oneclick":
        render_case("real_1x_oneclick_recovery", ScenarioSpec(task="obstacle", width=0.85, height=0.46, shape="wall", station=7.0, goal_x=13.5),
                    "M545  /  One-Click Auto-Staging (Too Close + Angled -8 deg)  [1.0x Real-Time]",
                    dict(init_x=3.55, init_y=-0.20, init_yaw_deg=-8.0, init_arm_q=[0.35, -0.55, 1.55, 0.35, -0.35]))
