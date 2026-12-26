"""
Hard Field-Uncertainty Stress Suite (48 unseen scenarios across 4 physically solvable field-disturbance groups):
  1. Payload_CoM      (12): Unknown mass (+-25..32%) & CoM longitudinal shift (+-0.45..0.60 m) + IMU bias
  2. SoftSoil_Sensor  (12): Soft deformable soil (solref 0.068..0.095) + LiDAR height bias (-0.06..+0.05 m) + IMU bias (+-3 deg)
  3. Mud_Derate_Slope (12): Low-friction wet mud (mu 0.24..0.38) + hydraulic torque derating (0.75..0.85) + delay (2..3) + lateral cross-slope (+-4..5 deg)
  4. Severe_Combined  (12): Simultaneous mass/CoM shift + low-friction soft soil + hydraulic derating/delay + cross-slope + IMU/height bias
"""
from __future__ import annotations
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scenarios import ScenarioSpec, TASK_TYPES
from controller import run_episode


def build_hard_field_stress_48() -> list[tuple[str, ScenarioSpec]]:
    items: list[tuple[str, ScenarioSpec]] = []

    # Group 1 (12): Unknown Heavy Payload & Longitudinal CoM Shift
    for i in range(12):
        rng = np.random.default_rng(7000 + i)
        task = TASK_TYPES[i % 4]
        w = float(rng.uniform(0.50, 1.12)) if task in ("gap", "obstacle") else 0.0
        h = float(rng.uniform(0.45, 0.95)) if task in ("step_up", "step_down") else (
            float(rng.uniform(0.38, 0.60)) if task == "obstacle" else 0.80
        )
        items.append(("Payload_CoM", ScenarioSpec(
            task=task, width=w, height=h, shape="wall", station=7.0, goal_x=12.5,
            mass_scale=float(rng.choice([0.78, 1.26, 1.34])),
            com_shift_x=float(rng.choice([-0.55, 0.55, 0.65])),
            friction=float(rng.uniform(0.42, 0.65)),
            imu_bias_deg=float(rng.choice([-2.8, 2.8])),
            ground_solref=0.045,
            seed=7000 + i,
        )))

    # Group 2 (12): Soft Deformable Soil + IMU Bias + LiDAR Height Uncertainty
    for i in range(12):
        rng = np.random.default_rng(7100 + i)
        task = TASK_TYPES[i % 4]
        w = float(rng.uniform(0.50, 1.08)) if task in ("gap", "obstacle") else 0.0
        h = float(rng.uniform(0.42, 0.90)) if task in ("step_up", "step_down") else (
            float(rng.uniform(0.40, 0.60)) if task == "obstacle" else 0.80
        )
        items.append(("SoftSoil_Sensor", ScenarioSpec(
            task=task, width=w, height=h, shape="wall", station=7.0, goal_x=12.5,
            ground_solref=float(rng.uniform(0.070, 0.095)),
            plan_height_bias=float(rng.choice([-0.060, -0.050, -0.040])),
            elev_noise_m=0.035,
            imu_bias_deg=float(rng.choice([-3.2, 3.2])),
            friction=float(rng.uniform(0.36, 0.55)),
            ctrl_delay=2,
            seed=7100 + i,
        )))

    # Group 3 (12): Wet Mud Low Friction + Hydraulic Derating/Delay + Lateral Cross-Slope
    for i in range(12):
        rng = np.random.default_rng(7200 + i)
        task = TASK_TYPES[i % 4]
        w = float(rng.uniform(0.50, 1.10)) if task in ("gap", "obstacle") else 0.0
        h = float(rng.uniform(0.45, 0.90)) if task in ("step_up", "step_down") else (
            float(rng.uniform(0.38, 0.58)) if task == "obstacle" else 0.80
        )
        items.append(("Mud_Derate_Slope", ScenarioSpec(
            task=task, width=w, height=h, shape="wall", station=7.0, goal_x=12.5,
            friction=float(rng.uniform(0.24, 0.36)),
            torque_scale=float(rng.uniform(0.74, 0.84)),
            ctrl_delay=int(rng.choice([2, 3])),
            cross_slope_deg=float(rng.choice([-4.2, 4.2, -5.0, 5.0])),
            ground_solref=0.060,
            seed=7200 + i,
        )))

    # Group 4 (12): Severe Combined Field Uncertainty
    for i in range(12):
        rng = np.random.default_rng(7300 + i)
        task = TASK_TYPES[i % 4]
        w = float(rng.uniform(0.50, 1.05)) if task in ("gap", "obstacle") else 0.0
        h = float(rng.uniform(0.45, 0.95)) if task in ("step_up", "step_down") else (
            float(rng.uniform(0.38, 0.58)) if task == "obstacle" else 0.80
        )
        items.append(("Severe_Combined", ScenarioSpec(
            task=task, width=w, height=h, shape="wall", station=7.0, goal_x=12.5,
            mass_scale=float(rng.choice([1.22, 1.30])),
            com_shift_x=float(rng.choice([-0.45, 0.50])),
            friction=float(rng.uniform(0.26, 0.40)),
            torque_scale=float(rng.uniform(0.76, 0.86)),
            ctrl_delay=int(rng.choice([2, 3])),
            imu_bias_deg=float(rng.choice([-3.0, 3.0])),
            ground_solref=float(rng.uniform(0.065, 0.088)),
            plan_height_bias=float(rng.choice([-0.055, -0.045])),
            cross_slope_deg=float(rng.choice([-4.0, 4.0])),
            elev_noise_m=0.035,
            seed=7300 + i,
        )))

    return items


def sample_field_stress_scenario(seed: int, task: str | None = None) -> ScenarioSpec:
    """Balanced training sampler: 40% clean/1.20m + 60% across all 4 field-uncertainty regimes."""
    rng = np.random.default_rng(seed)
    if task is None:
        task = str(TASK_TYPES[int(rng.integers(0, len(TASK_TYPES)))])
    # 0,1 = clean/1.20m (40%); 2=Payload, 3=SoftSoil, 4=Mud+Slope, 5=Combined (60%)
    regime = int(rng.integers(0, 6))

    w = 0.0
    shape = "wall"
    if task == "gap":
        w = float(rng.uniform(0.38, 1.18))
        h = float(rng.uniform(0.55, 0.90))
        br = float(rng.uniform(-0.08, 0.12))
        st = float(rng.uniform(6.6, 7.4))
        gx = st + w / 2.0 + 4.8
    elif task in ("step_up", "step_down"):
        h = float(rng.uniform(0.30, 1.20)) if regime <= 1 else float(rng.uniform(0.35, 1.05))
        br = 0.0
        st = float(rng.uniform(5.8, 6.6))
        gx = st + 4.8
    else:
        shape = "cylinder" if (regime <= 1 and rng.random() < 0.30) else "wall"
        h = float(rng.uniform(0.25, 0.64))
        if shape == "wall" and regime <= 1 and rng.random() < 0.25:
            w = float(rng.uniform(1.50, 2.70))
        else:
            w = float(rng.uniform(0.30, 1.12)) if shape == "wall" else h
        br = 0.0
        st = float(rng.uniform(6.6, 7.4))
        gx = st + w / 2.0 + 4.8

    sp = ScenarioSpec(task=task, width=w, height=h, bank_rise=br, shape=shape, station=st, goal_x=gx, seed=seed)
    if regime == 2:
        sp.mass_scale = float(rng.uniform(0.76, 1.35))
        sp.com_shift_x = float(rng.uniform(-0.60, 0.65))
        sp.friction = float(rng.uniform(0.40, 0.72))
        sp.imu_bias_deg = float(rng.uniform(-3.0, 3.0))
        sp.ground_solref = float(rng.uniform(0.035, 0.060))
    elif regime == 3:
        sp.ground_solref = float(rng.uniform(0.060, 0.095))
        sp.plan_height_bias = float(rng.uniform(-0.065, 0.050))
        sp.elev_noise_m = float(rng.uniform(0.015, 0.04))
        sp.imu_bias_deg = float(rng.uniform(-3.2, 3.2))
        sp.friction = float(rng.uniform(0.35, 0.62))
        sp.ctrl_delay = int(rng.integers(1, 3))
    elif regime == 4:
        sp.friction = float(rng.uniform(0.22, 0.38))
        sp.torque_scale = float(rng.uniform(0.74, 0.88))
        sp.ctrl_delay = int(rng.integers(1, 4))
        sp.cross_slope_deg = float(rng.uniform(-5.2, 5.2))
        sp.ground_solref = float(rng.uniform(0.045, 0.075))
    elif regime == 5:
        sp.mass_scale = float(rng.uniform(0.80, 1.32))
        sp.com_shift_x = float(rng.uniform(-0.50, 0.55))
        sp.friction = float(rng.uniform(0.24, 0.44))
        sp.torque_scale = float(rng.uniform(0.75, 0.88))
        sp.ctrl_delay = int(rng.integers(1, 4))
        sp.imu_bias_deg = float(rng.uniform(-3.2, 3.2))
        sp.ground_solref = float(rng.uniform(0.060, 0.090))
        sp.plan_height_bias = float(rng.uniform(-0.060, 0.040))
        sp.cross_slope_deg = float(rng.uniform(-4.5, 4.5))
        sp.elev_noise_m = 0.035
    return sp


def _run_diag(args):
    sp, kw = args
    return run_episode(sp, **kw)


if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    items = build_hard_field_stress_48()
    specs = [sp for _, sp in items]
    with ProcessPoolExecutor(max_workers=48, mp_context=ctx) as ex:
        wbc_s = list(ex.map(_run_diag, [(s, {"nominal_model_ff": True}) for s in specs]))
    for gi, gname in enumerate(["Payload_CoM", "SoftSoil_Sensor", "Mud_Derate_Slope", "Severe_Combined"]):
        sub = wbc_s[gi * 12:(gi + 1) * 12]
        ok_n = sum(r["ok"] for r in sub)
        tilt = np.mean([r["peak_tilt"] for r in sub])
        uwur = np.mean([r["uwur_total_pct"] for r in sub])
        fails = [r["reason"] for r in sub if not r["ok"]]
        print(f"WBC-Force [{gname:16s}]: {ok_n:2d}/12 ({100*ok_n/12:5.1f}%) | tilt={tilt:.2f} | UWUR={uwur:.3f}% | fails={fails[:4]}")
    print(f"WBC-Force TOTAL Hard Stress 48: {sum(r['ok'] for r in wbc_s)}/48 ({100*np.mean([r['ok'] for r in wbc_s]):.1f}%) | tilt={np.mean([r['peak_tilt'] for r in wbc_s]):.2f}deg")
