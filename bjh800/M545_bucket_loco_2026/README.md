# M545 21-DoF 铲斗背面平面支撑与统一多任务极端工况闭环 RL 控制 (`M545_bucket_loco_2026`)

独立工程目录，面向 Menzi Muck M545 步履式挖掘机的四大铲斗辅助极端工况：
- **过沟渠（Gap）**：全宽深沟与错岸高差
- **上高台（Step-Up）**：垂直高台攀爬与软着陆
- **下高台 / 陡坎（Step-Down）**：防前翻斗背先探支撑与缓降软着陆
- **跨越高障碍（Obstacle）**：矮墙 / 倒木 / 管道，按障碍高度自适应净空（不盲目抬至最高），物理范围内任意宽度（`0.25–1.40 m` 悬空直跨，`1.40–3.50 m` 宽平顶墙自动切换登台-通行-下台，超物理极限由安全掩码显式拒绝）

## 核心改造
1. **21-DoF 铲斗背面平面支撑（`build_xml.py`, `m545_bucket.xml`, `bucket_kinematics.py`）**：
   - 补建 `J_SHOVEL` 俯仰关节与执行器，按真机液压规格修正大臂/斗杆/伸缩臂力矩上限；
   - 以实心 3D 斗背平面板（`bucket_back_plate`, `1.96 m × 0.50 m`）实现稳定面接触，严格隔离并审计斗尖（`bucket_edge`）与腕部零触地；
   - 实现 3-DoF `(x, z, θ_back)` 斗背法向对齐逆解 + 4 关节雅可比力矩/姿态混合控制。
2. **统一 8 阶段力位控制底座 + 5 Hz 多任务闭环 PPO（`controller.py`, `policy_net.py`, `train_ppo.py`）**：
   - 输入 45 维（含 21 点局部高程剖面、任务与阶段编码、机身姿态、轮载、斗背力与贴合角），输出 6 维连续控制修正；
   - 64 进程 MuJoCo + H800 GPU 执行 40 轮 × 64 场 = 2,560 场三阶段课程学习（含域随机化），权重存至 `results/ppo_multitask/best_policy.npz`。

## 复现命令（`bjh800`）
```bash
cd /media/fulei/m545/m545-legged-control-2026h2/bjh800/M545_bucket_loco_2026
export PYTHONPATH="$PWD:$PWD/.pydeps"

# 1. 生成 21-DoF XML 并运行运动学 + 物理自检
python3 build_xml.py
python3 self_check_bucket.py

# 2. 运行 40 轮三阶段课程多任务 PPO 训练
python3 train_ppo.py --epochs 40 --batch 64 --workers 64 --gpu 0

# 3. 运行 1,244 场完整评测、基线对比、消融实验与压力测试
python3 eval_suite.py --workers 64 --n-per-task 32
```

结果文件位于 `results/ppo_multitask/` 与 `results/eval_suite/`（含 `summary.md`、`summary.json`、`episodes.json`）。
