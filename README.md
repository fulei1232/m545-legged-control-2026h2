# M545 步履式挖掘机盲走底盘调平与跨沟全身控制 (2026 H2 Archive)

> 针对 M545 四轮足/步履式工程机械，完整归档两大技术线的 MuJoCo 物理仿真源码、大规模压力测试、GPU 物理后端（MuJoCo Warp）复核与论文补实验修订材料：  
> 1. **无视觉盲走底盘调平（`m545_blind_v2` & `M545_paper_supp_20261207_v1`）**：ARS + PPO 两阶段课程、14,364 场补实验（63 组 × 228 场）与完整论文修订稿。  
> 2. **高程图驱动整段规划与跨沟全身控制（`M545_whole_policy_20261207`、`M545_fast_planner_20261207` 等）**：滚动+跨沟双专家选择网络、姿态反馈绕坡与 20-DoF 整机运动学规划。

---

## MuJoCo 物理仿真演示动画

| 复杂崎岖地形盲走底盘调平（RL Rough Terrain） | 连续 A→B 跨沟整段轨迹控制（Continuous A-to-B） |
| :---: | :---: |
| ![M545 崎岖地形](docs/media/m545_rough_terrain.gif) | ![M545 连续A到B](docs/media/m545_continuous_a_to_b.gif) |

| 多目标地图规划与跨沟演示（Goal Maps） | 全程四轮接触回放总览（Whole Route Replay） |
| :---: | :---: |
| ![M545 目标地图](docs/media/m545_goal_maps.gif) | ![全程回放](bjh800/M545_full_horizon_4contact_20261207/M545-WholeRoute-Replay.jpg) |

---

## 论文实验图表与绕坡对比

| 学习曲线与阶段对比（Fig 11） | 轮载与力学特性分析（Fig 12） |
| :---: | :---: |
| ![Fig 11 Learning](bjh800/M545_paper_supp_20261207_v1/ubuntu-evidence/figures/fig11_learning.png) | ![Fig 12 Mechanics](bjh800/M545_paper_supp_20261207_v1/ubuntu-evidence/figures/fig12_mechanics.png) |

| 传感偏置与延迟鲁棒性（Fig 13） | 整机绕坡与姿态反馈对比（`stability_v2`） |
| :---: | :---: |
| ![Fig 13 Sensing](bjh800/M545_paper_supp_20261207_v1/ubuntu-evidence/figures/fig13_sensing.png) | ![Ridge Comparison](bjh800/M545_whole_policy_20261207/stability_v2/release/ridge_comparison.png) |

---

## 一、无视觉盲走底盘调平 (`m545_blind_v2/` & `M545_paper_supp_20261207_v1/`)

### 1. 主评测结果（96 张留出地图 × 2 种驾法 = 192 场道路跟随）
入选发布链路累计训练量：**8,801,854 控制步 / 7,152 回合 / 4,819 张随机地形地图 / 122.25 仿真小时**（验证校验见 `bjh800/m545_blind_v2/SHA256SUMS`）。另有独立 36 张地图 × 3 控制器 = 108 场按键重放测试。

| 控制器 | 完成场数 (/192) | 平均倾角 RMS (°) | 最坏峰值倾角 (°) | 累计失载时间 (s) | 失载占比 (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 固定支腿 | 175 | 6.7249 | 32.9678 | 9,656.90 | 65.34% |
| 解析 PD | 184 | 1.6276 | 25.5117 | 9,642.19 | 66.51% |
| 旧版控制器 | 192 | 1.3382 | 23.7354 | 601.27 | 4.35% |
| 第一阶段 ARS | 192 | 1.3330 | 20.8058 | 452.06 | 3.29% |
| 第二阶段 PPO | 192 | 1.3222 | 20.4943 | 493.49 | 3.59% |
| **发布版 ARS（最终选中 `blind.npz`）** | **192 (100%)** | **1.3198** | **19.8493** | **382.04** | **2.78%** |

### 2. 论文补实验与鲁棒性压力测试（`M545_paper_supp_20261207_v1/`）
- **总评测规模**：主实验 **14,364 场**（63 组 × 228 场，原生 MuJoCo 3.12.0，逐场结果存于 `ubuntu-evidence/tables/episodes.csv.gz`），另加 **228 对**同地图/同指令 MuJoCo Warp GPU 物理后端独立核查（不混合统计）。
- **冻结模型压力测试**（详见 `ubuntu-ps-docs/M545-First-Results.csv`）：覆盖 IMU `1° / 2° / 3°` 偏置、中/重档组合失配，以及 `1–3` 个控制周期支腿指令延迟；在 1–3 周期延迟下仍保持 **192/192 (100%) 完成、失载占比仅 2.83%–3.00%**。
- **边界说明**：本轮结果全部来自 MuJoCo 低速轮行仿真，尚未进行实车验证；按键重放为预生成按键时序，并非人工实时驾驶。

---

## 二、高程图整段轨迹与跨沟控制 (`M545_whole_policy_20261207/` & `M545_fast_planner_20261207/`)

### 1. 整段双专家跨沟策略（`M545_whole_policy_20261207/`）
- **架构**：输入米制高程矩阵与 A/B 世界坐标，单次前向推理同时由**滚动专家**（3 分支 / `stability_v2` 升级为 5 条切线平滑滚动提案）与**跨沟专家**生成整段 20-DoF 参考（四腿升降、轮速、转向、侧摆、回转、动臂、斗杆、伸缩），再由**选择网络**按 MuJoCo 闭环回报在线择优；`stability_v2` 进一步加入底盘姿态反馈限幅修正与绕坡能力。
- **留出评测**：覆盖 96 张分层留出地图（常规随机/加强起伏/侧沟各 32 张）+ 32 张独立斜向错列坑地图（共 128 张）；`stability_v2` 对照 100 张 5 类分层地图 + 4 张固定场景（`before.json` / `after.json` / `report.json`）。
- **独立推理命令**（仅需 Python + NumPy + SciPy + PyTorch，CPU 单线程即可）：
  ```bash
  cd bjh800/M545_whole_policy_20261207/whole_policy   # 或 stability_v2/release
  python plan_file.py results/example.npz route.npz --a 0 0 --b 38 0
  ```

### 2. 工地地形快速规划器（`M545_fast_planner_20261207/rl_site/`）
- 单步 PPO（199,680 整段样本 / 2,048 训练图）从 80 条平滑曲线模板单次前向选路 + 第二阶段 ARS（720 次完整 MuJoCo 回放）学习 13 参数四腿对角补偿。
- 70541 号视频地图逐物理步核查（14,591 次接触检查）：最低轮载 **16.63 kN**，零离地、零非轮体触地。推理：`python infer.py --seed 70541 --out plan.csv`。

---

## 目录结构

```text
m545-legged-control-2026h2/
├── bjh800/
│   ├── m545_blind_v2/                      # 盲走调平完整源码、训练日志、684 场测试记录与 SHA256SUMS
│   ├── M545_paper_supp_20261207_v1/        # 14,364 场补实验证据包、GPU 物理核查、论文修订稿 PDF/DOCX 与图表
│   ├── M545_whole_policy_20261207/         # 整段跨沟策略、stability_v2（绕坡+姿态反馈）、terrain_v3、platform_v4/v5
│   ├── M545_fast_planner_20261207/         # 单次前向快速规划器（rl_site/）
│   ├── M545_full_horizon_4contact_20261207/# 全程四轮接触轨迹 CSV 与回放图
│   ├── M545_single_leg_RL_20261207/        # 单腿混合 RL 技能与诊断脚本
│   └── M545_goal_energy / M545_goal_planner / M545_preview_sim_20261207
├── ubuntu-ps-docs/                         # M545-First-Results.csv、M545-Paper-Experiments.docx、M545-Paper-Fig1-2b.docx
└── docs/media/                             # MuJoCo 崎岖地形、连续 A→B、多目标规划 GIF 演示
```

---

## 关联最终权重（ModelScope Private）
- https://www.modelscope.cn/models/fulei1232/humanoid-wam-gwbc-2026h2 （目录 `m545-legged-policies/`：含 `whole.pt`、`stability_v2/whole.pt`、`blind.npz`）
