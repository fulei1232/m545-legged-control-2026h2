# M545 盲走 v2 实验材料索引

归档日期为 2026 年 12 月 7 日。北京训练机的 SSH 别名为 `bja100-4`，归档目录为 `/media/fulei/m545_blind_v2/`。下表给出归档内路径。原始临时目录 `/tmp/m545_blind_v2_126/` 仍保留。

| 要核对的内容 | 归档内路径 | 用途 |
|---|---|---|
| 策略输入、动作与执行器 | `project/actor.py`、`project/drive.py` | 查明策略可见的本体反馈、三组支腿指令以及四腿分配方式 |
| 训练算法和奖励 | `project/train.py`、`project/ppo.py`、`project/trial.py` | 查 ARS 参数扰动、PPO 更新、每回合驾驶指令和回报 |
| 两阶段地形、车辆动力学 | `project/ground_stage1.py`、`project/ground.py`、`project/m545.xml` | 早期课程、最终三档路况和 MuJoCo 物理模型 |
| 最终权重 | `project/blind.npz` | 与 Windows v2 使用的权重相同；旧对照权重是 `project/policy.npy` |
| 模型选择 | `project/select_release.py`、`project/run/selection.json` | 两个候选在相同的 24 张验证地图、每图两种驾驶方式上的选择记录 |
| 入选模型的训练量 | `project/run/summary.json` 中的 `selected_lineage` | 三个入选检查点累计 8,801,854 个控制步、7,152 回合、4,819 张地图。日志计时相加为 673.46 秒，仿真时间为 122.25 小时 |
| 日志与复跑命令 | `project/run/phase1.jsonl`、`phase2.jsonl`、`site_ars.jsonl`、`site_ppo.jsonl`（均在同目录），以及 `project/run/实验说明.txt` | 最近一次验证最佳与最后一轮可能不同。日志时间不含材料准备、候选间的等待和发布测试 |
| 测试协议 | `project/evaluate.py`、`project/manual_test.py` | 路线跟随与无路线反馈的按键重放 |
| 逐场结果 | `project/run/test.json` | `rows` 为 96 张留出地图 × 2 种驾法 × 3 个控制器的 576 条记录；`manual_drives` 为另外 36 张地图 × 3 个控制器的 108 条记录 |
| 结果汇总 | `project/report_run.py`、`project/run/summary.json` | 正文表格应区别道路跟随与自由按键两种测试。对照按相同地图和驾驶方式配对，两条路线共享地图 |
| 北京机原始运行文件 | `original_runs/run1/`、`original_runs/run2/`、`original_runs/site/final3/` | 分别为基础 ARS、初段 PPO 和复杂工地 PPO 候选。中断试跑保存在 `original_runs/site/run3/`，不计入发布链路 |
| 本机复杂工地 ARS | `project/run/site_ars/`、`project/run/candidate_ars.npz` | 实际在 Ubuntu 主机 ps 上完成，此处补齐了北京机没有的训练记录。最终选中该候选 |
| 环境与校验 | `beijing_environment.txt`、`ubuntu_environment.txt`、`SHA256SUMS` | 前两份为归档时的环境版本；可在归档根目录执行 `sha256sum -c SHA256SUMS` 核对文件 |

## 写作时的区分

- 项目使用已有的 ARS 和 PPO。针对 M545 实现的部分包括支腿动作分配、本体观测、轮载与姿态奖励、随机路面及对照测试。
- 数据在线生成。归档保留模型参数、阶段检查点、迭代日志及逐场测试指标，没有保存 880 万步完整的逐帧训练轨迹。NPZ 为策略参数或阶段检查点，不能当作原始训练样本。
- 本轮结果来自 MuJoCo 低速轮行仿真。按键重放是预先生成的按键时序，并非人工驾驶试验。未验证实车，未对单项设计做消融。
- 可视化模型在北京机 `/media/fulei/sim_assets/m545_visual/m545.urdf`；它与训练用的物理 XML 用途不同。研究包未包含外观网格、贴图和 Windows 运行时。素材出处见 `visual_sources.txt`，对外发布前需另行核对许可。
