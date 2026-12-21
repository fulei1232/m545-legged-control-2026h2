# M545 盲走底盘调平　补充实验
本包只记录 M545 的仿真研究。正式部署权重仍为 base/blind.npz。不要把离地惩罚实验权重直接部署到实车。
## 数据入口
- tables/summary.csv、multiseed_summary.csv、multiseed_paired.csv、paired_map_effects.csv、oracle_bootstrap.csv、terrain_tiers.csv、training_resources.csv 分别给出逐组汇总、不确定性和计算资源。
- tables/episodes.csv.gz 每行是一场完整或被终止的评测。road/keys 分别代表道路跟随/按键重放。两个模型在同一地图与同一驾法上配对。loss 单位秒，exposure 单位秒，rms/peak 单位度。空的部件触地字段表示原评测没有记录，不能当作零。
- results/archived.jsonl 及 results/pd_selection.json 是归档模型复评和解析 PD 的验证选参。results/ood 和 results/refit 分别是冻结模型压力测试及后爪改进测试，results/models 为独立重训模型的评测。
- 训练与评测方案在 plan/experiment-protocol.md，结构对照的解释边界在 plan/review。锚定原始训练研究的归档测试表位于 base/test.json。阶段累计步数包含训练采集，不含验证；多个分支共用上游检查点时不能把其步数重复算作发布模型训练成本。
## 复现
环境需 Python、NumPy、MuJoCo 3.12.0、PyTorch 和 SciPy 等；绘图另需 matplotlib、pandas 等，Word 生成需 python-docx。运行 archived.py 复评归档模型。训练使用 chain.py，参数依次是架构代号和整数训练种子。FAMILY 环境变量控制 bench.py 的观测和动作形式，CONDITION 控制工况。原始标定、轮地模型、训练课程代码在 base 与 engine。读取正式结果时使用已有日志，不必覆盖或重启训练。训练用源代码和正式权重仅供复核和仿真。
## 统计口径
道路为 96 张地图各 2 种驾驶，按键为其余 36 张地图；两套任务分别报告。训练种子为 101、202、303，追加后爪微调固定 401；原始训练种子单独列示。地图聚类配对 bootstrap 区间不代表重新训练得到的波动。三对训练种子的双侧符号翻转检验最小可达 p 为 0.25。绘图程序 plots.py 从逐场实测数据与验证日志读取，图中报告基准和区间口径。

## 北京节点与物理后端
PFS 项目位于 /media/fulei/M545_paper_supp_20261207_v1。原生 MuJoCo 与 MuJoCo Warp 均为 3.12.0。项目环境、软件包校验和及编译缓存分别保存在 envs、wheels 与 cache。GPU 后端的安装方法、接触候选容量及独立闭环核查见 gpu_physics/README.md。tables/gpu_paired_cases.csv 与 gpu_backend.csv 单列 228 对同地图、同指令的后端测试。主实验全部采用原生 MuJoCo 物理并在 tables/episodes.csv.gz 中独立列示；不同物理后端的样本不混合统计。

## 修订稿与工作量
manuscripts 中有原输入稿、补实验修订稿及已排版的 PDF。转发阅读可以直接使用后两者。重建时在本包顶层依次运行 python analyze.py、python extra_stats.py、python gpu_report.py、python plots.py，然后运行 M545_OUTPUTS=manuscripts python paper.py。绘图可独立运行；投稿版本另外做过 PDF 文字、碰撞与 Word 分页检查。
主实验 14,364 场（63 组 × 228），另有 228 对物理后端复核。主实验包含归档模型、基线、独立重训、冻结权重压力测试与后爪微调的重复评测，同一张地图会在不同组重复出现。23 组重训结果中有 1 组为追加的残差输出层初始化核查，和预定的跨种子检验分开。读取训练日志时用 training_resources.csv 的 shared_upstream 排除重复计数。单种子消融仅作条件性比较。论文原有的作者、单位及通信地址占位项仍需作者补全。
