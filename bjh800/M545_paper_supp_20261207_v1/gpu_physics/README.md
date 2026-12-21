# M545 的北京 GPU 物理环境
此目录位于实际 GPFS 挂载 /media/fulei/M545_paper_supp_20261207_v1。/mnt/pfs 在本容器中是 overlay，未用来存储实验。训练环境、下载轮子及其 SHA-256、Warp 与 CUDA 编译缓存、源码、日志和检查点均在同一 GPFS 项目下。
进入项目目录后运行 source gpu_physics/env.sh。M545_PY 指向 envs/m545-mj312/bin/python。MuJoCo 3.12.0、mujoco-warp 3.12.0 及适配 CUDA 12 的 NVIDIA Warp 1.15.0 安装在项目环境；PyTorch 2.10.0+cu129 来自北京机原有系统镜像。仅在此进程使用镜像自带的 CUDA 12.9 forward-compat 库，没有更改宿主机驱动。install.sh、wheels/SHA256SUMS 和 gpu_physics/requirements-local.txt 可用于核查。
## 四卡闭环试验
在同一目录运行：
```bash
source gpu_physics/env.sh
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i PILOT_SEED=$((11300200+i)) PILOT_CAP=128 OPENBLAS_NUM_THREADS=1 "$M545_PY" -u gpu_physics/paired_drive.py >"gpu_physics/logs/recheck-$i.log" 2>&1 &
done
wait
```
每卡运行同图的两种驾驶方式。GPU 计算 200 Hz 物理，20 Hz 冻结控制器在主机上独立闭环反馈；CPU 参考试验使用相同的地图、权重与驾驶方式，并保留真轮载指标。正式论文的主比较固定原生 MuJoCo 后端。GPU 数据必须满足关闭或完成一致、倾角 RMS 差不超过 0.25°、失载占比差不超过 1 个百分点，且接触求解未出现缓存溢出，才可进入进一步等价性评估。仅通过静止承重不足以替代正式测试。
官方包默认每个高度场几何对最多保留 50 个碰撞候选。PILOT_CAP=128 在单个测试进程中增加候选缓存容量，不动高度图、地形分辨率、轮胎或关节，不修改已安装库；默认 50 的结果另存。gpu_physics/logs/ 下分开记录两种计算设置。

## 逐场复核
batch_drives.py 每卡处理不同的留出地图，包含 96 张道路图、两种驾驶方式和 36 张按键地图。原生 MuJoCo 与 GPU 物理各自闭环，所用输入与驾驶时序相同。每图一份 JSON 放在 cross-backend。GPU 对照只用于说明后端差异，论文中对控制算法、消融、载荷的主比较始终固定一个物理后端。
