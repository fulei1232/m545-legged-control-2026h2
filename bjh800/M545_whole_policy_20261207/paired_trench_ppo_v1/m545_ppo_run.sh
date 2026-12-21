#!/bin/bash
set -eu
cd /media/fulei/M545_whole_policy_20261207/paired_trench_ppo_v1/map_policy
source /media/fulei/M545_paper_supp_20261207_v1/gpu_physics/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
dir=results/trench_ppo
mkdir -p "$dir"
pids=()
for rank in 0 1 2 3; do
 "$M545_PY" -u trench_ppo_train.py --rank "$rank" > "$dir/seed_$rank.log" 2>&1 &
 pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
"$M545_PY" -u trench_ppo_train.py --workers 36 >"$dir/final.log" 2>&1
