#!/bin/bash
set -eu
cd /media/fulei/M545_whole_policy_20261207/paired_trench_ppo_v1/placement
source /media/fulei/M545_paper_supp_20261207_v1/gpu_physics/env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
while [[ ! -s ../map_policy/results/trench_ppo/test.json ]]; do sleep 4; done
"$M545_PY" -u trench_site_train.py
