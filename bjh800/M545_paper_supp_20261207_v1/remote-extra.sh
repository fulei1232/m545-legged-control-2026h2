#!/bin/bash
set -eu
cd "$(dirname "$0")"
i=$1
export CUDA_VISIBLE_DEVICES=$i WORKERS=9 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
case $i in
0) done_when=direct_ppo-101; family=oracle; rep=202;;
1) done_when=oracle-101; family=direct_ppo; rep=202;;
2) done_when=direct_struct-101; family=oracle; rep=303;;
3) done_when=nocurr_ars-101; family=direct_ppo; rep=303;;
esac
until test -f trained/$done_when/DONE; do sleep 45; done
exec /media/fulei/M545_paper_supp_20261207_v1/envs/m545-mj312/bin/python -u chain.py "$family" "$rep"
