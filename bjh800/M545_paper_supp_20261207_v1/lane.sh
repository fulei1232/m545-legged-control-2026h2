#!/bin/bash
set -eu
cd "$(dirname "$0")"
i=$1
export CUDA_VISIBLE_DEVICES=$i WORKERS=9 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
case $i in
0) set -- full/101 nodiag/101 direct_ppo/101;;
1) set -- full/202 nodiag/202 oracle/101;;
2) set -- full/303 nodiag/303 direct_struct/101;;
3) set -- linear/101 gainonly/101 nocurr_ppo/101 nocurr_ars/101;;
esac
for job; do /media/fulei/M545_paper_supp_20261207_v1/envs/m545-mj312/bin/python -u chain.py "$(dirname "$job")" "$(basename "$job")"; done
