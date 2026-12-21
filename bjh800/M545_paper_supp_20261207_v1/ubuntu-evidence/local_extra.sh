#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 WORKERS=8
while [[ ! -f results/ood/mu0.30.jsonl || $(wc -l <results/ood/mu0.30.jsonl) -lt 228 ]]; do sleep 25; done
for fam in nores noschedule; do
 python -u chain.py "$fam" 101
done
