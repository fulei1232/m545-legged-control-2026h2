#!/bin/bash
set -eu
cd "$(dirname "$0")"
export FAMILY=full CONDITION=nominal OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for m in hold legacy; do python bench.py base/blind.npz "results/controls/$m.jsonl" "$m" --mode "$m" --workers 5; done
