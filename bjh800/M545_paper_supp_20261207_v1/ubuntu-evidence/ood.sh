#!/bin/bash
set -eu
cd "$(dirname "$0")"
export FAMILY=full OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 
for c in nominal extended_0 folded_500 extended_500 folded_1000 extended_1000 folded_1500 extended_1500 bias1 bias2 bias3 imu0.1 imu0.3 imu0.5 enc0.1 enc0.3 enc0.5 delay1 delay2 delay3 lag0.20 lag0.25 lag0.30 mu0.55 mu0.425 mu0.30; do 
 CONDITION=$c python -u bench.py base/blind.npz results/ood/$c.jsonl blind --workers 17
done
