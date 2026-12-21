#!/bin/bash
set -eu
cd "$(dirname "$0")"
f=$1; pool=$2
if [[ "$f" == gainonly ]]; then
 until test -f trained/refit-401/ars/DONE; do sleep 20; done
fi
export WORKERS=$pool M545_EXEC_HOST=ps OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python chain.py "$f" 101
# The local full-101 upstream really ran in Beijing; copy its checkpoint and logs as ordinary files.
R=/media/fulei/M545_paper_supp_20261207_v1/trained/$f-101
rsync -azL --exclude=DONE "trained/$f-101/" "bja100-4:$R/"
for stage in s1 s2 ars ppo; do if test -f "trained/$f-101/$stage/DONE"; then ssh -o BatchMode=yes bja100-4 "touch $R/$stage/DONE"; fi; done
ssh -o BatchMode=yes bja100-4 "touch $R/DONE"
