#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 REP=401 PHASE=3
for f in clear refit; do
 export FAMILY=$f
 folder=trained/$f-401
 mkdir -p "$folder"
 if [[ ! -f "$folder/ars/DONE" ]]; then
 python -u engine/train.py --rounds 88 --workers 8 --site-init base/blind.npz --out "$folder/ars" >"$folder/train.log"
 touch "$folder/ars/DONE"
 fi
 for set in original fresh; do python -u bench.py "$folder/ars/best.npz" "results/refit/$f-$set.jsonl" "$f-401" --split "$set" --workers 8; done
done
FAMILY=full python -u bench.py base/blind.npz results/refit/blind-fresh.jsonl blind --split fresh --workers 8
