#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
while [ "$(find results/ood -name '*.jsonl' | wc -l)" != 28 ] || [ "$(cat results/ood/*.jsonl | wc -l)" != 6384 ]; do sleep 15; done
python analyze.py --partial
python plots.py stress
for n in fig12_mechanics fig13_sensing; do
 python /home/ps/.codex/skills/nature-figure/scripts/audit_figure_collisions.py "figures/$n.pdf" --json-out "figures/$n.collisions.json"
done
