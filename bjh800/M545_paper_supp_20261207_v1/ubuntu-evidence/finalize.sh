#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python analyze.py
python extra_stats.py
python gpu_report.py
python plots.py
D=/home/ps/.codex/skills/nature-figure/scripts
for n in fig11_learning fig12_mechanics fig13_sensing; do
 python "$D/audit_pdf_text.py" "figures/$n.pdf" >"results/$n.text_audit.txt" || true
 python "$D/audit_figure_collisions.py" "figures/$n.pdf" --json-out "figures/$n.collisions.json" >"results/$n.collision_audit.txt" || true
done
python paper.py
