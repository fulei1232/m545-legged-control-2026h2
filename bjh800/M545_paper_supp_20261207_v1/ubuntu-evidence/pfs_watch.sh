#!/bin/bash
set -eu
cd "$(dirname "$0")"
R=/media/fulei/M545_paper_supp_20261207_v1
while true; do
 bash pfs_evidence.sh || true
 if test -f results/DELIVERED; then
   O=$(realpath ../../../outputs)
   rsync -az "$O/M545_盲走底盘调平控制_补实验修订稿.docx" "$O/M545_补实验_数据代码和权重.zip" "bja100-4:$R/manuscripts/" && break
 fi
 sleep 180
done
