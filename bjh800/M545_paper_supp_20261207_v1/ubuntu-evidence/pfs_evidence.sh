#!/bin/bash
set -eu
cd "$(dirname "$0")"
remote=bja100-4:/media/fulei/M545_paper_supp_20261207_v1/ubuntu-evidence/
rsync -azL --exclude '__pycache__/' --exclude 'remote-trained/' --exclude 'checks/' --exclude 'gpu_physics/' --exclude '*.pid' --exclude 'qa/' --exclude 'rendered/' ./ "$remote"
