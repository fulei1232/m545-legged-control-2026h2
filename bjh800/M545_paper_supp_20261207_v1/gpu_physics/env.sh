# Source this file in bash on the Beijing worker.
M545_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/..";pwd)"
export M545_ROOT
export M545_PY="$M545_ROOT/envs/m545-mj312/bin/python"
export PATH="$M545_ROOT/envs/m545-mj312/bin:$PATH"
export WARP_CACHE_PATH="$M545_ROOT/cache/warp" CUDA_CACHE_PATH="$M545_ROOT/cache/cuda"
export TMPDIR="$M545_ROOT/cache/tmp" PIP_CACHE_DIR="$M545_ROOT/cache/pip"
# Shipped CUDA 12.9 forward-compatibility libraries are selected in this process only.
export LD_LIBRARY_PATH="/usr/local/cuda-12.9/compat:${LD_LIBRARY_PATH:-}"
