#!/bin/bash
set -euo pipefail
here="$(cd "$(dirname "$0")";pwd)"; root="$(dirname "$here")";env="$root/envs/m545-mj312";W="$root/wheels";mkdir -p "$root"/{envs,wheels,cache/pip,cache/warp,cache/cuda,cache/tmp}
export TMPDIR="$root/cache/tmp" PIP_CACHE_DIR="$root/cache/pip" PIP_INDEX_URL=https://pypi.org/simple
export PIP_DISABLE_PIP_VERSION_CHECK=1
/usr/bin/python3 -m venv --system-site-packages "$env"
read -r url sum name < <(/usr/bin/python3 -c "import json; a=json.load(open('$here/warp-source.json'));print(a['browser_download_url'],a['digest'].removeprefix('sha256:'),a['name'])")
if ! test -f "$W/$name"; then curl -fLSs --retry 2 --connect-timeout 6 --max-time 160 "$url" -o "$W/$name.part"; mv "$W/$name.part" "$W/$name"; fi
(cd "$W"; echo "$sum  $name" | sha256sum -c -)
"$env/bin/python" -m pip download --only-binary=:all: --dest "$W" "$W/$name" "mujoco==3.12.0" "mujoco-warp==3.12.0" "numpy==2.2.6"
"$env/bin/python" -m pip install --no-index --find-links "$W" "$W/$name" mujoco==3.12.0 mujoco-warp==3.12.0 numpy==2.2.6
"$env/bin/python" -m pip freeze --local >"$here/requirements-local.txt"
(cd "$W"; sha256sum *.whl > SHA256SUMS)
