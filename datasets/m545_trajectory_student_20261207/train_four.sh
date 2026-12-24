set -eu
base=/mnt/pfs/m545_trajectory_student
cd "$base/m545_whole_route/map_policy"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONPATH="$base/runtime"
dest="$base/student"
mkdir -p "$dest"
python3 train_trajectory_student.py "$base/traces" "$dest" up060 down060 --device cuda:0 >"$dest/gpu0.log" 2>&1 & p0=$!
python3 train_trajectory_student.py "$base/traces" "$dest" up080 down080 --device cuda:1 >"$dest/gpu1.log" 2>&1 & p1=$!
python3 train_trajectory_student.py "$base/traces" "$dest" up150 --device cuda:2 >"$dest/gpu2.log" 2>&1 & p2=$!
python3 train_trajectory_student.py "$base/trench_short" "$dest" trench --device cuda:3 >"$dest/gpu3.log" 2>&1 & p3=$!
for job in "$p0" "$p1" "$p2" "$p3"; do wait "$job"; done
