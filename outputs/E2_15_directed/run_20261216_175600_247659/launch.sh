#!/usr/bin/env bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
src=experiments/E2_15_directed
git status --short --branch
git rev-parse HEAD
test -z "$(git status --porcelain -- "$src" src/wms tests/test_directed.py experiments/E2_15_cover/run.py experiments/E2_08_memory experiments/E2_13_delayed)"
out="outputs/E2_15_directed/run_$(date -u +%Y%m%d_%H%M%S_%6N)"
mkdir -p outputs/E2_15_directed
mkdir "$out"
echo "$out"
trap 'rc=$?; date -u -Ins > "$out/ended"; echo "$rc" > "$out/exit_code"' EXIT
date -u -Ins > "$out/started"
{ git status --short --branch; git rev-parse HEAD; python -VV; python -c 'import importlib.metadata as m; print(sorted((d.name, d.version) for d in m.distributions()))'; uname -smr; grep -m1 "model name" /proc/cpuinfo; } > "$out/environment.txt"
cp "$src"/{launch.sh,design.md,review.md} "$out/"
sha256sum "$src"/*.* src/wms/*.py experiments/E2_08_memory/scenes.py experiments/E2_13_delayed/run.py tests/test_directed.py experiments/E2_15_cover/run.py > "$out/sources.sha256"
ulimit -v 3145728
exec > "$out/console.log" 2>&1
set -x
timeout 900 taskset -c 0 python -B "$src/run.py" "$out"
timeout 60 taskset -c 0 python -B "$src/summary.py" "$out"
