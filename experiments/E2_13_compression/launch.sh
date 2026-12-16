#!/usr/bin/env bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
src=experiments/E2_13_compression
git status --short --branch
git rev-parse HEAD
test -z "$(git status --porcelain -- "$src" src/wms tests/test_delayed.py experiments/E2_08_memory)"
out="outputs/E2_13_compression/run_$(date -u +%Y%m%d_%H%M%S_%6N)"
mkdir -p outputs/E2_13_compression
mkdir "$out"
echo "$out"
trap 'rc=$?; date -u -Ins > "$out/ended"; echo "$rc" > "$out/exit_code"' EXIT
date -u -Ins > "$out/started"
{ git status --short --branch; git rev-parse HEAD; python -VV; python -m pip list --disable-pip-version-check; uname -smr; grep -m1 "model name" /proc/cpuinfo; } > "$out/environment.txt"
cp "$src"/{launch.sh,design.md,review.md} "$out/"
sha256sum "$src"/*.* src/wms/*.py experiments/E2_13_delayed/run.py experiments/E2_13_prefix/run.py outputs/E2_13_prefix/run_20261216_141029_222682/{inputs.json,events.csv} tests/test_compression.py experiments/E2_08_memory/scenes.py tests/test_delayed.py > "$out/sources.sha256"
ulimit -v 3145728
exec > "$out/console.log" 2>&1
set -x
timeout 900 taskset -c 0 python -B "$src/run.py" "$out"
timeout 60 taskset -c 0 python -B "$src/summary.py" "$out"
