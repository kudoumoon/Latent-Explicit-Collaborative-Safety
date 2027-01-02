#!/usr/bin/env bash
# Development-only recipe. Use private authorized parent archives and a fresh output.
set -euo pipefail
umask 077
: "${P0_ROOT:?v1 required}" "${M_JOBS:?M parent registry}" "${K_JOBS:?E469 registry}" "${OUT:?fresh absolute path}"
[[ "$OUT" = /* ]]
mkdir "$OUT"
export PYTHONPATH="$PWD:$PWD/src" PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
run() {
    local name="$1" module="$2"
    shift 2
    local dest="$OUT/$name"
    mkdir "$dest"
    git rev-parse HEAD > "$dest/commit"
    git status -sb > "$dest/status"
    date -u +%FT%TZ > "$dest/start"
    local rc=0
    python -Bu -m "experiments.E4_69_system.$module" "$@" > "$dest/log" 2>&1 || rc=$?
    echo "$rc" > "$dest/exit"
    date -u +%FT%TZ > "$dest/end"
    if (( rc )); then tail -20 "$dest/log"; exit "$rc"; fi
    (cd "$dest"; find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
}
run data natural_data "$P0_ROOT" "$OUT/data"
run axes natural_axes "$P0_ROOT" "$OUT/axes"
run paired_homes natural_fit "$OUT/paired_homes" "$OUT/data" "$OUT/axes"
run reversal natural_score "$OUT/reversal" "$OUT/data" "$OUT/paired_homes"
run pair time_pair "$OUT/pair" "$OUT/data" "$OUT/axes"
run uniform uniform "$OUT/uniform" "$OUT/data" "$OUT/pair"
run home residential "$OUT/home" "$M_JOBS" "$K_JOBS"
run grade residential_score "$OUT/grade" "$OUT/home" "$M_JOBS" "$K_JOBS"
run originals originals "$OUT/originals" "$M_JOBS" "$K_JOBS"
(cd "$OUT/originals"; sha256sum --quiet -c SHA256SUMS)
run native requests_native "$OUT/native" "$OUT/originals" "$OUT/grade" "$M_JOBS" "$K_JOBS"
# C12 uses original registry pins, not retrained or re-timed jobs.
run joint natural_joint "$OUT/joint" "$K_JOBS" "$M_JOBS"
