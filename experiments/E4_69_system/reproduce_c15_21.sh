#!/usr/bin/env bash
# Authorized development data only. OUT must be new. Invoke from repository root.
set -euo pipefail
umask 077
: "${OUT:?absolute output}" "${OLD:?private archive_c914}" "${B1:?C22 segment}" "${FRESH:?C21 measurement}" "${BINDINGS:?project bindings}"
[[ "$OUT" = /* ]]
mkdir "$OUT"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD:$PWD/src:$PWD/E4 v1:$BINDINGS"
(cd "$OLD"; sha256sum --check --quiet SHA256SUMS)
run() {
    local name="$1" cmd="$2"
    shift 2
    local dir="$OUT/$name"
    mkdir "$dir"
    git rev-parse HEAD > "$dir/commit"
    git status -sb > "$dir/status"
    date -u +%FT%TZ > "$dir/start"
    local code=0
    python -Bu -m "experiments.E4_69_system.$cmd" "$dir" "$@" > "$dir/log" 2>&1 || code=$?
    date -u +%FT%TZ > "$dir/end"
    echo "$code" > "$dir/exit"
    if (( code )); then tail -20 "$dir/log"; exit "$code"; fi
    (cd "$dir"; find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
}
run C15 interaction "$OLD/e469natural1" "$OLD/e469uniform1"
run C16 renewal "$B1" "$FRESH"
run C17 extension "$B1" "$FRESH"
run C18 late "$B1" "$FRESH"
run C19 adaptive_run "$B1" "$FRESH"
run C20 tempo "$OLD/e469natural1" "$OLD/e469axes2" "$OLD/e469uniform1"
run C21 adaptive_run "$B1" "$FRESH" compare
