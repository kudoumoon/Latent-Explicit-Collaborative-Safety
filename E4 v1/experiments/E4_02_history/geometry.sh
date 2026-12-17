#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${E4_OUT:?}" "${CPU_PY:?}"
mkdir "$E4_OUT"
exec >> "$E4_OUT/console.log" 2>&1
finish() {
    rc=$?
    date -u +%FT%TZ > "$E4_OUT/ended"
    printf '%s\n' "$rc" > "$E4_OUT/exit_code"
}
trap finish EXIT
date -u +%FT%TZ > "$E4_OUT/started"
git status --short --branch > "$E4_OUT/status"
git rev-parse HEAD > "$E4_OUT/commit"
test -z "$(git status --porcelain)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
lscpu > "$E4_OUT/hardware"
"$CPU_PY" -c 'import numpy, sys; print(sys.version, numpy.__version__)' > "$E4_OUT/packages"
echo "python -B -m experiments.E4_02_history.geometry" > "$E4_OUT/command"
timeout -k 10s 600 "$CPU_PY" -B -m experiments.E4_02_history.geometry > "$E4_OUT/explicit.jsonl"
test "$(wc -l < "$E4_OUT/explicit.jsonl")" = 36
(cd "$E4_OUT" && sha256sum explicit.jsonl > explicit.sha256)
