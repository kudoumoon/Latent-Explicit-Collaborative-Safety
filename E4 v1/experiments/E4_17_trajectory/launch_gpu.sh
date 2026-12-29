#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${E4_OUT:?}" "${GPU_PY:?}"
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
: "${PANEL:?}" "${CUDA_VISIBLE_DEVICES:?}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cmp "$PANEL/commit" "$E4_OUT/commit"
test "$(cat "$PANEL/exit_code")" = 0
(cd "$PANEL/scored"; sha256sum -c --quiet ../scored.sha256)
(cd "$PANEL/rays"; sha256sum -c --quiet ../scored/rays.sha256)
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=name,driver_version,memory.free --format=csv > "$E4_OUT/hardware"
test "$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader |wc -l)" = 0
test "$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 8192
"$GPU_PY" -B -c 'import sys,numpy,torch;print(sys.version,numpy.__version__,torch.__version__)' > "$E4_OUT/packages"
args=(-B -m experiments.E4_17_trajectory.gpu)
printf '%q ' "$GPU_PY" "${args[@]}" > "$E4_OUT/command"
timeout -k 10s 300 "$GPU_PY" "${args[@]}"
cd "$E4_OUT"
test "$(du -sk . | cut -f1)" -le 524288
sha256sum dense.jsonl gpu.json hardware > gpu.sha256
