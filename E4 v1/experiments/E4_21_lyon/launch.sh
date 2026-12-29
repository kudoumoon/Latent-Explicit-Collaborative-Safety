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
"$CPU_PY" -c 'import cv2, numpy, sys, importlib.metadata; print(cv2.__version__, sys.version, numpy.__version__, importlib.metadata.version("pybullet"))' > "$E4_OUT/packages"
: "${LYON:?}"
(cd "$LYON"; sha256sum --quiet -c data.sha256)
cp "$LYON/data.sha256" "$E4_OUT/"
args=(-B -m experiments.E4_21_lyon.audit "$E4_OUT/scored")
printf '%q ' "$CPU_PY" "${args[@]}" > "$E4_OUT/command"
timeout -k 5s 600 "$CPU_PY" "${args[@]}"
cd "$E4_OUT/scored"
test "$(du -sk .. | cut -f1)" -le 262144
sha256sum * > ../scored.sha256
