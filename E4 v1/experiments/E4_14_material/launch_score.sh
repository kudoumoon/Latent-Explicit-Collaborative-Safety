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
for d in "${PANEL:?}" "${GPU:?}"; do
    cmp "$d/commit" "$E4_OUT/commit"
    test "$(cat "$d/exit_code")" = 0
done
(cd "$PANEL/scored" && sha256sum --quiet -c ../scored.sha256)
(cd "$PANEL/private" && sha256sum --quiet -c ../scored/private.sha256)
(cd "$GPU" && sha256sum --quiet -c private.sha256)
args=(-B -m experiments.E4_14_material.score "$PANEL" "$GPU" "$E4_OUT")
printf '%q ' "$CPU_PY" "${args[@]}" > "$E4_OUT/command"
timeout -k 5s 180 "$CPU_PY" "${args[@]}"
cd "$E4_OUT/scored"
sha256sum * > ../scored.sha256
