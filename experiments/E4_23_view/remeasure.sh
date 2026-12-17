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
: "${RAYS:?}"
ref=outputs/E4_17_trajectory/run_20261217_121556_882776
(cd "$ref" && sha256sum --quiet -c public.sha256)
checklist="$PWD/$ref/cpu.sha256"
(cd "$RAYS/../scored" && sha256sum --quiet -c "$checklist")
cmp "$RAYS/../commit" "$ref/cpu.commit"
test "$(cat "$RAYS/../exit_code")" = 0
: "${INPUTS:?}" "${MAPS:?}" "${PRIOR:?}"
(cd "$INPUTS";sha256sum -c --quiet transport.sha256)
test "$(cat "$PRIOR/exit_code")" = 0
(cd "$PRIOR/scored";sha256sum --quiet -c ../scored.sha256)
args=(-B -m experiments.E4_23_view.remeasure "$E4_OUT/scored")
printf '%q ' "$CPU_PY" "${args[@]}" > "$E4_OUT/command"
timeout -k 5s 300 "$CPU_PY" "${args[@]}"
cd "$E4_OUT/scored"
test "$(du -sk .. | cut -f1)" -le 131072
sha256sum * > ../scored.sha256
