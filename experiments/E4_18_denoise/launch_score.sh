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
: "${GPU:?}" "${PREVIOUS:?}"
test "$(cat "$GPU/commit")" = 2270defa641a6d2bf0f2995d42151bd7b63c3bbb
test "$(cat "$PREVIOUS/commit")" = cac8c92548502b01106bd59192ac7b720d3171f3
for d in "$GPU" "$PREVIOUS"; do
    test "$(cat "$d/exit_code")" = 0
    (cd "$d"; sha256sum -c --quiet private.sha256)
done
git diff --exit-code "$(cat "$GPU/commit")" HEAD -- src experiments/E4_02_history experiments/E4_15_revisit experiments/E4_18_denoise/{design.md,protocol.py,metrics.py,run.py,launch_gpu.sh}
cmp "$GPU/assets.sha256" "$PREVIOUS/assets.sha256"
args=(-B -m experiments.E4_18_denoise.score "$GPU" "$PREVIOUS" "$E4_OUT/scored")
printf '%q ' "$CPU_PY" "${args[@]}" > "$E4_OUT/command"
timeout -k 5s 600 "$CPU_PY" "${args[@]}"
cd "$E4_OUT/scored"
sha256sum * > ../scored.sha256
