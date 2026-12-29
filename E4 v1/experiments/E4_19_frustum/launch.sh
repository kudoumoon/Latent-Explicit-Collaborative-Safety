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
: "${GPU:?}" "${PANEL:?}" "${PREVIOUS:?}"
for d in "$PANEL" "$GPU" "$PREVIOUS";do
    test "$(cat "$d/exit_code")" = 0
done
(cd "$PANEL";echo '91ac587fb38fe39b013e5294d524e193e1d8ad26b12afdedcda03da5c2b4326b  scored.sha256' |sha256sum --quiet -c -)
(cd "$PANEL/scored";sha256sum -c --quiet ../scored.sha256)
(cd "$PANEL/rays";sha256sum -c --quiet ../scored/rays.sha256)
(cd "$GPU";echo '175be63d550f1a706e596f2c63a05011bde2ef7824e300888d4e55684d69e096  gpu.sha256' |sha256sum --quiet -c -;sha256sum -c --quiet gpu.sha256)
(cd "$PREVIOUS";echo '4cc41ffdc675a89224a3abf4f8131c501bc9ec8dfcec7d7f24664151f962aa47  scored.sha256' |sha256sum --quiet -c -)
(cd "$PREVIOUS/scored";sha256sum -c --quiet ../scored.sha256)
old=outputs/E4_17_trajectory/run_20261217_121556_882776
(cd "$old";sha256sum -c --quiet public.sha256)
cmp "$PREVIOUS/scored/records.jsonl" "$old/records.jsonl"
cmp "$PREVIOUS/scored/summary.json" "$old/summary.json"
args=(-B -m experiments.E4_19_frustum.audit "$PANEL" "$GPU" "$E4_OUT/scored")
printf '%q ' "$CPU_PY" "${args[@]}" > "$E4_OUT/command"
timeout -k 5s 600 "$CPU_PY" "${args[@]}"
cd "$E4_OUT/scored"
test "$(du -sk .. | cut -f1)" -lt 32768
sha256sum * > ../scored.sha256
