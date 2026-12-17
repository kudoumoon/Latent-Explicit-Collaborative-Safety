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
: "${RAYS:?}" "${INPUTS:?}" "${CUDA_VISIBLE_DEVICES:?}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ref=outputs/E4_17_trajectory/run_20261217_121556_882776
(cd "$ref";sha256sum --quiet -c public.sha256)
(cd outputs/E4_23_view/run_20261217_134450_360826;sha256sum --quiet -c public.sha256)
checklist="$PWD/$ref/cpu.sha256"
(cd "$RAYS/../scored";sha256sum --quiet -c "$checklist")
(cd "$RAYS";sha256sum --quiet -c ../scored/rays.sha256)
(cd "$INPUTS";sha256sum --quiet -c transport.sha256)
cmp "$RAYS/../commit" "$ref/cpu.commit"
test "$(cat "$RAYS/../exit_code")" = 0
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=name,driver_version,memory.free --format=csv > "$E4_OUT/hardware"
lscpu > "$E4_OUT/cpu"
test "$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader|wc -l)" -eq 0
test "$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 8192
"$GPU_PY" -B -c 'import sys,numpy,torch;print(sys.version,numpy.__version__,torch.__version__)' > "$E4_OUT/packages"
args=(-B -m experiments.E4_24_body.run "$E4_OUT")
printf '%q ' "$GPU_PY" "${args[@]}" > "$E4_OUT/command"
timeout -k 10s 900 "$GPU_PY" "${args[@]}"
cd "$E4_OUT/scored"
test "$(du -sk .. | cut -f1)" -le 262144
sha256sum * > ../scored.sha256
