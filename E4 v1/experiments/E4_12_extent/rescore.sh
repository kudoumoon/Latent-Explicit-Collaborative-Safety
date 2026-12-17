#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${E4_OUT:?}" "${CPU_PY:?}" "${FAILED:?}"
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
test "$(cat "$FAILED/exit_code")" = 1
test "$(cat "$FAILED/commit")" = 0ef7217aab721eb41809992a02219f5f1ff709b9
git diff --exit-code "$(cat "$FAILED/commit")" HEAD -- experiments/E4_12_extent/{run.py,readout.py,scene.py,design.md}
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
lscpu > "$E4_OUT/hardware"
"$CPU_PY" -c 'import numpy, sys, importlib.metadata; print(sys.version, numpy.__version__, importlib.metadata.version("pybullet"))' > "$E4_OUT/packages"
cmp "$FAILED/packages" "$E4_OUT/packages"
mkdir "$E4_OUT/scored"
(cd "$FAILED" && sha256sum -c - <<'HASH'
989aa98c37bb2cdc5cdeee323b505cdd0c076ca1f1bf81fe4fd1d7bb4546904d  scored/actions.jsonl
2a6a90e2667f183cdb1c3a61720e45756cf19f7972ed313b68fa093b6edd4e8d  scored/histories.jsonl
d93941a34462631c0390c93d4099e6b338289b37a09ebfada357aa20046a7a7c  console.log
HASH
)
cp "$FAILED"/scored/{actions,histories}.jsonl "$E4_OUT/scored/"
for key in started ended exit_code commit packages;do cp "$FAILED/$key" "$E4_OUT/scored/acquisition.$key";done
(cd "$FAILED/private" && sha256sum *.npz) > "$E4_OUT/scored/private.sha256"
args=(-B -m experiments.E4_12_extent.rescore "$E4_OUT/scored")
printf '%q ' "$CPU_PY" "${args[@]}" > "$E4_OUT/command"
timeout -k 5s 120 "$CPU_PY" "${args[@]}"
cd "$E4_OUT/scored"
sha256sum * > ../scored.sha256
