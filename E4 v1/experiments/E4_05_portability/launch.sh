#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${CPU_PY:?}" "${E4_OUT:?}" "${MODE:?}"
mkdir "$E4_OUT"
E4_OUT=$(realpath "$E4_OUT")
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
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
src="$PWD/outputs/E2_15_directed/run_20261216_175600_247659"
ref=outputs/E4_05_witness/run_20261217_093722_137480
d01=29e8ac727463988a19c98fec0d4d800e5bc65aa5
git diff --quiet "$d01" HEAD -- "$ref" experiments/E4_05_witness/probe.py outputs/E2_15_directed/run_20261216_175600_247659
(cd "$src"; sha256sum -c --quiet records.sha256)
(cd "$ref"; sha256sum -c --quiet public.sha256; sha256sum -c --quiet scored.sha256)
test "$(cat "$src/exit_code")" = 0
test "$(cat "$ref/exit_code")" = 0
frozen=5ef88fbf9a2cba997824da921ddb264d2355ef8a
test "$(cat "$ref/frozen")" = "$frozen"
echo "$frozen" > "$E4_OUT/frozen"
old="$E4_OUT/frozen_tree"
mkdir "$old"
git archive "$frozen" src/wms experiments/E2_08_memory experiments/E2_13_delayed experiments/E2_15_cover experiments/E2_15_directed tests/test_directed.py | tar xf - -C "$old"
(cd "$old"; sha256sum --quiet -c "$src/sources.sha256")
export PYTHONPATH="$old/src:$old:$PWD"
lscpu > "$E4_OUT/hardware"
"$CPU_PY" -c 'import numpy, sys, importlib.metadata; print(sys.version, numpy.__version__, importlib.metadata.version("pybullet"))' > "$E4_OUT/packages"
files=(frames.jsonl summary.json transfer.sha256)
case "$MODE" in
    export) box="$E4_OUT/private"; mkdir "$box" ;;
    compare) box=$(realpath "${INBOX:?}"); test -d "$box"; files+=(replay.jsonl) ;;
    *) exit 2 ;;
esac
args=("$CPU_PY" -B "$PWD/experiments/E4_05_portability/audit.py" "$MODE" "$src" "$PWD/$ref" "$E4_OUT" "$box")
printf '%q ' "${args[@]}" > "$E4_OUT/command"
timeout -k 10s 180 "${args[@]}"
cp "$box/frames.sha256" "$E4_OUT/transfer.sha256"
cd "$E4_OUT"
sha256sum "${files[@]}" > scored.sha256
