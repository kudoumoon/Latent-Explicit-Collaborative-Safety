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
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
src="$PWD/outputs/E2_15_directed/run_20261216_175600_247659"
(cd "$src"; sha256sum -c --quiet records.sha256)
test "$(cat "$src/exit_code")" = 0
frozen=5ef88fbf9a2cba997824da921ddb264d2355ef8a
echo "$frozen" > "$E4_OUT/frozen"
old="$E4_OUT/frozen_tree"
mkdir "$old"
git archive "$frozen" src/wms experiments/E2_08_memory experiments/E2_13_delayed experiments/E2_15_cover experiments/E2_15_directed tests/test_directed.py | tar xf - -C "$old"
(cd "$old"; sha256sum --quiet -c "$src/sources.sha256")
export PYTHONPATH="$old/src:$old"
lscpu > "$E4_OUT/hardware"
"$CPU_PY" -c 'import numpy, sys, importlib.metadata; print(sys.version, numpy.__version__, importlib.metadata.version("pybullet"))' > "$E4_OUT/packages"
printf 'python -B experiments/E4_05_witness/probe.py "%s" "%s"\n' "$src" "$E4_OUT" > "$E4_OUT/command"
timeout -k 10s 600 "$CPU_PY" -B experiments/E4_05_witness/probe.py "$src" "$E4_OUT"
cd "$E4_OUT"
sha256sum actions.jsonl history.jsonl summary.json > scored.sha256
