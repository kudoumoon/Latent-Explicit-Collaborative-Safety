#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${E4_OUT:?}" "${CPU_PY:?}" "${M:?}" "${D:?}"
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
for source in "$D" "$M"; do test "$(cat "$source/exit_code")" = 0; done
cmp "$M/run.py" experiments/E4_02_movement/run.py
cmp "$D/events.jsonl" outputs/E4_02_history/run_20261217_084948_071640/events.jsonl
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
lscpu > "$E4_OUT/hardware"
"$CPU_PY" -c 'import numpy, sys; print(sys.version, numpy.__version__)' > "$E4_OUT/packages"
printf 'python -B -m experiments.E4_02_movement.effects --gpu "%s" --reference "%s" --out "%s/scored"\n' "$M" "$D" "$E4_OUT" > "$E4_OUT/command"
timeout -k 5s 180 "$CPU_PY" -B -m experiments.E4_02_movement.effects --gpu "$M" --reference "$D" --out "$E4_OUT/scored"
cd "$E4_OUT/scored"
cp "$M"/{events.jsonl,assets.sha256} .
for key in started ended exit_code commit; do cp "$M/$key" "gpu.$key"; done
sha256sum * > ../scored.sha256
