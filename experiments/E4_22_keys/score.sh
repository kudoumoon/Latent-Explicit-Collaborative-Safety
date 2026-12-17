#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${E4_OUT:?}" "${CPU_PY:?}" "${X:?}" "${D:?}" "${REF:?}"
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
for src in "$D" "$X"; do test "$(cat "$src/exit_code")" = 0; done
(cd "$REF" && sha256sum -c --quiet public.sha256)
cmp "$X/run.py" experiments/E4_22_keys/run.py
cmp "$X/protocol.py" experiments/E4_22_keys/protocol.py
cmp "$X/design.md" experiments/E4_22_keys/design.md
cmp "$D/events.jsonl" "$REF/events.jsonl"
cmp "$X/assets.sha256" "$REF/assets.sha256"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
lscpu > "$E4_OUT/hardware"
"$CPU_PY" -c 'import numpy, sys; print(sys.version, numpy.__version__)' > "$E4_OUT/packages"
(cd outputs/E4_02_movement/run_20261217_090544_991605 && sha256sum --quiet -c public.sha256)
(cd outputs/E4_10_temporal/run_20261217_102556_652516 && sha256sum --quiet -c public.sha256)
echo 'python -B -m experiments.E4_22_keys.score "$X/events.jsonl" "$E4_OUT/scored"' > "$E4_OUT/command"
timeout -k 5s 180 "$CPU_PY" -B -m experiments.E4_22_keys.score "$X/events.jsonl" "$E4_OUT/scored"
cd "$E4_OUT/scored"
cp "$X"/{events.jsonl,assets.sha256} .
for file in started ended commit exit_code packages; do
    cp "$X/$file" "gpu.$file"
done
sha256sum * > ../scored.sha256
