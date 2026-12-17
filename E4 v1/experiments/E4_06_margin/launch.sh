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
: "${S:?}"
test "$(cat "$S/exit_code")" = 0
(cd "$S/scored" && sha256sum -c --quiet ../scored.sha256)
(cd "$X" && sha256sum -c --quiet "$S/scored/private.sha256")
(cd "$D" && sha256sum -c --quiet "$REF/private.sha256")
cmp "$D/events.jsonl" "$REF/events.jsonl"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
lscpu > "$E4_OUT/hardware"
"$CPU_PY" -c 'import numpy, sys; print(sys.version, numpy.__version__)' > "$E4_OUT/packages"
args=(-B -m experiments.E4_06_margin.run --gpu "$X" --source "$D" --ref "$REF" --score "$S/scored" --out "$E4_OUT/scored")
printf '%q ' "$CPU_PY" "${args[@]}" > "$E4_OUT/command"
timeout -k 5s 600 "$CPU_PY" "${args[@]}"
cd "$E4_OUT/scored"
sha256sum * > ../scored.sha256
