#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${E4_OUT:?}" "${CPU_PY:?}" "${D:?}" "${C:?}" "${S:?}"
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
for source in "$D" "$C" "$S"; do test "$(cat "$source/exit_code")" = 0; done
(cd "$S/scored" && sha256sum -c --quiet ../scored.sha256)
(cd "$C" && sha256sum -c explicit.sha256)
(cd "$D" && sha256sum -c --quiet "$S/scored/private.sha256")
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
lscpu > "$E4_OUT/hardware"
"$CPU_PY" -c 'import numpy, sys; print(sys.version, numpy.__version__)' > "$E4_OUT/packages"
printf 'python -B -m experiments.E4_02_limits.run --gpu "%s" --explicit "%s/explicit.jsonl" --summary "%s/scored/summary.json" --out "%s/scored"\n' "$D" "$C" "$S" "$E4_OUT" > "$E4_OUT/command"
timeout -k 5s 180 "$CPU_PY" -B -m experiments.E4_02_limits.run --gpu "$D" \
    --explicit "$C/explicit.jsonl" --summary "$S/scored/summary.json" --out "$E4_OUT/scored"
(cd "$E4_OUT/scored" && sha256sum limits.json twins.jsonl > ../scored.sha256)
