#!/usr/bin/env bash
# Offline scoring from a private, checksum-verified copy of analyze.py.
set -euo pipefail
umask 077
: "${D:?}" "${C:?}" "${E4_OUT:?}" "${CPU_PY:?}" "${P:?}"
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
cmp "$D/commit" "$C/commit"
cmp "$D/commit" "$E4_OUT/commit"
test "$(cat "$D/exit_code")" = 0
test "$(cat "$C/exit_code")" = 0
(cd "$C"; sha256sum -c explicit.sha256)
(cd "$P"; sha256sum -c analysis.sha256)
cp "$P"/{analyze.py,analysis.sha256,analysis.commit,post.sh} "$E4_OUT/"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$CPU_PY" -c 'import numpy, sys; print(sys.version, numpy.__version__)' > "$E4_OUT/packages"
printf 'python -B analyze.py --gpu "%s" --explicit "%s/explicit.jsonl" --out scored\n' "$D" "$C" > "$E4_OUT/command"
timeout -k 5s 180 "$CPU_PY" -B "$E4_OUT/analyze.py" --gpu "$D" --explicit "$C/explicit.jsonl" --out "$E4_OUT/scored"
cd "$E4_OUT/scored"
cp "$D"/{events.jsonl,assets.sha256} "$C/explicit.jsonl" .
(cd "$D"; sha256sum *.npz) >private.sha256
for key in started ended exit_code commit; do
    cp "$D/$key" "gpu.$key"
    cp "$C/$key" "cpu.$key"
done
cp "$P/analysis.commit" .
sha256sum * > ../scored.sha256
