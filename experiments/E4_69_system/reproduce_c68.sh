#!/usr/bin/env bash
# Seen development inputs only. Use a new absolute OUT for each attempt.
set -euo pipefail
umask 077
: "${SMB_V1:?}" "${VENV:?}" "${BINDINGS:?}" "${C_BANK:?}" "${OUT:?}" "${P:?}" "${F:?}"
test "$OUT" = "$(realpath -m "$OUT")"
mkdir "$OUT"
exec >"$OUT/log" 2>&1
trap 'rc=$?;date -u +%FT%TZ >"$OUT/end";echo "$rc" >"$OUT/exit"' EXIT
date -u +%FT%TZ >"$OUT/start"
git rev-parse HEAD
git status -sb
py="$VENV/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONHASHSEED=0
export PYTHONPATH="$PWD:$PWD/src:$PWD/E4 v1:$BINDINGS"
"$py" -IBc 'import sys,numpy,torch,scipy;print(sys.version,numpy.__version__,torch.__version__,scipy.__version__)'
lscpu
mkdir "$OUT/posts" "$OUT/home"
"$py" -B -m unittest discover -s tests -p 'test_c68*.py' -v
"$py" -Bu -m experiments.E4_69_system.c68_posts "$OUT/posts" "$P" "$F" \
    "$C_BANK/archive_c4148/e469permit1" "$C_BANK/archive_c2228/e469wider1"
"$py" -Bu -m experiments.E4_69_system.c68_home "$OUT/home" "$SMB_V1" "$C_BANK" \
    "$(cat "$C_BANK/t2_20270102T103840Z/a_v2.path")" \
    "$(cat "$C_BANK/t3c65_20270102T123800Z/a_history.path")"
(cd "$OUT"; sha256sum posts/*.json posts/*.csv home/*.json >payload.sha256)
for name in orders.json home.json; do
    cmp "$OUT/home/$name" "docs/goal/E4_69/results/c68/$name"
done
