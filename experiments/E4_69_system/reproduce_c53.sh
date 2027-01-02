#!/usr/bin/env bash
# Authorized development host only, with archived C3/C35 runs in C_BANK. OUT must be fresh.
set -euo pipefail
umask 077
: "${SMB_V1:?}" "${M_JOBS:?}" "${VENV:?}" "${BINDINGS:?}" "${C_BANK:?}" "${OUT:?}"
test "$VENV" = "$(realpath "$VENV")"
test "$OUT" = "$(realpath -m "$OUT")"
test -d "$C_BANK/archive_c2935"
mkdir "$OUT"
exec >"$OUT/log" 2>&1
trap 'rc=$?;date -u +%FT%TZ >"$OUT/end";echo "$rc" >"$OUT/exit"' EXIT
date -u +%FT%TZ >"$OUT/start"
git rev-parse HEAD
git status -sb
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONHASHSEED=0
export PYTHONPATH="$PWD:$PWD/src:$PWD/E4 v1:$BINDINGS"
py="$VENV/bin/python"
box=(bwrap --unshare-net --unshare-pid --ro-bind /usr /usr --symlink usr/lib /lib
    --symlink usr/lib64 /lib64 --dev /dev --proc /proc --tmpfs /tmp --ro-bind "$VENV" /env
    --ro-bind "$PWD/experiments" /work/experiments --ro-bind "$PWD/src" /work/src
    --ro-bind "$PWD/E4 v1/experiments" /legacy/experiments
    --ro-bind "$(realpath "$BINDINGS/pybullet.cpython-310-x86_64-linux-gnu.so")" /bindings/pybullet.cpython-310-x86_64-linux-gnu.so
    --chdir /work --clearenv --setenv PYTHONPATH /work:/work/src:/legacy:/bindings
    --setenv OPENBLAS_NUM_THREADS 1 --setenv MKL_NUM_THREADS 2 --setenv OMP_NUM_THREADS 2
    --setenv HOME /tmp)
mkdir "$OUT"/{blind,grade,trace,release}
"$py" -B -m experiments.E4_69_system.v2_replay "$OUT/blind" "$M_JOBS" "$C_BANK" "${box[@]}"
"$py" -B -m experiments.E4_69_system.v2_grade "$OUT/grade" "$OUT/blind" "$C_BANK"
"$py" -B -m experiments.E4_69_system.v2_trace "$OUT/trace" "$OUT/blind" "$C_BANK" "$SMB_V1"
"$py" -B -m experiments.E4_69_system.v2_verify "$OUT/release" "$OUT/blind" "$C_BANK" "${box[@]}"
for item in grade/records grade/summary trace/trace release/release; do
    cmp "$OUT/$item.json" "docs/goal/E4_69/results/c53/${item#*/}.json"
done
