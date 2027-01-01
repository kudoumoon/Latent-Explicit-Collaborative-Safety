#!/usr/bin/env bash
# Authorized development host only, after reproduce.sh in C1_RUN. OUT must be fresh.
set -euo pipefail
umask 077
: "${SMB_V1:?}" "${M_JOBS:?}" "${VENV:?}" "${BINDINGS:?}" "${C1_RUN:?}" "${OUT:?}"
test "$VENV" = "$(realpath "$VENV")"
test "$OUT" = "$(realpath -m "$OUT")"
test "$(cat "$C1_RUN/exit")" = 0
mkdir "$OUT"
exec >"$OUT/log" 2>&1
trap 'rc=$?;date -u +%FT%TZ >"$OUT/end";echo "$rc" >"$OUT/exit"' EXIT
date -u +%FT%TZ >"$OUT/start"
git rev-parse HEAD
git status -sb
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' PYTHONHASHSEED=0
export PYTHONPATH="$PWD:$PWD/src:$PWD/E4 v1:$BINDINGS"
py="$VENV/bin/python"
prep="$C1_RUN/input"
pred="$C1_RUN/blind"
(cd "$prep";sha256sum --quiet -c inventory.sha256)
mkdir "$OUT"/{compat,v3,hy}
"$py" -B -m experiments.E4_69_system.compat "$SMB_V1" "$M_JOBS" "$OUT/compat" "$prep"
box=(bwrap --unshare-net --unshare-pid --ro-bind /usr /usr --symlink usr/lib /lib
    --symlink usr/lib64 /lib64 --dev /dev --proc /proc --tmpfs /tmp --ro-bind "$VENV" /env
    --ro-bind "$PWD/experiments" /work/experiments --ro-bind "$PWD/src" /work/src
    --ro-bind "$PWD/E4 v1/experiments" /legacy/experiments
    --ro-bind "$(realpath "$BINDINGS/pybullet.cpython-310-x86_64-linux-gnu.so")" /bindings/pybullet.cpython-310-x86_64-linux-gnu.so
    --chdir /work --clearenv --setenv PYTHONPATH /work:/work/src:/legacy:/bindings
    --setenv OPENBLAS_NUM_THREADS 1 --setenv MKL_NUM_THREADS 2 --setenv OMP_NUM_THREADS 2
    --setenv HOME /tmp)
"$py" -B -m experiments.E4_69_system.vthree "$SMB_V1" "$prep" "$pred" "$OUT/v3" "${box[@]}"
"$py" -B -m experiments.E4_69_system.hycore "$M_JOBS" "$prep" "$OUT/compat" "$pred" "$OUT/hy" "${box[@]}"
for item in compat/cache v3/v3 hy/hy; do
    cmp "$OUT/$item.json" "docs/goal/E4_69/results/${item#*/}.json"
done
