#!/usr/bin/env bash
# Run from repository root, on the authorized development host only.
set -euo pipefail
umask 077
: "${SMB_V1:?}" "${M_JOBS:?}" "${VENV:?}" "${BINDINGS:?}" "${RUN:?}"
test "$VENV" = "$(realpath "$VENV")"
test "$RUN" = "$(realpath -m "$RUN")"
mkdir "$RUN"
exec >"$RUN/log" 2>&1
trap 'rc=$?;date -u +%FT%TZ >"$RUN/end";echo "$rc" >"$RUN/exit"' EXIT
date -u +%FT%TZ > "$RUN/start"
git rev-parse HEAD
git status -sb
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' PYTHONHASHSEED=0
export PYTHONPATH="$PWD:$PWD/src:$PWD/E4 v1:$BINDINGS"
py="$VENV/bin/python"
"$py" -IBc 'import sys,numpy,scipy,torch;print(sys.version,numpy.__version__,scipy.__version__,torch.__version__)'
mkdir "$RUN"/{input,blind,score,audit}
"$py" -B -m experiments.E4_69_system.prepare "$SMB_V1" "$RUN/input" "$M_JOBS"
(cd "$RUN/input";sha256sum manager/* sensors/* requests/* weights/* > inventory.sha256)
"$py" -B -m experiments.E4_69_system.replay "$RUN/input" "$RUN/blind" \
    bwrap --unshare-net --unshare-pid --ro-bind /usr /usr --symlink usr/lib /lib \
    --symlink usr/lib64 /lib64 --dev /dev --proc /proc --tmpfs /tmp --ro-bind "$VENV" /env \
    --ro-bind "$PWD/experiments" /work/experiments --ro-bind "$PWD/src" /work/src \
    --ro-bind "$PWD/E4 v1/experiments" /legacy/experiments \
    --ro-bind "$(realpath "$BINDINGS/pybullet.cpython-310-x86_64-linux-gnu.so")" /bindings/pybullet.cpython-310-x86_64-linux-gnu.so \
    --chdir /work --clearenv --setenv PYTHONPATH /work:/work/src:/legacy:/bindings \
    --setenv OPENBLAS_NUM_THREADS 1 --setenv MKL_NUM_THREADS 2 --setenv OMP_NUM_THREADS 2 \
    --setenv HOME /tmp --ro-bind "$RUN/input/weights" /weights \
    -- /env/bin/python -B -m experiments.E4_69_system.reader
(cd "$RUN/blind"; echo 'fba198382ba28ea63475cd3cccd1255b263f952ae8ae6164351f260560a54056  sealed.json'|sha256sum -c -)
(cd "$RUN/input";sha256sum -c --quiet inventory.sha256)
"$py" -B -m experiments.E4_69_system.score "$RUN/input" "$RUN/blind" "$RUN/score"
"$py" -B -m experiments.E4_69_system.audit "$RUN/input" "$RUN/score" "$RUN/audit"
cmp "$RUN/score/aggregate.json" docs/goal/E4_69/results/aggregate.json
cmp "$RUN/audit/audit.json" docs/goal/E4_69/results/audit.json
