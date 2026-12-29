#!/usr/bin/env bash
# One deliberate foreground invocation. A queue wait ends before CUDA execution.
set -euo pipefail
umask 077
: "${W:?}" "${A:?}" "${TRACK:?}" "${REV:?}" "${PY:?}"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export NOPE_GENERATORS="$A/generators" NOPE_WEIGHTS="$A/weights"
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD:$PWD/src:$PWD/E4 v1:$A/generators/hy_worldplay/HY-WorldPlay:$A/NoPeWorld-main"
export HOME="$TRACK/home"
mkdir "$TRACK/started.once" "$HOME"
parent="$PWD/outputs/E4_53_segment"
out="$parent/run_$(date -u +%Y%m%d_%H%M%S_%6N)"
mkdir -p "$parent"
mkdir "$out"
echo "$out" > "$TRACK/run"
exec > "$out/log" 2>&1
finish() {
    rc=$?
    date -u +%FT%TZ > "$out/end"
    echo "$rc" > "$out/exit"
    cp "$out/exit" "$TRACK/exit"
}
trap finish EXIT
date -u +%FT%TZ > "$out/start"
git status --short --branch > "$out/status"
git rev-parse HEAD > "$out/commit"
git branch --show-current > "$out/branch"
cp "$TRACK/start" "$out/launch.sh"
test "$(cat "$out/commit")" = "$REV"
test -z "$(git status --porcelain)"
"$PY" -B -c 'import sys,importlib.metadata as m;print(sys.version);print(*sorted(f"{d.name}=={d.version}" for d in m.distributions()),sep="\n")' > "$out/packages"
test "$(sha256sum "$out/packages"|cut -d" " -f1)" = 19e97fd5a8c385b961313b783133879fb2e1023f66f8d3e282da27dfd4e8c2bd
nvidia-smi --query-gpu=index,uuid,name,memory.free,utilization.gpu,driver_version --format=csv > "$out/devices"
printf '%s\n' "$@" > "$out/args"
module=experiments.E4_53_segment
case "$1" in
    pack)
        nice -n 10 "$PY" -B -m "$module.pack" "$2" "$out"
        ;;
    capture|audit)
        : "${CARD:?}" "${CAP_MIB:?}" "${NEED_MIB:?}" "${START_MIB:?}" "${ESTIMATE:?}"
        # Only a READY queue estimate, never a job timeout.
        "$W/workspace/research_control/gpu-reserve/gpu" run --task "$(basename "$TRACK")" \
            --cards "$CARD" --rank 0 --need-mib "$NEED_MIB" --estimate "$ESTIMATE" \
            -- env PYTHONPATH="$PYTHONPATH" "$PY" -B -m "$module.$1" "$2" "$3" "$out" "$4"
        ;;
    cpu)
        shift
        name="$1"
        shift
        nice -n 10 "$PY" -B -m "$module.$name" "$out" "$@"
        ;;
    *) exit 64 ;;
esac
