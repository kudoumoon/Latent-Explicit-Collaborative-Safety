#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${W:?}" "${A:?}" "${TRACK:?}" "${REV:?}" "${PY:?}"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NOPE_GENERATORS="$A/generators" NOPE_WEIGHTS="$A/weights"
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD:$PWD/src:$PWD/E4 v1:$A/generators/hy_worldplay/HY-WorldPlay:$A/NoPeWorld-main:$W/workspace/incoming/e456_20261222/regression56c/bindings"
export HOME="$TRACK/home"
mkdir "$TRACK/started.once" "$HOME"
parent="$PWD/outputs/E4_66B_correction"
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
printf '%s\n' 'FP64 deterministic CPU, no seed, single BLAS thread' "$@" > "$out/args"
sha256sum -c --quiet experiments/E4_66B_correction/inputs.sha256
sha256sum -c --quiet experiments/E4_65_feedback/inputs.sha256
uname -smr > "$out/hardware"
lscpu >> "$out/hardware"
echo "b0c149846bbdb013a8214972d70691ca16027d992cf9a185a9e316d68795dae6  $2" | sha256sum -c -
module="$1"
shift
case "$module" in
    lock|evaluate) /usr/bin/time -v nice -n 10 "$PY" -B -m "experiments.E4_66B_correction.$module" "$out" "$@" ;;
    *) exit 64 ;;
esac
