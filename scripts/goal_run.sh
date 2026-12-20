#!/usr/bin/env bash
# Single frozen experiment step. TRACK and data paths are absolute.
set -euo pipefail
umask 077
: "${W:?}" "${A:?}" "${TRACK:?}" "${REV:?}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export E4_ASSETS="$A" TORCH_HOME="$TRACK/home/torch" HOME="$TRACK/home"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD/src:$PWD:$PWD/E4 v1:$A/generators/hy_worldplay/HY-WorldPlay:$A/NoPeWorld-main"
export PANEL="$W/E4 v1/e4-15-revisit/outputs/E4_15_revisit/run_20261217_114116_301349"
export E415="$W/E4 v1/e4-15-revisit/outputs/E4_15_revisit/run_20261217_114216_342296"
export E418="$W/E4 v1/e4-18-denoise/outputs/E4_18_denoise/run_20261217_122405_752599"
export ADDRESSES="$W/E4 v2/outputs/E4_27_binding/run_20261217_173429_528736/addresses.jsonl"
if [[ "$1" == series ]]; then
    shift
    mkdir "$TRACK/once" "$HOME"
    finish_series() {
        rc=$?
        date -u +%FT%TZ > "$TRACK/end"
        echo "$rc" > "$TRACK/exit"
    }
    trap finish_series EXIT
    "$A/.venv/bin/python" -B -m scripts.goal_series "$@"
    exit 0
fi
stage=$1
limit=$2
shift 2
[[ "$stage" =~ ^E4_[0-9]+_[a-z0-9_]+$ ]]
[[ "$limit" =~ ^[1-9][0-9]*$ ]]
test "$limit" -le 2400
mkdir "$TRACK/once" "$HOME"
dir="$W/E4 v2/outputs/$stage/run_$(date -u +%Y%m%d_%H%M%S_%6N)"
mkdir -p "$(dirname "$dir")"
mkdir "$dir"
export E4_OUT="$dir/data"
mkdir "$E4_OUT"
echo "$dir" > "$TRACK/runs"
exec >>"$dir/log" 2>&1
finish() {
    rc=$?
    date -u +%FT%TZ > "$dir/end"
    echo "$rc" > "$dir/exit"
    cp "$dir/exit" "$TRACK/exit"
    cp "$dir/end" "$TRACK/end"
}
trap finish EXIT
date -u +%FT%TZ > "$dir/start"
git status -sb > "$dir/status"
git rev-parse HEAD > "$dir/commit"
test "$(cat "$dir/commit")" = "$REV"
test -z "$(git status --porcelain)"
test "$(cat "$PANEL/exit_code")" = 0
test "$(sha256sum < "$PANEL/scored/panel.jsonl" | cut -d' ' -f1)" = 6f1fb58a867d0d452c73375c18a2b2d4356110026f63047c0a8c1d820bd98d26
py="$A/.venv/bin/python"
"$py" -B -c 'import sys, importlib.metadata as m;print(sys.version);print(*sorted(f"{d.name}=={d.version}" for d in m.distributions()), sep="\n")' > "$dir/packages"
nvidia-smi --query-gpu=index,uuid,name,memory.free,utilization.gpu,driver_version --format=csv > "$dir/devices"
printf '%q ' "$py" -B -m "$@" > "$dir/command"
cp "$TRACK/start" "$dir/launch.sh"
printf '%s\n' "$limit" > "$dir/timeout"
if [[ -n "${FEATURES:-}" ]]; then
    test -d "$FEATURES"
    test "$(cat "$FEATURES/../exit")" = 0
    test "$(wc -l < "$FEATURES/joined.jsonl")" -eq 48
fi
if [[ "$1" == scripts.goal_gpu ]]; then
    "$py" -B -m "$@"
else
    timeout -k 20s "$limit" "$py" -B -m "$@"
fi
