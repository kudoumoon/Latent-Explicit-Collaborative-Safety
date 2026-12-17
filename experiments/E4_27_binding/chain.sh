#!/usr/bin/env bash
# Run only from a dedicated clean checkout. Single attempt, exclusive GPU only.
set -euo pipefail
umask 077
: "${W:?}" "${A:?}" "${TRACK:?}" "${REV:?}" "${ADDRESSES:?}"
test "$(git rev-parse HEAD)" = "$REV"
test -z "$(git status --porcelain)"
test -d "$TRACK"
mkdir "$TRACK/once"
exec >>"$TRACK/log" 2>&1
finish() {
    rc=$?
    echo "$rc" > "$TRACK/exit"
    date -u +%FT%TZ > "$TRACK/end"
}
trap finish EXIT
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export E4_ASSETS="$A" E4_OUT="$TRACK" TORCH_HOME="$TRACK/home/torch" HOME="$TRACK/home"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD/src:$PWD:$PWD/E4 v1:$A/generators/hy_worldplay/HY-WorldPlay:$A/NoPeWorld-main"
export PANEL="$W/E4 v1/e4-15-revisit/outputs/E4_15_revisit/run_20261217_114116_301349"
export E415="$W/E4 v1/e4-15-revisit/outputs/E4_15_revisit/run_20261217_114216_342296"
export E418="$W/E4 v1/e4-18-denoise/outputs/E4_18_denoise/run_20261217_122405_752599"
py="$A/.venv/bin/python"
pins="$PWD/E4 v1/outputs/E4_15_revisit/run_20261217_114216_342296/assets.sha256"
mkdir "$HOME"
date -u
git status -sb
git rev-parse HEAD
test "$(sha256sum < "$ADDRESSES" | cut -d' ' -f1)" = 9f9dfb81323d09b67e032d30fca132882c453a7c7f3ad03bc7df9ff8fce2678d
test "$(cat "$PANEL/exit_code")" = 0
(cd "$PANEL"; sha256sum --quiet -c scored/inputs.sha256)
test "$(sha256sum < "$pins" | cut -d' ' -f1)" = 9ba83cbb113f4c6a0a05c5a53555309f70524e2948508765e9bfa0ae326a44e7
(cd "$A"; timeout 600s sha256sum --quiet -c "$pins")
"$py" -B 'E4 v1/experiments/E4_10_temporal/check_patch.py' "$A"
"$py" -c 'from importlib.metadata import distributions; print(sorted((d.name,d.version) for d in distributions()))' > "$TRACK/packages"
"$py" -c 'from experiments.E4_27_binding.official import inputs; inputs()'
test "$(df -B1 --output=avail "$TRACK"|tail -1)" -gt 12000000000
idle() {
    local count free use
    count=$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader | wc -l) || exit 3
    free=$(nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits) || exit 3
    use=$(nvidia-smi -i "$1" --query-gpu=utilization.gpu --format=csv,noheader,nounits) || exit 3
    [[ $count = 0 && $free -ge 43008 && $use = 0 ]]
}
exec 9>>"$W/workspace/research_control/e4_v2_exclusive.lock"
flock -n 9
for ((i=0;i<480;i++)); do
    date -u
    nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
    for card in 0 1; do
        if idle "$card"; then
            sleep 10
            if idle "$card"; then
                uuid=$(nvidia-smi -i "$card" --query-gpu=uuid --format=csv,noheader)
                [[ "$uuid" = GPU-* ]]
                echo "GPU $card $uuid"
                export CUDA_VISIBLE_DEVICES="$uuid"
                break 2
            fi
        fi
    done
    sleep 30
done
if [[ -z "$CUDA_VISIBLE_DEVICES" ]]; then echo 'No exclusive GPU'; exit 75; fi
step() {
    local stage=$1 limit=$2 dir
    shift 2
    dir="$W/E4 v2/outputs/$stage/run_$(date -u +%Y%m%d_%H%M%S_%6N)"
    mkdir -p "$(dirname "$dir")"
    mkdir "$dir"
    export E4_OUT="$dir/data"
    mkdir "$E4_OUT"
    echo "$dir" >> "$TRACK/runs"
    git status -sb > "$dir/status"
    git rev-parse HEAD > "$dir/commit"
    test "$(cat "$dir/commit")" = "$REV"
    test -z "$(git status --porcelain)"
    cp "$TRACK/packages" "$dir/"
    nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu,driver_version --format=csv > "$dir/devices"
    printf '%q ' "$@" > "$dir/command"
    date -u > "$dir/start"
    local rc=0
    timeout -k 30s "$limit" "$@" >"$dir/log" 2>&1 || rc=$?
    date -u > "$dir/end"
    echo "$rc" > "$dir/exit"
    test "$rc" = 0 || exit "$rc"
}
idle "$CUDA_VISIBLE_DEVICES"
step E4_27_binding 600 "$py" -m experiments.E4_27_binding.official
idle "$CUDA_VISIBLE_DEVICES"
step E4_27_binding 2100 "$py" -m experiments.E4_27_binding.capture
export FEATURES="$E4_OUT" CUDA_VISIBLE_DEVICES=""
flock -u 9
timeout 300 "$py" -m experiments.E4_27_binding.join
step E4_28_read 900 "$py" -m experiments.E4_28_read.run B
step E4_29_increment 900 "$py" -m experiments.E4_29_increment.run full
date -u
