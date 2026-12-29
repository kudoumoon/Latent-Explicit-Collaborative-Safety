#!/usr/bin/env bash
# Run in the pinned clean E4 v2 worktree with an empty private track and reviewed pack.
set -euo pipefail
umask 077
: "${W:?}" "${A:?}" "${TRACK:?}" "${REV:?}" "${PACK:?}" "${RECEIPT:?}" "${LECS_DEVICES:?}"
mkdir "$TRACK/once" "$TRACK/home"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HOME="$TRACK/home" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_HOME="$TRACK/home/torch"
export NOPE_GENERATORS="$A/generators" NOPE_WEIGHTS="$A/weights"
export PYTHONPATH="$PWD/src:$PWD:$PWD/E4 v1:$A/generators/hy_worldplay/HY-WorldPlay:$A/NoPeWorld-main"
export CUDA_VISIBLE_DEVICES=""
dir="$PWD/outputs/E4_52_history_binding/run_$(date -u +%Y%m%d_%H%M%S_%6N)"
mkdir -p "$(dirname "$dir")"
mkdir "$dir" "$dir/data"
export E4_OUT="$dir/data"
printf '%s\n' "$dir" >"$TRACK/runs"
exec >"$dir/log" 2>&1
finish() {
    rc=$?
    date -u +%FT%TZ >"$dir/end"
    printf '%s\n' "$rc" >"$dir/exit"
    cp "$dir/exit" "$TRACK/exit"
}
trap finish EXIT
date -u +%FT%TZ >"$dir/start"
git status --short --branch >"$dir/status"
git rev-parse HEAD >"$dir/commit"
test "$(cat "$dir/commit")" = "$REV"
test -z "$(git status --porcelain)"
printf '%s\n' "$RECEIPT" >"$dir/inputs.sha256"
cp "$TRACK/start" "$dir/launch.sh"
nvidia-smi --query-gpu=index,uuid,name,memory.free,utilization.gpu,driver_version --format=csv > "$dir/devices"
py="$A/.venv/bin/python"
"$py" -B -c 'import sys, importlib.metadata as m;print(sys.version);print(*sorted(f"{d.name}=={d.version}" for d in m.distributions()), sep="\n")' > "$dir/packages"
"$py" -B -m experiments.E4_52_history_binding.launch
