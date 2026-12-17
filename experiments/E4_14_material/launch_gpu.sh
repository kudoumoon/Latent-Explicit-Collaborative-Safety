#!/usr/bin/env bash
# Run from the clean frozen checkout. PANEL and all assets are read-only inputs.
set -euo pipefail
umask 077
: "${E4_ASSETS:?}" "${E4_OUT:?}" "${E4_PINS:?}" "${CUDA_VISIBLE_DEVICES:?}" "${PANEL:?}"
mkdir -p "$(dirname "$E4_OUT")"
mkdir "$E4_OUT"
E4_OUT=$(realpath "$E4_OUT")
PANEL=$(realpath "$PANEL")
export E4_OUT PANEL
exec >>"$E4_OUT/console.log" 2>&1
finish() {
    rc=$?
    date -u +%FT%TZ > "$E4_OUT/ended"
    printf '%s\n' "$rc" > "$E4_OUT/exit_code"
}
trap finish EXIT
date -u +%FT%TZ > "$E4_OUT/started"
git status --short --branch > "$E4_OUT/status"
git rev-parse HEAD > "$E4_OUT/commit"
test -z "$(git status --porcelain)"
test "$(cat "$PANEL/exit_code")" = 0
cmp "$E4_OUT/commit" "$PANEL/commit"
(cd "$PANEL/scored" && sha256sum --quiet -c ../scored.sha256)
(cd "$PANEL/clips" && sha256sum --quiet -c ../scored/clips.sha256)
cp "$PANEL/commit" "$E4_OUT/panel.commit"
cp "$PANEL/scored/clips.sha256" "$E4_OUT/"
cp "$E4_PINS/assets.sha256" "$E4_OUT/"
cp experiments/E4_14_material/{design.md,gpu.py,launch_gpu.sh,verify_gpu.py} src/wms/dit_tap.py "$E4_OUT/"
cp experiments/E4_01_dit/run.py "$E4_OUT/hy_load.py"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HOME="$E4_OUT/home" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD/src:$PWD:$E4_ASSETS/generators/hy_worldplay/HY-WorldPlay"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
mkdir "$HOME"
test "$(cat "$E4_PINS/assets.exit")" = 0
test "$(grep -c ': OK$' "$E4_PINS/assets.log")" = 62
test "$(wc -l < "$E4_OUT/assets.sha256")" = 62
cmp "$E4_OUT/assets.sha256" outputs/E4_01_dit/run_20261217_075947_674762/assets.sha256
while read -r digest asset; do
    test -f "$E4_ASSETS/$asset"
    test "$E4_PINS/assets.log" -nt "$E4_ASSETS/$asset"
done < "$E4_OUT/assets.sha256"
py="$E4_ASSETS/.venv/bin/python"
"$py" -B experiments/E4_10_temporal/check_patch.py "$E4_ASSETS"
"$py" -B -m experiments.E4_14_material.verify_gpu "$PANEL" "$E4_OUT"
"$py" -B -c 'from importlib.metadata import distributions
import sys
print(sys.version)
print(*sorted(f"{d.name}=={d.version}" for d in distributions()),sep="\n")' > "$E4_OUT/packages"
nvidia-smi --query-gpu=index,uuid,name,memory.free,utilization.gpu,driver_version --format=csv > "$E4_OUT/devices"
test "$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0
test "$(df --output=avail -k "$E4_OUT" | tail -1)" -gt 4194304
printf '%s\n' "$CUDA_VISIBLE_DEVICES" > "$E4_OUT/device"
echo 'python -B experiments/E4_14_material/gpu.py' > "$E4_OUT/command"
timeout -k 20s 2400 "$py" -B experiments/E4_14_material/gpu.py
cd "$E4_OUT"
test "$(du -sk . | cut -f1)" -le 4194304
sha256sum commit panel.commit panel.json clips.sha256 assets.sha256 design.md gpu.py launch_gpu.sh \
    verify_gpu.py dit_tap.py hy_load.py events.jsonl desc_*.npz > private.sha256
