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
test "$(cat "$PANEL/commit")" = cac8c92548502b01106bd59192ac7b720d3171f3
git diff --exit-code "$(cat "$PANEL/commit")" HEAD -- experiments/E4_15_revisit/{run.py,scene.py} experiments/E4_02_history/{run.py,scene.py} experiments/E4_01_dit/run.py src/wms/dit_tap.py
(cd "$PANEL/scored" && sha256sum --quiet -c ../scored.sha256)
(cd "$PANEL"; grep '  past/' scored/inputs.sha256 > "$E4_OUT/past.sha256"; test "$(wc -l < "$E4_OUT/past.sha256")" = 48; sha256sum --quiet -c "$E4_OUT/past.sha256")
cp "$E4_PINS/assets.sha256" "$E4_OUT/"
cp experiments/E4_18_denoise/{design.md,run.py,protocol.py,launch_gpu.sh}  src/wms/dit_tap.py "$E4_OUT/"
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
"$py" -B -c 'from importlib.metadata import distributions
import sys
print(sys.version)
print(*sorted(f"{d.name}=={d.version}" for d in distributions()),sep="\n")' > "$E4_OUT/packages"
nvidia-smi --query-gpu=index,uuid,name,memory.free,utilization.gpu,driver_version --format=csv > "$E4_OUT/devices"
test "$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0
test "$(df --output=avail -k "$E4_OUT" | tail -1)" -gt 4194304
printf '%s\n' "$CUDA_VISIBLE_DEVICES" > "$E4_OUT/device"
(
    cd "$E4_ASSETS/generators/hy_worldplay/HY-WorldPlay"
    sha256sum -c <<'EOF'
62b7b3026492523b86d16b6977fa711d6ae39de88e7ba052ceb0afb895457f19  hyvideo/schedulers/scheduling_flow_match_discrete.py
18e3237b261557e785c42fdfc01b66d2c3b5e420ad34c45dc846f89732cf6586  hyvideo/pipelines/worldplay_video_pipeline.py
5b859ab7ac6c1c7d32e0f5e2df4abcc2d1ba3bda4f082d9196e03742ab67d350  hyvideo/commons/__init__.py
EOF
)
"$py" -B -m experiments.E4_18_denoise.protocol "$E4_OUT/pins.json"
(cd "$E4_OUT"; echo '7df372b4bd76dfd869e782794f31b216b8d307e7d28d0b7db963ee6c0f627d96  pins.json' | sha256sum -c -)
printf '%s\n' 'python -B -m experiments.E4_18_denoise.run' > "$E4_OUT/command"
timeout -k 20s 4800 "$py" -B -m experiments.E4_18_denoise.run
cd "$E4_OUT"
test "$(du -sk . | cut -f1)" -le 4194304
test "$(find . -maxdepth 1 -name '*.npy' | wc -l)" -eq 1200
sha256sum commit past.sha256 pins.json assets.sha256 design.md run.py protocol.py launch_gpu.sh dit_tap.py hy_load.py events.jsonl *.npy > private.sha256
