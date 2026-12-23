#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${TRACK:?}" "${REV:?}" "${W:?}" "${A:?}" "${PY:?}"
test "$1" = record || test "$1" = readout
mkdir "$TRACK/started.once" "$TRACK/home"
export HOME="$TRACK/home" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NOPE_GENERATORS="$A/generators" NOPE_WEIGHTS="$A/weights"
out="$PWD/outputs/E4_63_transfer/run_$(date -u +%Y%m%d_%H%M%S_%6N)"
mkdir -p "$PWD/outputs/E4_63_transfer"
mkdir "$out"
echo "$out" > "$TRACK/run"
exec >"$out/log" 2>&1
trap 'rc=$?; date -u +%FT%TZ > "$out/end"; echo "$rc" > "$out/exit"; cp "$out/exit" "$TRACK/exit"' EXIT
date -u +%FT%TZ > "$out/start"
git status -sb >"$out/status"
git rev-parse HEAD >"$out/commit"
git branch --show-current >"$out/branch"
test "$(cat "$out/commit")" = "$REV"
test -z "$(git status --porcelain)"
cp "$TRACK/start" "$out/launch.sh"
lscpu > "$out/cpu"
printf '%s\n' "$@" >"$out/args"
"$PY" -B -c 'import sys,importlib.metadata as m;print(sys.version);print(*sorted(f"{d.name}=={d.version}" for d in m.distributions()),sep="\n")' > "$out/packages"
test "$(sha256sum "$out/packages"|cut -d" " -f1)" = 19e97fd5a8c385b961313b783133879fb2e1023f66f8d3e282da27dfd4e8c2bd
name=$1
shift
nice -n 10 "$PY" -B -m "experiments.E4_63_transfer.$name" "$out" "$@"
