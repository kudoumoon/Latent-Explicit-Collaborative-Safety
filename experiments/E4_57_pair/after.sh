#!/usr/bin/env bash
# Only reduce this authorized run. No retry or new experiments.
set -euo pipefail
umask 077
: "${TRACK:?}" "${REV:?}" "${W:?}" "${A:?}" "${PY:?}"
jobs=$(dirname "$TRACK")
mkdir "$TRACK/waiting.once"
date -u +%FT%TZ > "$TRACK/wait_begin"
root_of() {
    local folder="$jobs/$1"
    local root
    root=$(cat "$folder/run")
    test "$(cat "$root/commit")" = "$2" || return 1
    test "$(cat "$root/exit")" = 0 || return 1
    printf '%s\n' "$root"
}
while true; do
    pending=0
    for name in s57warp s57uniform; do
        if test -s "$jobs/$name/exit"; then
            test "$(cat "$jobs/$name/exit")" = 0 || exit 42
        elif tmux -L lecs has-session -t "=$name" 2>/dev/null; then
            pending=1
        elif ! test -s "$jobs/$name/exit"; then
            echo "No exit code or active session for $name" >&2
            exit 43
        fi
    done
    if test "$pending" = 0; then break; fi
    sleep 30
done
prep=$(root_of s57prep 7098c5c601cc6adc1e69197ee352e4223ba39097)
gpu=4b68e8bdef9fa5be5f1a18acb5e401782b39b465
warp=$(root_of s57warp "$gpu")
uniform=$(root_of s57uniform "$gpu")
exec bash experiments/E4_57_pair/execute.sh evaluate "$W/workspace/incoming/e455_20261222/jobs" "$prep" "$warp" "$uniform"
