# Bash usage from the checkout: source scripts/activate_wm_safety.sh
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    printf '%s\n' 'Run with source scripts/activate_wm_safety.sh in Bash.' >&2
    exit 2
fi

_wms_activate_checkout() {
    local repo conda_base
    repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)" || return 1
    if ! command -v conda >/dev/null; then
        printf '%s\n' 'Conda unavailable. See README.md for the Python venv setup.' >&2
        return 1
    fi
    conda_base="$(conda info --base)" || return 1
    source "$conda_base/etc/profile.d/conda.sh" || return 1
    conda activate "${WMS_CONDA_ENV:-wm_safety}" || return 1
    export WM_HOME="$repo"
    export WMS_ROOT="${WMS_ROOT:-$(dirname -- "$repo")}"
    export MODELS_DIR="${MODELS_DIR:-$WMS_ROOT/checkpoints}"
    export DATASETS_DIR="${DATASETS_DIR:-$WMS_ROOT/data}"
    printf 'World Model Safety · %s\n' "$WM_HOME"
}
if _wms_activate_checkout; then
    unset -f _wms_activate_checkout
else
    unset -f _wms_activate_checkout
    return 1
fi
