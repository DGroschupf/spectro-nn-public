#!/usr/bin/env bash
#
# Pull spectro-nn results from the core cluster back to local/NFS storage.
# =========================================================================
# Syncs run outputs (checkpoints, evaluations, configs) back after jobs
# complete. All transfers are rsync over ssh, so repeated invocations are
# incremental and safe mid-training.
#
# Usage:
#   ./scripts/pull_from_core.sh --checkpoints [exp]   # best_model.pt + final_model.pt only
#   ./scripts/pull_from_core.sh --eval [exp]          # Full evaluation NPZ folder
#   ./scripts/pull_from_core.sh --metrics-json [exp]  # metrics.json files only, no NPZs
#   ./scripts/pull_from_core.sh --optuna <exp>        # Journal -> SQLite -> dashboard
#   ./scripts/pull_from_core.sh --configs             # Generated YAMLs from Optuna finalize
#   ./scripts/pull_from_core.sh --all [exp]           # Everything: outputs + configs
#
# Configuration via environment (defaults match the current cluster layout):
#   SPECTRO_CORE_HOST   ssh host/alias of the cluster login node (default: core)
#   SPECTRO_CORE_BASE   remote project base (default: /scratch/user/spectro-nn)
#   SPECTRO_LOCAL_BASE  local destination base (default: <repo>/outputs/from_core)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "${SCRIPT_DIR}")"

REMOTE_HOST="${SPECTRO_CORE_HOST:-core}"
REMOTE_BASE="${SPECTRO_CORE_BASE:-/scratch/user/spectro-nn}"
LOCAL_BASE="${SPECTRO_LOCAL_BASE:-${REPO_DIR}/outputs/from_core}"

RSYNC="rsync -avh --progress"

usage() {
    sed -n '3,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 2
}

# Resolve the remote outputs subtree for an optional experiment name.
remote_outputs() {
    local exp="${1:-}"
    if [[ -n "${exp}" ]]; then
        echo "${REMOTE_BASE}/outputs/${exp}"
    else
        echo "${REMOTE_BASE}/outputs"
    fi
}

local_outputs() {
    local exp="${1:-}"
    if [[ -n "${exp}" ]]; then
        echo "${LOCAL_BASE}/outputs/${exp}"
    else
        echo "${LOCAL_BASE}/outputs"
    fi
}

pull_checkpoints() {
    local exp="${1:-}"
    local src dst
    src="$(remote_outputs "${exp}")"
    dst="$(local_outputs "${exp}")"
    mkdir -p "${dst}"
    ${RSYNC} \
        --include='*/' \
        --include='best_model.pt' \
        --include='final_model.pt' \
        --exclude='*' \
        --prune-empty-dirs \
        "${REMOTE_HOST}:${src}/" "${dst}/"
}

pull_eval() {
    local exp="${1:-}"
    local src dst
    src="$(remote_outputs "${exp}")"
    dst="$(local_outputs "${exp}")"
    mkdir -p "${dst}"
    ${RSYNC} \
        --include='*/' \
        --include='*/evaluation/**' \
        --exclude='*' \
        --prune-empty-dirs \
        "${REMOTE_HOST}:${src}/" "${dst}/"
}

pull_metrics_json() {
    local exp="${1:-}"
    local src dst
    src="$(remote_outputs "${exp}")"
    dst="$(local_outputs "${exp}")"
    mkdir -p "${dst}"
    ${RSYNC} \
        --include='*/' \
        --include='metrics.json' \
        --include='per_sample_metrics.json' \
        --include='search_results.json' \
        --exclude='*' \
        --prune-empty-dirs \
        "${REMOTE_HOST}:${src}/" "${dst}/"
}

pull_optuna() {
    local exp="${1:?--optuna requires an experiment name}"
    local src dst
    src="$(remote_outputs "${exp}")/optuna"
    dst="$(local_outputs "${exp}")/optuna"
    mkdir -p "${dst}"
    ${RSYNC} "${REMOTE_HOST}:${src}/" "${dst}/"
    echo "Converting journal to SQLite and launching dashboard ..."
    python "${SCRIPT_DIR}/convert_optuna_journal.py" \
        "${dst}/study.journal" --overwrite --dashboard
}

pull_configs() {
    # The filter was `--include='*.generated.yaml' --exclude='*'`, which could
    # not match anything, for two independent reasons:
    #
    #  * Wrong name. run_finalize.sh writes
    #    configs/hydra/experiment/<template>_generated.yaml -- an UNDERSCORE,
    #    deliberately, "so the +experiment=<name> selector stays a single flat
    #    name" (slurm/run_finalize.sh). The dot form only ever existed in
    #    write_retrain_config.py's docstring example.
    #  * Wrong depth. `--exclude='*'` excludes DIRECTORIES too, so rsync never
    #    descends from configs/ into hydra/experiment/ and the file is out of
    #    reach whatever the name pattern says. `--include='*/'` is what lets it
    #    recurse; --prune-empty-dirs keeps the local copy from filling with the
    #    empty tree that then comes with it.
    #
    # Both legacy spellings are accepted so an older remote run still comes
    # across.
    mkdir -p "${LOCAL_BASE}/configs"
    ${RSYNC} \
        --include='*/' \
        --include='*_generated.yaml' \
        --include='*.generated.yaml' \
        --exclude='*' \
        --prune-empty-dirs \
        "${REMOTE_HOST}:${REMOTE_BASE}/configs/" \
        "${LOCAL_BASE}/configs/"
}

pull_all() {
    local exp="${1:-}"
    pull_configs
    local src dst
    src="$(remote_outputs "${exp}")"
    dst="$(local_outputs "${exp}")"
    mkdir -p "${dst}"
    ${RSYNC} --exclude='mlruns/' "${REMOTE_HOST}:${src}/" "${dst}/"
}

[[ $# -ge 1 ]] || usage

case "$1" in
    --checkpoints)    pull_checkpoints "${2:-}" ;;
    --eval)           pull_eval "${2:-}" ;;
    --metrics-json)   pull_metrics_json "${2:-}" ;;
    --optuna)         pull_optuna "${2:-}" ;;
    --configs)        pull_configs ;;
    --all)            pull_all "${2:-}" ;;
    -h|--help)        usage ;;
    *)                echo "Unknown option: $1" >&2; usage ;;
esac

echo "Done."
