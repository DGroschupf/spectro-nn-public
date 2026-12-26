#!/bin/bash
#
# SLURM Job Script: score saved prediction NPZs (metrics only, CPU node)
# ======================================================================
# Runs `spectro eval-preds` on <run_dir>/checkpoints/evaluation/<split>/<split>
# — the folder the UI's Evaluate page and the training-time evaluator write
# predictions to — and writes metrics.json + per_sample_metrics.json one level
# up, the layout checkpoints/evaluation/val/ has after training. No model
# load, no GPU: WORKERS scoring processes (~3 GB RAM each) on a CPU node.
#
# Why a job at all: the metric suite (lesion-wise RC, dilated CNR maps on the
# full grid) costs minutes of CPU per case, so 113 test cases at one process
# take hours; 24 processes on a jobs-cpu node take ~20 minutes.
#
#   sbatch slurm/run_eval_preds.sh <preset> <run_dir> [<split>]
#   sbatch slurm/run_eval_preds.sh exp1_v7d2_v8c2_safe outputs/hydra-run/exp1-v7d2-v8c2-safe
#
# <preset> pins the target and input keys to the preset's data.volumes
# (smi_map / recon_act_conc) instead of the alias guess. <split> defaults to
# test. WORKERS (default 24) sets --workers; keep --cpus-per-task >= 2 x WORKERS
# (each worker runs 2 torch threads) and --mem >= 3 GB x WORKERS.
#
# EVAL_SRC=<dir> prepends that src/ directory to PYTHONPATH, so a newer
# spectro_nn (e.g. one synced to <repo>/.head-src/src, with a configs symlink
# beside it) scores the files while the repo's own src/ stays as the running
# training jobs imported it. Scoring needs no GPU code, so the same container
# serves both.
#
# Relative paths resolve against the repo dir on the cluster.
#
#SBATCH --job-name=SpectroNN_EvalPreds
#SBATCH --account=my-account
#SBATCH --partition=jobs-cpu
#SBATCH --cpus-per-task=48
#SBATCH --mem=110G
#SBATCH --time=04:00:00
#SBATCH -o logs/spectro_eval_preds_%j.log
#SBATCH -e logs/spectro_eval_preds_%j.err

set -uo pipefail

# sbatch runs a *copy* of this file from /var/spool/slurmd/job<id>/, so the
# repo cannot be derived from ${BASH_SOURCE[0]} -- see slurm/lib.sh.
SPECTRO_REPO_DIR="${SPECTRO_REPO_DIR:-/scratch/user/spectro-nn}"
source "${SPECTRO_REPO_DIR}/slurm/lib.sh"

PRESET="${1:?usage: sbatch slurm/run_eval_preds.sh <preset> <run_dir> [<split>]}"
RUN_DIR="${2:?missing run dir}"
SPLIT="${3:-test}"
WORKERS="${WORKERS:-24}"
EVAL_SRC="${EVAL_SRC:-}"

EVAL_DIR="${RUN_DIR}/checkpoints/evaluation/${SPLIT}"
PRED_DIR="${EVAL_DIR}/${SPLIT}"
if [ ! -d "${SPECTRO_REPO_DIR}/${PRED_DIR}" ] && [ ! -d "${PRED_DIR}" ]; then
    echo "No prediction folder at ${PRED_DIR}" >&2
    exit 2
fi

spectro_banner "spectro-nn eval-preds (metrics only)" "Preset: ${PRESET}" \
    "Predictions: ${PRED_DIR}" "Metrics: ${EVAL_DIR}/metrics.json" "Workers: ${WORKERS}" \
    "Source override: ${EVAL_SRC:-none}"

SRC_EXPORT=""
if [ -n "${EVAL_SRC}" ]; then
    SRC_EXPORT="export PYTHONPATH=${EVAL_SRC}:\${PYTHONPATH:-}"
fi

EXIT_CODE=0
# Two torch threads per scoring process: the pool, not intra-op threading, is
# where the parallelism is, and 24 x 4 threads would oversubscribe 48 cores.
spectro_exec "
        export OMP_NUM_THREADS=2
        ${SRC_EXPORT}
        python -m spectro_nn.main eval-preds +experiment=${PRESET} \
            --folder-preds '${PRED_DIR}' \
            --output '${EVAL_DIR}/metrics.json' \
            --workers ${WORKERS}
" || EXIT_CODE=$?

spectro_finish "${EXIT_CODE}" "eval-preds"
exit "${EXIT_CODE}"
