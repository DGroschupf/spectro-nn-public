#!/bin/bash
#
# SLURM Job Script for spectro-nn Standalone Evaluation (test + inference export)
# ===========================================================================
#
# Usage:
#   sbatch slurm/run_eval.sh eval_exp1
#   sbatch slurm/run_eval.sh eval_exp1 <checkpoint_dir> <checkpoint_name> ["<extra overrides>"]
# Composes the named experiment/ preset; the optional 2nd/3rd args set
# evaluation.checkpoint_dir / evaluation.checkpoint_name as Hydra overrides
# so the standalone evaluator can load the checkpoint and export inference NPZs.
# The optional 4th arg is appended verbatim (e.g. "data.training_data=<cohort>"
# to score a checkpoint on the cohort it was trained on after the preset moved
# to a newer one); pass "" for the 2nd/3rd args to keep their defaults.
#
#SBATCH --job-name=SpectroNN_Eval
#SBATCH --account=my-account
#SBATCH --partition=jobs-gpu
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH -o logs/spectro_eval_%j.log
#SBATCH -e logs/spectro_eval_%j.err

# ==============================================================================
# Configuration
# ==============================================================================

# sbatch runs a *copy* of this file from /var/spool/slurmd/job<id>/, so the
# repo cannot be derived from ${BASH_SOURCE[0]} -- see slurm/lib.sh.
SPECTRO_REPO_DIR="${SPECTRO_REPO_DIR:-/scratch/user/spectro-nn}"
source "${SPECTRO_REPO_DIR}/slurm/lib.sh"

# Experiment preset (default eval_exp1) plus optional checkpoint overrides.
EXPERIMENT="${1:-eval_exp1}"
CHECKPOINT_DIR_ARG="${2:-}"
CHECKPOINT_NAME_ARG="${3:-}"
EXTRA_OVERRIDES="${4:-}"

OVERRIDES="+experiment=${EXPERIMENT}"
if [ -n "${CHECKPOINT_DIR_ARG}" ]; then
    OVERRIDES="${OVERRIDES} evaluation.checkpoint_dir=${CHECKPOINT_DIR_ARG}"
fi
if [ -n "${CHECKPOINT_NAME_ARG}" ]; then
    OVERRIDES="${OVERRIDES} evaluation.checkpoint_name=${CHECKPOINT_NAME_ARG}"
fi
if [ -n "${EXTRA_OVERRIDES}" ]; then
    OVERRIDES="${OVERRIDES} ${EXTRA_OVERRIDES}"
fi

# Create logs directory

# ==============================================================================
# Job Information
# ==============================================================================

echo "======================================"
echo "spectro-nn Standalone Evaluation Job"
echo "======================================"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: ${SLURM_NODELIST}"
echo "GPU: ${CUDA_VISIBLE_DEVICES}"
echo "Overrides: ${OVERRIDES}"
echo "Start time: $(date)"
echo "======================================"

# ==============================================================================
# Run Evaluation
# ==============================================================================

spectro_exec "
        python -m spectro_nn.main infer-eval ${OVERRIDES}
"

EXIT_CODE=$?

# ==============================================================================
# Job Complete
# ==============================================================================

echo "======================================"
echo "Job finished at $(date)"
echo "Exit code: ${EXIT_CODE}"
echo "======================================"

exit ${EXIT_CODE}
