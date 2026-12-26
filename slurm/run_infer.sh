#!/bin/bash
#
# SLURM Job Script for spectro-nn Inference
# ==========================================
# Short GPU job that runs `spectro infer` for a catalog model on an NPZ file
# or folder. Predictions are auto-registered in the cluster catalog when the
# model is referenced by alias/id; sync the catalog afterwards to see them
# elsewhere. Submitted by the UI's Jobs page (remote-inference round-trip) or
# manually:
#
#   sbatch slurm/run_infer.sh <model_ref> <input_path> <output_dir> [extra args...]
#   sbatch slurm/run_infer.sh exp1-l1 inference_in/patient1 outputs/inference_out/patient1
#
# Relative input/output paths resolve against the repo dir on the cluster.
#
#SBATCH --job-name=SpectroNN_Infer
#SBATCH --account=my-account
#SBATCH --partition=jobs-gpu
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH -o logs/spectro_infer_%j.log
#SBATCH -e logs/spectro_infer_%j.err

set -uo pipefail

# sbatch runs a *copy* of this file from /var/spool/slurmd/job<id>/, so the
# repo cannot be derived from ${BASH_SOURCE[0]} -- see slurm/lib.sh.
SPECTRO_REPO_DIR="${SPECTRO_REPO_DIR:-/scratch/user/spectro-nn}"
source "${SPECTRO_REPO_DIR}/slurm/lib.sh"

MODEL_REF="${1:?usage: sbatch slurm/run_infer.sh <model_ref> <input_path> <output_dir>}"
INPUT_PATH="${2:?missing input path}"
OUTPUT_DIR="${3:?missing output dir}"
shift 3
EXTRA_ARGS="$*"


echo "======================================"
echo "spectro-nn Inference Job"
echo "======================================"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: ${SLURM_NODELIST}"
echo "Model: ${MODEL_REF}"
echo "Input: ${INPUT_PATH}"
echo "Output: ${OUTPUT_DIR}"
echo "Extra: ${EXTRA_ARGS}"
echo "Start time: $(date)"
echo "======================================"

spectro_exec "
        python -m spectro_nn.main infer \
            --model '${MODEL_REF}' \
            --input '${INPUT_PATH}' \
            --output '${OUTPUT_DIR}' \
            --device cuda ${EXTRA_ARGS}
"

EXIT_CODE=$?

echo "======================================"
echo "Job finished at $(date)"
echo "Exit code: ${EXIT_CODE}"
echo "======================================"

exit ${EXIT_CODE}
