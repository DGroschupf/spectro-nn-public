#!/bin/bash
#
# SLURM Job Script: predict one NPZ folder with several training runs
# ====================================================================
# Runs `spectro infer --run <run_dir>` for every run directory given, on the
# same input folder, so a set of models can be compared case by case (thesis
# figures, per-patient discussion). Each run's predictions land in
# <output_base>/<run dir basename>/<stem>_pred.npz.
#
# The evaluator does not keep predictions, so this is how the volumes behind
# per_sample_metrics.json are regenerated: `--run` reuses the run's config
# (full-volume inference, no count renormalisation) and normalization stats,
# hence the prediction equals what the run was scored on.
#
# By default each prediction file is then stripped to the ``inference`` array
# plus its scalar provenance (the input arrays it would otherwise duplicate
# are already in the input NPZ) — pass STRIP=0 to keep the full payload.
#
#   sbatch slurm/run_infer_runs.sh <input_dir> <output_base> <run_dir> [<run_dir> ...]
#   sbatch slurm/run_infer_runs.sh inference_in/thesis_patients outputs/thesis_patients \
#       outputs/hydra-run/exp1-v7d2-v8c2-safe outputs/hydra-run/exp1-swinfir-v8bloss-e150
#
# INFER_CONFIG_NAME=<file> predicts with <run_dir>/checkpoints/<file> instead of
# the run's own config.json (checkpoint and normalization stats still come
# from the run dir) — e.g. a copy with evaluation.full_volume_inference off to
# compare sliding-window against full-volume predictions of the same model.
#
# Relative paths resolve against the repo dir on the cluster.
#
#SBATCH --job-name=SpectroNN_InferRuns
#SBATCH --account=my-account
#SBATCH --partition=jobs-gpu
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH -o logs/spectro_infer_runs_%j.log
#SBATCH -e logs/spectro_infer_runs_%j.err

set -uo pipefail

# sbatch runs a *copy* of this file from /var/spool/slurmd/job<id>/, so the
# repo cannot be derived from ${BASH_SOURCE[0]} -- see slurm/lib.sh.
SPECTRO_REPO_DIR="${SPECTRO_REPO_DIR:-/scratch/user/spectro-nn}"
source "${SPECTRO_REPO_DIR}/slurm/lib.sh"

INPUT_DIR="${1:?usage: sbatch slurm/run_infer_runs.sh <input_dir> <output_base> <run_dir> [<run_dir> ...]}"
OUTPUT_BASE="${2:?missing output base dir}"
shift 2
[ $# -ge 1 ] || { echo "at least one run dir is required" >&2; exit 2; }
STRIP="${STRIP:-1}"
INFER_CONFIG_NAME="${INFER_CONFIG_NAME:-}"

spectro_banner "spectro-nn Inference (several runs)" \
    "Input: ${INPUT_DIR}" "Output base: ${OUTPUT_BASE}" "Runs: $*" "Strip: ${STRIP}" \
    "Config override: ${INFER_CONFIG_NAME:-none}"

EXIT_CODE=0
for RUN_DIR in "$@"; do
    NAME="$(basename "${RUN_DIR}")"
    OUT_DIR="${OUTPUT_BASE}/${NAME}"
    CONFIG_ARG=""
    if [ -n "${INFER_CONFIG_NAME}" ]; then
        CONFIG_ARG="--config '${RUN_DIR}/checkpoints/${INFER_CONFIG_NAME}'"
    fi
    echo "--- ${NAME} -> ${OUT_DIR}"
    spectro_exec "
        python -m spectro_nn.main infer \
            --run '${RUN_DIR}' ${CONFIG_ARG} \
            --input '${INPUT_DIR}' \
            --output '${OUT_DIR}' \
            --device cuda
    " || { EXIT_CODE=$?; echo "infer failed for ${NAME} (exit ${EXIT_CODE})"; continue; }

    if [ "${STRIP}" = "1" ]; then
        spectro_exec "
        python - '${OUT_DIR}' <<'PY'
import sys
from pathlib import Path
import numpy as np

out_dir = Path(sys.argv[1])
for f in sorted(out_dir.glob('*_pred.npz')):
    with np.load(f, allow_pickle=True) as z:
        keep = {k: z[k] for k in z.files if k == 'inference' or z[k].ndim < 3}
    tmp = f.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **keep)
    tmp.replace(f)
    print('stripped', f.name, sorted(keep))
PY
        " || { EXIT_CODE=$?; echo "strip failed for ${NAME} (exit ${EXIT_CODE})"; }
    fi
done

spectro_finish "${EXIT_CODE}" "Inference"
exit "${EXIT_CODE}"
