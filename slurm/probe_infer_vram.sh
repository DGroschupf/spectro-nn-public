#!/bin/bash
#
# SLURM Job Script: peak GPU memory of `spectro infer` on one volume
# ==================================================================
# Runs scripts/probe_infer_vram.py for one training run on one NPZ, in the
# run's own inference mode and in every extra config given, and prints one
# VRAM_PROBE line per mode to the job log. Short: a few minutes on a B200.
#
#   sbatch slurm/probe_infer_vram.sh <run_dir> <case.npz> [<alt config name> ...]
#   sbatch slurm/probe_infer_vram.sh outputs/hydra-run/exp1-v7d2-v8c2-safe \
#       inference_in/thesis_patients/patient-001_..._-t24.npz config_sliding.json
#
# Relative paths resolve against the repo dir on the cluster.
#
#SBATCH --job-name=SpectroNN_VRAMProbe
#SBATCH --account=my-account
#SBATCH --partition=jobs-gpu
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH -o logs/spectro_vram_probe_%j.log
#SBATCH -e logs/spectro_vram_probe_%j.err

set -uo pipefail

# sbatch runs a *copy* of this file from /var/spool/slurmd/job<id>/, so the
# repo cannot be derived from ${BASH_SOURCE[0]} -- see slurm/lib.sh.
SPECTRO_REPO_DIR="${SPECTRO_REPO_DIR:-/scratch/user/spectro-nn}"
source "${SPECTRO_REPO_DIR}/slurm/lib.sh"

RUN_DIR="${1:?usage: sbatch slurm/probe_infer_vram.sh <run_dir> <case.npz> [<alt config name> ...]}"
CASE_NPZ="${2:?missing case npz}"
shift 2
EXTRA_CONFIGS="$*"

spectro_banner "spectro-nn inference VRAM probe" "Run: ${RUN_DIR}" "Case: ${CASE_NPZ}" \
    "Extra configs: ${EXTRA_CONFIGS}"

EXIT_CODE=0
spectro_exec "
        python scripts/probe_infer_vram.py '${RUN_DIR}' '${CASE_NPZ}' ${EXTRA_CONFIGS}
" || EXIT_CODE=$?

spectro_finish "${EXIT_CODE}" "VRAM probe"
exit "${EXIT_CODE}"
