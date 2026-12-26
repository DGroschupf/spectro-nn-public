#!/bin/bash
#
# GENERATED FILE -- do not edit by hand.
# Rendered by scripts/gen_slurm_scripts.py from slurm/job_matrix.yaml and
# slurm/templates/retrain.sh.tmpl. Change those and re-run the generator;
# tests/test_slurm_scripts.py fails while this file is stale.
#
# SLURM Job: full-fidelity RETRAIN of the best search config
# ==========================================================
# 2x B200, FSDP, jobs-gpu-long, 7-00:00:00
#
# Trains the winning hyperparameters (filled into the preset) to full length
# on the long partition. No Optuna.
#
# Usage:
#   sbatch slurm/run_retrain_b200_2gpu.sh
#   sbatch slurm/run_retrain_b200_2gpu.sh exp1_swinfir_retrain
#
#SBATCH --job-name=SpectroNN_Retrain_b200_2GPU_FSDP
#SBATCH --account=my-account
#SBATCH --partition=jobs-gpu-long
#SBATCH --gres=gpu:b200:2
#SBATCH --cpus-per-gpu=32
#SBATCH --mem=192G
#SBATCH --time=7-00:00:00
#SBATCH -o logs/spectro_retrain_%j.log
#SBATCH -e logs/spectro_retrain_%j.err

set -uo pipefail

# sbatch runs a *copy* of this file from /var/spool/slurmd/job<id>/, so the
# repo cannot be derived from ${BASH_SOURCE[0]} -- see slurm/lib.sh.
SPECTRO_REPO_DIR="${SPECTRO_REPO_DIR:-/scratch/user/spectro-nn}"
source "${SPECTRO_REPO_DIR}/slurm/lib.sh"

EXPERIMENT="${1:-exp1_l1_retrain}"

spectro_banner "spectro-nn Retrain (best config, 2x B200, FSDP, jobs-gpu-long, 7-00:00:00)" "Experiment: ${EXPERIMENT}"

EXIT_CODE=0
spectro_exec "
        # 32 CPUs/GPU are allocated; the config default of 4 dataloader workers
        # starves the GPU on NFS-backed NPZ reads.
        python -m spectro_nn.main train \
            runtime.distributed=fsdp \
            runtime.fsdp.sharding_strategy=full_shard \
            +experiment=${EXPERIMENT} \
            training.num_workers=16
" || EXIT_CODE=$?

spectro_finish "${EXIT_CODE}" "Retrain"
exit "${EXIT_CODE}"
