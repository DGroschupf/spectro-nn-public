#!/bin/bash
#
# GENERATED FILE -- do not edit by hand.
# Rendered by scripts/gen_slurm_scripts.py from slurm/job_matrix.yaml and
# slurm/templates/finalize.sh.tmpl. Change those and re-run the generator;
# tests/test_slurm_scripts.py fails while this file is stale.
#
# SLURM Job: FINALIZE -- pick best search params, then full-fidelity retrain.
# ==========================================================================
# 2x B200, FSDP, jobs-gpu-long, 7-00:00:00
#
# Reads the Optuna study, writes a concrete retrain config from the best
# trial, then trains it to full length. Normally launched automatically by
# run_pipeline.sh with a dependency on the search array; can also run alone
# once the search has at least one completed trial.
#
# Usage:
#   sbatch slurm/run_finalize_b200_2gpu.sh
#   sbatch slurm/run_finalize_b200_2gpu.sh search_swinfir exp1_swinfir_retrain
#
#SBATCH --job-name=SpectroNN_Finalize_b200_2GPU_FSDP
#SBATCH --account=my-account
#SBATCH --partition=jobs-gpu-long
#SBATCH --gres=gpu:b200:2
#SBATCH --cpus-per-gpu=32
#SBATCH --mem=192G
#SBATCH --time=7-00:00:00
#SBATCH -o logs/spectro_finalize_%j.log
#SBATCH -e logs/spectro_finalize_%j.err

set -uo pipefail

# sbatch runs a *copy* of this file from /var/spool/slurmd/job<id>/, so the
# repo cannot be derived from ${BASH_SOURCE[0]} -- see slurm/lib.sh.
SPECTRO_REPO_DIR="${SPECTRO_REPO_DIR:-/scratch/user/spectro-nn}"
source "${SPECTRO_REPO_DIR}/slurm/lib.sh"

SEARCH_EXPERIMENT="${1:-search_loss_v8c}"
TEMPLATE="${2:-exp1_l1_retrain}"
# Generated preset lives in the experiment/ group; underscore (not dot) so the
# +experiment=<name> selector stays a single flat name.
GENERATED_NAME="${TEMPLATE}_generated"
GENERATED="configs/hydra/experiment/${GENERATED_NAME}.yaml"

spectro_banner "spectro-nn Finalize (best -> full retrain, 2x B200, FSDP, jobs-gpu-long, 7-00:00:00)" \
    "Search experiment: ${SEARCH_EXPERIMENT}" \
    "Retrain template: ${TEMPLATE}"

EXIT_CODE=0
spectro_exec "
        set -euo pipefail

        echo '--- Selecting best params and writing retrain preset ---'
        python scripts/write_retrain_config.py \
            --search-experiment '${SEARCH_EXPERIMENT}' \
            --template '${TEMPLATE}' \
            --out '${GENERATED}'

        echo '--- Full-fidelity retrain of best config ---'
        # 32 CPUs/GPU are allocated; the config default of 4 dataloader workers
        # starves the GPU on NFS-backed NPZ reads.
        python -m spectro_nn.main train \
            runtime.distributed=fsdp \
            runtime.fsdp.sharding_strategy=full_shard \
            +experiment='${GENERATED_NAME}' \
            training.num_workers=16
" || EXIT_CODE=$?

spectro_finish "${EXIT_CODE}" "Finalize"
exit "${EXIT_CODE}"
