#!/bin/bash
#
# GENERATED FILE -- do not edit by hand.
# Rendered by scripts/gen_slurm_scripts.py from slurm/job_matrix.yaml and
# slurm/templates/train.sh.tmpl. Change those and re-run the generator;
# tests/test_slurm_scripts.py fails while this file is stale.
#
# SLURM Job Script for spectro-nn Training -- 4x A100, FSDP, jobs-gpu-long, 3-00:00:00
# ====================================================
#
# Usage (the argument is the Hydra override string, default "+experiment=exp1"):
#   sbatch slurm/run_job_long_a100_4gpu_fsdp.sh
#   sbatch slurm/run_job_long_a100_4gpu_fsdp.sh "+experiment=exp1 model=swinunetr"
#   SPECTRO_SRC=<dir>/src sbatch slurm/run_job_long_a100_4gpu_fsdp.sh "+experiment=..."
#
# SPECTRO_SRC prepends that src/ directory to PYTHONPATH, so one run can use
# newer code than the checkout without touching the tree that running and
# queued jobs import from. The Hydra configs then come from <dir>/configs
# (config/install_paths.py), so point it at a copy with both src/ and configs/.
#
# Launch: no torchrun/srun. One python process sees every allocated GPU and
# spawns one worker per GPU (torch.multiprocessing.spawn) -- see resolve_plan
# in spectro_nn.application.distributed. runtime.distributed=auto keeps a full
# model replica per GPU (plain DDP, least communication); the _fsdp variants
# shard params/grads/optimizer state across the GPUs so a model too large for
# one GPU still fits.
#
#SBATCH --job-name=SpectroNN_TrainLong_a100_4GPU_FSDP
#SBATCH --account=my-account
#SBATCH --partition=jobs-gpu-long
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-gpu=32
#SBATCH --mem=256G
#SBATCH --time=3-00:00:00
#SBATCH -o logs/spectro_%j.log
#SBATCH -e logs/spectro_%j.err

# sbatch runs a *copy* of this file from /var/spool/slurmd/job<id>/, so the
# repo cannot be derived from ${BASH_SOURCE[0]} -- see slurm/lib.sh.
SPECTRO_REPO_DIR="${SPECTRO_REPO_DIR:-/scratch/user/spectro-nn}"
source "${SPECTRO_REPO_DIR}/slurm/lib.sh"

OVERRIDES="${1:-+experiment=exp1}"
SPECTRO_SRC="${SPECTRO_SRC:-}"
SRC_EXPORT=""
if [ -n "${SPECTRO_SRC}" ]; then
    SRC_EXPORT="export PYTHONPATH=${SPECTRO_SRC}:\${PYTHONPATH:-}"
fi

spectro_banner "spectro-nn Training Job (4x A100, FSDP, jobs-gpu-long, 3-00:00:00)" "Overrides: ${OVERRIDES}" \
    "Source override: ${SPECTRO_SRC:-none}"

EXIT_CODE=0
spectro_exec "
        ${SRC_EXPORT}
        # 32 CPUs/GPU are allocated; the config default of 4 dataloader workers
        # starves the GPU on NFS reads. Placed first so OVERRIDES can still win.
        python -m spectro_nn.main train \
            runtime.distributed=fsdp \
            runtime.fsdp.sharding_strategy=full_shard \
            training.num_workers=16 \
            ${OVERRIDES}
" || EXIT_CODE=$?

spectro_finish "${EXIT_CODE}" "Training"
exit "${EXIT_CODE}"
