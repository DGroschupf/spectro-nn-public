#!/bin/bash
#
# SLURM Job Script for spectro-nn Multi-GPU (DDP) Training
# ========================================================
#
# Launches one process per GPU with `srun` (one task = one rank = one GPU) and
# lets spectro-nn's DistributedDataParallel runtime wire them together. Works on
# a single multi-GPU node and across multiple nodes without changes — scale by
# raising --nodes and/or --ntasks-per-node.
#
# Usage:
#   sbatch slurm/run_job_ddp.sh                                   # +experiment=exp1
#   sbatch slurm/run_job_ddp.sh "+experiment=exp1 model=swinunetr" # extra overrides
#
# Key idea: each srun task sees exactly one GPU (--gpus-per-task=1), so inside
# the container CUDA device 0 is that task's GPU. SLURM sets SLURM_PROCID /
# SLURM_LOCALID / SLURM_NTASKS per task; MASTER_ADDR/PORT are resolved here on
# the host (scontrol may be absent inside the container) and exported into it.
#
#SBATCH --job-name=SpectroNN_DDP
#SBATCH --account=my-account
#SBATCH --partition=jobs-gpu
#SBATCH --nodes=1
#                                    # --ntasks-per-node and --gres are set at
#                                    # submission time via sbatch CLI options,
#                                    # e.g.: sbatch --gres=gpu:a100:3 --ntasks-per-node=3
#SBATCH --cpus-per-task=8            # dataloader workers per rank
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH -o logs/spectro_ddp_%j.log
#SBATCH -e logs/spectro_ddp_%j.err

# ==============================================================================
# Configuration
# ==============================================================================

# sbatch runs a *copy* of this file from /var/spool/slurmd/job<id>/, so the
# repo cannot be derived from ${BASH_SOURCE[0]} -- see slurm/lib.sh.
SPECTRO_REPO_DIR="${SPECTRO_REPO_DIR:-/scratch/user/spectro-nn}"
source "${SPECTRO_REPO_DIR}/slurm/lib.sh"

# Config file: use argument or default
OVERRIDES="${1:-+experiment=exp1}"


# ==============================================================================
# DDP rendezvous (resolved on the host; scontrol lives here, not in the SIF)
# ==============================================================================

export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
# Derive a stable per-job port to avoid clashes with co-located jobs.
export MASTER_PORT=$(( 29500 + SLURM_JOB_ID % 20000 ))

# NCCL: uncomment and set to the cluster's high-speed interface if the default
# interface auto-detection picks the wrong NIC (symptom: init hangs).
# export NCCL_SOCKET_IFNAME=ib0
# export NCCL_DEBUG=INFO

# ==============================================================================
# Job Information
# ==============================================================================

echo "======================================"
echo "spectro-nn DDP Training Job"
echo "======================================"
echo "Job ID:       ${SLURM_JOB_ID}"
echo "Nodes:        ${SLURM_JOB_NODELIST}"
echo "Tasks (GPUs): ${SLURM_NTASKS}"
echo "MASTER:       ${MASTER_ADDR}:${MASTER_PORT}"
echo "Overrides:    ${OVERRIDES}"
echo "Start time:   $(date)"
echo "======================================"

# ==============================================================================
# Run Training — srun starts one container per task; each becomes a DDP rank.
# ==============================================================================

# `spectro_exec --srun`, NOT `srun ... spectro_exec`: spectro_exec is a bash
# function from slurm/lib.sh, and srun exec's a program. The bare form failed
# every task with "spectro_exec: command not found", exit 127 -- the exact
# failure slurm/lib.sh:31 warns about -- so this script has never started a
# DDP rank. The --srun flag exists for precisely this, and wraps the
# singularity call in `srun --kill-on-bad-exit=1` so one dying rank takes the
# step down instead of hanging (every other multi-rank script uses the flag
# form already).
spectro_exec --srun "
        # runtime.distributed=auto detects SLURM_NTASKS>1 and inits DDP from the
        # env (SLURM_PROCID/LOCALID + MASTER_ADDR/PORT). num_workers is per-rank.
        python -m spectro_nn.main train \
            runtime.distributed=auto \
            training.num_workers=8 \
            ${OVERRIDES}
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
