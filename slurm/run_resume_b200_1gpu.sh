#!/bin/bash
#
# SLURM Job Script for spectro-nn Training — RESUME (B200, 1 GPU)
# =================================================================
#
# Continues an interrupted run via `spectro train --resume`: reloads that
# run's own config, model/optimizer/scheduler/scaler state, epoch, and RNG
# state from <output_dir>/checkpoints/latest.pt, then trains from the next
# epoch. Requires the run to have completed at least one epoch under
# --resume-aware code (latest.pt is written every epoch and on preemption).
#
# Usage:
#   sbatch slurm/run_resume_b200_1gpu.sh <output_dir>                        # resume as-is
#   sbatch slurm/run_resume_b200_1gpu.sh <output_dir> "training.num_epochs=150"  # + overrides
#
# --signal=B:USR1@180 makes SLURM send SIGUSR1 180s before the wall-time
# kill; the trainer catches it, saves latest.pt at the next epoch boundary,
# and exits cleanly — re-submit this same script afterwards to continue.
#
#SBATCH --job-name=SpectroNN_Resume_b200_1GPU
#SBATCH --account=my-account
#SBATCH --partition=jobs-gpu
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-gpu=32
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --signal=B:USR1@180
#SBATCH -o logs/spectro_resume_%j.log
#SBATCH -e logs/spectro_resume_%j.err

# ==============================================================================
# Configuration
# ==============================================================================

# sbatch runs a *copy* of this file from /var/spool/slurmd/job<id>/, so the
# repo cannot be derived from ${BASH_SOURCE[0]} -- see slurm/lib.sh.
SPECTRO_REPO_DIR="${SPECTRO_REPO_DIR:-/scratch/user/spectro-nn}"
source "${SPECTRO_REPO_DIR}/slurm/lib.sh"

OUTPUT_DIR="$1"
EXTRA_OVERRIDES="${2:-}"

if [ -z "${OUTPUT_DIR}" ]; then
    echo "Usage: sbatch slurm/run_resume_b200_1gpu.sh <output_dir> [extra overrides]"
    exit 1
fi

if [ ! -f "${OUTPUT_DIR}/checkpoints/latest.pt" ]; then
    echo "No checkpoints/latest.pt under ${OUTPUT_DIR} — nothing to resume."
    echo "Start a fresh run with run_job_b200_1gpu.sh instead."
    exit 1
fi

# Create logs directory

# ==============================================================================
# Job Information
# ==============================================================================

echo "======================================"
echo "spectro-nn Training Job (resume)"
echo "======================================"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: ${SLURM_NODELIST}"
echo "GPU: ${CUDA_VISIBLE_DEVICES}"
echo "Resuming: ${OUTPUT_DIR}"
echo "Extra overrides: ${EXTRA_OVERRIDES}"
echo "Start time: $(date)"
echo "======================================"

# ==============================================================================
# Run Training
# ==============================================================================

# --signal=B:USR1@180 targets THIS batch shell (that is what the B: prefix
# means), not the job step. Run in the foreground with no trap, bash's default
# disposition for SIGUSR1 is to terminate, so the script -- and the training
# under it -- died at T-180s without the trainer ever hearing the signal. The
# header above promises the opposite, and on a *resume* script the cost is the
# whole epoch: the next resume restarts from an older latest.pt.
#
# Same idiom as run_search.sh: background the container, forward the signal to
# the python process, and wait for it. `exec python` inside makes python
# replace the inner shell, so the signal reaches the trainer directly.
CHILD_PID=""
trap 'echo "Forwarding SIGUSR1 to trainer (wall-time approaching)"; kill -USR1 "${CHILD_PID}" 2>/dev/null' USR1
trap 'echo "Forwarding SIGTERM to trainer"; kill -TERM "${CHILD_PID}" 2>/dev/null' TERM

spectro_exec --background "
        exec python -m spectro_nn.main train --resume ${OUTPUT_DIR} ${EXTRA_OVERRIDES}
"
CHILD_PID="${SPECTRO_CHILD_PID}"

# A trapped signal interrupts `wait`, so loop until the child actually exits.
# (No set +e/-e pair: this script never enabled errexit.)
wait "${CHILD_PID}"
EXIT_CODE=$?
while kill -0 "${CHILD_PID}" 2>/dev/null; do
    wait "${CHILD_PID}"
    EXIT_CODE=$?
done

# ==============================================================================
# Job Complete
# ==============================================================================

echo "======================================"
echo "Job finished at $(date)"
echo "Exit code: ${EXIT_CODE}"
echo "======================================"

exit ${EXIT_CODE}
