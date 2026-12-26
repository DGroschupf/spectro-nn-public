#!/bin/bash
#
# SLURM ARRAY Job: distributed Optuna hyperparameter SEARCH
# =========================================================
# Every array task is one Optuna worker; all workers share the JournalStorage
# file in the config, forming a single distributed ASHA study.
#
# Usage:
#   sbatch slurm/run_search.sh
#   sbatch slurm/run_search.sh search_swinfir       # an experiment/ preset name (archived/<name> for old ones)
#
# Array width = number of concurrent GPU workers. Set total tasks AND the %
# throttle to your per-user QOS cap so every worker runs immediately for the
# full window (no late stragglers that risk being killed mid-trial).
# jobs-gpu-long allows 4 concurrent B200 (7-day max wall). `0-3%4` = 4 workers.
# The per-worker run length is bounded by optimization.timeout_seconds in the
# config (default 3 days), so --time is just the safety cap.
#
# --signal=B:USR1@180 sends SIGUSR1 to this batch script 180 s before the
# wall-time kill. The script forwards it into the container; the worker traps
# it (cli optimize-spectro installs the handler) and finishes its current
# trial as PRUNED instead of leaving an orphaned RUNNING trial in the journal.
#
#SBATCH --job-name=SpectroNN_Search_b200_4GPU
#SBATCH --account=my-account
#SBATCH --partition=jobs-gpu-long
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-gpu=24
#SBATCH --mem=96G
#SBATCH --time=7-00:00:00
#SBATCH --array=0-3%4
#SBATCH --signal=B:USR1@180
#SBATCH -o logs/spectro_search_%A_%a.log
#SBATCH -e logs/spectro_search_%A_%a.err

set -euo pipefail

# sbatch runs a *copy* of this file from /var/spool/slurmd/job<id>/, so the
# repo cannot be derived from ${BASH_SOURCE[0]} -- see slurm/lib.sh.
SPECTRO_REPO_DIR="${SPECTRO_REPO_DIR:-/scratch/user/spectro-nn}"
source "${SPECTRO_REPO_DIR}/slurm/lib.sh"
EXPERIMENT="${1:-search_loss_v8c}"
# The journal dir is auto-created by the Optuna adapter; results land in the
# spectro_db catalog (tracking.provider=sqlite) and search_results.json.


echo "======================================"
echo "spectro-nn Hyperparameter Search (worker ${SLURM_ARRAY_TASK_ID})"
echo "======================================"
echo "Array job: ${SLURM_ARRAY_JOB_ID}  task: ${SLURM_ARRAY_TASK_ID}"
echo "Node: ${SLURM_NODELIST}"
echo "GPU: ${CUDA_VISIBLE_DEVICES}"
echo "Experiment: ${EXPERIMENT}"
echo "Start time: $(date)"
echo "======================================"

# A host-RAM cgroup OOM kills the worker with an uncatchable SIGKILL (exit
# 137), so the study's own `catch=(Exception,)` and CUDA-OOM handler cannot
# save it. Because all workers share a persistent JournalStorage study, a
# freshly launched worker simply resumes pulling new trials — so we relaunch
# the container on an unexpected death (up to MAX_RESTARTS) instead of letting
# one OOM take this array task, and the whole search, down. Graceful shutdowns
# (SLURM wall-time SIGUSR1 / scancel SIGTERM) exit 0 and are never restarted.
MAX_RESTARTS="${SEARCH_MAX_RESTARTS:-10}"
SHUTDOWN=0
CHILD_PID=""

trap 'SHUTDOWN=1; echo "Forwarding SIGUSR1 to worker (wall-time approaching)"; kill -USR1 "${CHILD_PID}" 2>/dev/null' USR1
trap 'SHUTDOWN=1; echo "Forwarding SIGTERM to worker"; kill -TERM "${CHILD_PID}" 2>/dev/null' TERM

launch_worker() {
    # Run the container in the background so this script can forward SLURM's
    # USR1 pre-kill warning to the python worker. `exec python` makes python
    # replace the inner shell, so the signal reaches the worker directly.
    spectro_exec --background "
            exec python -m spectro_nn.main optimize +experiment=${EXPERIMENT} training.num_workers=4
"
    CHILD_PID="${SPECTRO_CHILD_PID}"
}

set +e
ATTEMPT=0
while :; do
    launch_worker

    # A trapped signal interrupts `wait`, so loop until the child actually exits.
    wait "${CHILD_PID}"
    EXIT_CODE=$?
    while kill -0 "${CHILD_PID}" 2>/dev/null; do
        wait "${CHILD_PID}"
        EXIT_CODE=$?
    done

    # Clean exit, or a shutdown we deliberately forwarded: stop for good.
    if [ "${EXIT_CODE}" -eq 0 ] || [ "${SHUTDOWN}" -eq 1 ]; then
        break
    fi

    ATTEMPT=$((ATTEMPT + 1))
    if [ "${ATTEMPT}" -gt "${MAX_RESTARTS}" ]; then
        echo "Worker died (exit ${EXIT_CODE}); reached MAX_RESTARTS=${MAX_RESTARTS} — giving up."
        break
    fi
    echo "Worker died (exit ${EXIT_CODE}, likely OOM) at $(date) — resuming study (restart ${ATTEMPT}/${MAX_RESTARTS})."
    sleep 10
done
set -e

echo "======================================"
echo "Search worker ${SLURM_ARRAY_TASK_ID} finished at $(date)"
echo "Exit code: ${EXIT_CODE}  (restarts: ${ATTEMPT})"
echo "======================================"

exit ${EXIT_CODE}
