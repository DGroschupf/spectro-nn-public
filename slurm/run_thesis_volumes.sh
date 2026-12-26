#!/bin/bash
#
# SLURM Job Script: thesis volume pass over the saved test predictions
# =====================================================================
# Runs results/thesis_volumes.py in manifest mode on the cluster, where the
# test archives of every trained model already sit in
# <run>/checkpoints/evaluation/test/, and writes one small pickle per case
# (ROI activities, COV, radial profiles) to outputs/thesis_test_cache/<series>/.
# Only those pickles (~2 MB per series) are pulled to the Mac; the archives
# themselves (3-6 GB per model) stay here.
#
#   sbatch slurm/run_thesis_volumes.sh [<manifest>] [<cache_root>]
#   sbatch slurm/run_thesis_volumes.sh results/thesis_volumes_manifest.json outputs/thesis_test_cache
#
# Why a MIG slice and not jobs-cpu: the pass is pure numpy/scipy (~11 s per
# case, one process each), but jobs-cpu-qos caps the whole group at 384 CPUs
# and is usually full; a 1g.10gb slice on jobs-gpu comes with 16 cores under
# jobs-gpu-qos and is otherwise idle. WORKERS (default 16) processes, ~1 GB
# each. Existing pickles are skipped, so a re-run after new models land only
# does the new series. Relative paths resolve against the repo dir.
#
#SBATCH --job-name=SpectroNN_ThesisVolumes
#SBATCH --account=my-account
#SBATCH --partition=jobs-gpu
#SBATCH --gres=gpu:nvidia_a100_1g.10gb:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH -o logs/spectro_thesis_volumes_%j.log
#SBATCH -e logs/spectro_thesis_volumes_%j.err

set -uo pipefail

# sbatch runs a *copy* of this file from /var/spool/slurmd/job<id>/, so the
# repo cannot be derived from ${BASH_SOURCE[0]} -- see slurm/lib.sh.
SPECTRO_REPO_DIR="${SPECTRO_REPO_DIR:-/scratch/user/spectro-nn}"
source "${SPECTRO_REPO_DIR}/slurm/lib.sh"

MANIFEST="${1:-results/thesis_volumes_manifest.json}"
CACHE_ROOT="${2:-outputs/thesis_test_cache}"
WORKERS="${WORKERS:-16}"

spectro_banner "spectro-nn thesis volume pass" "Manifest: ${MANIFEST}" \
    "Cache: ${CACHE_ROOT}" "Workers: ${WORKERS}"

EXIT_CODE=0
# One thread per process: the pool is the parallelism, 16 x 4 threads would
# oversubscribe the 16 cores of the slice.
spectro_exec "
        export OMP_NUM_THREADS=1
        python results/thesis_volumes.py --manifest '${MANIFEST}' \
            --cache-root '${CACHE_ROOT}' --workers ${WORKERS}
" || EXIT_CODE=$?

spectro_finish "${EXIT_CODE}" "thesis volume pass"
exit "${EXIT_CODE}"
