#!/bin/bash
#
# SLURM Job Script for scripts/probe_local_memory.py on a cluster B200
# ======================================================================
#
# Same synthetic-batch memory probe used locally on a workstation, run here
# to get the *real* cluster-GPU frontier (more VRAM than nuk/mac) before
# widening a search space to rely on it. Output is a CSV, not a search —
# no Optuna study, no training data needed.
#
# Runs in the script's MODEL mode: calibrate a closed form, verify it against
# measurement, then bisect the one unknown scalar (the usable VRAM ceiling).
# See the module docstring for why that beats a grid here.
#
# Usage:
#   sbatch slurm/run_job_b200_probe_memory.sh
#   sbatch slurm/run_job_b200_probe_memory.sh "--mode grid --stop-after-oom ..."
#   sbatch slurm/run_job_b200_probe_memory.sh "" logs/probe_custom_name.csv   # override just the CSV path
#
#SBATCH --job-name=SpectroNN_ProbeMemory_b200_1GPU
#SBATCH --account=my-account
# jobs-gpu, NOT jobs-gpu-long. Jobs 4209721 and 4209749 both died on
# jobs-gpu-long with CUDA error 802 (see the health check below) while
# run_job_b200_1gpu.sh was training happily on jobs-gpu at the same time --
# same container, same --nv, same driver, different node pool. The probe needs
# 01:30, so it has no reason to be on the 7-day partition at all.
#SBATCH --partition=jobs-gpu
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#SBATCH -o logs/spectro_probe_%j.log
#SBATCH -e logs/spectro_probe_%j.err

# ==============================================================================
# Configuration
# ==============================================================================

# sbatch runs a *copy* of this file from /var/spool/slurmd/job<id>/, so the
# repo cannot be derived from ${BASH_SOURCE[0]} -- see slurm/lib.sh.
SPECTRO_REPO_DIR="${SPECTRO_REPO_DIR:-/scratch/user/spectro-nn}"
source "${SPECTRO_REPO_DIR}/slurm/lib.sh"

# Probe args: use argument or default.
#
# WHY THIS IS NO LONGER A GRID
# logs/probe_b200_4209192.csv ran the blind sweep and got 81 successful rows
# before the 04:00 wall. Fitting those to
# peak = p_L*f^2 + batch*patch^3*(a1_L*f + a0)   (spectro_nn.core.memory_model)
# reproduces EVERY one of them to 1e-4 GB, and predicts a held-out blocks=5
# point that was never in the fit to 0.004 GB. Peak allocation is a closed form
# here, not an empirical surface: a caching allocator on fixed cuDNN algorithm
# choices is deterministic, so ~12 probes already determined the other 69.
#
# What that sweep did NOT pin down is the only genuinely unknown number, the
# usable ceiling. It bracketed it between 164.96 GB (largest fit) and 177.99 GB
# (smallest OOM) — a 13 GB band, i.e. a whole filter tier of ambiguity at the
# operating point — because a grid walks toward the frontier instead of aiming
# at it. Model mode spends its probes on calibration, on verifying the
# extrapolation against measurement, and then on bisecting that band.
#
# RESULT (job 4211490, logs/probe_b200_4211490.csv): 33 probes closed that band
# to 1.2 GB — 176.82 GB fits, 177.99 GB OOMs — and fitted blocks 2-5 to 1e-4 GB.
# blocks=6 came back at a 9.9% residual and is excluded from the report; its
# params term jumps 10x, so the closed form does not describe it. Probe depth 6
# with --mode grid if it is ever wanted.
#
# One caveat for the next run: the VERIFY phase produced nothing. Its first
# per-depth verification point (2L 256p 224f 2n, predicted 246 GB) OOMed, and
# the phase stops at the first OOM, so the run reported "fit is UNCHECKED".
# What rescued it was a frontier probe that happened to land far outside its
# depth's calibration box — 5L 224p 112f 4n, predicted 176.816, measured
# 176.819 — i.e. the extrapolation was confirmed at the deepest depth in the
# search space, by luck rather than by design. Do not read a clean frontier
# bisection as verification on its own; check that the largest fit sits well
# outside the calibration box before trusting the numbers.
#
# Ranges stay at the GPU's real span (filters 64..256, blocks 2..6, patch
# 192..256, batch 1..8) rather than search_arch_v7's current bounds: the point
# is to find the ceiling, not to confirm the box that already exists. In model
# mode a wide range costs nothing extra — it widens the REPORT, not the number
# of probes, since everything outside the calibration and bisection sets is
# predicted rather than run. Patch <= 160 is still excluded: it came back True
# at every combination tried, so it cannot move the frontier.
#
# --report-at 192 4 makes the emitted search_space snippet land on the
# operating point search_arch_v7 / search_loss_v8 actually train at.
#
# --mem=128G matches the real training jobs: the probe allocates the model
# straight on the GPU, but the cgroup still has to cover the CUDA host-side
# context. Each combo runs in its own subprocess (probe_local_memory.py),
# so a driver-level crash on one combo can't take the rest of the sweep with
# it the way it did in logs/probe_b200_4207935.csv. One such crash survives in
# the 4209192 CSV (blocks=2 patch=256 filters=128 batch=2, predicted 140.6 GB
# while a 140.9 GB combo succeeded) — model mode reports it separately instead
# of treating it as a memory limit, and re-probes it as a normal candidate.
#
# The probe runs with autocast bf16 by default, matching training=standard
# (use_amp: true) — pass --no-amp only to measure an fp32 frontier.
#
# ~32 probes at roughly a minute each, hence 01:30:00 rather than the grid's
# 04:00:00.
PROBE_ARGS="${1:---filters 64 96 128 160 192 224 256 --blocks 2 3 4 5 6 --patch 192 224 256 --batch 1 2 4 8 --report-at 192 4}"
CSV_PATH="${2:-${SCRIPT_DIR}/logs/probe_b200_${SLURM_JOB_ID}.csv}"

# Create logs directory

# ==============================================================================
# Job Information
# ==============================================================================

echo "======================================"
echo "spectro-nn Memory Probe Job"
echo "======================================"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: ${SLURM_NODELIST}"
echo "GPU: ${CUDA_VISIBLE_DEVICES}"
echo "Probe args: ${PROBE_ARGS}"
echo "CSV path: ${CSV_PATH}"
echo "Start time: $(date)"
echo "======================================"

# GPU health check BEFORE the probe. Jobs 4209721 and 4209749 both held a b200
# with CUDA_VISIBLE_DEVICES=0 set and still could not start CUDA:
#
#   torch.cuda.is_available()=False, device_count=1
#   libcuda.so.1 loads, so the driver IS visible
#   CUDA error 802: system not yet initialized
#
# 802 is cudaErrorSystemNotReady. On an NVSwitch/NVLink part it means
# nvidia-fabricmanager (or, on Blackwell, nvidia-imex) is down or mismatched
# against the driver ON THAT NODE. nvidia-smi still lists the GPU, so the plain
# smi output does NOT catch it — the Fabric section is what does.
#
# Job 4209753 then hit it on the B200 node (jobs-gpu) too, WHILE a training job was
# running on that same node, and this check is what explained it:
#
#   Fabric  State : In Progress      <- not "Completed"
#           CliqueId : N/A
#   systemctl is-active nvidia-fabricmanager -> active
#
# The fabric never converges. Already-running processes keep their CUDA context,
# so a live training job on the node proves nothing about whether a NEW job can
# start there. That is why the partition swap alone did not help, and why
# "active" from systemctl is not the signal to trust — Fabric State is.
# search/retrain/finalize all target jobs-gpu-long and will fail the same way.
# This is an admin ticket (fabricmanager, and on Blackwell nvidia-imex), not a
# config problem. To pin or avoid a specific node:
#     sbatch --exclude=<node> slurm/run_job_b200_probe_memory.sh
#     sbatch --nodelist=<node> slurm/run_job_b200_probe_memory.sh
echo "--- host nvidia-smi ---"
nvidia-smi || echo "nvidia-smi FAILED on the host: the node's driver stack is broken"
echo "--- NVLink fabric state (what error 802 is about) ---"
nvidia-smi -q | grep -A4 -i "^\s*Fabric" || echo "no Fabric section reported"
echo "--- fabric manager service ---"
systemctl is-active nvidia-fabricmanager 2>/dev/null || echo "fabricmanager status not queryable from the job"
echo "======================================"

# ==============================================================================
# Run Probe
# ==============================================================================

spectro_exec "
        # Environment kept identical to run_job_b200_1gpu.sh's. The probe exists
        # to measure the frontier the training jobs will hit, so anything that
        # could shift allocation behaviour must match what they run under.
        python scripts/probe_local_memory.py ${PROBE_ARGS} --csv ${CSV_PATH}
"

EXIT_CODE=$?

# ==============================================================================
# Job Complete
# ==============================================================================

echo "======================================"
echo "Job finished at $(date)"
echo "Exit code: ${EXIT_CODE}"
echo "CSV written to: ${CSV_PATH}"
echo "======================================"

exit ${EXIT_CODE}
