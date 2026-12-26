#!/bin/bash
#
# SLURM Job Script for spectro-nn Synthetic Corpus Generation (CPU only)
# =====================================================================
#
# Usage (the argument is passed to `spectro synth` after the dataset root):
#   sbatch slurm/run_synth.sh "--name synth_plain_10k --cases 10000 --fwhm-mm 24 --counts-per-ml 200"
#   sbatch --mem=400G slurm/run_synth.sh "--name synth_plain_25k --cases 25000 ..."
#
# Writes <training_data_root>/<name>/{train,val,test}/*.npz, the root every
# train job reads (configs/hydra/data/cluster.yaml), so the corpus trains with
# data.training_data=<name> and nothing else.
#
# Resources: one single-threaded process, ~0.1-0.2 s per 96^3 case, so a CPU
# node and no GPU. The writer keeps every case in memory until it assigns the
# splits (io/synthetic_dataset.py, write_dataset) -- ~14 MB per 96^3 case, so
# --mem has to grow with --cases: the default 192G covers ~12k cases.
#
#SBATCH --job-name=SpectroNN_Synth
#SBATCH --account=my-account
#SBATCH --partition=jobs-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=192G
#SBATCH --time=08:00:00
#SBATCH -o logs/spectro_synth_%j.log
#SBATCH -e logs/spectro_synth_%j.err

# sbatch runs a *copy* of this file from /var/spool/slurmd/job<id>/, so the
# repo cannot be derived from ${BASH_SOURCE[0]} -- see slurm/lib.sh.
SPECTRO_REPO_DIR="${SPECTRO_REPO_DIR:-/scratch/user/spectro-nn}"
source "${SPECTRO_REPO_DIR}/slurm/lib.sh"

DATA_ROOT="${SCRIPT_DIR}/training_data"
SYNTH_ARGS="${1:---name synthetic_pvc}"

spectro_banner "spectro-nn Synthetic Corpus (CPU, jobs-cpu)" "Root: ${DATA_ROOT}" "Args: ${SYNTH_ARGS}"

EXIT_CODE=0
spectro_exec "
        python -m spectro_nn.main synth ${DATA_ROOT} ${SYNTH_ARGS}
" || EXIT_CODE=$?

spectro_finish "${EXIT_CODE}" "Synthetic corpus generation"
exit "${EXIT_CODE}"
