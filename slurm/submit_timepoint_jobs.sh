#!/bin/bash
# Submit the four timepoint-specific trainings of one recipe to SLURM.
#
# Usage: ./slurm/submit_timepoint_jobs.sh [preset-prefix]
#   default prefix exp1_v7d2_v8c2_safe -> exp1_v7d2_v8c2_safe_{24h,48h,72h,168h}
#
# The per-timepoint datasets must exist first:
#   python3 scripts/split_dataset_by_timepoint.py <training_data_root>/<cohort>
# A 300-epoch timepoint run (a quarter of the cohort per epoch) fits one 8 h
# jobs-gpu job, so no resume chain is needed.

PREFIX="${1:-exp1_v7d2_v8c2_safe}"

for timepoint in 24h 48h 72h 168h; do
    preset="${PREFIX}_${timepoint}"
    if [ ! -f "configs/hydra/experiment/${preset}.yaml" ]; then
        echo "No preset configs/hydra/experiment/${preset}.yaml - run from the repo root." >&2
        exit 2
    fi
    echo "Submitting job for $preset..."
    sbatch slurm/run_job_b200_1gpu.sh "+experiment=$preset"
done

echo "All jobs submitted."
