#!/bin/bash
#
# END-TO-END tuning pipeline: search -> (auto) finalize+retrain.
# ==============================================================
# Run this ONCE on the login node (NOT via sbatch). It submits the search
# array, then submits the finalize job with a dependency so it starts only
# after the whole search array finishes. The finalize job picks the best
# trial, writes the retrain config, and trains it to full length.
#
# Usage:
#   ./slurm/run_pipeline.sh
#   ./slurm/run_pipeline.sh search_swinfir exp1_swinfir_retrain
#
# Result:
#   - study:        outputs/exp1-search-l1-v6/optuna/study.journal
#   - best preset:  configs/hydra/experiment/exp1_l1_retrain_generated.yaml
#   - trained model: outputs/exp1-l1-best/checkpoints/{best_model,final_model}.pt

set -euo pipefail
# Submit paths below, and the logs/ paths inside the scripts, are repo-relative.
cd "$(dirname "${BASH_SOURCE[0]}")/.."

SEARCH_EXPERIMENT="${1:-search_loss_v8c}"
TEMPLATE="${2:-exp1_l1_retrain}"

# afterany (not afterok): the study is usable even if a single worker fails
# (e.g. one OOM). The finalize job aborts itself if no trial completed.
SEARCH_ID=$(sbatch --parsable slurm/run_search.sh "${SEARCH_EXPERIMENT}")
echo "Submitted search array: ${SEARCH_ID}"

FINALIZE_ID=$(sbatch --parsable \
    --dependency=afterany:"${SEARCH_ID}" \
    slurm/run_finalize.sh "${SEARCH_EXPERIMENT}" "${TEMPLATE}")
echo "Submitted finalize (after search): ${FINALIZE_ID}"

echo
echo "Pipeline queued. Track with:"
echo "  squeue --me"
echo "  tail -f logs/spectro_search_${SEARCH_ID}_*.err"
echo "  tail -f logs/spectro_finalize_${FINALIZE_ID}.log"
