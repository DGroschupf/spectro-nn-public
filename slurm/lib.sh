# shellcheck shell=bash
#
# Shared body for every run_*.sh SLURM submit script.
#
# The scripts differ only in their #SBATCH header (GPU type/count, memory,
# time limit, partition) and in the command they run inside the container.
# Everything else — repo location, container image, the environment the job
# needs, the banner and the exit reporting — was copy-pasted into all of them,
# which is how run_job_a100_2gpu.sh ended up announcing itself as a b200 job.
# It lives here once instead.
#
# Sourced, never executed:
#
#   SPECTRO_REPO_DIR="${SPECTRO_REPO_DIR:-/scratch/user/spectro-nn}"
#   source "${SPECTRO_REPO_DIR}/slurm/lib.sh"
#   spectro_banner "spectro-nn Training Job" "Overrides: ${OVERRIDES}"
#   EXIT_CODE=0
#   spectro_exec "python -m spectro_nn.main train ${OVERRIDES}" || EXIT_CODE=$?
#   spectro_finish "${EXIT_CODE}" "Training"
#   exit "${EXIT_CODE}"
#
# The train / finalize / retrain scripts are rendered from slurm/job_matrix.yaml
# by scripts/gen_slurm_scripts.py; edit the matrix or slurm/templates/, not the
# generated files.
#
# The repo path must be spelled out like that, NOT derived from
# ${BASH_SOURCE[0]}: sbatch stages a copy of the submit script at
# /var/spool/slurmd/job<id>/slurm_script and runs *that*, so inside a job
# ${BASH_SOURCE[0]} points at the spool directory and the source silently
# misses. Job 4210438 died that way -- "slurm/lib.sh: No such file or
# directory", then "spectro_exec: command not found", exit 127.
#
# Both paths are overridable from the environment so the scripts can be
# exercised outside the cluster (SPECTRO_REPO_DIR=$PWD ./slurm/run_job.sh).

SCRIPT_DIR="${SPECTRO_REPO_DIR:-/scratch/user/spectro-nn}"
CONTAINER="${SPECTRO_CONTAINER:-${SCRIPT_DIR}/spectro-nn-container.sif}"

mkdir -p "${SCRIPT_DIR}/logs"


spectro_banner() {
    # $1 = job title, remaining args = extra lines to print under it.
    local title="$1"
    shift
    echo "======================================"
    echo "${title}"
    echo "======================================"
    echo "Job ID: ${SLURM_JOB_ID:-}"
    echo "Node: ${SLURM_NODELIST:-}"
    echo "GPU: ${CUDA_VISIBLE_DEVICES:-}"
    local line
    for line in "$@"; do
        echo "${line}"
    done
    echo "Start time: $(date)"
    echo "======================================"
}


spectro_exec() {
    # Run a command inside the container with the job environment set up.
    #
    #   spectro_exec [--srun|--background] "<shell inside the container>"
    #
    # --srun wraps the call in `srun --kill-on-bad-exit=1` for the multi-rank
    # scripts, so one dying rank takes the step down instead of hanging.
    #
    # --background runs it with `&` and publishes the pid as
    # SPECTRO_CHILD_PID, which the search workers need so the script can
    # forward SLURM's SIGUSR1 wall-time warning to the python process.
    #
    # The payload is expanded by the *calling* shell, exactly as it was when
    # each script embedded it in a double-quoted heredoc. Anything that must
    # reach the inner shell unexpanded stays backslash-escaped by the caller.
    local -a launcher=()
    local background=0
    while :; do
        case "${1:-}" in
            --srun) launcher=(srun --kill-on-bad-exit=1); shift ;;
            --background) background=1; shift ;;
            *) break ;;
        esac
    done
    local payload="$1"

    if [ "${background}" -eq 1 ]; then
        "${launcher[@]}" singularity exec --nv \
            -B "${SCRIPT_DIR}:${SCRIPT_DIR}" \
            --pwd "${SCRIPT_DIR}" \
            "${CONTAINER}" \
            /bin/bash -c "
        export PYTHONUNBUFFERED=1
        export PYTHONIOENCODING=utf-8
        export OMP_NUM_THREADS=4
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        export TRITON_CACHE_DIR=${SCRIPT_DIR}/.cache/triton
        export TORCHINDUCTOR_CACHE_DIR=${SCRIPT_DIR}/.cache/inductor
        export PYTHONPATH=${SCRIPT_DIR}/src:\${PYTHONPATH:-}
        export SPECTRO_WORKSTATION=cluster
        cd ${SCRIPT_DIR}
${payload}
    " &
        SPECTRO_CHILD_PID=$!
        return 0
    fi

    "${launcher[@]}" singularity exec --nv \
        -B "${SCRIPT_DIR}:${SCRIPT_DIR}" \
        --pwd "${SCRIPT_DIR}" \
        "${CONTAINER}" \
        /bin/bash -c "
        export PYTHONUNBUFFERED=1
        export PYTHONIOENCODING=utf-8
        export OMP_NUM_THREADS=4
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        export TRITON_CACHE_DIR=${SCRIPT_DIR}/.cache/triton
        export TORCHINDUCTOR_CACHE_DIR=${SCRIPT_DIR}/.cache/inductor
        export PYTHONPATH=${SCRIPT_DIR}/src:\${PYTHONPATH:-}
        export SPECTRO_WORKSTATION=cluster
        cd ${SCRIPT_DIR}
${payload}
    "
}


spectro_finish() {
    # $1 = exit code, $2 = optional job label for the closing banner.
    # Only reports; the caller exits with the code so this stays usable
    # under `set -e`.
    local code="$1"
    local label="${2:-Job}"
    echo "======================================"
    echo "${label} finished at $(date)"
    echo "Exit code: ${code}"
    echo "======================================"
}
