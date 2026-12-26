# 0006 — Generate the hardware-variant SLURM scripts from one matrix

> **Status:** Accepted · **Date:** 2026-09-03

## Context

The train, finalize and retrain submit scripts exist in many hardware
variants (GPU type, count, partition, memory, wall time, DDP or FSDP). They
were copy-pasted, and they drifted: job names stopped matching the `--gres`
lines, and `run_job_a100_2gpu.sh` announced itself as a B200 job. Separately,
a script cannot find the repository from `${BASH_SOURCE[0]}`, because `sbatch`
runs a spooled copy (job 4210438 died that way).

## Decision

- `slurm/job_matrix.yaml` has one row per script. `slurm/templates/<kind>.sh.tmpl`
  holds one template per job kind, and `scripts/gen_slurm_scripts.py` renders
  the rows into `slurm/`. The rendered scripts are committed, so `sbatch` needs
  only the checkout.
- The body every script shares (repo and container paths, job environment,
  banner, exit report) is `slurm/lib.sh`, sourced through an explicit
  `SPECTRO_REPO_DIR`.
- Scripts with a distinct purpose (search array, pipeline, resume, multi-node
  DDP, eval, infer, memory probe) stay hand-written.

## Consequences

- A hardware change is one matrix row. `tests/test_slurm_scripts.py` runs
  `gen_slurm_scripts.py --check` and fails when a rendered script is stale.
- Cost: generated files must not be edited by hand (their header says so).

## Evidence

- `b5a0dea` (generated SLURM scripts), `29206b1` (moved to `slurm/`).
- [Cluster operations](../slurm.md).
