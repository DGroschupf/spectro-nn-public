# 0005 — Share distributed Optuna studies through JournalStorage

> **Status:** Accepted · **Date:** 2026-06-06

## Context

A search runs as a SLURM array: N workers, each on its own GPU, possibly on
different nodes, all proposing and pruning trials in one study. The only
storage every node shares is NFS. SQLite over NFS with concurrent writers
corrupts or locks up, and a database server is not available on the cluster.
A study also has to survive workers dying (OOM kills, wall-time limits) and
restarting.

## Decision

`optimization.storage` takes `journal:<path>` (conventionally
`journal://${data.output_dir}/optuna/study.journal`), and
`adapters/optuna_adapter.py` maps it to Optuna's file-based `JournalStorage`,
an append-only log that is safe for concurrent writers. RDB URLs are still
accepted, and `null` means in-memory, single process, no resume.

## Consequences

- Workers are stateless. A restarted worker resumes pulling trials, which is
  what makes the search scripts' OOM restart loop and the SIGUSR1 → PRUNED
  shutdown safe.
- ASHA pruning compares trials across all workers.
- Cost: optuna-dashboard needs an RDB, so a journal is converted
  (`scripts/convert_optuna_journal.py`, `scripts/pull_from_core.sh --optuna`).
  Restarted studies are seeded from an old journal with
  `scripts/warm_start_study.py`.

## Evidence

- `7480d11` (distributed search pipeline).
- `src/spectro_nn/adapters/optuna_adapter.py` (`_resolve_storage`).
- [Hyperparameter search](../optimizer_readme.md), [Cluster operations](../slurm.md).
