# 0002 — Track experiments in a custom, torch-free SQLite catalog instead of MLflow

> **Status:** Accepted · **Date:** 2026-06-25 (MLflow removed 2026-07-21)

## Context

Runs happen on three machines: a laptop (`mac`), a group workstation (`nuk`)
and the SLURM cluster. Each writes models, inferences, evaluations and
searches. MLflow tracked training runs, but:

- its SQLite backend contended under parallel search workers on NFS (`02243c6`,
  "avoid MLflow SQLite contention during parallel search");
- it models runs, not the project's objects: inferences on registered datasets,
  evaluations linked to an inference, salience maps, cluster jobs;
- there was no way to merge records between machines that are not always
  connected, and absolute paths from one machine are meaningless on another;
- the UI and the catalog tooling had to import the ML stack to read anything.

## Decision

A separate package, `src/spectro_db`, holds a SQLite catalog:

- **Standard library plus `pyyaml`/`typer` only.** It never imports torch or
  `spectro_nn`, and the dependency points `spectro_nn → spectro_db` only.
- **Portable paths.** Every file is `(workstation, relative path)`, resolved
  through a per-machine registry at read time.
- **Merge, not share.** Each machine owns its file. `spectro db sync` merges a
  copied remote file: per-row last-write-wins on `updated_at`, with
  `updated_machine` breaking ties, soft-delete tombstones, and an atomic commit
  after integrity checks.
- **Behind a port.** `spectro_nn` reaches it only through
  `adapters/sqlite_tracking_adapter.py` (satisfies `TrackingPort`) and
  `adapters/sqlite_catalog_adapter.py` (satisfies `CatalogPort`).
- Mounted as `spectro db …`, lazily, so the catalog CLI starts without torch.

## Consequences

- The UI, sync and catalog CLI run on any machine. The catalog knows every
  object the project produces, and jobs are linked to the configs they ran.
- Offline machines converge by exchanging files. Conflicts resolve
  deterministically, with no shared baseline.
- Cost: this is the project's own code to maintain (schema versions, additive
  migrations, sync). There is no MLflow UI, so the Streamlit hub fills that
  role.
- Search trials do not flush per-epoch metrics to the catalog. What is kept of
  a trial is `trial_traces/` on disk and the search's summary row.

## Evidence

- `304fa8d` (package), `c11156c` (cutover), `0a262d5` (MLflow removed).
- `src/spectro_db/schema.py`, `src/spectro_db/services/sync.py`,
  `src/spectro_db/io/paths.py`; `tests/spectro_db/`.
- User documentation: [Experiment catalog](../spectro_db.md).
