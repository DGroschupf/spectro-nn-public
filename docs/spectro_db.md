# Experiment catalog (`spectro_db`)

> **Status:** Current · **Audience:** anyone looking for a past run, moving
> results between machines, or changing the catalog code.

`spectro_db` is the experiment catalog: one SQLite file per workstation that
records every model, inference, evaluation, salience map, dataset,
hyperparameter search and cluster job. It is a separate package
(`src/spectro_db/`) that uses only the standard library plus `pyyaml` and
`typer`, never torch. The catalog CLI, the Streamlit hub and the sync therefore
run on any machine without the ML stack.

| Question | Answer |
|---|---|
| Where is the database? | `<base_dir>/.spectro/db.sqlite3`, where `base_dir` is this workstation's entry in the registry ([Environment variables](reference/environment.md#workstation-registry-format)) |
| Which workstation am I? | `SPECTRO_WORKSTATION`, else a hostname guess. `spectro db status` prints it. |
| How does a run get in? | `spectro train` / `optimize` / `infer` / `salience` register what they produce through the tracking adapter. Older run directories come in with `spectro db migrate-from-runs` or the UI's **Import** page. |
| How do I see another machine's runs? | Sync its catalog into yours (below). Reads are always local. |
| Why is my search trial missing? | Search trials never flush their per-epoch metrics to the catalog. What survives of a trial is `trial_traces/trial_NNNNN/` on disk and the search's summary row (`hyperparameter_searches`). |

## Commands

```bash
spectro db status                          # workstation, DB path, row counts per table
spectro db list-models [--machine cluster] [--tag best]
spectro db show-model <alias-or-id>        # with its inferences, evaluations, salience maps
spectro db alias <model-id> exp1-l1        # give a model a short, unique alias
spectro db register-npz --path /abs/p07_48h.npz --alias p07_t48   # then: spectro infer --input p07_t48
spectro db jobs                            # which config went to which SLURM job
spectro db sync --from cluster --dry-run   # preview a merge
```

Every command and option: [`spectro db`](cli/db.md) and `spectro db <command> --help`.

## Data model

```mermaid
erDiagram
    models ||--o{ inferences : "model_id"
    models ||--o{ evaluations : "model_id"
    models ||--o{ salience_maps : "model_id"
    inferences |o--o{ evaluations : "inference_id (optional)"
    models {
        text id PK
        text alias UK
        text checkpoint_path_relative
        text checkpoint_workstation
        text config "JSON"
        text metrics "JSON"
        text training_losses "JSON"
        int allow_overwrite
    }
    inferences {
        text id PK
        text model_id FK
        text input_path_relative
        text output_path_relative
        text metrics "JSON"
    }
    evaluations {
        text id PK
        text model_id FK
        text inference_id FK
        text metrics "JSON"
    }
    salience_maps {
        text id PK
        text model_id FK
        text map_path_relative
        text target
        text method
    }
    npz_datasets {
        text id PK
        text alias UK
        text path_relative
        text patient_key
        text timepoint_label
        real hours_post_injection
    }
    hyperparameter_searches {
        text id PK
        text search_name UK
        text best_params "JSON"
        real best_value
    }
    jobs {
        text id PK
        text slurm_job_id
        text kind
        text experiment_preset
        text resolved_config "JSON"
        text linked_model_id
    }
```

The authoritative DDL is `src/spectro_db/schema.py` (`SCHEMA_VERSION`,
`SCHEMA_SQL`, `ADDED_COLUMNS`, `INDEX_SQL`). The diagram shows the columns
that matter for navigation. Every syncable table also carries `created_at`,
`updated_at`, `updated_machine` and a nullable `deleted_at`.

Three rules shape the schema:

1. **Paths are portable.** A file is stored as `(workstation, relative path)`
   and resolved against the reader's workstation registry at read time, so a
   row written on the cluster opens correctly on a laptop after sync.
2. **Deletes are soft.** A delete sets `deleted_at`, and every query hides such
   rows. The row is kept so the deletion can replicate. Deleting a model
   tombstones its inferences, evaluations and salience maps too.
3. **No silent overwrite.** `Catalog.register_model` refuses to replace an
   existing model unless the caller passes `force=True` or the stored row has
   `allow_overwrite=1`.

`sync_log` and `migrations` are local audit tables and are not synced.

## Sync between machines

```mermaid
sequenceDiagram
    participant L as local catalog
    participant S as staging copy
    participant R as remote catalog (rsynced / mounted)
    Note over L,R: spectro db sync --from cluster
    L->>S: checkpoint + copy live DB
    R->>S: per row id: newer updated_at wins<br/>(tie: larger updated_machine)
    S->>S: PRAGMA integrity_check + foreign_key_check
    S->>L: os.replace (atomic)
    Note over L: a crash mid-apply leaves the live DB untouched
```

Sync is one-directional and idempotent. It merges a *remote* catalog file into
the local one. Run it on each machine after copying the other's file over, and
all replicas converge. Tombstones travel as ordinary rows, so additions and
deletions both propagate without a shared baseline. The remote file is opened
read-only and never changed, so `--from` on a mounted share cannot give the
peer's live catalog this machine's journal mode (see
[Catalog on a shared filesystem](#catalog-on-a-shared-filesystem)).

```bash
spectro db sync --from cluster             # remote DB at <cluster base_dir>/.spectro/db.sqlite3, locally reachable
spectro db sync --remote-db /tmp/cluster.sqlite3
```

The UI's **Sync** page does the rsync and the merge in one step ("Pull &
merge") using the workstation's `ssh_host`. **Sync both ways** then runs the
mirror image on the peer. It uploads a snapshot of the local catalog (SQLite
online backup, so the `-wal` tail is included) to a scratch dir there and runs
`SPECTRO_WORKSTATION=<peer> <spectro_cmd> db sync --remote-db <snapshot>` over
ssh. Both ends then converge in one click. The peer merges into its own file
atomically, so rows its running jobs write meanwhile are never clobbered.
`spectro_cmd` comes from the workstation registry
([environment reference](reference/environment.md#workstation-registry-format)).
A peer without one can only be pulled from.

## Importing old run directories

`spectro db migrate-from-runs --root outputs/` (or the UI's **Import → Add from
run dir**) scans a tree and registers everything each run directory holds in
one pass (`spectro_db.services.migration.ingest_run_dir`):

| Found | Becomes |
|---|---|
| `checkpoints/best_model.pt` + `checkpoints/config.json` | a model. The config path is stored, so `spectro infer` finds the config and its normalization stats. |
| `metrics.json` | an evaluation linked to the model |
| `<stem>_pred.npz` | an inference whose input is the sibling `<stem>.npz` |
| `search_results.json` | a hyperparameter-search row, upserted by name. A search-only directory, whose trial checkpoints were deleted, is valid input. |

Re-scanning is idempotent: an already registered model is skipped whole,
auxiliary records included. Anything that cannot be mapped cleanly becomes a
warning in the report, never an abort. `--dry-run` only counts.

## Catalog on a shared filesystem

On the cluster the catalog is one SQLite file on NFS
(`/data2/.../spectro-nn/.spectro/db.sqlite3`), written by every job on every
node. SQLite's WAL mode keeps its lock index in a shared-memory file (`-shm`)
that processes on different hosts cannot share. Over NFS, writers from several
nodes then fail with `sqlite3.OperationalError: locking protocol`. On
2026-09-25 this cost the catalog rows of three trainings that finished within
two hours of each other while other jobs were writing.

`connect()` therefore picks the journal mode per file
(`spectro_db.io.store.journal_mode_for`):

- **Network filesystem** (NFS, CIFS/SMB, Lustre, GPFS, BeeGFS, Ceph, … read
  from `/proc/self/mounts`, longest matching mount point): the rollback
  journal (`DELETE`), which locks through the filesystem.
- **Local disk** (and macOS, which has no mount table): WAL, as before.
- `SPECTRO_DB_JOURNAL_MODE=wal|delete` overrides the detection.

Only a machine's own catalog goes through this. A sync reads the other
machine's file read-only (`connect_readonly`), because a Mac cannot tell a
mounted share from its own disk and would otherwise switch the cluster's file
back to WAL.

Every connection also waits up to 30 s (`BUSY_TIMEOUT_S`) for another writer's
lock instead of failing at once.

**Converting an existing WAL file:** leaving WAL needs every other connection
closed. A training job connects when it starts and holds the connection until
it ends, so while an older job still has the file open in WAL, `connect()`
leaves it in WAL without waiting. The first connection that finds itself alone
converts the file, and the mode is stored in the file from then on.

**The end-of-training write is retried.** A run writes its catalog row once,
when training ends. On a lock error the tracking adapter retries four times,
after 5, 10, 20 and 40 s. Any other error, or a lock that outlasts the
retries, is logged and training still ends normally.

**The row is kept on disk until it is in.** Before that write the adapter
saves the row as `catalog_pending.json` in the run's output directory and
removes the file once the write succeeds. A file left behind is a finished run
the catalog is missing. The next run that registers from the same outputs
folder (`outputs/hydra-run/` on the cluster) writes every row left pending
there, then removes the files, so a missed row fills in by itself. A row the
catalog already has is dropped, and only the machine that trained a run
writes its row (a run dir copied over from nuk keeps its file for nuk).

On 2026-09-26 SwinFIR e300 and the two recon-arm runs still lost their rows:
they had loaded the code from before the journal-mode fix when they started,
and a running job keeps the code it started with.

### A finished run is missing from the catalog

If `run.log` ends with

```text
sqlite tracking: failed to register model '<id>': locking protocol
```

the run is complete (its checkpoints and trace files are on disk), but it has
no row, so `spectro db list-models` and every sync miss it. To add it without
waiting for the next run, inside the container on the cluster:

```bash
python scripts/register_finished_run.py outputs/hydra-run/<run> --dry-run
python scripts/register_finished_run.py outputs/hydra-run/<run>
```

With a `catalog_pending.json` in the run directory, the script writes that
row as saved and removes the file. Without one (runs from before the file
existed), it rebuilds what the trainer would have written: the trainer's
parameter dict (from `checkpoints/config.json`), normalization stats, best
epoch, the last training and validation metrics, the loss history from
`grokking_trace.jsonl` / `validation_trace.jsonl`, and start and end times
from `run.log`. The per-epoch loss components the live run held in memory are
not on disk and are missing from a rebuilt history. Then sync as usual.

## Where the code is

| Layer | Module | Role |
|---|---|---|
| Schema | `spectro_db/schema.py` | DDL, `SCHEMA_VERSION`, additive column migrations |
| IO | `spectro_db/io/store.py` | Connection (journal mode per filesystem, busy timeout, foreign keys), schema init and version check, atomic file replace |
| IO | `spectro_db/io/paths.py` | Workstation registry, `(workstation, relative)` ↔ absolute |
| Services | `spectro_db/services/catalog.py` | `Catalog`: typed CRUD, JSON columns, overwrite protection, cascading soft delete |
| Services | `spectro_db/services/sync.py` | `sync_into`: diff, last-write-wins merge, validated atomic commit |
| Services | `spectro_db/services/migration.py` | Import legacy run directories (idempotent, best effort) |
| CLI | `spectro_db/cli/app.py` | `spectro db …`, mounted lazily by `spectro_nn` |
| Bridge | `spectro_nn/adapters/sqlite_catalog_adapter.py`, `sqlite_tracking_adapter.py` | The only place `spectro_nn` touches `spectro_db`. Tracking accumulates params and metrics during training and registers the model on `end_run`, retrying on lock errors. |

The dependency points one way only: `spectro_nn → spectro_db`. `spectro_db`
must never import `spectro_nn`. Why a custom SQLite catalog exists at all:
[ADR 0002](decisions/0002-sqlite-catalog.md).

## Changing the schema

1. Edit the DDL in `schema.py` and bump `SCHEMA_VERSION`.
2. An added column goes into `ADDED_COLUMNS`, which `init_schema` replays as
   `ALTER TABLE … ADD COLUMN` on older catalogs. Additive only: never reuse a
   column name with a new meaning, because old replicas keep syncing the old
   semantics.
3. An index over a new column goes into `INDEX_SQL`, which is applied after
   the column migrations.
4. Add a test under `tests/spectro_db/`.
