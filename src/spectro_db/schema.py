"""SQLite schema definition for the spectro_db catalog.

The schema is kept as a Python string constant (rather than a ``.sql`` data
file) so it is always importable from the installed wheel without packaging
extra data files. Bump ``SCHEMA_VERSION`` whenever the DDL changes and add a
migration step in ``spectro_db.io.store.init_schema``.

Every syncable table carries ``updated_at`` (ISO-8601 UTC),
``updated_machine`` and a nullable ``deleted_at`` tombstone so the
diff-based sync can resolve conflicts deterministically (last-write-wins,
machine name as tiebreaker) and propagate deletes across machines without a
shared baseline. Deletes are *soft*: rows with ``deleted_at`` set are hidden
from all queries but kept so the tombstone replicates. The ``sync_log`` and
``migrations`` tables are local audit trails and are NOT synced.

The DDL is split into :data:`SCHEMA_SQL` (tables) and :data:`INDEX_SQL`
(indices) because additive column migrations must run *between* the two: an
index over a column added in a later version cannot be created before the
``ALTER TABLE`` that introduces it. See ``spectro_db.io.store.init_schema``.
"""

from __future__ import annotations

SCHEMA_VERSION = 4
"""Bump on any DDL change; ``init_schema`` validates ``PRAGMA user_version``."""

# Tables replicated across workstations during sync, in dependency order so
# inserts/deletes can be applied without violating foreign keys.
SYNCABLE_TABLES: tuple[str, ...] = (
    "models",
    "npz_datasets",
    "inferences",
    "evaluations",
    "salience_maps",
    "hyperparameter_searches",
    "jobs",
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS models (
    id TEXT PRIMARY KEY,
    alias TEXT UNIQUE,
    checkpoint_path_relative TEXT NOT NULL,
    checkpoint_workstation TEXT NOT NULL,
    config_path_relative TEXT,
    config_workstation TEXT,
    config TEXT NOT NULL,
    training_start_datetime TEXT NOT NULL,
    training_end_datetime TEXT,
    training_machine TEXT NOT NULL,
    metrics TEXT,
    training_losses TEXT,
    training_duration_seconds INTEGER,
    allow_overwrite INTEGER NOT NULL DEFAULT 0,
    tags TEXT,
    notes TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    updated_machine TEXT NOT NULL,
    deleted_at TEXT
);

CREATE TABLE IF NOT EXISTS npz_datasets (
    id TEXT PRIMARY KEY,
    alias TEXT UNIQUE NOT NULL,
    path_relative TEXT NOT NULL,
    workstation TEXT NOT NULL,
    registered_datetime TEXT NOT NULL,
    registered_machine TEXT NOT NULL,
    metadata TEXT,
    notes TEXT,
    pseudonym TEXT,
    patient_key TEXT,
    timepoint_label TEXT,
    hours_post_injection REAL,
    source_artifact_id TEXT,
    npz_schema_version INTEGER,
    real_data INTEGER,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    updated_machine TEXT NOT NULL,
    deleted_at TEXT
);

CREATE TABLE IF NOT EXISTS inferences (
    id TEXT PRIMARY KEY,
    model_id TEXT NOT NULL REFERENCES models(id) ON DELETE CASCADE,
    input_path_relative TEXT NOT NULL,
    input_workstation TEXT NOT NULL,
    input_alias TEXT,
    output_path_relative TEXT NOT NULL,
    output_workstation TEXT NOT NULL,
    inference_datetime TEXT NOT NULL,
    inference_machine TEXT NOT NULL,
    inference_duration_seconds INTEGER,
    config_used TEXT,
    metrics TEXT,
    tags TEXT,
    notes TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    updated_machine TEXT NOT NULL,
    deleted_at TEXT
);

CREATE TABLE IF NOT EXISTS evaluations (
    id TEXT PRIMARY KEY,
    model_id TEXT NOT NULL REFERENCES models(id) ON DELETE CASCADE,
    inference_id TEXT REFERENCES inferences(id) ON DELETE CASCADE,
    evaluation_datetime TEXT NOT NULL,
    evaluation_machine TEXT NOT NULL,
    eval_config TEXT,
    metrics TEXT NOT NULL,
    evaled_files TEXT,
    notes TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    updated_machine TEXT NOT NULL,
    deleted_at TEXT
);

CREATE TABLE IF NOT EXISTS salience_maps (
    id TEXT PRIMARY KEY,
    model_id TEXT NOT NULL REFERENCES models(id) ON DELETE CASCADE,
    input_path_relative TEXT NOT NULL,
    input_workstation TEXT NOT NULL,
    input_alias TEXT,
    map_path_relative TEXT NOT NULL,
    map_workstation TEXT NOT NULL,
    overlay_path_relative TEXT,
    target TEXT NOT NULL,
    method TEXT NOT NULL,
    samples INTEGER,
    noise REAL,
    salience_datetime TEXT NOT NULL,
    salience_machine TEXT NOT NULL,
    params TEXT,
    tags TEXT,
    notes TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    updated_machine TEXT NOT NULL,
    deleted_at TEXT
);

CREATE TABLE IF NOT EXISTS hyperparameter_searches (
    id TEXT PRIMARY KEY,
    search_name TEXT UNIQUE,
    search_datetime TEXT NOT NULL,
    search_machine TEXT NOT NULL,
    search_config TEXT NOT NULL,
    objective_metric TEXT,
    n_trials INTEGER,
    best_trial_id INTEGER,
    best_params TEXT,
    best_value REAL,
    search_duration_seconds INTEGER,
    trials_metadata TEXT,
    notes TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    updated_machine TEXT NOT NULL,
    deleted_at TEXT
);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    slurm_job_id TEXT,
    workstation TEXT NOT NULL,
    kind TEXT NOT NULL,
    experiment_preset TEXT,
    overrides TEXT,
    resolved_config TEXT,
    sbatch_script TEXT,
    submitted_at TEXT NOT NULL,
    submitted_machine TEXT NOT NULL,
    last_state TEXT,
    state_updated_at TEXT,
    output_dir TEXT,
    log_path TEXT,
    linked_model_id TEXT,
    notes TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    updated_machine TEXT NOT NULL,
    deleted_at TEXT
);

CREATE TABLE IF NOT EXISTS sync_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    operation TEXT NOT NULL,
    table_name TEXT NOT NULL,
    row_id TEXT,
    source_machine TEXT NOT NULL,
    destination_machine TEXT,
    conflict_details TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS migrations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    migration_name TEXT UNIQUE,
    migration_datetime TEXT NOT NULL,
    source TEXT,
    records_created INTEGER,
    warnings TEXT,
    created_at TEXT NOT NULL
);

"""

# Columns added after v3, as ``(table, column, sqlite_type)``. ``init_schema``
# replays these as ``ALTER TABLE ... ADD COLUMN`` on catalogs created by an
# older spectro_db; SQLite has no ``ADD COLUMN IF NOT EXISTS``, so the caller
# checks ``PRAGMA table_info`` first. Additive only — never reuse a name with a
# different meaning, since old replicas keep syncing the old semantics.
ADDED_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("npz_datasets", "pseudonym", "TEXT"),
    ("npz_datasets", "patient_key", "TEXT"),
    ("npz_datasets", "timepoint_label", "TEXT"),
    ("npz_datasets", "hours_post_injection", "REAL"),
    ("npz_datasets", "source_artifact_id", "TEXT"),
    ("npz_datasets", "npz_schema_version", "INTEGER"),
    ("npz_datasets", "real_data", "INTEGER"),
)

# Index DDL, applied after ADDED_COLUMNS so indices may span new columns.
INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_models_alias ON models(alias);
CREATE INDEX IF NOT EXISTS idx_models_training_machine ON models(training_machine);
CREATE INDEX IF NOT EXISTS idx_inferences_model_id ON inferences(model_id);
CREATE INDEX IF NOT EXISTS idx_inferences_input_alias ON inferences(input_alias);
CREATE INDEX IF NOT EXISTS idx_inferences_machine ON inferences(inference_machine);
CREATE INDEX IF NOT EXISTS idx_evaluations_model_id ON evaluations(model_id);
CREATE INDEX IF NOT EXISTS idx_evaluations_inference_id ON evaluations(inference_id);
CREATE INDEX IF NOT EXISTS idx_salience_model_id ON salience_maps(model_id);
CREATE INDEX IF NOT EXISTS idx_salience_machine ON salience_maps(salience_machine);
CREATE INDEX IF NOT EXISTS idx_salience_input_alias ON salience_maps(input_alias);
CREATE INDEX IF NOT EXISTS idx_hp_searches_machine
    ON hyperparameter_searches(search_machine);
CREATE INDEX IF NOT EXISTS idx_npz_alias ON npz_datasets(alias);
CREATE INDEX IF NOT EXISTS idx_npz_pseudonym ON npz_datasets(pseudonym);
CREATE INDEX IF NOT EXISTS idx_npz_timepoint ON npz_datasets(timepoint_label);
CREATE INDEX IF NOT EXISTS idx_jobs_slurm ON jobs(slurm_job_id);
CREATE INDEX IF NOT EXISTS idx_jobs_workstation ON jobs(workstation);
CREATE INDEX IF NOT EXISTS idx_sync_log_table ON sync_log(table_name);
"""

# One live dataset per physical file. Partial (``deleted_at IS NULL``) so a
# soft-deleted row never blocks re-registering the same path, and separate from
# INDEX_SQL so ``init_schema`` can turn the IntegrityError raised on a catalog
# that already holds duplicates into an actionable message.
UNIQUE_NPZ_PATH_SQL = """
CREATE UNIQUE INDEX IF NOT EXISTS uq_npz_workstation_path
    ON npz_datasets(workstation, path_relative) WHERE deleted_at IS NULL;
"""
