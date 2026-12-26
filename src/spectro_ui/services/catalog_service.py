"""Frontend access to the ``spectro_db`` catalog.

Thin Streamlit-facing wrapper over the pure ``spectro_db`` package: it opens
the local workstation's catalog, exposes the tables as cached DataFrames, and
forwards mutations (register / alias / tag / delete), sync and migration. No
torch import — this is exactly why ``spectro_db`` is a separate package.

Read helpers are cached with ``st.cache_data`` keyed on the DB file's
mtime+size, so reruns hit the cache; every mutation clears the cache and the
mtime bump busts it after a sync replaces the file.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

from spectro_db.io.paths import (
    WorkstationError,
    WorkstationRegistry,
    current_workstation,
    workstation_source,
)
from spectro_db.io.store import connect, default_db_path
from spectro_db.services.catalog import Catalog
from spectro_db.services.migration import (
    import_run_dirs,
)
from spectro_db.services.migration import (
    ingest_run_dir as _ingest_run_dir,
)
from spectro_db.services.sync import SyncReport, sync_into

# ---------------------------------------------------------------------------
# Workstation / DB resolution
# ---------------------------------------------------------------------------


@st.cache_resource
def registry() -> WorkstationRegistry:
    """Load (and cache) the workstation registry for this process."""
    return WorkstationRegistry.load()


def workstations() -> list[str]:
    """All known workstation names, sorted."""
    return sorted(registry().base_dirs)


def default_workstation() -> str:
    """Best guess for the active workstation, else the first known one."""
    try:
        return current_workstation()
    except Exception:  # noqa: BLE001 - hostname heuristic miss; fall back
        names = workstations()
        return names[0] if names else "mac"


def detection() -> tuple[str, str]:
    """Return ``(workstation, source)`` where source is env/hostname/default.

    Lets the UI show the auto-detected workstation and how confident it is.
    """
    return default_workstation(), workstation_source()


def db_path_for(workstation: str) -> Path:
    """Catalog file path for *workstation* (may not exist yet)."""
    return default_db_path(registry().base_dir(workstation))


def ssh_host_for(workstation: str) -> str | None:
    """Known ssh host to pull *workstation*'s catalog, or ``None`` if unset."""
    return registry().ssh_host(workstation)


def spectro_cmd_for(workstation: str) -> str | None:
    """Shell prefix running the spectro CLI on *workstation* over ssh, or ``None``."""
    return registry().spectro_cmd(workstation)


def outputs_base_for(workstation: str) -> Path:
    """Run-outputs root for *workstation* (``base_dir/outputs`` convention)."""
    return registry().base_dir(workstation) / "outputs"


def is_local_workstation(workstation: str) -> bool:
    """True when *workstation*'s base dir exists on this machine.

    Guards the sidebar picker: a workstation whose base dir is not present
    locally (e.g. picking ``cluster`` while on nuk) cannot serve as the active
    catalog — its data arrives via Sync instead.
    """
    try:
        return registry().base_dir(workstation).exists()
    except Exception:  # noqa: BLE001 - unknown name counts as not local
        return False


def local_workstations() -> list[str]:
    """Known workstations whose base dir exists on this machine."""
    return [w for w in workstations() if is_local_workstation(w)]


def _filesystem_machine() -> str | None:
    """Machine name from the CLI's ``data=auto`` detector, or ``None``.

    Ranks the per-machine dataset roots by deepest existing ancestor, so it
    tells nuk and cluster apart even when both base dirs are mounted on the
    same host (nuk's root is several levels deeper than ``/data2``'s). Using
    it here keeps the UI on the same machine the ``spectro`` subprocess will
    resolve. Guarded: a missing ``spectro_nn`` import never breaks the sidebar.
    """
    try:
        from spectro_nn.config.data_locations import active_machine

        return active_machine()
    except Exception:  # noqa: BLE001 - detection must never break the UI
        return None


def _deepest_local(candidates: list[str]) -> str:
    """Pick the candidate with the most path components in its base dir.

    Tie-break of last resort: alphabetical order would put ``cluster`` first
    on every host, silently making a merely-mounted peer the active one.
    """
    return max(candidates, key=lambda w: len(registry().base_dir(w).parts))


def auto_pick() -> tuple[str, str]:
    """Return ``(workstation, reason)`` for the machine this app runs on.

    Resolution order, each step skipped unless it names a workstation whose
    base dir exists here (an unusable pick would only trip the sidebar guard):

    1. ``env`` — ``SPECTRO_WORKSTATION``, the authoritative source.
    2. ``filesystem`` — the machine the CLI's ``data=auto`` would resolve.
       Outranks the hostname hint: hostname substrings collide (a nuk host
       named after the ``core-`` cluster matches the cluster hint) while the
       dataset roots do not, and this keeps the UI on the same machine the
       ``spectro`` subprocess resolves.
    3. ``hostname`` — the substring heuristic, when the filesystem is mute.
    4. ``base-dir`` — the local workstation with the deepest base dir.
    5. ``fallback`` — the detected name, else the first known one.
    """
    detected, source = detection()
    names = workstations()

    def usable(name: str | None) -> bool:
        return name in names and is_local_workstation(str(name))

    if source == "env" and usable(detected):
        return detected, "env"
    machine = _filesystem_machine()
    if usable(machine):
        return str(machine), "filesystem"
    if source == "hostname" and usable(detected):
        return detected, "hostname"
    local = local_workstations()
    if local:
        return _deepest_local(local), "base-dir"
    return (detected if detected in names else (names[0] if names else "mac")), (
        "fallback"
    )


def auto_workstation() -> str:
    """The workstation :func:`auto_pick` resolves, without the reason."""
    return auto_pick()[0]


def active_workstation() -> str:
    """The workstation every page reads from: the sidebar pick, else detected.

    ``active_workstation`` is the single session key that replaces the old mix
    of ``catalog_workstation`` and free-text ``remote_*`` fields.
    """
    return st.session_state.get("active_workstation") or auto_workstation()


def resolved_paths(workstation: str) -> dict[str, str]:
    """All host/path values a page needs, derived from the registry.

    One place turns a workstation name into the concrete transport + locations
    that used to be typed by hand into the sidebar.
    """
    reg = registry()
    return {
        "base_dir": str(reg.base_dir(workstation)),
        "db_path": str(db_path_for(workstation)),
        "outputs_base": str(outputs_base_for(workstation)),
        "ssh_host": reg.ssh_host(workstation) or "",
        "inference_host": reg.inference_host(workstation) or "",
    }


def open_catalog(workstation: str) -> Catalog:
    """Open a fresh catalog connection (must be fresh: sync swaps the file)."""
    return Catalog(connect(db_path_for(workstation)), machine=workstation)


#: (db path, db mtime_ns, db size, wal mtime_ns, wal size) -- see _db_token.
#: Aliased so the eight cached readers below cannot drift from its shape.
_DbToken = tuple[str, int, int, int, int]


def _db_token(workstation: str) -> _DbToken:
    """Cache key: (path, mtime_ns, size, wal_mtime_ns, wal_size); 0 when absent.

    The ``-wal`` sidecar has to be in the key. The catalog runs in WAL mode
    (``PRAGMA journal_mode = WAL`` in spectro_db.io.store), so a commit lands
    in ``catalog.db-wal`` and leaves the main file's mtime and size untouched
    until something checkpoints. Keying on the main file alone meant a fresh
    reader saw the new rows while ``st.cache_data`` kept serving the old ones:
    a model registered by a training run, or anything `spectro db sync`
    pulled in, stayed invisible on the page until the app restarted.
    Reproduced: 50 rows committed, token byte-identical before and after.

    Both are stat() calls on the same directory entry the page already
    touches, so this costs nothing per rerun. `sync` swaps the DB file and
    deletes the sidecar, which moves the main-file half of the key as before.
    """
    path = db_path_for(workstation)
    if not path.exists():
        return (str(path), 0, 0, 0, 0)
    stat = path.stat()
    try:
        wal = path.with_name(path.name + "-wal").stat()
        wal_key = (wal.st_mtime_ns, wal.st_size)
    except OSError:  # no sidecar: checkpointed, or not opened in WAL mode yet
        wal_key = (0, 0)
    return (str(path), stat.st_mtime_ns, stat.st_size, *wal_key)


# ---------------------------------------------------------------------------
# Cached reads -> DataFrames
# ---------------------------------------------------------------------------


@st.cache_data
def _models_records(token: _DbToken, workstation: str) -> list[dict]:
    return open_catalog(workstation).list_models()


@st.cache_data
def _inferences_records(token: _DbToken, workstation: str) -> list[dict]:
    return open_catalog(workstation).list_inferences()


@st.cache_data
def _evaluations_records(token: _DbToken, workstation: str) -> list[dict]:
    return open_catalog(workstation).list_evaluations()


@st.cache_data
def _salience_records(token: _DbToken, workstation: str) -> list[dict]:
    return open_catalog(workstation).list_salience()


@st.cache_data
def _npz_records(token: _DbToken, workstation: str) -> list[dict]:
    return open_catalog(workstation).list_npz()


@st.cache_data
def _hp_records(token: _DbToken, workstation: str) -> list[dict]:
    return open_catalog(workstation).list_hp_searches()


def _df(records: list[dict], columns: list[str]) -> pd.DataFrame:
    """Build a DataFrame with exactly *columns* (in order), tolerant of empties.

    Unlisted columns are dropped on purpose: the record dicts carry decoded
    JSON blobs (``training_losses`` is a per-step list of metric dicts,
    ``trials_metadata`` a per-trial list) that Arrow expands enormously — a few
    hundred models were enough to push a single ``st.dataframe`` message past
    Streamlit's 200 MB limit. Pages needing a blob read the row via the
    ``*_records`` / detail helpers instead.
    """
    if not records:
        return pd.DataFrame(columns=columns)
    df = pd.DataFrame(records)
    return df[[c for c in columns if c in df.columns]]


def models_df(workstation: str) -> pd.DataFrame:
    """Models table for *workstation* as a DataFrame."""
    cols = [
        "id",
        "alias",
        "training_machine",
        "training_start_datetime",
        "tags",
        "checkpoint_workstation",
        "checkpoint_path_relative",
    ]
    return _df(_models_records(_db_token(workstation), workstation), cols)


def inferences_df(workstation: str) -> pd.DataFrame:
    """Inferences table as a DataFrame."""
    cols = [
        "id",
        "model_id",
        "inference_machine",
        "inference_datetime",
        "input_alias",
        "output_workstation",
        "output_path_relative",
    ]
    return _df(_inferences_records(_db_token(workstation), workstation), cols)


def evaluations_df(workstation: str) -> pd.DataFrame:
    """Evaluations table as a DataFrame."""
    cols = ["id", "model_id", "evaluation_machine", "evaluation_datetime", "metrics"]
    return _df(_evaluations_records(_db_token(workstation), workstation), cols)


def salience_df(workstation: str) -> pd.DataFrame:
    """Salience maps table as a DataFrame (newest first)."""
    cols = [
        "id",
        "model_id",
        "target",
        "method",
        "input_alias",
        "salience_machine",
        "salience_datetime",
        "map_workstation",
        "map_path_relative",
        "overlay_path_relative",
    ]
    return _df(_salience_records(_db_token(workstation), workstation), cols)


def salience_records(workstation: str) -> list[dict]:
    """Salience maps as raw records (the viewer needs the full rows)."""
    return _salience_records(_db_token(workstation), workstation)


def npz_df(workstation: str) -> pd.DataFrame:
    """NPZ datasets table as a DataFrame, including provenance columns."""
    cols = [
        "alias",
        "patient_key",
        "timepoint_label",
        "hours_post_injection",
        "workstation",
        "path_relative",
        "registered_datetime",
        "id",
    ]
    return _df(_npz_records(_db_token(workstation), workstation), cols)


def hp_df(workstation: str) -> pd.DataFrame:
    """Hyperparameter searches table as a DataFrame."""
    cols = [
        "search_name",
        "best_value",
        "n_trials",
        "search_machine",
        "search_datetime",
        "id",
    ]
    return _df(_hp_records(_db_token(workstation), workstation), cols)


@st.cache_data
def _model_detail(token: _DbToken, workstation: str, ref: str) -> dict:
    return open_catalog(workstation).get_model(ref)


def model_detail(workstation: str, ref: str) -> dict:
    """Full model record (config, metrics, training-loss timeline) for one id.

    The table frames stay slim (see :func:`_df`); anything needing a model's
    JSON blobs pulls that single row through here.
    """
    return _model_detail(_db_token(workstation), workstation, ref)


@st.cache_data
def _hp_detail(token: _DbToken, workstation: str, ref: str) -> dict:
    return open_catalog(workstation).get_hp_search(ref)


def hp_search_detail(workstation: str, ref: str) -> dict:
    """Full hyperparameter-search record (best params + per-trial metadata)."""
    return _hp_detail(_db_token(workstation), workstation, ref)


def counts(workstation: str) -> dict[str, int]:
    """Row counts per entity for a status summary."""
    token = _db_token(workstation)
    return {
        "models": len(_models_records(token, workstation)),
        "inferences": len(_inferences_records(token, workstation)),
        "evaluations": len(_evaluations_records(token, workstation)),
        "salience": len(_salience_records(token, workstation)),
        "datasets": len(_npz_records(token, workstation)),
        "hp_searches": len(_hp_records(token, workstation)),
    }


def resolve_abs(workstation: str, file_workstation: str, relative_path: str) -> Path:
    """Resolve a stored ``(workstation, relative)`` pair to an absolute path.

    Sync-aware, mirroring ``SqliteCatalogAdapter._resolve_synced`` on the CLI
    side: a file registered on one workstation and later rsynced to another
    keeps the same relative path, so prefer *workstation*'s base dir when the
    file actually landed there. Without this the UI shows the cluster path for
    a model that is sitting locally on nuk — and disagrees with the path the
    ``spectro`` subprocess will actually use.

    Falls back to ``file_workstation`` (the row's recorded location) when the
    file is not local, so the displayed path stays meaningful — and when
    *workstation* is not a known name at all.
    """
    reg = registry()
    try:
        local = reg.resolve(workstation, relative_path)
    except WorkstationError:
        return reg.resolve(file_workstation, relative_path)
    if local.exists():
        return local
    return reg.resolve(file_workstation, relative_path)


# ---------------------------------------------------------------------------
# Mutations (clear the read cache so the UI reflects the change immediately)
# ---------------------------------------------------------------------------


def _bust() -> None:
    """Invalidate cached reads after a write."""
    _models_records.clear()
    _inferences_records.clear()
    _evaluations_records.clear()
    _salience_records.clear()
    _npz_records.clear()
    _hp_records.clear()
    _hp_detail.clear()


def bust_cache() -> None:
    """Invalidate cached reads.

    Call after writes made through a caller-owned
    :class:`~spectro_db.services.catalog.Catalog` (a bulk-registration loop,
    say), which bypass the single-call helpers below.
    """
    _bust()


def _resolve_config_src(workstation: str, config_src: str) -> tuple[str, str]:
    """Resolve a run dir / config file to ``(config_text, config_path_relative)``.

    Accepts a training run dir (looks for ``checkpoints/config.json`` then
    ``config.json``) or a config file directly. The returned relative path lets
    inference find both the config and the ``normalization_stats`` sidecar that
    lives beside it — which is exactly what a manually registered model needs.
    """
    p = Path(config_src).expanduser()
    cfg_file: Path | None = None
    if p.is_dir():
        for cand in (p / "checkpoints" / "config.json", p / "config.json"):
            if cand.is_file():
                cfg_file = cand
                break
    elif p.is_file():
        cfg_file = p
    if cfg_file is None:
        msg = (
            f"No config.json found at '{config_src}' — point at the training run "
            "dir (containing checkpoints/config.json) or a config file."
        )
        raise FileNotFoundError(msg)
    text = cfg_file.read_text(encoding="utf-8")
    rel = registry().to_relative(workstation, cfg_file)
    return text, rel


def register_model(
    workstation: str,
    *,
    id: str,
    checkpoint_abs: Path,
    alias: str | None = None,
    config: str = "{}",
    config_src: str | None = None,
    metrics: dict[str, float] | None = None,
    notes: str | None = None,
    training_machine: str | None = None,
    started: str | None = None,
    allow_overwrite: bool = False,
    force: bool = False,
) -> dict:
    """Register a model and refresh caches, storing a portable checkpoint path.

    ``checkpoint_abs`` is an absolute path under the workstation base; it is
    converted to ``(workstation, relative_path)`` before storage. When
    ``config_src`` (a run dir or config file) is given, its config is captured
    and a portable ``config_path_relative`` is stored so ``spectro infer`` can
    load the right config + normalization stats instead of guessing them from
    the checkpoint location.
    """
    from spectro_db.services.catalog import utcnow

    config_path_relative: str | None = None
    if config_src:
        config, config_path_relative = _resolve_config_src(workstation, config_src)

    rel = registry().to_relative(workstation, Path(checkpoint_abs))
    row = open_catalog(workstation).register_model(
        id=id,
        alias=alias,
        checkpoint_path_relative=rel,
        checkpoint_workstation=workstation,
        config=config,
        config_path_relative=config_path_relative,
        config_workstation=workstation if config_path_relative else None,
        training_machine=training_machine or workstation,
        training_start_datetime=started or utcnow(),
        metrics=metrics,
        notes=notes,
        allow_overwrite=allow_overwrite,
        force=force,
    )
    _bust()
    return row


def register_npz(workstation: str, alias: str, path_abs: Path) -> dict:
    """Register an NPZ file under an alias and refresh caches."""
    rel = registry().to_relative(workstation, Path(path_abs))
    row = open_catalog(workstation).register_npz(
        alias=alias, path_relative=rel, workstation=workstation
    )
    _bust()
    return row


def set_alias(workstation: str, ref: str, alias: str) -> None:
    """Set a model alias and refresh caches."""
    open_catalog(workstation).set_alias(ref, alias)
    _bust()


def update_tags(
    workstation: str, ref: str, add: list[str] | None, remove: list[str] | None
) -> None:
    """Add/remove model tags and refresh caches."""
    open_catalog(workstation).update_tags(ref, add=add, remove=remove)
    _bust()


def delete_model(workstation: str, ref: str) -> str:
    """Soft-delete a model (cascades) and refresh caches."""
    out = open_catalog(workstation).delete_model(ref)
    _bust()
    return out


def delete_inference(workstation: str, inference_id: str) -> str:
    """Soft-delete an inference (cascades) and refresh caches."""
    out = open_catalog(workstation).delete_inference(inference_id)
    _bust()
    return out


def delete_npz(workstation: str, ref: str) -> str:
    """Soft-delete an NPZ dataset and refresh caches."""
    out = open_catalog(workstation).delete_npz(ref)
    _bust()
    return out


def delete_salience(workstation: str, salience_id: str) -> str:
    """Soft-delete a salience map record and refresh caches."""
    out = open_catalog(workstation).delete_salience(salience_id)
    _bust()
    return out


def register_salience(
    workstation: str,
    *,
    model_ref: str,
    input_abs: Path,
    map_abs: Path,
    target: str,
    method: str,
    overlay_abs: Path | None = None,
    input_alias: str | None = None,
    notes: str | None = None,
) -> dict:
    """Log an existing ``*_salience.npz`` for a model, storing portable paths.

    Lets the Salience page adopt maps produced outside the catalog flow (a
    plain-path ``spectro salience`` run, or files copied from another machine
    into this workstation's tree).
    """
    reg = registry()
    row = open_catalog(workstation).register_salience(
        model_ref=model_ref,
        input_path_relative=reg.to_relative(workstation, Path(input_abs)),
        input_workstation=workstation,
        map_path_relative=reg.to_relative(workstation, Path(map_abs)),
        map_workstation=workstation,
        overlay_path_relative=(
            reg.to_relative(workstation, Path(overlay_abs))
            if overlay_abs is not None
            else None
        ),
        target=target,
        method=method,
        input_alias=input_alias,
        notes=notes,
    )
    _bust()
    return row


def delete_evaluation(workstation: str, evaluation_id: str) -> str:
    """Soft-delete an evaluation and refresh caches."""
    out = open_catalog(workstation).delete_evaluation(evaluation_id)
    _bust()
    return out


def delete_hp_search(workstation: str, ref: str) -> str:
    """Soft-delete a hyperparameter search and refresh caches."""
    out = open_catalog(workstation).delete_hp_search(ref)
    _bust()
    return out


def delete_job(workstation: str, ref: str) -> str:
    """Soft-delete a job and refresh caches."""
    out = open_catalog(workstation).delete_job(ref)
    _bust()
    return out


def register_evaluation(
    workstation: str,
    model_ref: str,
    metrics: dict,
    evaled_files: list[dict] | None = None,
    notes: str | None = None,
) -> dict:
    """Record an evaluation linked to a model and refresh caches."""
    row = open_catalog(workstation).register_evaluation(
        model_ref=model_ref, metrics=metrics, evaled_files=evaled_files, notes=notes
    )
    _bust()
    return row


def register_inference(
    workstation: str,
    *,
    model_ref: str,
    input_abs: Path,
    output_abs: Path,
    input_alias: str | None = None,
    metrics: dict | None = None,
    notes: str | None = None,
) -> dict:
    """Log an existing inference output for a model, storing portable paths.

    ``input_abs`` / ``output_abs`` are absolute paths under the workstation base;
    both are converted to ``(workstation, relative)`` before storage.
    """
    rel_in = registry().to_relative(workstation, Path(input_abs))
    rel_out = registry().to_relative(workstation, Path(output_abs))
    row = open_catalog(workstation).register_inference(
        model_ref=model_ref,
        input_path_relative=rel_in,
        input_workstation=workstation,
        output_path_relative=rel_out,
        output_workstation=workstation,
        input_alias=input_alias,
        metrics=metrics,
        notes=notes,
    )
    _bust()
    return row


# ---------------------------------------------------------------------------
# Jobs (SLURM provenance)
# ---------------------------------------------------------------------------


def jobs_df(workstation: str) -> pd.DataFrame:
    """Jobs table (submission provenance) as a DataFrame."""
    cols = [
        "slurm_job_id",
        "kind",
        "workstation",
        "experiment_preset",
        "sbatch_script",
        "last_state",
        "submitted_at",
        "output_dir",
        "log_path",
        "id",
    ]
    records = open_catalog(workstation).list_jobs()
    return _df(records, cols)


def register_job(ws: str, **kwargs: object) -> dict:
    """Record a submitted job (kwargs as in ``Catalog.register_job``)."""
    return open_catalog(ws).register_job(**kwargs)  # type: ignore[arg-type]


def get_job(workstation: str, ref: str) -> dict:
    """Fetch one job by catalog id or SLURM job id."""
    return open_catalog(workstation).get_job(ref)


def update_job_state(workstation: str, ref: str, state: str) -> dict:
    """Update a job's scheduler state."""
    return open_catalog(workstation).update_job_state(ref, state)


# ---------------------------------------------------------------------------
# Sync + migration
# ---------------------------------------------------------------------------


def sync(workstation: str, remote_db: Path, *, dry_run: bool) -> SyncReport:
    """Merge *remote_db* into the local catalog (last-write-wins, atomic)."""
    report = sync_into(
        db_path_for(workstation), Path(remote_db), machine=workstation, dry_run=dry_run
    )
    if report.applied:
        _bust()
    return report


def snapshot_db(workstation: str, dest: Path) -> Path:
    """Write a consistent single-file copy of *workstation*'s catalog to *dest*.

    Uses SQLite's online backup, so writes still sitting in the ``-wal`` file
    are included and the copy needs no sidecars — safe to rsync to a peer while
    this machine keeps writing.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.unlink(missing_ok=True)
    src = sqlite3.connect(db_path_for(workstation))
    try:
        dst = sqlite3.connect(dest)
        try:
            src.backup(dst)
        finally:
            dst.close()
    finally:
        src.close()
    return dest


def migrate_runs(workstation: str, root: Path, *, dry_run: bool) -> dict:
    """Bulk-import every legacy run directory under *root* (model+eval+inferences)."""
    report = import_run_dirs(
        open_catalog(workstation), Path(root), workstation, registry(), dry_run=dry_run
    )
    if not dry_run:
        _bust()
    return report


def ingest_run_dir(workstation: str, run_dir: Path, *, dry_run: bool) -> dict:
    """Ingest a single run directory: model + evaluation + inference rows.

    The primary 'Add from run dir' import flow. Returns per-object counts plus a
    ``warnings`` list.
    """
    warnings: list[str] = []
    counts = _ingest_run_dir(
        open_catalog(workstation),
        Path(run_dir),
        workstation,
        registry(),
        dry_run=dry_run,
        warnings=warnings,
    )
    if not dry_run:
        _bust()
    return {**counts, "warnings": warnings}
