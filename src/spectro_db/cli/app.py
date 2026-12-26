"""``spectro db`` command-line interface.

A standalone Typer app for managing the local catalog: listing and inspecting
models / inferences / evaluations / salience maps / datasets / HP searches,
tagging and aliasing, deletion, sync between workstations, and run-dir import.

Imports only ``spectro_db`` (pure stdlib + pyyaml + typer), so ``spectro db``
runs on any machine without pulling in torch. ``spectro_nn`` mounts this app
lazily via ``add_typer``.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import typer

from spectro_db.io.paths import WorkstationRegistry, current_workstation
from spectro_db.io.store import connect, default_db_path
from spectro_db.schema import SYNCABLE_TABLES
from spectro_db.services.catalog import (
    Catalog,
    CatalogError,
    ModelExistsError,
    utcnow,
)
from spectro_db.services.sync import sync_into

db_app = typer.Typer(
    name="db",
    help="Catalog: models, inferences, evaluations, datasets, sync.",
    no_args_is_help=True,
    add_completion=False,
)


class _Context:
    """Resolved local catalog plus workstation registry for one CLI command."""

    def __init__(self) -> None:
        self.registry = WorkstationRegistry.load()
        self.workstation = current_workstation()
        self.db_path = default_db_path(self.registry.base_dir(self.workstation))
        self.catalog = Catalog(connect(self.db_path), machine=self.workstation)


def _ctx() -> _Context:
    """Build a command context, converting domain errors to clean exits."""
    try:
        return _Context()
    except Exception as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc


def _echo_json(obj: object) -> None:
    """Pretty-print a dict/list as JSON to stdout."""
    typer.echo(json.dumps(obj, indent=2, default=str))


def _row(values: list[str], widths: list[int]) -> str:
    """Format a fixed-width table row."""
    return "  ".join(v[:w].ljust(w) for v, w in zip(values, widths, strict=False))


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


@db_app.command("list-models")
def list_models(
    machine: Annotated[
        str | None, typer.Option(help="Filter by training machine.")
    ] = None,
    tag: Annotated[str | None, typer.Option(help="Filter by tag.")] = None,
) -> None:
    """List registered models."""
    ctx = _ctx()
    models = ctx.catalog.list_models(machine=machine, tag=tag)
    if not models:
        typer.echo("(no models)")
        return
    widths = [22, 14, 12, 20, 24]
    typer.echo(_row(["ID", "ALIAS", "MACHINE", "TRAINED", "TAGS"], widths))
    for m in models:
        typer.echo(
            _row(
                [
                    str(m["id"]),
                    str(m.get("alias") or "-"),
                    str(m["training_machine"]),
                    str(m["training_start_datetime"]),
                    ",".join(m.get("tags") or []) or "-",
                ],
                widths,
            )
        )


@db_app.command("show-model")
def show_model(ref: Annotated[str, typer.Argument(help="Model id or alias.")]) -> None:
    """Show one model with its inferences, evaluations and salience maps."""
    ctx = _ctx()
    try:
        model = ctx.catalog.get_model(ref)
    except CatalogError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    model["checkpoint_abs"] = str(
        ctx.registry.resolve(
            model["checkpoint_workstation"], model["checkpoint_path_relative"]
        )
    )
    model["inferences"] = ctx.catalog.list_inferences(model_ref=ref)
    model["evaluations"] = ctx.catalog.list_evaluations(model_ref=ref)
    model["salience_maps"] = ctx.catalog.list_salience(model_ref=ref)
    _echo_json(model)


@db_app.command("register-model")
def register_model(
    model_id: Annotated[
        str, typer.Option("--id", prompt="Model id", help="Unique model id.")
    ],
    checkpoint: Annotated[
        Path,
        typer.Option(
            prompt="Checkpoint path", help="Absolute path to the checkpoint file."
        ),
    ],
    alias: Annotated[str | None, typer.Option(help="Friendly alias.")] = None,
    config_file: Annotated[
        Path | None, typer.Option(help="Config YAML/JSON to store (else empty).")
    ] = None,
    metrics: Annotated[
        str | None, typer.Option(help="Metrics as JSON, e.g. '{\"val_loss\":0.1}'.")
    ] = None,
    training_machine: Annotated[
        str | None, typer.Option(help="Machine that trained it (default: this one).")
    ] = None,
    started: Annotated[
        str | None, typer.Option(help="Training date ISO-8601 (default: now).")
    ] = None,
    notes: Annotated[str | None, typer.Option(help="Free-text note.")] = None,
    allow_overwrite: Annotated[
        bool, typer.Option("--allow-overwrite", help="Permit future overwrites.")
    ] = False,
    force: Annotated[
        bool, typer.Option("--force", help="Replace an existing model now.")
    ] = False,
    skip_verify: Annotated[
        bool,
        typer.Option("--skip-verify", help="Register even if the file is missing."),
    ] = False,
) -> None:
    """Manually register a model (e.g. a legacy checkpoint).

    Prompts for ``--id`` and ``--checkpoint`` if omitted. The checkpoint must
    live under this workstation's base directory so the catalog can store a
    portable relative path; the command explains how to fix it if not.
    """
    ctx = _ctx()
    checkpoint = checkpoint.expanduser()
    if not skip_verify and not checkpoint.is_file():
        typer.echo(
            f"error: checkpoint not found: {checkpoint}\n"
            "       fix the path, or pass --skip-verify to register anyway.",
            err=True,
        )
        raise typer.Exit(code=2)
    try:
        rel = ctx.registry.to_relative(ctx.workstation, checkpoint)
    except Exception as exc:
        typer.echo(
            f"error: {exc}\n"
            f"       the checkpoint must sit under the '{ctx.workstation}' base "
            f"dir ({ctx.registry.base_dir(ctx.workstation)}).\n"
            "       move it there, or run this on the workstation that owns it.",
            err=True,
        )
        raise typer.Exit(code=2) from exc

    config_text = config_file.read_text(encoding="utf-8") if config_file else "{}"
    try:
        metrics_dict = json.loads(metrics) if metrics else None
    except json.JSONDecodeError as exc:
        typer.echo(f"error: --metrics is not valid JSON: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    try:
        ctx.catalog.register_model(
            id=model_id,
            alias=alias,
            checkpoint_path_relative=rel,
            checkpoint_workstation=ctx.workstation,
            config=config_text,
            training_machine=training_machine or ctx.workstation,
            training_start_datetime=started or utcnow(),
            metrics=metrics_dict,
            allow_overwrite=allow_overwrite,
            notes=notes,
            force=force,
        )
    except ModelExistsError as exc:
        typer.echo(f"error: {exc}\n       pass --force to replace it now.", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"registered model '{model_id}' -> {ctx.workstation}:{rel}")


@db_app.command("alias")
def set_alias(
    ref: Annotated[str, typer.Argument(help="Model id or current alias.")],
    alias: Annotated[str, typer.Argument(help="New alias.")],
) -> None:
    """Assign or change a model's alias."""
    ctx = _ctx()
    _guard(lambda: ctx.catalog.set_alias(ref, alias))
    typer.echo(f"{ref} -> alias '{alias}'")


@db_app.command("tag-model")
def tag_model(
    ref: Annotated[str, typer.Argument(help="Model id or alias.")],
    add: Annotated[
        list[str] | None, typer.Option(help="Tags to add (repeatable).")
    ] = None,
    remove: Annotated[list[str] | None, typer.Option(help="Tags to remove.")] = None,
) -> None:
    """Add or remove tags on a model."""
    ctx = _ctx()
    model = _guard(lambda: ctx.catalog.update_tags(ref, add=add, remove=remove))
    typer.echo(f"tags: {model['tags']}")


@db_app.command("delete-model")
def delete_model(
    ref: Annotated[str, typer.Argument(help="Model id or alias.")],
    yes: Annotated[bool, typer.Option("--yes", help="Skip confirmation.")] = False,
) -> None:
    """Soft-delete a model and cascade-tombstone its inferences + evaluations."""
    ctx = _ctx()
    if not yes:
        typer.confirm(
            f"Delete model '{ref}' and all its inferences/evaluations?", abort=True
        )
    model_id = _guard(lambda: ctx.catalog.delete_model(ref))
    typer.echo(f"deleted {model_id} (tombstoned; propagates on next sync)")


@db_app.command("purge-trial-models")
def purge_trial_models(
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="List the rows without deleting.")
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", help="Skip confirmation.")] = False,
) -> None:
    """Remove model rows left behind by hyperparameter-search trials.

    Searches used to register every trial as its own model ('<search>-trial_00042')
    while the optimizer deleted that trial's checkpoint right afterwards, so the
    rows point at files that no longer exist. Current searches no longer create
    them; this clears the historical ones.
    """
    ctx = _ctx()
    candidates = _guard(lambda: ctx.catalog.purge_hpo_trial_models(dry_run=True))
    if not candidates:
        typer.echo("(no hyperparameter-search trial models in the catalog)")
        return
    for model_id in candidates:
        typer.echo(model_id)
    if dry_run:
        typer.echo(f"{len(candidates)} row(s) would be deleted (--dry-run)")
        return
    if not yes:
        typer.confirm(f"Delete these {len(candidates)} trial models?", abort=True)
    deleted = _guard(ctx.catalog.purge_hpo_trial_models)
    typer.echo(f"deleted {len(deleted)} row(s) (tombstoned; propagates on next sync)")


# ---------------------------------------------------------------------------
# Inferences / evaluations
# ---------------------------------------------------------------------------


@db_app.command("list-inferences")
def list_inferences(
    model: Annotated[str | None, typer.Option(help="Filter by model id/alias.")] = None,
    machine: Annotated[str | None, typer.Option(help="Filter by machine.")] = None,
) -> None:
    """List inference runs."""
    ctx = _ctx()
    items = _guard(
        lambda: ctx.catalog.list_inferences(model_ref=model, machine=machine)
    )
    if not items:
        typer.echo("(no inferences)")
        return
    widths = [32, 18, 14, 20]
    typer.echo(_row(["ID", "MODEL", "MACHINE", "WHEN"], widths))
    for i in items:
        typer.echo(
            _row(
                [
                    i["id"],
                    i["model_id"],
                    i["inference_machine"],
                    i["inference_datetime"],
                ],
                widths,
            )
        )


@db_app.command("delete-inference")
def delete_inference(
    inference_id: Annotated[str, typer.Argument(help="Inference id.")],
    yes: Annotated[bool, typer.Option("--yes", help="Skip confirmation.")] = False,
) -> None:
    """Soft-delete an inference and its evaluations."""
    ctx = _ctx()
    if not yes:
        typer.confirm(f"Delete inference '{inference_id}'?", abort=True)
    _guard(lambda: ctx.catalog.delete_inference(inference_id))
    typer.echo(f"deleted {inference_id}")


@db_app.command("list-evaluations")
def list_evaluations(
    model: Annotated[str | None, typer.Option(help="Filter by model id/alias.")] = None,
) -> None:
    """List evaluations."""
    ctx = _ctx()
    items = _guard(lambda: ctx.catalog.list_evaluations(model_ref=model))
    if not items:
        typer.echo("(no evaluations)")
        return
    for e in items:
        typer.echo(
            f"{e['id']}  {e['model_id']}  {e['evaluation_datetime']}  {e['metrics']}"
        )


# ---------------------------------------------------------------------------
# Salience maps
# ---------------------------------------------------------------------------


@db_app.command("list-salience")
def list_salience(
    model: Annotated[str | None, typer.Option(help="Filter by model id/alias.")] = None,
    target: Annotated[str | None, typer.Option(help="Filter by target region.")] = None,
) -> None:
    """List registered salience maps (`spectro salience` outputs)."""
    ctx = _ctx()
    items = _guard(lambda: ctx.catalog.list_salience(model_ref=model, target=target))
    if not items:
        typer.echo("(no salience maps)")
        return
    widths = [32, 18, 10, 12, 20]
    typer.echo(_row(["ID", "MODEL", "TARGET", "METHOD", "WHEN"], widths))
    for s in items:
        typer.echo(
            _row(
                [
                    s["id"],
                    s["model_id"],
                    s["target"],
                    s["method"],
                    s["salience_datetime"],
                ],
                widths,
            )
        )


@db_app.command("delete-salience")
def delete_salience(
    salience_id: Annotated[str, typer.Argument(help="Salience map id.")],
    yes: Annotated[bool, typer.Option("--yes", help="Skip confirmation.")] = False,
) -> None:
    """Soft-delete a salience map record (the files on disk are kept)."""
    ctx = _ctx()
    if not yes:
        typer.confirm(f"Delete salience map '{salience_id}'?", abort=True)
    _guard(lambda: ctx.catalog.delete_salience(salience_id))
    typer.echo(f"deleted {salience_id}")


# ---------------------------------------------------------------------------
# NPZ datasets
# ---------------------------------------------------------------------------


# Provenance sidecar written next to the archive by spectro's ``network_prep``
# stage. Read as JSON rather than from the ``.npz`` itself so ``spectro db``
# stays free of a numpy dependency.
_PROVENANCE_SIDECAR = "provenance.json"

# Machine-readable artifact manifest spectro's Executor writes into the same
# folder. Holds the ``artifact_id``, which the stage itself cannot know: the
# artifact row is created after the stage has finished writing.
_ARTIFACT_MANIFEST = "artifact_manifest.json"

# Sidecar keys copied straight into the matching npz_datasets columns.
_PROVENANCE_KEYS = (
    "pseudonym",
    "patient_key",
    "timepoint_label",
    "hours_post_injection",
    "npz_schema_version",
    "real_data",
)


def _read_json(path: Path) -> dict[str, object]:
    """Return *path* parsed as a JSON object, or an empty dict if unusable."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _read_provenance(npz_path: Path) -> dict[str, object]:
    """Return the provenance fields recorded beside *npz_path*, if any.

    Missing, unreadable, or malformed files yield an empty dict: patient
    provenance enriches the catalog but must never block registering a dataset
    that predates it.
    """
    folder = Path(npz_path).parent
    raw = _read_json(folder / _PROVENANCE_SIDECAR)
    prov: dict[str, object] = {
        k: raw[k] for k in _PROVENANCE_KEYS if raw.get(k) is not None
    }
    artifact_id = _read_json(folder / _ARTIFACT_MANIFEST).get("artifact_id")
    if artifact_id is not None:
        prov["source_artifact_id"] = str(artifact_id)
    return prov


@db_app.command("register-npz")
def register_npz(
    alias: Annotated[str, typer.Option(help="Unique alias for the NPZ file.")],
    path: Annotated[
        Path, typer.Option(help="Absolute path to the .npz on this machine.")
    ],
    metadata: Annotated[str | None, typer.Option(help="JSON metadata.")] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Re-point an existing alias.")
    ] = False,
) -> None:
    """Register an NPZ file under an alias (for `spectro infer --input <alias>`).

    Patient / timepoint provenance is picked up automatically from a
    ``provenance.json`` sidecar written by spectro's ``network_prep`` stage, so
    later queries can select datasets by timepoint. Registering a path another
    alias already covers fails instead of creating a second handle on it.
    """
    ctx = _ctx()
    rel = ctx.registry.to_relative(ctx.workstation, path)
    meta = json.loads(metadata) if metadata else None
    prov = _read_provenance(path)
    _guard(
        lambda: ctx.catalog.register_npz(
            alias=alias,
            path_relative=rel,
            workstation=ctx.workstation,
            metadata=meta,
            force=force,
            **prov,  # type: ignore[arg-type]
        )
    )
    where = f" [{prov['pseudonym']}]" if prov.get("pseudonym") else ""
    typer.echo(f"registered npz '{alias}' -> {ctx.workstation}:{rel}{where}")


@db_app.command("list-npz")
def list_npz(
    patient: Annotated[
        str | None, typer.Option(help="Filter by patient key (pseudonym base).")
    ] = None,
    timepoint: Annotated[
        list[str] | None,
        typer.Option(help="Filter by timepoint label; repeatable (e.g. t24)."),
    ] = None,
    real_data: Annotated[
        bool | None,
        typer.Option("--real-data/--simulated", help="Filter by data kind."),
    ] = None,
) -> None:
    """List registered NPZ datasets, optionally filtered by patient/timepoint."""
    ctx = _ctx()
    items = ctx.catalog.list_npz(
        patient_key=patient,
        timepoint_labels=timepoint or None,
        real_data=real_data,
    )
    if not items:
        typer.echo("(no datasets)")
        return
    for d in items:
        tp = d.get("timepoint_label") or "-"
        typer.echo(f"{d['alias']:24}  {tp:6}  {d['workstation']}:{d['path_relative']}")


# ---------------------------------------------------------------------------
# Hyperparameter searches
# ---------------------------------------------------------------------------


@db_app.command("list-hp-searches")
def list_hp_searches() -> None:
    """List hyperparameter searches."""
    ctx = _ctx()
    items = ctx.catalog.list_hp_searches()
    if not items:
        typer.echo("(no searches)")
        return
    for s in items:
        typer.echo(
            f"{s['search_name']:28}  best={s.get('best_value')}  "
            f"trials={s.get('n_trials')}  {s['search_datetime']}"
        )


@db_app.command("show-hp-search")
def show_hp_search(
    ref: Annotated[str, typer.Argument(help="Search name or id.")],
) -> None:
    """Show a hyperparameter search in full."""
    ctx = _ctx()
    _echo_json(_guard(lambda: ctx.catalog.get_hp_search(ref)))


# ---------------------------------------------------------------------------
# Jobs (SLURM / remote execution provenance)
# ---------------------------------------------------------------------------


@db_app.command("jobs")
def list_jobs(
    workstation: Annotated[
        str | None, typer.Option(help="Filter by target workstation.")
    ] = None,
) -> None:
    """List submitted jobs (which config went to which SLURM job id)."""
    ctx = _ctx()
    items = ctx.catalog.list_jobs(workstation=workstation)
    if not items:
        typer.echo("(no jobs)")
        return
    widths = [10, 9, 10, 24, 12, 20]
    header = ["SLURM", "KIND", "TARGET", "PRESET", "STATE", "SUBMITTED"]
    typer.echo(_row(header, widths))
    for j in items:
        typer.echo(
            _row(
                [
                    str(j.get("slurm_job_id") or "-"),
                    j["kind"],
                    j["workstation"],
                    str(j.get("experiment_preset") or "-"),
                    str(j.get("last_state") or "-"),
                    j["submitted_at"],
                ],
                widths,
            )
        )


@db_app.command("show-job")
def show_job(
    ref: Annotated[str, typer.Argument(help="Job id or SLURM job id.")],
) -> None:
    """Show one job in full, including the stored config snapshot."""
    ctx = _ctx()
    _echo_json(_guard(lambda: ctx.catalog.get_job(ref)))


# ---------------------------------------------------------------------------
# Status + sync
# ---------------------------------------------------------------------------


@db_app.command("status")
def status() -> None:
    """Summarise catalog contents on this workstation."""
    ctx = _ctx()
    cat = ctx.catalog
    typer.echo(f"workstation : {ctx.workstation}")
    typer.echo(f"database    : {ctx.db_path}")
    typer.echo(f"models      : {len(cat.list_models())}")
    typer.echo(f"inferences  : {len(cat.list_inferences())}")
    typer.echo(f"evaluations : {len(cat.list_evaluations())}")
    typer.echo(f"salience    : {len(cat.list_salience())}")
    typer.echo(f"datasets    : {len(cat.list_npz())}")
    typer.echo(f"hp-searches : {len(cat.list_hp_searches())}")
    typer.echo(f"jobs        : {len(cat.list_jobs())}")


@db_app.command("sync")
def sync(
    remote_db: Annotated[
        Path | None, typer.Option(help="Path to a remote catalog .sqlite3 to merge in.")
    ] = None,
    from_workstation: Annotated[
        str | None,
        typer.Option("--from", help="Resolve remote DB from a workstation base dir."),
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Preview changes only.")
    ] = False,
) -> None:
    """Merge a remote catalog into the local one (last-write-wins, atomic).

    Provide either ``--remote-db PATH`` or ``--from WORKSTATION`` (resolves to
    that workstation's ``<base>/.spectro/db.sqlite3``, useful when the remote
    tree is rsynced/mounted locally).
    """
    ctx = _ctx()
    if (remote_db is None) == (from_workstation is None):
        typer.echo("error: pass exactly one of --remote-db or --from", err=True)
        raise typer.Exit(code=2)
    if from_workstation is not None:
        remote_db = default_db_path(ctx.registry.base_dir(from_workstation))
    if not Path(remote_db).is_file():  # type: ignore[arg-type]
        typer.echo(f"error: remote catalog not found: {remote_db}", err=True)
        raise typer.Exit(code=2)

    report = sync_into(ctx.db_path, remote_db, machine=ctx.workstation, dry_run=dry_run)  # type: ignore[arg-type]
    verb = "would apply" if dry_run else "applied"
    typer.echo(f"{verb} {report.total} change(s)")
    for table in SYNCABLE_TABLES:
        counts = report.summary().get(table)
        if counts:
            typer.echo(f"  {table}: {counts}")


@db_app.command("migrate-from-runs")
def migrate_from_runs(
    root: Annotated[
        Path, typer.Option(help="Directory tree of legacy run dirs (e.g. outputs/).")
    ],
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Report only.")] = False,
) -> None:
    """Scan a tree for legacy run dirs and register each as a model.

    A run dir is any folder with ``checkpoints/best_model.pt``; its
    ``checkpoints/config.json`` and a sibling ``metrics.json`` are imported when
    present. Existing models are skipped (never overwritten).
    """
    from spectro_db.services.migration import import_run_dirs

    ctx = _ctx()
    report = import_run_dirs(
        ctx.catalog, root, ctx.workstation, ctx.registry, dry_run=dry_run
    )
    _echo_json(report)


def _guard[T](action: Callable[[], T]) -> T:
    """Run *action*, converting :class:`CatalogError` into a clean exit-2."""
    try:
        return action()
    except CatalogError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc


def run() -> None:
    """Console-script entrypoint for a standalone ``spectro-db`` (optional)."""
    db_app()
