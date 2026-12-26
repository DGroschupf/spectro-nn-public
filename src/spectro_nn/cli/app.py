"""Unified ``spectro`` command-line interface.

One Typer app, one override style. Every config-driven subcommand composes the
experiment from the Hydra groups in ``configs/hydra/`` and validates it against
the strict Pydantic ``ExperimentConfig`` *before* any compute starts, so a typo
fails at compose time, not 30 s into a job::

    spectro train model=swinunetr training=standard data=auto
    spectro train +experiment=exp1_l1 training.num_epochs=1
    spectro optimize model=unet optimization=search_loss_v8c
    spectro infer-eval +experiment=eval_exp1

The compose API (``hydra.compose``) is used instead of ``@hydra.main`` so Typer
owns the subcommand layer and overrides are passed positionally:
``spectro <cmd> [group=option ...] [dotted.key=value ...]``.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from spectro_nn.config.data_locations import register_data_location_resolver
from spectro_nn.config.experiment import ExperimentConfig
from spectro_nn.config.hydra_schema import register_schemas
from spectro_nn.config.install_paths import (
    eval_preds_input_cache_dir,
    experiment_dirs,
    hydra_config_dir,
    hydra_searchpath_overrides,
    user_config_dir,
)
from spectro_nn.logging_setup import configure_logging

if TYPE_CHECKING:  # heavy: imported lazily inside _build_runner at runtime
    from spectro_nn.application.runner import ApplicationRunner

logger = logging.getLogger(__name__)

# Schema + auto_data resolver must be registered before any compose() runs.
register_schemas()
register_data_location_resolver()

app = typer.Typer(
    help="spectro-nn: Hydra-composed training, evaluation, inference and tooling.",
    no_args_is_help=True,
    add_completion=False,
)

# Catalog commands live in the standalone, torch-free ``spectro_db`` package and
# are mounted here as ``spectro db ...``. The import is cheap (pure stdlib).
from spectro_db.cli import db_app  # noqa: E402

app.add_typer(db_app, name="db")

_OVERRIDES_HELP = (
    "A bare preset name (exp1_l1) and/or Hydra overrides: group picks "
    "(model=swinunetr), dotted keys (training.num_epochs=1), or explicit "
    "presets (+experiment=exp1_l1). See `spectro presets` for what exists."
)
_Overrides = Annotated[list[str] | None, typer.Argument(help=_OVERRIDES_HELP)]

_DryRun = Annotated[
    bool,
    typer.Option(
        "--dry-run",
        help="Compose + validate only; print the resolved config and exit.",
    ),
]

_Resume = Annotated[
    Path | None,
    typer.Option(
        "--resume",
        help="Resume an interrupted run: pass its output_dir, the "
        "checkpoints/latest.pt inside it, or the experiment preset it was "
        "started from (resolved to that preset's output_dir). Reloads that "
        "run's own config, "
        "model/optimizer/scheduler/scaler state, epoch, and RNG state, then "
        "continues from the next epoch. Extra overrides still apply on top "
        "(e.g. training.num_epochs=150).",
    ),
]


def _normalize_overrides(overrides: list[str] | None) -> list[str]:
    """Preset-first sugar: a bare first argument becomes ``+experiment=<arg>``.

    ``spectro train exp1_l1`` ≡ ``spectro train +experiment=exp1_l1``. Only the
    first argument is rewritten, and only when it carries no ``=`` and no Hydra
    prefix — full override syntax passes through untouched.
    """
    items = list(overrides or [])
    if items and "=" not in items[0] and not items[0].startswith(("+", "~", "@")):
        items[0] = f"+experiment={items[0]}"
    return items


def compose_config(
    overrides: list[str] | None, *, attach_file_log: bool = True
) -> ExperimentConfig:
    """Compose + validate an ``ExperimentConfig`` from Hydra groups and overrides.

    Exits with code 2 on any compose or schema-validation error so a bad
    override never reaches compute. ``attach_file_log=False`` skips creating
    ``output_dir/run.log`` — for validate-only paths that must not touch disk.

    The config tree is the installed package's (or the checkout's, see
    :mod:`spectro_nn.config.install_paths`), with the user's
    ``SPECTRO_CONFIG_DIR`` appended to the search path when it exists.
    """
    import hydra
    from hydra.core.global_hydra import GlobalHydra
    from hydra.errors import HydraException, InstantiationException
    from hydra_zen import instantiate
    from omegaconf import OmegaConf
    from omegaconf.errors import OmegaConfBaseException
    from pydantic import ValidationError

    configure_logging()
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    try:
        with hydra.initialize_config_dir(
            version_base="1.3", config_dir=str(hydra_config_dir())
        ):
            cfg = hydra.compose(
                config_name="base",
                overrides=[
                    *hydra_searchpath_overrides(),
                    *_normalize_overrides(overrides),
                ],
            )
        config = instantiate(cfg)
    except (
        HydraException,
        InstantiationException,
        OmegaConfBaseException,
        ValidationError,
    ) as exc:
        logger.error("Config compose/validation failed:\n%s", exc)
        raise typer.Exit(code=2) from exc

    if not isinstance(config, ExperimentConfig):
        logger.error(
            "Composed config did not instantiate to ExperimentConfig (got %s) — "
            "is base_schema first in base.yaml defaults?",
            type(config).__name__,
        )
        raise typer.Exit(code=2)
    # Touch the resolved view so interpolation errors surface here, not later.
    OmegaConf.to_container(cfg, resolve=True)

    # Persist the run log alongside the run's artifacts. stdout still streams
    # (and is captured by SLURM); this gives a durable copy under output_dir.
    if attach_file_log:
        from spectro_nn.logging_setup import add_file_logging

        log_path = add_file_logging(Path(config.data.output_dir) / "run.log")
        if log_path is not None:
            logger.info("Saving run log to %s", log_path)
    return config


def _resolve_resume_dir(resume: Path) -> Path:
    """Accept a run's output_dir, its checkpoints/latest.pt, or a preset name.

    An existing path always wins. A bare name that is not one (``spectro train
    --resume exp1_l1``) is composed as that experiment preset and resolves to
    the preset's ``data.output_dir`` — the directory a plain ``spectro train
    exp1_l1`` on this machine writes to.
    """
    path = resume.expanduser()
    if not path.exists() and len(resume.parts) == 1 and resume.suffix != ".pt":
        preset = compose_config([str(resume)], attach_file_log=False)
        path = Path(preset.data.output_dir).expanduser().resolve()
        logger.info("Resuming preset %s from %s", resume, path)
        return path
    path = path.resolve()
    return path.parent.parent if path.is_file() else path


def _compose_resume_config(
    resume: Path, overrides: list[str] | None, *, attach_file_log: bool
) -> ExperimentConfig:
    """Rebuild the exact config a prior run used, then layer extra overrides on top.

    Unlike :func:`compose_config`, this does not re-run Hydra group selection —
    ``--resume`` continues the run that already lives in ``output_dir``, so its
    own ``checkpoints/config.json`` (written at the start of that run) is the
    base, not the current ``configs/hydra/`` tree.
    """
    import json

    import yaml
    from omegaconf import OmegaConf
    from pydantic import ValidationError

    # compose_config does this for a fresh run; without it a resumed run
    # logs nothing below WARNING, to stdout or to run.log.
    configure_logging()
    output_dir = _resolve_resume_dir(resume)
    config_path = output_dir / "checkpoints" / "config.json"
    if not config_path.is_file():
        logger.error("No config.json found for --resume at %s", config_path)
        raise typer.Exit(code=2)

    base = OmegaConf.create(json.loads(config_path.read_text(encoding="utf-8")))
    for item in _normalize_overrides(overrides):
        if "=" not in item:
            continue
        key, _, value = item.partition("=")
        OmegaConf.update(base, key, yaml.safe_load(value), merge=True)

    try:
        config = ExperimentConfig.model_validate(
            OmegaConf.to_container(base, resolve=True)
        )
    except ValidationError as exc:
        logger.error("Resumed config failed validation:\n%s", exc)
        raise typer.Exit(code=2) from exc

    if attach_file_log:
        from spectro_nn.logging_setup import add_file_logging

        log_path = add_file_logging(Path(config.data.output_dir) / "run.log")
        if log_path is not None:
            logger.info("Saving run log to %s", log_path)
    return config


def _build_runner(config: ExperimentConfig) -> ApplicationRunner:
    """Create the application runner (imported lazily to keep --help fast)."""
    from spectro_nn.application.runner import ApplicationRunner
    from spectro_nn.orchestration.training_service import TrainingService

    return ApplicationRunner(training_service=TrainingService(config=config))


# ---------------------------------------------------------------------------
# Config-driven commands (train / infer-eval / optimize)
# ---------------------------------------------------------------------------


@app.command()
def validate(overrides: _Overrides = None) -> None:
    """Compose + validate a config and print the resolved YAML (no compute).

    Exit code 0 means every override resolved and passed schema validation;
    2 means it would have failed at run time. Used by the UI's Jobs page to
    check a submission before it goes to the cluster, and handy as a manual
    pre-flight: ``spectro validate exp1 training.num_epochs=1``.
    """
    _print_resolved(compose_config(overrides, attach_file_log=False))


@app.command()
def presets() -> None:
    """List experiment presets and config groups (what you can compose from).

    The one-stop answer to "what can I type": each ``experiment/`` preset with
    its first comment line, then every config group's options. Presets and
    options from the user config dir (``SPECTRO_CONFIG_DIR``) are included.
    """
    typer.echo("Experiment presets (spectro train <name>):")
    # Subfolders (archived/) are listed by their group-relative name, which is
    # what +experiment= takes.
    for exp_dir in experiment_dirs():
        for preset in sorted(exp_dir.rglob("*.yaml")):
            name = preset.relative_to(exp_dir).with_suffix("").as_posix()
            typer.echo(f"  {name:32} {_first_comment(preset)}")
    typer.echo("\nConfig groups (group=option):")
    roots = [hydra_config_dir(), user_config_dir()]
    groups = sorted(
        {
            p.name
            for root in roots
            if root.is_dir()
            for p in root.iterdir()
            if p.is_dir()
        }
        - {"experiment"}
    )
    for group in groups:
        options = sorted(
            {
                p.relative_to(root / group).with_suffix("").as_posix()
                for root in roots
                for p in (root / group).rglob("*.yaml")
            }
        )
        typer.echo(f"  {group:16} {', '.join(options)}")


def _first_comment(preset: Path) -> str:
    """A preset's first comment line (its one-line description), or ``""``."""
    for line in preset.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("#") and "@package" not in stripped:
            return stripped.lstrip("# ").strip()
    return ""


def _print_resolved(config: ExperimentConfig) -> None:
    """Dump the validated config as YAML (shared by validate / --dry-run)."""
    import yaml

    sys.stdout.write(
        yaml.safe_dump(
            config.model_dump(mode="json"), sort_keys=False, default_flow_style=False
        )
    )


@app.command()
def train(
    overrides: _Overrides = None, dry_run: _DryRun = False, resume: _Resume = None
) -> None:
    """Train a model from a composed Hydra config, or resume an interrupted run.

    ``spectro train exp1_l1`` — a bare first argument selects the experiment
    preset; further overrides follow Hydra syntax. ``--resume <output_dir>``
    continues that run instead of composing a fresh one (extra overrides
    still apply on top, e.g. ``training.num_epochs=150``).
    """
    if resume is not None:
        config = _compose_resume_config(resume, overrides, attach_file_log=not dry_run)
    else:
        config = compose_config(overrides, attach_file_log=not dry_run)
    if dry_run:
        _print_resolved(config)
        return
    from spectro_nn.slurm_signals import install_shutdown_handlers

    # Ctrl+C / SIGTERM / SIGUSR1 finish the current epoch, save latest.pt and
    # exit. Trainer.run installs the same handlers in every worker; this covers
    # the spawn-mode parent, which would otherwise die on Ctrl+C mid-join.
    install_shutdown_handlers()
    # Route through the distributed launcher: it runs single-process, initialises
    # DDP from a torchrun/srun environment, or spawns one worker per local GPU,
    # per ``runtime.distributed``. The single-process path is unchanged.
    from spectro_nn.orchestration.launcher import (
        run_training_distributed,
    )

    result = run_training_distributed(config, resume=resume is not None)
    if result.preempted:
        logger.info(
            "Training preempted — state saved, resume with: spectro train --resume %s",
            config.data.output_dir,
        )
    else:
        logger.info("Training finished with loss=%.4f", result.train_loss)


@app.command(name="infer-eval")
def infer_eval(overrides: _Overrides = None, dry_run: _DryRun = False) -> None:
    """Evaluate a checkpoint on a dataset split and export predictions + metrics.

    This is the dataset-driven evaluation (formerly ``eval-spectro``). For
    prediction without ground truth use ``spectro infer``.
    """
    config = compose_config(overrides, attach_file_log=not dry_run)
    if dry_run:
        _print_resolved(config)
        return
    result = _build_runner(config).run_evaluation(config)  # type: ignore[attr-defined]
    logger.info(
        "Evaluation finished: ssim=%.4f dice=%.4f vaa=%.2f%%",
        result.ssim,
        result.dice,
        result.vaa,
    )


@app.command()
def optimize(overrides: _Overrides = None, dry_run: _DryRun = False) -> None:
    """Run an Optuna hyperparameter search (requires optimization.enabled)."""
    config = compose_config(overrides, attach_file_log=not dry_run)
    if dry_run:
        _print_resolved(config)
        return
    if not config.optimization.enabled:
        logger.error(
            "Optimization is disabled — compose with e.g. optimization=search_loss_v8c"
        )
        raise typer.Exit(code=2)

    from spectro_nn.slurm_signals import (
        install_shutdown_handlers,
    )

    # SLURM sends SIGUSR1 before the wall-time kill; the handler lets the worker
    # finish its in-flight trial in a recorded state instead of orphaning it.
    install_shutdown_handlers()
    best_params = _build_runner(config).run_optimization(config)  # type: ignore[attr-defined]
    logger.info("Optimization finished. Best params: %s", best_params)


# ---------------------------------------------------------------------------
# Pure inference (predict only) — see application/inference.py
# ---------------------------------------------------------------------------


@app.command()
def infer(
    run: Annotated[
        Path | None,
        typer.Option(help="Training run dir (uses its config + normalization stats)."),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option(help="Experiment config YAML/JSON (if not using --run)."),
    ] = None,
    model: Annotated[
        Path | None,
        typer.Option(help="Checkpoint .pt (default <run>/checkpoints/best_model.pt)."),
    ] = None,
    inputs: Annotated[
        Path | None,
        typer.Option(
            "--input",
            help="A folder of .npz OR a single .npz to run inference on.",
        ),
    ] = None,
    nifti_map: Annotated[
        list[str] | None,
        typer.Option(
            "--map",
            help="NIfTI input mapping key=path (repeatable), e.g. "
            "--map recon_noisy_act_conc=spect.nii --map rho_map=ct.nii.",
        ),
    ] = None,
    output: Annotated[
        Path,
        typer.Option(help="Output dir (npz inputs) or .nii.gz file (NIfTI inputs)."),
    ] = Path("inference_out"),
    device: Annotated[str, typer.Option(help="auto | cuda | mps | cpu.")] = "auto",
    overlap: Annotated[float, typer.Option(help="Sliding-window overlap.")] = 0.25,
    shifted_window: Annotated[
        bool,
        typer.Option("--shifted-window/--no-shifted-window"),
    ] = True,
    rescale_to_input: Annotated[
        bool | None,
        typer.Option(
            "--rescale-to-input/--no-rescale-to-input",
            help="Rescale prediction total activity to match input image "
            "counts (overrides config).",
        ),
    ] = None,
    rescale_scope: Annotated[
        str | None,
        typer.Option(
            "--rescale-scope",
            help="Count scope for rescaling: 'body' or 'volume' (overrides config).",
        ),
    ] = None,
    rescale_in_scope: Annotated[
        bool | None,
        typer.Option(
            "--rescale-in-scope/--no-rescale-in-scope",
            help="Apply the factor only inside the scope mask (body) instead of "
            "the whole volume.",
        ),
    ] = None,
    rescale_feather: Annotated[
        float | None,
        typer.Option(
            "--rescale-feather",
            help="Feather distance (voxels) tapering the factor back to 1.0 "
            "outside the body. Needs --rescale-in-scope.",
        ),
    ] = None,
    rescale_zero_outside: Annotated[
        bool | None,
        typer.Option(
            "--rescale-zero-outside/--no-rescale-zero-outside",
            help="Fade predicted values to zero across the feather band. Needs "
            "--rescale-in-scope.",
        ),
    ] = None,
) -> None:
    """Run prediction only — no metrics — on npz folder, single npz, or NIfTIs.

    Input modes (exactly one):
      * ``--input DIR``  : every ``*.npz`` below DIR -> ``<stem>_pred.npz``
      * ``--input FILE.npz`` : single file -> ``<stem>_pred.npz``
      * ``--map k=path ...`` : NIfTI files mapped onto model input channels -> NIfTI
    """
    from spectro_nn.application.inference import run_inference
    from spectro_nn.logging_setup import configure_logging

    configure_logging()

    # Catalog alias resolution: a --model / --input value that is not an
    # existing file is treated as a catalog alias (`spectro infer --model
    # exp1-l1 --input patient1_recon1e8`). Plain paths keep working unchanged.
    catalog, model_ref = _resolve_catalog_refs_for_infer(model, inputs)
    if catalog is not None and model_ref is not None:
        model = catalog.resolve_model_checkpoint(model_ref)
        if run is None and config is None:
            # Prefer the config the catalog recorded for this model (set at
            # registration) over guessing a training-run layout from the
            # checkpoint path — manually registered models often have neither
            # config.json nor stats beside the checkpoint. The stored ``config``
            # text column is NOT used here: trained models persist flat params
            # there, not a full ExperimentConfig, so only the on-disk pointer is
            # safe to load.
            _, config = catalog.resolve_model_config(model_ref)
            run = _infer_stats_dir(model, config)
    if catalog is not None and inputs is not None:
        inputs = catalog.resolve_npz_input(str(inputs))

    try:
        written = run_inference(
            run_dir=run,
            config_path=config,
            checkpoint=model,
            npz_input=inputs,
            nifti_map=nifti_map,
            output=output,
            device=device,
            overlap=overlap,
            shifted_window=shifted_window,
            rescale_to_input=rescale_to_input,
            rescale_scope=rescale_scope,
            rescale_in_scope=rescale_in_scope,
            rescale_feather=rescale_feather,
            rescale_zero_outside=rescale_zero_outside,
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        raise typer.Exit(code=2) from exc
    logger.info("Inference wrote %d output(s) to %s", len(written), output)

    # Best-effort: log each prediction to the catalog when a model alias was used.
    if catalog is not None and model_ref is not None and inputs is not None:
        for out_path in written:
            catalog.register_inference_record(
                model_ref=model_ref,
                input_path=inputs,
                output_path=out_path,
                input_alias=str(inputs.stem) if inputs.is_file() else None,
            )


def _resolve_catalog_refs_for_infer(
    model: Path | None, inputs: Path | None
) -> tuple[object | None, str | None]:
    """Decide whether catalog resolution applies and build an adapter lazily.

    Returns ``(adapter, model_ref)``. ``adapter`` is ``None`` when neither a
    model alias nor an input alias is in play (so plain-path inference never
    pays the catalog cost). ``model_ref`` is the alias/id when ``--model`` is
    not an existing file, else ``None``.
    """
    model_is_alias = model is not None and not model.exists()
    input_is_alias = inputs is not None and not inputs.exists()
    if not (model_is_alias or input_is_alias):
        return None, None
    try:
        from spectro_nn.adapters.sqlite_catalog_adapter import (
            SqliteCatalogAdapter,
        )

        adapter = SqliteCatalogAdapter()
    except Exception as exc:
        logger.error(
            "Cannot resolve catalog alias (set SPECTRO_WORKSTATION / "
            "workstations.yaml): %s",
            exc,
        )
        raise typer.Exit(code=2) from exc
    return adapter, (str(model) if model_is_alias else None)


def _infer_stats_dir(checkpoint: Path, config_path: Path | None) -> Path:
    """Locate the run dir holding ``normalization_stats.{yaml,json}``.

    Inference loads stats as a sidecar from a run dir (``inference._load_stats``).
    For a catalog model the checkpoint and config can live in different places,
    so probe the obvious candidates — beside the config, beside the checkpoint,
    and their run-dir parents — and return the first that actually has stats.

    Falls back to the checkpoint's grandparent (the legacy ``<run>/checkpoints/
    model.pt`` layout) so behaviour is unchanged when nothing else matches; a
    truly missing stats file is then caught loudly by ``_require_stats_for_method``.
    """
    candidates: list[Path] = []
    if config_path is not None:
        candidates += [config_path.parent, config_path.parent.parent]
    candidates += [checkpoint.parent, checkpoint.parent.parent]
    seen: set[Path] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if (cand / "normalization_stats.yaml").exists() or (
            cand / "normalization_stats.json"
        ).exists():
            return cand
    return checkpoint.parent.parent


# ---------------------------------------------------------------------------
# Salience mapping (gradient saliency + overlay) — see application/salience.py
# ---------------------------------------------------------------------------


@app.command()
def salience(
    run: Annotated[
        Path | None,
        typer.Option(help="Training run dir (uses its config + normalization stats)."),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option(help="Experiment config YAML/JSON (if not using --run)."),
    ] = None,
    model: Annotated[
        Path | None,
        typer.Option(help="Checkpoint .pt (or catalog alias, like `spectro infer`)."),
    ] = None,
    inputs: Annotated[
        Path | None,
        typer.Option(
            "--input", help="A folder of .npz OR a single .npz to map salience on."
        ),
    ] = None,
    output: Annotated[
        Path, typer.Option(help="Output dir for *_salience.npz and *_salience.png.")
    ] = Path("salience_out"),
    target: Annotated[
        str,
        typer.Option(
            help="Region whose predicted activity the salience explains: "
            "whole | body | kidney | lesion."
        ),
    ] = "whole",
    method: Annotated[
        str, typer.Option(help="vanilla | smoothgrad (noise-averaged gradient).")
    ] = "vanilla",
    samples: Annotated[
        int, typer.Option(min=1, help="SmoothGrad samples (ignored for vanilla).")
    ] = 16,
    noise: Annotated[
        float, typer.Option(help="SmoothGrad noise as a fraction of input range.")
    ] = 0.15,
    also_infer: Annotated[
        bool,
        typer.Option(
            "--also-infer/--no-also-infer",
            help="Also run + store the model prediction in the output npz.",
        ),
    ] = True,
    png: Annotated[
        bool,
        typer.Option("--png/--no-png", help="Render a slice-montage overlay PNG."),
    ] = True,
    slices: Annotated[
        int, typer.Option(min=1, help="Number of slices in the montage PNG.")
    ] = 6,
    device: Annotated[str, typer.Option(help="auto | cuda | mps | cpu.")] = "auto",
) -> None:
    """Map input-voxel salience for a checkpoint and visualise it on the input.

    Back-propagates the summed predicted activity in ``--target`` onto the input
    voxels; the absolute gradient is the salience. Writes ``<stem>_salience.npz``
    (openable with ``spectro view``) and, unless ``--no-png``, an overlay
    montage. ``--also-infer`` additionally stores the prediction itself.
    """
    from spectro_nn.application.salience import run_salience
    from spectro_nn.logging_setup import configure_logging

    configure_logging()

    # Reuse infer's catalog-alias resolution so `--model <alias>` works here too.
    catalog, model_ref = _resolve_catalog_refs_for_infer(model, inputs)
    if catalog is not None and model_ref is not None:
        model = catalog.resolve_model_checkpoint(model_ref)
        if run is None and config is None:
            _, config = catalog.resolve_model_config(model_ref)
            run = _infer_stats_dir(model, config)
    if catalog is not None and inputs is not None:
        inputs = catalog.resolve_npz_input(str(inputs))

    try:
        written = run_salience(
            run_dir=run,
            config_path=config,
            checkpoint=model,
            npz_input=inputs,
            output=output,
            device=device,
            target=target,  # type: ignore[arg-type]
            method=method,
            samples=samples,
            noise=noise,
            also_infer=also_infer,
            make_png=png,
            n_slices=slices,
        )
    except (FileNotFoundError, ValueError, KeyError) as exc:
        logger.error("%s", exc)
        raise typer.Exit(code=2) from exc
    logger.info("Salience wrote %d file(s) to %s", len(written), output)

    # Best-effort: log each map to the catalog when a model alias was used
    # (same contract as `spectro infer`, so the Salience page can list them).
    if catalog is not None and model_ref is not None and inputs is not None:
        _register_salience_maps(
            catalog,
            model_ref=model_ref,
            inputs=inputs,
            written=written,
            target=target,
            method=method,
            samples=samples if method == "smoothgrad" else None,
            noise=noise if method == "smoothgrad" else None,
        )


def _register_salience_maps(
    catalog: object,  # SqliteCatalogAdapter, kept loose like the infer path
    *,
    model_ref: str,
    inputs: Path,
    written: list[Path],
    target: str,
    method: str,
    samples: int | None,
    noise: float | None,
) -> None:
    """Register every ``*_salience.npz`` in *written* with its overlay + source.

    ``run_salience`` returns the npz and (optionally) the PNG per input file;
    they are paired back up by stem here, and the source npz is recovered from
    the same stem so a folder input records the right input per map.
    """
    overlays = {p.stem: p for p in written if p.suffix == ".png"}
    for map_path in written:
        if not map_path.name.endswith("_salience.npz"):
            continue
        stem = map_path.name.removesuffix("_salience.npz")
        if inputs.is_dir():
            source = next(inputs.rglob(f"{stem}.npz"), inputs)
        else:
            source = inputs
        catalog.register_salience_record(
            model_ref=model_ref,
            input_path=source,
            map_path=map_path,
            overlay_path=overlays.get(f"{stem}_salience"),
            target=target,
            method=method,
            samples=samples,
            noise=noise,
            input_alias=stem if source.is_file() else None,
        )


# ---------------------------------------------------------------------------
# Tooling (check-data / eval-preds / view / manual)
# ---------------------------------------------------------------------------


_CheckMode = Annotated[
    str,
    typer.Option(
        "--mode",
        help="keys: layout + required keys on every patient; schema (default): "
        "+ header shapes on every patient + content rules on a sample; full: "
        "content rules on every patient.",
    ),
]


@app.command(name="check-data")
def check_data(
    overrides: _Overrides = None,
    path: Annotated[
        Path | None,
        typer.Option(
            "--path",
            help="Dataset root holding train/ val/ test/ (all checked) or a "
            "single split directory, instead of the composed config's split "
            "paths. The schema still comes from the config (data=auto).",
        ),
    ] = None,
    mode: _CheckMode = "schema",
    max_patients: Annotated[
        int,
        typer.Option(
            "--max-patients",
            min=1,
            help="Patients per split content-checked in schema mode.",
        ),
    ] = 8,
    split: Annotated[
        list[str] | None,
        typer.Option(
            "--split", help="Restrict to a split (train/val/eval); repeatable."
        ),
    ] = None,
    strict: Annotated[
        bool, typer.Option("--strict", help="Treat warnings as failures.")
    ] = False,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the report as JSON.")
    ] = False,
) -> None:
    """Validate a dataset against its volume schema without training.

    ``spectro check-data exp1_l1`` checks the composed config's splits with
    the same rules the start-of-training check applies; ``--path`` checks any
    directory against that schema (``data=auto`` when no preset is given).
    Exit 0 = clean, 1 = issues (warnings too under ``--strict``), 2 = the
    config did not compose. Never writes to disk.
    """
    from spectro_nn.adapters.dataset_inspector import (
        NpzDatasetInspector,
    )
    from spectro_nn.cli._checkdata import render_report, run_check_data

    config = compose_config(overrides, attach_file_log=False)
    try:
        report, failed = run_check_data(
            NpzDatasetInspector(),
            config,
            path=path,
            mode=mode,
            max_patients=max_patients,
            splits=split or (),
            strict=strict,
        )
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(render_report(report, as_json=as_json))
    if failed:
        raise typer.Exit(code=1)


@app.command()
def synth(
    out: Annotated[
        Path,
        typer.Argument(help="Dataset root; the corpus is written to <out>/<name>."),
    ],
    name: Annotated[
        str, typer.Option("--name", help="Dataset directory name under <out>.")
    ] = "synthetic_pvc",
    cases: Annotated[
        int, typer.Option("--cases", min=1, help="Number of phantoms to generate.")
    ] = 64,
    size: Annotated[
        int, typer.Option("--size", min=8, help="Cubic grid size in voxels.")
    ] = 96,
    voxel_mm: Annotated[
        float,
        typer.Option(
            "--voxel-mm",
            min=0.1,
            help="Isotropic spacing. 4.0 matches the real pipeline's grid.",
        ),
    ] = 4.0,
    fwhm_mm: Annotated[
        float,
        typer.Option(
            "--fwhm-mm",
            min=0.0,
            help="System resolution. The real system is 8-12 mm FWHM.",
        ),
    ] = 10.0,
    counts_per_ml: Annotated[
        float | None,
        typer.Option(
            "--counts-per-ml",
            help="Poisson noise level. Omit for a NOISE-FREE corpus, which is "
            "the exactly invertible case the grokking probe needs.",
        ),
    ] = None,
    recovery_iterations: Annotated[
        int,
        typer.Option(
            "--recovery-iterations",
            min=0,
            help="Richardson-Lucy steps standing in for the reconstruction's "
            "own resolution modelling. 0 = raw blur, which matches a "
            "BLUR_NONE reconstruction most closely.",
        ),
    ] = 0,
    seed: Annotated[int, typer.Option("--seed", help="Corpus seed.")] = 0,
) -> None:
    """Generate a synthetic PVC training corpus — no simulator, no cluster.

    Writes ``<out>/<name>/{train,val,test}/*.npz`` in the same format the real
    corpus uses, so it trains with ``data.training_data=<name>`` and no other
    change. Seconds per case instead of the hours the Monte-Carlo chain costs.

    The default is deliberately noise-free: only an exactly invertible
    operator has a provably-correct solution for a network to converge on,
    which is the precondition the grokking question needs. Add
    ``--counts-per-ml`` for a more realistic, no longer exactly invertible
    corpus once the question shifts from "does it grok" to "does it transfer".
    """
    from spectro_nn.application.synth import SynthSpec, generate_corpus
    from spectro_nn.core.pvc_forward import ForwardSpec

    spec = SynthSpec(
        n_cases=cases,
        shape=(size, size, size),
        voxel_mm=(voxel_mm, voxel_mm, voxel_mm),
        forward=ForwardSpec(
            fwhm_mm=fwhm_mm,
            counts_per_ml=counts_per_ml,
            recovery_iterations=recovery_iterations,
        ),
        seed=seed,
    )
    try:
        written = generate_corpus(out, name, spec)
    except (ValueError, OSError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc
    total = sum(len(paths) for paths in written.values())
    typer.echo(
        f"Wrote {total} case(s) to {Path(out) / name}\n"
        f"  train {len(written['train'])}  "
        f"val {len(written['val'])}  test {len(written['test'])}\n\n"
        f"Train on it with:\n"
        f"  spectro train +experiment=synth_grok_probe "
        f"data.training_data_root={out} data.training_data={name}"
    )


@app.command()
def grok(
    run: Annotated[
        Path,
        typer.Argument(
            help="Run output directory (or its checkpoints/ subdirectory).",
        ),
    ],
    window: Annotated[
        int,
        typer.Option(
            "--window",
            min=2,
            help="Trailing epochs the compression rate is fitted over, and "
            "the shortest run of flat epochs that counts as a plateau.",
        ),
    ] = 20,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the report as JSON.")
    ] = False,
) -> None:
    """Diagnose whether a run is memorising, compressing, or underfitting.

    Reads ``checkpoints/grokking_trace.jsonl``, which the trainer appends one
    line per epoch, so this works on a run that is still training as well as
    on a finished one. Exit 0 = diagnosed (every regime, including the
    unwelcome ones), 2 = no readable trace.

    The projection it prints extrapolates a weight-norm band measured on
    modular-arithmetic classifiers (arXiv:2609.10657) onto voxel regression.
    It is a hypothesis to test, and the report says so in its notes.
    """
    from spectro_nn.cli._grok import run_grok

    code = run_grok(run, window=window, as_json=as_json, echo=typer.echo)
    if code:
        raise typer.Exit(code=code)


@app.command(name="eval-preds")
def eval_preds(
    folder_preds: Annotated[
        Path, typer.Option("--folder-preds", help="Directory of prediction NPZs.")
    ],
    output: Annotated[Path, typer.Option(help="Output metrics JSON path.")],
    overrides: _Overrides = None,
    config: Annotated[
        Path | None,
        typer.Option(
            help="A run's checkpoints/config.json (or a YAML/JSON config) to take "
            "the target/input keys and objective weights from, instead of a "
            "preset — what re-scoring a trained model's predictions needs.",
        ),
    ] = None,
    cnr_dilation_radius: Annotated[
        int, typer.Option(min=1, help="Dilation radius (voxels) for CNR metrics.")
    ] = 2,
    workers: Annotated[
        int,
        typer.Option(
            min=0,
            help="Score files in this many processes (~3 GB RAM each); "
            "0 = auto from free cores and memory. Same numbers for any count.",
        ),
    ] = 1,
    input_cache: Annotated[
        bool,
        typer.Option(
            help="Reuse the input_* baseline from earlier runs on the same test "
            "files (cached under $SPECTRO_HOME/cache; keyed on array content "
            "and metric code, so a stale entry is never served).",
        ),
    ] = True,
) -> None:
    """Recompute metrics on a folder of saved prediction NPZs (no model load).

    ``spectro eval-preds exp1_l1 --folder-preds ... --output ...`` scores
    against the preset's ``data.volumes.target`` and input key — the ground
    truth the model was trained on; ``--config <run>/checkpoints/config.json``
    takes them from a trained run instead. Without a preset or overrides the keys
    are guessed from the alias lists (``target``, ``true_act_conc``,
    ``smi_map``, ``true``), which picks ``true_act_conc`` over ``smi_map``
    when an archive carries both.

    Kidney/lesion region metrics are derived from the ``lesion_map`` array when
    present in the NPZs (label 1/2 = left/right kidney, >= 3 = lesions). The
    search objective's terms are scored as the evaluator scores them, with the
    preset's ``optimization.objective_weights`` (schema defaults without one).
    """
    from spectro_nn.application.inference import load_config
    from spectro_nn.cli._evalpreds import run_eval_preds
    from spectro_nn.core.metrics.objective import weights_mapping

    if config is not None and overrides:
        typer.echo("Pass either --config or preset/overrides, not both.", err=True)
        raise typer.Exit(code=2)
    input_key: str | None = None
    target_key: str | None = None
    objective_params: dict[str, float] | None = None
    experiment = (
        load_config(None, config)
        if config is not None
        else compose_config(overrides, attach_file_log=False)
        if overrides
        else None
    )
    if experiment is not None:
        volumes = experiment.data.volumes
        if volumes is not None:
            input_key, target_key = volumes.input[0], volumes.target
        objective_params = weights_mapping(experiment.optimization.objective_weights)

    try:
        run_eval_preds(
            folder_preds,
            output,
            cnr_dilation_radius,
            input_key=input_key,
            target_key=target_key,
            workers=workers,
            input_cache_dir=eval_preds_input_cache_dir() if input_cache else None,
            objective_params=objective_params,
        )
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc
    except RuntimeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc


@app.command()
def dosimetry(
    folder: Annotated[
        Path,
        typer.Option(
            help="Folder with one .npz per timepoint; hours are parsed from the "
            "filename (e.g. patient_24h.npz, 48h.npz)."
        ),
    ],
    output: Annotated[
        Path | None,
        typer.Option(help="Destination JSON path (omit to only print a summary)."),
    ] = None,
    true_source: Annotated[
        str,
        typer.Option(
            help="Ground-truth array to use: 'auto' (true_act_conc, else "
            "smi_map), 'true_act_conc', or 'smi_map'."
        ),
    ] = "auto",
    dose: Annotated[
        bool,
        typer.Option(
            "--dose/--no-dose",
            help="Also convert cumulated activity to absorbed dose [Gy] with a "
            "mass-rescaled red-bone-marrow S-value. Off by default: the "
            "activity numbers stand on their own.",
        ),
    ] = False,
    real_data: Annotated[
        bool,
        typer.Option(
            "--real-data",
            help="For NPZs with no 'lesion_map'/'lesion_maps' (real patient "
            "data with no lesion annotations). Kidneys come from "
            "TotalSegmentator labels 2/3 in 'segmentation' instead, and every "
            "lesion-dependent ROI (lesions, per-bone/lesion-bearing marrow) is "
            "skipped — only kidneys and whole-body red_bone_marrow remain.",
        ),
    ] = False,
    voxel_size_mm: Annotated[
        float,
        typer.Option(
            "--voxel-size-mm",
            min=0.0,
            help="Isotropic grid spacing (mm) the NPZs were resampled to — "
            "'target_isotropic_spacing_mm' in co_registration_default.yaml. "
            "Only change this if that pipeline config changes.",
        ),
    ] = 4.0,
) -> None:
    """Red-bone-marrow cumulated activity from multi-timepoint NPZs.

    Fits a mono-exponential time-activity curve per ROI and integrates it from
    injection to infinity (A0 * T_eff / ln2). ROIs are the lesions from
    ``lesion_map`` (label >= 3) and the lesion-bearing vertebrae/sacrum from
    ``segmentation`` with the lesion voxels removed, so the marrow signal shows
    what spilled in. At least three timepoints are required.
    """
    from spectro_nn.cli._dosimetry import run_dosimetry

    try:
        run_dosimetry(
            folder,
            output,
            true_source=true_source,
            with_dose=dose,
            require_lesion_map=not real_data,
            voxel_size_mm=voxel_size_mm,
        )
    except FileNotFoundError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc


@app.command()
def view(
    path: Annotated[
        Path, typer.Argument(help="A .npz file or a directory of .npz files.")
    ],
    keys: Annotated[
        str | None, typer.Option(help="Comma-separated NPZ keys to display.")
    ] = None,
    max_files: Annotated[
        int, typer.Option(min=1, help="Max files loaded when a directory is given.")
    ] = 4,
) -> None:
    """Open exported inference NPZ files in napari."""
    from spectro_nn.cli._view import (
        collect_npz_files,
        launch_napari_viewer,
    )

    if path.is_dir():
        files = collect_npz_files(path)[:max_files]
        if not files:
            typer.echo(f"No NPZ files found below: {path}", err=True)
            raise typer.Exit(code=2)
    elif path.is_file():
        files = [path]
    else:
        typer.echo(f"Path not found: {path}", err=True)
        raise typer.Exit(code=2)

    parsed_keys = [k.strip() for k in keys.split(",") if k.strip()] if keys else None
    typer.echo(f"Opening {len(files)} NPZ file(s) in napari...")
    try:
        launch_napari_viewer(files, requested_keys=parsed_keys)
    except RuntimeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc


@app.command()
def manual(
    output: Annotated[
        Path | None, typer.Option(help="Write the manual to a Markdown file.")
    ] = None,
) -> None:
    """Print the full, auto-generated configuration reference."""
    from spectro_nn.config.manual import render_manual

    text = render_manual()
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
        typer.echo(f"Manual written to {output}")
    else:
        sys.stdout.write(text)


@app.command()
def ui(
    host: Annotated[str, typer.Option(help="Bind host.")] = "localhost",
    port: Annotated[int, typer.Option(min=1, max=65535, help="Bind port.")] = 8501,
) -> None:
    """Launch the Streamlit hub (the ``spectro_ui`` package, ``[ui]`` extra)."""
    import importlib.util
    import subprocess

    ui_spec = importlib.util.find_spec("spectro_ui")
    if ui_spec is None or ui_spec.origin is None:
        typer.echo("The spectro_ui package is not installed.", err=True)
        raise typer.Exit(code=2)
    if importlib.util.find_spec("streamlit") is None:
        typer.echo(
            "Streamlit is not installed. Install the UI extra: "
            "pip install 'spectro-nn[ui]'",
            err=True,
        )
        raise typer.Exit(code=2)
    entry = Path(ui_spec.origin).parent / "app.py"
    typer.echo(f"Starting Streamlit on http://{host}:{port}")
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(entry),
        "--server.address",
        host,
        "--server.port",
        str(port),
    ]
    raise typer.Exit(code=subprocess.call(cmd))


def run() -> None:
    """Console-script entrypoint (``spectro``)."""
    app()
