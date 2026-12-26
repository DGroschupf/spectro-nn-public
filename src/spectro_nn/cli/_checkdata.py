"""``spectro check-data`` helper: run the dataset check without training.

Thin glue between the Typer command and ``application.data_precheck``: it
resolves *which* splits to inspect (a composed config's split paths, or a
``--path`` directory) and renders the report; every rule and the pass/fail
decision live in the application/core layers.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from spectro_nn.application.data_precheck import (
    DatasetCheckReport,
    inspect_splits,
    policy_from_config,
    split_paths_from_config,
)
from spectro_nn.config.experiment import DataCheckMode, ExperimentConfig
from spectro_nn.ports.dataset_check_port import DatasetCheckPort

_SPLIT_DIRS: tuple[str, ...] = ("train", "val", "test")
_SPLIT_NAMES: dict[str, str] = {"train": "train", "val": "val", "test": "eval"}


def resolve_path_splits(path: Path, splits: Sequence[str] = ()) -> dict[str, Path]:
    """``{split: dir}`` for ``--path``.

    A root holding ``train/`` / ``val/`` / ``test/`` yields every split that
    exists (filtered by ``splits`` when given); any other directory is
    treated as one split named after its directory.
    """
    path = path.expanduser().resolve()
    if not path.is_dir():
        msg = f"--path is not a directory: {path}"
        raise FileNotFoundError(msg)
    wanted = set(splits)
    found = {
        _SPLIT_NAMES[d]: path / d
        for d in _SPLIT_DIRS
        if (path / d).is_dir()
        and (not wanted or _SPLIT_NAMES[d] in wanted or d in wanted)
    }
    if found:
        return found
    return {path.name: path}


def run_check_data(
    port: DatasetCheckPort,
    config: ExperimentConfig,
    *,
    path: Path | None,
    mode: str,
    max_patients: int,
    splits: Sequence[str],
    strict: bool,
) -> tuple[DatasetCheckReport, bool]:
    """Run the check and return ``(report, failed)``.

    The schema and content policy always come from ``config``
    (``data.volumes``, ``data.check``, ``cropping.kidney_labels``); ``path``
    only replaces *where* the splits are read from.
    """
    schema = config.data.schema
    policy = policy_from_config(config)
    paths = (
        resolve_path_splits(path, splits)
        if path is not None
        else split_paths_from_config(config, list(splits) or None)
    )
    if not paths:
        msg = f"no split directories to check (requested: {list(splits) or 'config'})"
        raise ValueError(msg)
    if mode == DataCheckMode.OFF:
        mode = DataCheckMode.KEYS
    report = inspect_splits(
        paths, schema, port, mode=mode, max_patients=max_patients, policy=policy
    )
    failed = bool(report.errors) or (strict and bool(report.warnings))
    return report, failed


def render_report(report: DatasetCheckReport, *, as_json: bool) -> str:
    if as_json:
        return json.dumps(report.to_dict(), indent=2)
    return report.render()
