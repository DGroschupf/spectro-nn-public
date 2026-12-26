"""Serialization of a run's JSON side-artifacts.

``checkpoints/`` holds three JSON files besides the weights — ``config.json``,
``dataset_names.json`` and ``data_check.json``. What goes in them is the
Trainer's decision; *how* they reach disk is this layer's, which is why the
open/dump/encoding details live here rather than inside the training loop.

Every write creates the parent directory and returns the path, so a caller can
hand the result straight to ``TrackingPort.log_artifact``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

CONFIG_FILENAME = "config.json"
DATASET_NAMES_FILENAME = "dataset_names.json"
DATA_CHECK_FILENAME = "data_check.json"


def write_json(path: Path, payload: object) -> Path:
    """Write ``payload`` as indented UTF-8 JSON, creating parents as needed.

    ``default=str`` keeps a stray Path or enum from failing the dump — these
    are records of a run, and losing one to a serialization error would cost
    more than the slightly lossy repr.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, default=str),
        encoding="utf-8",
    )
    return path


def save_config_json(config_dict: dict[str, object], save_dir: Path) -> Path:
    """Write the full experiment config to ``<save_dir>/config.json``."""
    path = write_json(Path(save_dir) / CONFIG_FILENAME, config_dict)
    logger.info("Saved config to %s", path)
    return path


def save_dataset_names(names: dict[str, list[str]], save_dir: Path) -> Path:
    """Write the per-split sample listing to ``<save_dir>/dataset_names.json``."""
    return write_json(Path(save_dir) / DATASET_NAMES_FILENAME, names)


def save_data_check(report: dict[str, object], save_dir: Path) -> Path:
    """Write the start-of-run dataset check to ``<save_dir>/data_check.json``."""
    return write_json(Path(save_dir) / DATA_CHECK_FILENAME, report)
