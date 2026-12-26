"""``io.run_artifacts`` owns how a run's JSON side-files reach disk."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


class TestWriteJson:
    def test_creates_missing_parents(self, tmp_path: Path) -> None:
        from spectro_nn.io.run_artifacts import write_json

        path = write_json(tmp_path / "a" / "b" / "x.json", {"k": 1})
        assert json.loads(path.read_text(encoding="utf-8")) == {"k": 1}

    def test_returns_the_path_so_it_can_be_logged_as_an_artifact(
        self, tmp_path: Path
    ) -> None:
        from spectro_nn.io.run_artifacts import write_json

        assert write_json(tmp_path / "x.json", []) == tmp_path / "x.json"

    def test_non_serializable_values_degrade_instead_of_raising(
        self, tmp_path: Path
    ) -> None:
        """A record of a run is worth more than an exact repr of one field."""
        from spectro_nn.io.run_artifacts import write_json

        path = write_json(tmp_path / "x.json", {"where": Path("/tmp/run")})
        assert json.loads(path.read_text(encoding="utf-8")) == {"where": "/tmp/run"}

    def test_overwrites_an_existing_file(self, tmp_path: Path) -> None:
        from spectro_nn.io.run_artifacts import write_json

        write_json(tmp_path / "x.json", {"v": 1})
        path = write_json(tmp_path / "x.json", {"v": 2})
        assert json.loads(path.read_text(encoding="utf-8")) == {"v": 2}


class TestNamedArtifacts:
    @pytest.mark.parametrize(
        ("func", "filename", "payload"),
        [
            ("save_config_json", "config.json", {"model": {"name": "unet"}}),
            ("save_dataset_names", "dataset_names.json", {"train": ["p1", "p2"]}),
            ("save_data_check", "data_check.json", {"ok": True}),
        ],
    )
    def test_each_writes_its_fixed_filename(
        self, tmp_path: Path, func: str, filename: str, payload: dict
    ) -> None:
        from spectro_nn.io import run_artifacts

        path = getattr(run_artifacts, func)(payload, tmp_path)
        assert path == tmp_path / filename
        assert json.loads(path.read_text(encoding="utf-8")) == payload
