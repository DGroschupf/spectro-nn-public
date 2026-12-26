"""Shape stats must read what the adapter reads, and never decompress a volume.

The point of the script is to answer "how big can a patch or a full volume get"
before a run is launched, over NFS, on a cohort. That is only useful if it (a)
sees the same patient set training sees and (b) stays a header read — a script
that pulls hundreds of full volumes across the network is one nobody runs.
"""

from __future__ import annotations

import importlib.util
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "dataset_shape_stats.py"

_KEYS = ("recon_act_conc", "rho_map", "smi_map")


def _load_script() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("_dataset_shape_stats", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


stats_script = _load_script()


def _write_split(root: Path, shapes: dict[str, tuple[int, int, int]]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for name, shape in shapes.items():
        np.savez_compressed(
            root / f"{name}.npz",
            **{key: np.zeros(shape, dtype=np.float32) for key in _KEYS},
        )
    return root


class TestCollectSplit:
    def test_reports_every_patient_shape(self, tmp_path: Path) -> None:
        root = _write_split(
            tmp_path / "train",
            {"a": (188, 204, 204), "b": (400, 204, 204), "c": (256, 204, 204)},
        )
        result = stats_script._collect_split("train", root, "recon_act_conc")
        assert sorted(s[0] for s in result.shapes) == [188, 256, 400]
        assert result.dropped == []
        assert result.missing is None

    def test_a_missing_split_is_reported_not_raised(self, tmp_path: Path) -> None:
        """A dataset with no test/ split is normal; it must not kill the run."""
        result = stats_script._collect_split(
            "test", tmp_path / "absent", "recon_act_conc"
        )
        assert result.missing is not None
        assert result.shapes == []

    def test_never_decompresses_a_volume(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Header reads only — the whole point of running this over NFS.

        ``ZipFile.read`` is the decompressing path; ``open`` + a 128-byte header
        read is the cheap one the inspector uses. If a refactor ever swaps in
        ``np.load(...)[key]`` this fires instead of silently pulling gigabytes.
        """

        def _forbidden(*_args: object, **_kwargs: object) -> bytes:
            raise AssertionError("decompressed a volume; header read expected")

        monkeypatch.setattr(zipfile.ZipFile, "read", _forbidden)
        root = _write_split(tmp_path / "train", {"a": (188, 204, 204)})
        result = stats_script._collect_split("train", root, "recon_act_conc")
        assert result.shapes == [(188, 204, 204)]


class TestReport:
    def test_axis_table_separates_the_varying_axis(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """z varies, in-plane does not — the whole reason to print per axis."""
        shapes = [(188, 204, 204), (400, 204, 204)]
        stats_script._print_axis_table("ALL", shapes)
        lines = capsys.readouterr().out.splitlines()
        z_row = next(line for line in lines if "0 (z)" in line)
        y_row = next(line for line in lines if "1 (y)" in line)
        assert "188" in z_row and "400" in z_row
        # Label "1 (y)" is two tokens, then min/mean/std/median/max.
        assert y_row.split()[2:] == ["204", "204.0", "0.0", "204.0", "204"]

    def test_voxel_row_uses_the_product_not_the_axis_means(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Memory scales on voxels; the mean of a product is not the product of
        means, and sizing a run off the latter under-provisions."""
        stats_script._print_axis_table("ALL", [(100, 100, 100), (200, 200, 200)])
        mvox = next(
            line for line in capsys.readouterr().out.splitlines() if "Mvox" in line
        )
        # (1 + 8) / 2 = 4.5 Mvox, not (150**3)/1e6 = 3.4.
        assert "4.5" in mvox


class TestPatchFit:
    def test_reports_the_axis_a_patch_has_to_pad(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A patch longer than an axis buys zeros, not anatomy.

        The cropper pads silently (``MixedAimedCropd._pad_to_patch``), so
        nothing fails — the run just spends compute on padding, and the only
        place that becomes visible is here.
        """
        shapes = [(177, 204, 204), (207, 204, 204), (383, 204, 204)]
        stats_script._print_patch_fit(shapes, 192)
        out = capsys.readouterr().out
        z_row = next(line for line in out.splitlines() if line.strip().startswith("z"))
        y_row = next(line for line in out.splitlines() if line.strip().startswith("y"))
        # One of three volumes is shorter than 192 in z; none are in-plane.
        assert "33.3%" in z_row
        assert "0.0%" in y_row

    def test_coverage_is_capped_at_one_volume(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A patch bigger than the volume covers it once, not 150% of it."""
        stats_script._print_patch_fit([(100, 100, 100)], 200)
        assert "covers 100.0%" in capsys.readouterr().out
