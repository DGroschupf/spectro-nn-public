"""Unit tests for the NIfTI/MONAI data adapter."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from torch.utils.data import Dataset

from spectro_nn.adapters.npz_nifti_adapter import NiftiAdapter, _build_data_list
from spectro_nn.core.data.transforms import CropSpec
from tests.conftest import SyntheticDatasetFactory


def _make_dummy_nifti_files(patient_dir: Path, keys: list[str]) -> None:
    """Create dummy empty .nii.gz files for testing without nibabel."""
    for key in keys:
        filename = f"{key}.nii.gz"
        (patient_dir / filename).touch()


def _make_flat_npz_patient(npz_path: Path, keys: list[str]) -> None:
    """Create a flat patient NPZ archive containing all requested keys."""
    payload = {key: np.zeros((2, 2, 2), dtype=np.float32) for key in keys}
    np.savez(npz_path, **payload)


class TestBuildDataList:
    def test_builds_correct_data_list_structure(self) -> None:
        """_build_data_list should return list of dicts with path strings."""
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            patient1 = root / "patient_001"
            patient1.mkdir()
            _make_dummy_nifti_files(patient1, ["input", "target", "seg", "body_mask"])

            data = _build_data_list(root)
            assert len(data) == 1
            assert isinstance(data[0], dict)
            assert all(
                key in data[0] for key in ["input", "target", "seg", "body_mask"]
            )

    def test_skips_incomplete_directories(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Directories missing any required file are skipped — and reported."""
        with TemporaryDirectory() as tmpdir, caplog.at_level("WARNING"):
            root = Path(tmpdir)
            # Complete patient
            complete = root / "patient_001"
            complete.mkdir()
            _make_dummy_nifti_files(complete, ["input", "target", "seg", "body_mask"])
            # Incomplete patient (missing body_mask)
            incomplete = root / "patient_002"
            incomplete.mkdir()
            _make_dummy_nifti_files(incomplete, ["input", "target", "seg"])

            data = _build_data_list(root)
            assert len(data) == 1
        warnings = [r for r in caplog.records if r.levelname == "WARNING"]
        assert len(warnings) == 1
        assert "patient_002" in warnings[0].getMessage()

    def test_raises_on_empty_directory(self) -> None:
        """Raising ValueError when no complete patients are found."""
        with TemporaryDirectory() as tmpdir:
            with pytest.raises(ValueError):
                _build_data_list(Path(tmpdir))

    def test_raises_on_nonexistent_path(self) -> None:
        """Raising FileNotFoundError for missing directory."""
        with pytest.raises(FileNotFoundError):
            _build_data_list(Path("/nonexistent/path"))

    def test_sorts_patients_by_name(self) -> None:
        """Patients should be sorted alphabetically."""
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for name in ["patient_003", "patient_001", "patient_002"]:
                p = root / name
                p.mkdir()
                _make_dummy_nifti_files(p, ["input", "target", "seg", "body_mask"])

            data = _build_data_list(root)
            names = [Path(d["input"]).parent.name for d in data]
            assert names == ["patient_001", "patient_002", "patient_003"]

    def test_supports_custom_input_key_names(self) -> None:
        """Custom input keys should map to matching filename stems."""
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            patient = root / "patient_001"
            patient.mkdir()
            _make_dummy_nifti_files(
                patient,
                ["recon_act_conc", "target", "seg", "body_mask"],
            )

            data = _build_data_list(root, model_input_keys=["recon_act_conc", "seg"])
            assert len(data) == 1
            assert data[0]["recon_act_conc"].endswith("recon_act_conc.nii.gz")

    def test_flat_npz_supports_configurable_auxiliary_keys(self) -> None:
        """Flat NPZ datasets should validate configurable target/seg/mask keys."""
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_flat_npz_patient(
                root / "patient001.npz",
                [
                    "recon_noiseless_act_conc",
                    "segmentation",
                    "true_act_conc",
                    "segmentation_body",
                ],
            )

            data = _build_data_list(
                root,
                model_input_keys=["recon_noiseless_act_conc", "segmentation"],
                required_file_keys=[
                    "recon_noiseless_act_conc",
                    "segmentation",
                    "target",
                    "seg",
                    "body_mask",
                ],
                source_key_map={
                    "target": "true_act_conc",
                    "seg": "segmentation",
                    "body_mask": "segmentation_body",
                },
                required_flat_npz_keys=[
                    "recon_noiseless_act_conc",
                    "segmentation",
                    "true_act_conc",
                    "segmentation_body",
                ],
            )

            assert len(data) == 1
            assert all(
                key in data[0]
                for key in [
                    "recon_noiseless_act_conc",
                    "segmentation",
                    "target",
                    "seg",
                    "body_mask",
                ]
            )


class TestNiftiAdapter:
    @patch("spectro_nn.adapters.npz_nifti_adapter.CacheDataset")
    def test_load_train_returns_dataset(self, mock_cache_dataset: MagicMock) -> None:
        """load_train should return a PyTorch Dataset."""
        mock_cache_dataset.return_value = MagicMock(spec=Dataset)

        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            p = root / "patient_001"
            p.mkdir()
            _make_dummy_nifti_files(p, ["input", "target", "seg", "body_mask"])

            adapter = NiftiAdapter()
            result = adapter.load_train(root)
            assert isinstance(result, Dataset)

    @patch("spectro_nn.adapters.npz_nifti_adapter.CacheDataset")
    def test_load_validation_returns_dataset(
        self, mock_cache_dataset: MagicMock
    ) -> None:
        """load_validation should return a PyTorch Dataset."""
        mock_cache_dataset.return_value = MagicMock(spec=Dataset)

        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            p = root / "patient_001"
            p.mkdir()
            _make_dummy_nifti_files(p, ["input", "target", "seg", "body_mask"])

            adapter = NiftiAdapter()
            result = adapter.load_validation(root)
            assert isinstance(result, Dataset)

    @patch("spectro_nn.adapters.npz_nifti_adapter.CacheDataset")
    def test_load_eval_returns_dataset(self, mock_cache_dataset: MagicMock) -> None:
        """load_eval should return a PyTorch Dataset."""
        mock_cache_dataset.return_value = MagicMock(spec=Dataset)

        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            p = root / "patient_001"
            p.mkdir()
            _make_dummy_nifti_files(p, ["input", "target", "seg", "body_mask"])

            adapter = NiftiAdapter()
            result = adapter.load_eval(root)
            assert isinstance(result, Dataset)

    def test_cache_rate_and_num_workers_passed_to_constructor(self) -> None:
        """Constructor params should be stored and used."""
        adapter = NiftiAdapter(cache_rate=0.5, num_workers=2)
        assert adapter._cache_rate == 0.5
        assert adapter._num_workers == 2

    def test_normalization_scale_none_for_non_percentile_method(self) -> None:
        """Non-global_percentile methods expose no denorm scale."""
        adapter = NiftiAdapter(normalization_method="none")
        assert adapter.normalization_scale("target") is None

    def test_normalization_scale_reads_from_own_output_dir(self) -> None:
        """Scale resolves via the adapter's own artifact path, not a caller dir.

        Guards the deep-val denorm bug: a per-trial config.data.output_dir may
        differ from where the adapter wrote normalization_stats.yaml.
        """
        with TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            adapter = NiftiAdapter(
                normalization_method="global_percentile",
                output_dir=out,
                # Keep input/target scales distinct so this test exercises the
                # artifact-read path itself, not the shared-scale override.
                share_input_target_scale=False,
            )
            adapter._write_percentile_artifact({"input": 2.0, "target": 3.0})
            assert adapter.normalization_scale("target") == 3.0
            assert adapter.normalization_scale("input") == 2.0
            assert adapter.normalization_scale("missing") is None

    def test_raises_on_missing_directory(self) -> None:
        """Adapter should raise when directory is missing."""
        adapter = NiftiAdapter()
        with pytest.raises(FileNotFoundError):
            adapter.load_train(Path("/nonexistent"))

    @patch("spectro_nn.adapters.npz_nifti_adapter.CacheDataset")
    @patch("spectro_nn.adapters.npz_nifti_adapter.build_train_transforms")
    def test_load_train_forwards_categorical_keys_to_transforms(
        self,
        mock_build_train_transforms: MagicMock,
        mock_cache_dataset: MagicMock,
    ) -> None:
        """Training datasets should pass resolved categorical keys to transforms."""
        mock_build_train_transforms.return_value = MagicMock()
        mock_cache_dataset.return_value = MagicMock(spec=Dataset)

        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            patient = root / "patient_001"
            patient.mkdir()
            _make_dummy_nifti_files(
                patient,
                [
                    "recon_noiseless_act_conc",
                    "target",
                    "segmentation",
                    "segmentation_body",
                ],
            )

            adapter = NiftiAdapter(
                model_input_keys=["recon_noiseless_act_conc", "segmentation"],
                seg_key="segmentation",
                body_mask_key="segmentation_body",
            )

            adapter.load_train(root)

        categorical_keys = mock_build_train_transforms.call_args.kwargs[
            "categorical_keys"
        ]
        assert categorical_keys == {
            "seg",
            "body_mask",
            "segmentation",
            "segmentation_body",
        }

    @patch("spectro_nn.adapters.npz_nifti_adapter.CacheDataset")
    @patch("spectro_nn.adapters.npz_nifti_adapter.build_train_transforms")
    def test_load_train_forwards_zero_outside_body_to_transforms(
        self,
        mock_build_train_transforms: MagicMock,
        mock_cache_dataset: MagicMock,
    ) -> None:
        """The body-masking mode must reach the transform factory."""
        mock_build_train_transforms.return_value = MagicMock()
        mock_cache_dataset.return_value = MagicMock(spec=Dataset)

        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            patient = root / "patient_001"
            patient.mkdir()
            _make_dummy_nifti_files(
                patient,
                ["input", "target", "seg", "body_mask"],
            )

            adapter = NiftiAdapter(normalization_zero_outside_body=True)
            adapter.load_train(root)

        kwargs = mock_build_train_transforms.call_args.kwargs
        assert kwargs["zero_outside_body"] is True


class TestApplyCropConfig:
    """apply_crop_config syncs per-run cropping so HPO trials actually vary it."""

    @staticmethod
    def _cfg(**cropping_kwargs: object):  # noqa: ANN205
        from types import SimpleNamespace

        from spectro_nn.config.experiment import CroppingConfig

        return SimpleNamespace(cropping=CroppingConfig(**cropping_kwargs))

    def test_none_strategy_disables_cropping(self) -> None:
        adapter = NiftiAdapter(
            crop=CropSpec(strategy="aimed_lesion", patch_size=(128, 128, 128))
        )
        adapter.apply_crop_config(
            self._cfg(strategy="none", patch_size=(160, 160, 160))
        )
        assert adapter._crop.strategy == "none"
        assert adapter._crop.enabled is False
        assert adapter._crop.patch_size == (160, 160, 160)

    def test_real_strategy_enables_and_syncs_aimed_params(self) -> None:
        adapter = NiftiAdapter(crop=CropSpec(enabled=False, strategy="none"))
        cfg = self._cfg(
            enabled=True,
            strategy="aimed_lesion",
            patch_size=(96, 96, 96),
            aimed_kidney_fraction=0.33,
        )
        adapter.apply_crop_config(cfg)
        assert adapter._crop.enabled is True
        assert adapter._crop.strategy == "aimed_lesion"
        assert adapter._crop.patch_size == (96, 96, 96)
        assert adapter._crop.aimed_kidney_fraction == 0.33


class TestLateFailures:
    """Where a broken dataset fails in the adapter itself.

    An incomplete patient directory is dropped with a WARNING (still dropped:
    the hard failure with a full report belongs to the start-of-run dataset
    check). A missing key on a later flat archive is not detected by
    ``_build_data_list`` — the dataset check covers that; the lazy
    ``KeyError`` from ``LoadNpzKeysd`` stays as the last line of defence.
    """

    def test_incomplete_patient_directory_is_dropped_with_a_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        complete = tmp_path / "patient_000"
        complete.mkdir()
        _make_dummy_nifti_files(complete, ["input", "target", "seg", "body_mask"])
        incomplete = tmp_path / "patient_001"
        incomplete.mkdir()
        _make_dummy_nifti_files(incomplete, ["input", "target", "seg"])

        with caplog.at_level("WARNING", logger="spectro_nn.adapters.npz_nifti_adapter"):
            data = _build_data_list(tmp_path)
        assert len(data) == 1
        messages = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        assert len(messages) == 1
        assert "patient_001" in messages[0]
        assert "body_mask.nii.gz" in messages[0]

    def test_flat_archive_missing_a_key_on_a_later_patient_is_not_detected(
        self, synthetic_dataset: SyntheticDatasetFactory
    ) -> None:
        ds = synthetic_dataset(
            "flat_npz",
            {"train": 3},
            per_patient={"train/patient_002": {"omit": ("target",)}},
        )
        required = ("recon_act_conc", "rho_map", "target", "seg", "body_mask")
        flat = (
            "recon_act_conc",
            "rho_map",
            "smi_map",
            "segmentation",
            "segmentation_body",
        )
        data = _build_data_list(
            ds.split_path("train"),
            required_file_keys=required,
            required_flat_npz_keys=flat,
        )
        assert len(data) == 3

    def test_missing_key_raises_lazily_from_load_npz_keysd_on_the_third_sample(
        self, synthetic_dataset: SyntheticDatasetFactory
    ) -> None:
        from spectro_nn.core.data.transforms import LoadNpzKeysd

        ds = synthetic_dataset(
            "flat_npz",
            {"train": 3},
            per_patient={"train/patient_002": {"omit": ("target",)}},
        )
        required = ("recon_act_conc", "rho_map", "target", "seg", "body_mask")
        data = _build_data_list(
            ds.split_path("train"),
            required_file_keys=required,
            required_flat_npz_keys=(
                "recon_act_conc",
                "rho_map",
                "smi_map",
                "segmentation",
                "segmentation_body",
            ),
        )
        loader = LoadNpzKeysd(
            keys=required,
            npz_key_map={
                "target": "smi_map",
                "seg": "segmentation",
                "body_mask": "segmentation_body",
            },
        )
        loader(data[0])
        loader(data[1])
        with pytest.raises(KeyError, match="smi_map"):
            loader(data[2])

    def test_partial_and_total_source_key_maps_build_the_same_data_list(
        self, tmp_path: Path
    ) -> None:
        """``.get(key, key)`` makes identity entries for inputs a no-op (§4)."""
        _make_flat_npz_patient(
            tmp_path / "patient001.npz",
            [
                "recon_noiseless_act_conc",
                "segmentation",
                "true_act_conc",
                "segmentation_body",
            ],
        )
        partial = {
            "target": "true_act_conc",
            "seg": "segmentation",
            "body_mask": "segmentation_body",
        }
        total = {
            **partial,
            "recon_noiseless_act_conc": "recon_noiseless_act_conc",
            "segmentation": "segmentation",
        }
        kwargs = {
            "model_input_keys": ["recon_noiseless_act_conc", "segmentation"],
            "required_file_keys": [
                "recon_noiseless_act_conc",
                "segmentation",
                "target",
                "seg",
                "body_mask",
            ],
            "required_flat_npz_keys": [
                "recon_noiseless_act_conc",
                "segmentation",
                "true_act_conc",
                "segmentation_body",
            ],
        }
        assert _build_data_list(tmp_path, source_key_map=partial, **kwargs) == (
            _build_data_list(tmp_path, source_key_map=total, **kwargs)
        )
