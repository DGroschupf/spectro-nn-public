"""Unit tests for the evaluation use-case."""

import json
import math
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from spectro_nn.application.evaluator import Evaluator
from spectro_nn.core.results import EvaluationResult


def _make_dummy_eval_batch() -> dict[str, object]:
    """Return a dummy evaluation batch."""
    return {
        "input": torch.randn(1, 1, 16, 16, 16),
        "target": torch.randn(1, 1, 16, 16, 16),
        "seg": torch.zeros(1, 16, 16, 16, dtype=torch.long),
        "body_mask": torch.ones(1, 16, 16, 16),
    }


class _OnesOutputModel(torch.nn.Module):
    """Simple model test double returning all-ones predictions."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(x)


class TestEvaluator:
    def test_evaluator_initialization(self) -> None:
        """Evaluator should accept data port and store it."""
        data_port = MagicMock()
        evaluator = Evaluator(data_port=data_port)
        assert evaluator._data_port is data_port

    def test_evaluator_returns_evaluation_result(self) -> None:
        """Evaluator.run should return an EvaluationResult."""
        data_port = MagicMock()
        mock_dataset = MagicMock()
        mock_dataset.__iter__ = lambda self: iter([_make_dummy_eval_batch()])
        mock_dataset.__len__ = lambda self: 1
        data_port.load_eval.return_value = mock_dataset

        evaluator = Evaluator(data_port=data_port)

        config = MagicMock()

        config.input_normalization.method = "none"
        config.runtime.device = "cpu"
        config.data.eval_path = Path("/eval")
        config.evaluation.compute_ssim = True
        config.evaluation.compute_dice = True
        config.evaluation.dice_threshold_fraction = 0.4
        config.evaluation.dice_window_dilation = 8
        config.evaluation.compute_vaa = True
        config.evaluation.vaa_tolerance = 0.1

        result = evaluator.run(config, split="test")
        assert isinstance(result, EvaluationResult)
        assert isinstance(result.ssim, float)
        assert isinstance(result.dice, float)
        assert isinstance(result.vaa, float)

    def test_evaluator_calls_load_eval(self) -> None:
        """Evaluator should call data_port.load_eval."""
        data_port = MagicMock()
        mock_dataset = MagicMock()
        mock_dataset.__iter__ = lambda self: iter([])
        mock_dataset.__len__ = lambda self: 0
        data_port.load_eval.return_value = mock_dataset

        evaluator = Evaluator(data_port=data_port)

        config = MagicMock()

        config.input_normalization.method = "none"
        config.runtime.device = "cpu"
        config.data.eval_path = Path("/eval")
        config.evaluation.compute_ssim = False
        config.evaluation.compute_dice = False
        config.evaluation.compute_vaa = False

        evaluator.run(config, split="test")
        data_port.load_eval.assert_called_once_with(Path("/eval"))

    def test_evaluator_with_no_samples(self) -> None:
        """Evaluator should return 0.0 for all metrics when no samples exist."""
        data_port = MagicMock()
        mock_dataset = MagicMock()
        mock_dataset.__iter__ = lambda self: iter([])
        mock_dataset.__len__ = lambda self: 0
        data_port.load_eval.return_value = mock_dataset

        evaluator = Evaluator(data_port=data_port)

        config = MagicMock()

        config.input_normalization.method = "none"
        config.runtime.device = "cpu"
        config.data.eval_path = Path("/eval")
        config.evaluation.compute_ssim = True
        config.evaluation.compute_dice = True
        config.evaluation.dice_threshold_fraction = 0.4
        config.evaluation.dice_window_dilation = 8
        config.evaluation.compute_vaa = True
        config.evaluation.vaa_tolerance = 0.1

        result = evaluator.run(config, split="test")
        assert result.ssim == 0.0
        assert result.dice == 0.0
        assert result.vaa == 0.0
        # With no samples every configured metric aggregates to 0.0.
        for summary in (
            result.output_metrics_mean,
            result.output_metrics_std,
            result.input_metrics_mean,
            result.input_metrics_std,
            result.delta_metrics_mean,
            result.delta_metrics_std,
        ):
            assert summary
            assert all(value == 0.0 for value in summary.values())

    def test_evaluator_reports_input_output_delta_summaries(self) -> None:
        """Evaluator should aggregate mean/std for output, input, and delta metrics."""
        data_port = MagicMock()
        # Non-uniform target/lesion_map so the fraction-matching dice threshold
        # (quantile of the prediction) is meaningful rather than degenerate.
        target = torch.zeros(1, 1, 8, 8, 8)
        target[:, :, :4] = 1.0
        lesion_map = torch.zeros(1, 8, 8, 8, dtype=torch.long)
        lesion_map[:, :4] = 1  # kidney label; matches the hot half of target

        def _batch(input_tensor: torch.Tensor) -> dict[str, object]:
            return {
                "input": input_tensor,
                "target": target,
                "seg": torch.zeros(1, 8, 8, 8, dtype=torch.long),
                "body_mask": torch.ones(1, 8, 8, 8),
                "lesion_map": lesion_map,
            }

        mock_dataset = MagicMock()
        mock_dataset.__iter__ = lambda self: iter(
            [
                _batch(torch.zeros(1, 1, 8, 8, 8)),
                _batch(target.clone()),
            ]
        )
        mock_dataset.__len__ = lambda self: 2
        data_port.load_eval.return_value = mock_dataset

        evaluator = Evaluator(data_port=data_port)

        config = MagicMock()

        config.input_normalization.method = "none"
        config.runtime.device = "cpu"
        config.data.eval_path = Path("/eval")
        config.evaluation.compute_ssim = False
        config.evaluation.compute_dice = True
        config.evaluation.dice_threshold_fraction = 0.4
        config.evaluation.dice_window_dilation = 8
        config.evaluation.compute_vaa = False
        config.evaluation.cnr_dilation_radius = 2
        config.evaluation.inference_overlap = 0.25
        config.evaluation.use_shifted_window_inference = False

        result = evaluator.run(
            config,
            split="test",
            model=_OnesOutputModel(),
            save_inference=False,
        )

        assert result.output_metrics_mean is not None
        assert result.output_metrics_std is not None
        assert result.input_metrics_mean is not None
        assert result.input_metrics_std is not None
        assert result.delta_metrics_mean is not None
        assert result.delta_metrics_std is not None

        # The flat "dice" key must be exactly the lesion-based region.dice
        # value (compute_dice_map), not a separately computed proxy.
        assert result.organ_metrics_mean is not None
        assert result.dice == result.output_metrics_mean["dice"]
        assert result.output_metrics_mean["dice"] == pytest.approx(
            result.organ_metrics_mean["region"]["dice"]
        )
        assert result.input_metrics_mean is not None
        assert result.input_organ_metrics_mean is not None
        assert result.input_metrics_mean["dice"] == pytest.approx(
            result.input_organ_metrics_mean["region"]["dice"]
        )
        assert 0.0 <= result.output_metrics_mean["dice"] <= 1.0
        assert 0.0 <= result.input_metrics_mean["dice"] <= 1.0
        assert "dice" in result.delta_metrics_mean

    def test_evaluator_respects_metric_toggles(self) -> None:
        """Evaluator should only compute metrics that are enabled."""
        data_port = MagicMock()
        volume = torch.ones(1, 1, 16, 16, 16)
        mock_dataset = MagicMock()
        mock_dataset.__iter__ = lambda self: iter(
            [
                {
                    "input": volume,
                    "target": volume.clone(),
                    "seg": torch.zeros(1, 16, 16, 16, dtype=torch.long),
                    "body_mask": torch.ones(1, 16, 16, 16),
                }
            ]
        )
        mock_dataset.__len__ = lambda self: 1
        data_port.load_eval.return_value = mock_dataset

        evaluator = Evaluator(data_port=data_port)

        config = MagicMock()

        config.input_normalization.method = "none"
        config.runtime.device = "cpu"
        config.data.eval_path = Path("/eval")
        config.evaluation.compute_ssim = True
        config.evaluation.compute_dice = False
        config.evaluation.compute_vaa = False

        result = evaluator.run(config, split="test")
        # Only SSIM should be non-zero
        assert result.ssim > 0.0
        assert result.dice == 0.0
        assert result.vaa == 0.0

    def test_smi_metrics_registered_only_with_smi_map_passthrough(self) -> None:
        """SMI metrics need smi_map passed through; otherwise they must not exist.

        Registering them without the volume would record a default per sample
        and publish a confident 0.0 for a metric that never ran.
        """
        evaluator = Evaluator(data_port=MagicMock())

        config = MagicMock()

        config.input_normalization.method = "none"
        config.evaluation.compute_ssim = False
        config.evaluation.compute_dice = False
        config.evaluation.compute_vaa = True
        config.data.passthrough_keys = []

        assert evaluator._enabled_metric_names(config) == ("vaa",)

        config.data.passthrough_keys = ["smi_map"]
        assert evaluator._enabled_metric_names(config) == (
            "vaa",
            "rc_smi",
            "rc_smi_body",
            "gaussblurred_gradient_smi",
        )

    @pytest.mark.parametrize(
        ("target", "expected"),
        [("smi_map", "target already is"), ("act_conc", "Add it to evaluate")],
    )
    def test_skipped_smi_metrics_log_says_why(
        self, target: str, expected: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        """With smi_map as the target the skip is redundant, not a missing volume."""
        evaluator = Evaluator(data_port=MagicMock())
        config = MagicMock()
        config.evaluation.compute_ssim = False
        config.evaluation.compute_vaa = True
        config.data.passthrough_keys = []
        config.data.volumes.target = target

        with caplog.at_level("INFO", logger="spectro_nn.application.evaluator_metrics"):
            assert evaluator._enabled_metric_names(config) == ("vaa",)
        assert any(expected in r.getMessage() for r in caplog.records)

    def test_evaluator_fails_when_enabled_metric_produces_no_value(self) -> None:
        """A metric enabled but never computed must raise, not average to 0.0."""
        batch = _make_dummy_eval_batch()  # no smi_map volume

        data_port = MagicMock()
        mock_dataset = MagicMock()
        mock_dataset.__iter__ = lambda self: iter([batch])
        mock_dataset.__len__ = lambda self: 1
        data_port.load_eval.return_value = mock_dataset

        evaluator = Evaluator(data_port=data_port)

        config = MagicMock()

        config.input_normalization.method = "none"
        config.runtime.device = "cpu"
        config.data.eval_path = Path("/eval")
        config.data.passthrough_keys = ["smi_map"]
        config.evaluation.compute_ssim = False
        config.evaluation.compute_dice = False
        config.evaluation.compute_vaa = False

        with pytest.raises(RuntimeError, match="rc_smi"):
            evaluator.run(config, split="test", save_inference=False)

    def test_evaluator_routes_to_load_validation_for_val_split(self) -> None:
        """Evaluator with split='val' should call load_validation with val_path."""
        data_port = MagicMock()
        mock_dataset = MagicMock()
        mock_dataset.__iter__ = lambda self: iter([])
        mock_dataset.__len__ = lambda self: 0
        data_port.load_validation.return_value = mock_dataset

        evaluator = Evaluator(data_port=data_port)

        config = MagicMock()

        config.input_normalization.method = "none"
        config.runtime.device = "cpu"
        config.data.val_path = Path("/val")
        config.evaluation.compute_ssim = False
        config.evaluation.compute_dice = False
        config.evaluation.compute_vaa = False

        evaluator.run(config, split="val")

        data_port.load_validation.assert_called_once_with(Path("/val"))
        data_port.load_eval.assert_not_called()

    def test_evaluator_routes_to_load_eval_for_test_split(self) -> None:
        """Evaluator with split='test' should call load_eval with eval_path."""
        data_port = MagicMock()
        mock_dataset = MagicMock()
        mock_dataset.__iter__ = lambda self: iter([])
        mock_dataset.__len__ = lambda self: 0
        data_port.load_eval.return_value = mock_dataset

        evaluator = Evaluator(data_port=data_port)

        config = MagicMock()

        config.input_normalization.method = "none"
        config.runtime.device = "cpu"
        config.data.eval_path = Path("/eval")
        config.evaluation.compute_ssim = False
        config.evaluation.compute_dice = False
        config.evaluation.compute_vaa = False

        evaluator.run(config, split="test")

        data_port.load_eval.assert_called_once_with(Path("/eval"))
        data_port.load_validation.assert_not_called()

    def test_evaluator_writes_metrics_json_with_inference_exports(
        self,
        tmp_path: Path,
    ) -> None:
        """Evaluator should persist aggregated metrics next to exported NPZs."""
        patient_dir = tmp_path / "eval" / "patient_001"
        patient_dir.mkdir(parents=True)
        input_npz = patient_dir / "recon_noisy_act_conc.npz"
        np.savez_compressed(input_npz, recon_noisy_act_conc=np.ones((2, 2, 2)))

        batch = _make_dummy_eval_batch()
        batch["recon_noisy_act_conc_meta_dict"] = {"filename_or_obj": str(input_npz)}

        data_port = MagicMock()
        mock_dataset = MagicMock()
        mock_dataset.__iter__ = lambda self: iter([batch])
        mock_dataset.__len__ = lambda self: 1
        data_port.load_eval.return_value = mock_dataset

        evaluator = Evaluator(data_port=data_port)

        config = MagicMock()

        config.input_normalization.method = "none"
        config.runtime.device = "cpu"
        config.data.eval_path = tmp_path / "eval"
        config.data.output_dir = tmp_path / "outputs"
        config.data.model_input_keys = ["recon_noisy_act_conc"]
        config.evaluation.compute_ssim = False
        config.evaluation.compute_dice = False
        config.evaluation.compute_vaa = False

        result = evaluator.run(config, split="test", save_inference=True)

        assert result.metrics_json_path is not None
        metrics_path = Path(result.metrics_json_path)
        assert metrics_path.exists()
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        assert payload["split"] == "test"
        assert "ssim" in payload
        assert "output_metrics_mean" in payload
        assert "output_metrics_std" in payload
        assert "input_metrics_mean" in payload
        assert "input_metrics_std" in payload
        assert "delta_metrics_mean" in payload
        assert "delta_metrics_std" in payload


class TestOrganMetricAggregation:
    """Cohort aggregation of ratio-to-1 metrics."""

    @staticmethod
    def _aggregate(values: list[float]) -> dict[str, float]:
        evaluator = Evaluator(data_port=MagicMock())
        means, _stds = evaluator._aggregate_organ_metrics(
            {"kidney": {"rc_lesionmap": values}}
        )
        assert means is not None
        return means["kidney"]

    def test_absdev_does_not_let_patients_cancel(self) -> None:
        """An overshooting patient must not offset an undershooting one.

        The cohort mean of RC 0.5 and RC 1.5 is exactly 1.0, so |1 - mean|
        reports a *perfect* recovery for a model that is 50% wrong on both
        patients. The per-patient deviation reports 0.5, which is what a
        quantitative-accuracy claim needs.
        """
        aggregated = self._aggregate([0.5, 1.5])
        assert aggregated["rc_lesionmap"] == pytest.approx(1.0)
        assert aggregated["rc_lesionmap_absdev"] == pytest.approx(0.5)

    def test_absdev_matches_the_mean_when_deviation_is_one_sided(self) -> None:
        """With no cancellation the two aggregates agree."""
        aggregated = self._aggregate([0.8, 0.6])
        assert aggregated["rc_lesionmap"] == pytest.approx(0.7)
        assert aggregated["rc_lesionmap_absdev"] == pytest.approx(0.3)

    def test_absdev_skips_nan_patients(self) -> None:
        """A missing VOI drops out of both aggregates rather than scoring."""
        aggregated = self._aggregate([float("nan"), 0.5])
        assert aggregated["rc_lesionmap_absdev"] == pytest.approx(0.5)

    def test_non_ratio_metrics_get_no_absdev(self) -> None:
        """NMAE's ideal is 0, not 1 — a deviation-from-1 there is meaningless."""
        evaluator = Evaluator(data_port=MagicMock())
        means, _stds = evaluator._aggregate_organ_metrics({"body": {"nmae": [0.2]}})
        assert means is not None
        assert "nmae_absdev" not in means["body"]


class TestObjectiveTerms:
    """The evaluator scores the objective with the trainer's own function.

    ``objective_terms`` is what the optimizer scores a trial on; it comes from
    ``core.metrics.objective`` exactly as the per-epoch selection metric does,
    which is what makes the final score the axis the checkpoint was chosen on.
    """

    @staticmethod
    def _run() -> "EvaluationResult":
        # Background tissue at 0.2 so overshoot outside the organs is defined
        # (a zero target there would make the term absent, not zero).
        target = torch.full((1, 1, 8, 8, 8), 0.2)
        target[:, :, :4] = 1.0
        target[:, :, 6:8, :2, :2] = 2.0  # one 16-voxel lesion
        lesion_map = torch.zeros(1, 8, 8, 8, dtype=torch.long)
        lesion_map[:, :4] = 1
        lesion_map[:, 6:8, :2, :2] = 3

        def _batch(input_tensor: torch.Tensor) -> dict[str, object]:
            return {
                "input": input_tensor,
                "target": target,
                "seg": torch.zeros(1, 8, 8, 8, dtype=torch.long),
                "body_mask": torch.ones(1, 8, 8, 8),
                "lesion_map": lesion_map,
            }

        data_port = MagicMock()
        mock_dataset = MagicMock()
        mock_dataset.__iter__ = lambda self: iter(
            [_batch(target * 0.5), _batch(target.clone())]
        )
        mock_dataset.__len__ = lambda self: 2
        data_port.load_eval.return_value = mock_dataset

        from spectro_nn.config.experiment import ObjectiveWeightsConfig

        config = MagicMock()
        config.input_normalization.method = "none"
        config.runtime.device = "cpu"
        config.data.eval_path = Path("/eval")
        config.evaluation.compute_ssim = False
        config.evaluation.compute_dice = True
        config.evaluation.dice_threshold_fraction = 0.4
        config.evaluation.dice_window_dilation = 8
        config.evaluation.compute_vaa = False
        config.evaluation.cnr_dilation_radius = 2
        config.evaluation.inference_overlap = 0.25
        config.evaluation.use_shifted_window_inference = False
        config.evaluation.renormalize_to_input_counts = False
        config.optimization.objective_weights = ObjectiveWeightsConfig(
            lesion_each_rc=1.5, lesion_min_voxels=1
        )
        return Evaluator(data_port=data_port).run(
            config, split="test", model=_OnesOutputModel(), save_inference=False
        )

    def test_result_carries_cohort_objective_terms(self) -> None:
        result = self._run()

        assert result.objective_terms is not None
        assert result.input_objective_terms is not None
        # The model predicts 1.0 everywhere: kidney RC 1, lesion RC 0.5.
        assert result.objective_terms["kidney_rc"] == pytest.approx(0.0, abs=1e-6)
        assert result.objective_terms["lesion_rc"] == pytest.approx(0.5, abs=1e-6)
        assert result.objective_terms["lesion_each_rc"] == pytest.approx(0.5, abs=1e-6)
        assert result.objective_terms["lesion_each_n"] == 2
        # The input is the target scaled by 0.5 and by 1.0: deviations 0.5, 0.
        assert result.input_objective_terms["kidney_rc"] == pytest.approx(0.25)

    def test_organ_blocks_expose_the_new_terms(self) -> None:
        result = self._run()

        assert result.organ_metrics_mean is not None
        # Ones everywhere over a 0.2 background: overshoot 0.8 / 0.2 = 4.0.
        assert result.organ_metrics_mean["other"]["overshoot"] == pytest.approx(
            4.0, abs=1e-4
        )
        assert result.input_organ_metrics_mean is not None
        assert result.input_organ_metrics_mean["other"]["overshoot"] == pytest.approx(
            0.0, abs=1e-6
        )
        lesion_each = result.organ_metrics_mean["lesion_each"]
        # The cohort ratio of sums, not a mean of the per-patient numerators.
        assert lesion_each["rc_absdev"] == pytest.approx(
            result.objective_terms["lesion_each_rc"]
        )
        assert lesion_each["n"] == 2
        assert result.input_organ_metrics_mean is not None
        assert "rc_absdev" in result.input_organ_metrics_mean["lesion_each"]
        assert result.delta_organ_metrics_mean is not None
        assert "rc_absdev" in result.delta_organ_metrics_mean["lesion_each"]

    def test_per_sample_blocks_carry_the_per_patient_sums(self) -> None:
        """What the catalog needs to re-score a cohort without the volumes."""
        from spectro_nn.application import evaluator as evaluator_module

        recorded: list[dict[str, object]] = []
        original = evaluator_module.Evaluator._record_organ_metric_values

        def spy(
            self: object, state: object, organ_metrics: dict, *args: object
        ) -> None:
            recorded.append(dict(organ_metrics))
            original(self, state, organ_metrics, *args)  # type: ignore[arg-type]

        with patch.object(
            evaluator_module.Evaluator, "_record_organ_metric_values", spy
        ):
            self._run()

        assert len(recorded) == 2
        block = recorded[0]["lesion_each"]
        assert set(block) >= {"rc_absdev_wsum", "weight_sum", "n", "n_degenerate"}
        assert block["n"] == 1
        assert "overshoot" in recorded[0]["other"]


class TestGlobalMetrics:
    """The ``global`` group holds the whole-volume (unmasked) metrics."""

    @staticmethod
    def _organ_metrics() -> dict[str, dict[str, float]]:
        torch.manual_seed(0)
        target = torch.zeros(1, 1, 8, 8, 8)
        target[..., 2:6, 2:6, 2:6] = 1.0
        body_mask = torch.zeros(1, 8, 8, 8)
        body_mask[..., 2:6, 2:6, 2:6] = 1.0
        pred = target + 0.05  # uniform bias, inside the body and outside it

        config = MagicMock()
        config.evaluation.compute_dice = False
        return Evaluator._compute_organ_metrics(
            MagicMock(),
            pred,
            target,
            seg=torch.zeros(1, 8, 8, 8, dtype=torch.long),
            body_mask=body_mask,
            config=config,
        )

    def test_global_nmae_is_emitted_beside_global_rc(self) -> None:
        """``objective_weights.global_nmae`` charges a metric nothing produced.

        The optimizer read it as ``output_metrics_mean["nmae"]``, a name
        Evaluator._enabled_metric_names can never return (it yields only
        ssim / ssim_body / vaa and the SMI set), so the lookup was NaN,
        _nonneg turned that into 0.0, and the ``global_nmae: 0.01`` in nine
        shipped search configs contributed exactly nothing to any trial.
        """
        metrics = self._organ_metrics()

        assert "nmae" in metrics["global"]
        assert "rc" in metrics["global"]

    def test_global_nmae_charges_error_the_body_mask_hides(self) -> None:
        """Otherwise it would duplicate ``body.nmae`` and buy nothing.

        The whole point of the unmasked term is out-of-body error: the same
        uniform bias costs 0.05 inside the body, where the target is hot, and
        0.40 over the whole volume, where most of the target is zero.
        """
        metrics = self._organ_metrics()

        assert metrics["body"]["nmae"] == pytest.approx(0.05, abs=1e-5)
        assert metrics["global"]["nmae"] == pytest.approx(0.40, abs=1e-5)


class TestBackgroundCov:
    """``background.cov``: noise of the image over the uniform tissue."""

    @staticmethod
    def _organ_metrics(
        noise: float, lesion_map: torch.Tensor | None
    ) -> dict[str, dict[str, float]]:
        generator = torch.Generator().manual_seed(0)
        body_mask = torch.zeros(1, 32, 32, 32)
        body_mask[..., 2:30, 2:30, 2:30] = 1.0
        target = 10.0 * body_mask.unsqueeze(1)
        target[..., 14:18, 14:18, 14:18] = 400.0
        pred = target * (1.0 + noise * torch.randn(target.shape, generator=generator))

        config = MagicMock()
        config.evaluation.compute_dice = False
        return Evaluator._compute_organ_metrics(
            MagicMock(),
            pred,
            target,
            seg=torch.zeros(1, 32, 32, 32, dtype=torch.long),
            body_mask=body_mask,
            config=config,
            lesion_map=lesion_map,
        )

    @staticmethod
    def _lesion_map() -> torch.Tensor:
        lesion_map = torch.zeros(1, 32, 32, 32)
        lesion_map[..., 14:18, 14:18, 14:18] = 3.0
        return lesion_map

    def test_reads_the_relative_noise_of_the_background(self) -> None:
        metrics = self._organ_metrics(0.2, self._lesion_map())

        assert metrics["background"]["cov"] == pytest.approx(0.2, rel=0.05)

    def test_hot_lesion_does_not_enter_the_region(self) -> None:
        """A noise-free image reads 0 although it holds a lesion 40x the background."""
        metrics = self._organ_metrics(0.0, self._lesion_map())

        assert metrics["background"]["cov"] == pytest.approx(0.0, abs=1e-9)

    def test_is_nan_without_the_lesion_map(self) -> None:
        """Without the labels the uniform region is unknown — not measured."""
        metrics = self._organ_metrics(0.2, None)

        assert math.isnan(metrics["background"]["cov"])
