"""Physical-space scaling of the Evaluator: denormalization, count renormalization."""

from pathlib import Path

import torch

from spectro_nn.application.evaluator_metrics import EvaluationBatch
from spectro_nn.config.experiment import ExperimentConfig
from spectro_nn.core.data.transforms import TARGET_KEY, UNMASKED_SUFFIX
from spectro_nn.ports.data_port import DataPort


class ScalingMixin:
    """Map normalized tensors back to physical units before metrics are computed."""

    _data_port: DataPort

    def _port_scale(self, key: str) -> float | None:
        """Resolve a denorm scale from the data port (its own artifact path)."""
        resolver = getattr(self._data_port, "normalization_scale", None)
        if resolver is None:
            return None
        try:
            scale = resolver(key)
        except Exception:  # noqa: BLE001
            return None
        # Reject non-numeric results (e.g. MagicMock from test doubles).
        if isinstance(scale, bool) or not isinstance(scale, (int, float)):
            return None
        return float(scale)

    def _stats_file_scale(self, config: ExperimentConfig, key: str) -> float | None:
        """Read one ``global_percentile`` scale from ``normalization_stats.yaml``.

        Returns None when the method is not global_percentile, the stats file is
        missing or unreadable, or it carries no entry for ``key``.
        """
        norm = getattr(config, "input_normalization", None)
        if norm is None or getattr(norm, "method", None) != "global_percentile":
            return None
        stats_path = Path(config.data.output_dir) / norm.stats_filename
        if not stats_path.exists():
            return None
        try:
            import yaml

            payload = yaml.safe_load(stats_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return None
        stats = payload.get("stats") if isinstance(payload, dict) else None
        if not isinstance(stats, dict):
            return None
        scale = stats.get(key)
        return float(scale) if scale is not None else None

    def _target_denorm_scale(self, config: ExperimentConfig) -> float | None:
        """Resolve the global-percentile target scale.

        Prefers the data port (which knows the real artifact path) so the
        in-training deep-val evaluator works even when ``config.data.output_dir``
        points at a per-trial dir that lacks the stats file. Falls back to the
        config-relative ``normalization_stats.yaml`` for external callers.

        Returns None when method is not global_percentile or stats are missing.
        """
        port_scale = self._port_scale(TARGET_KEY)
        if port_scale is not None:
            return port_scale
        return self._stats_file_scale(config, TARGET_KEY)

    def _input_denorm_scale(self, config: ExperimentConfig) -> float | None:
        """Read global-percentile input scale from normalization_stats.yaml.

        Returns None when method is not global_percentile or stats are missing.
        """
        primary_key = (
            config.data.model_input_keys[0] if config.data.model_input_keys else "input"
        )
        port_scale = self._port_scale(primary_key)
        if port_scale is not None:
            return port_scale
        return self._stats_file_scale(config, primary_key)

    def _denormalize_to_physical(
        self,
        config: ExperimentConfig,
        batch: EvaluationBatch,
        pred_dev: torch.Tensor,
        target_dev: torch.Tensor,
        model_input: torch.Tensor,
        device: torch.device,
        primary_key: str,
        target_scale: float | None,
        input_scale: float | None,
        sample_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Denormalize prediction/target/input to physical space for metrics.

        Loss computation intentionally stays in normalized space. The method is
        taken from config, not inferred from ``target_scale is not None``: under
        global_percentile the input and target each carry their OWN per-key
        percentile, so substituting one scale for the other (or silently
        skipping denorm) corrupts the RC ratio. Only dataset-level scales
        exist — a per-sample statistic of the *target* must never enter here,
        since that would hand ground-truth information to the prediction.
        """
        norm_method = getattr(
            getattr(config, "input_normalization", None), "method", None
        )
        # Use only the first input channel for baseline comparison; multi-channel
        # inputs (e.g. recon + seg) have a different shape than the single-channel
        # target and would cause metric computation to fail.
        #
        # Prefer the pre-masking copy the eval pipeline retains when
        # ``zero_outside_body`` is on. Scoring the MASKED input as the baseline
        # compared it against a target that is never masked: background leakage
        # became a mean over an all-zero region, i.e. exactly 0 by
        # construction, so `delta = output_leak - 0` reported the model as
        # strictly worse than doing nothing on a headline metric regardless of
        # how it performed, and the input's global RC was depressed purely by
        # the blanking (0.656 -> 0.193 on one archive).
        unmasked = batch.get(f"{primary_key}{UNMASKED_SUFFIX}")
        if isinstance(unmasked, torch.Tensor):
            primary_input = unmasked.to(device)
            if primary_input.dim() == model_input.dim():
                primary_input = primary_input[:, :1]
        else:
            primary_input = model_input[:, :1].to(device)

        if norm_method == "global_percentile":
            return self._denormalize_global_percentile(
                config,
                pred_dev,
                target_dev,
                primary_input,
                primary_key,
                target_scale,
                input_scale,
            )

        if norm_method in ("none", None):
            # Nothing was normalised: every tensor is already physical.
            return pred_dev, target_dev, primary_input
        msg = f"Unsupported input_normalization.method for evaluation: {norm_method!r}"
        raise ValueError(msg)

    def _denormalize_global_percentile(
        self,
        config: ExperimentConfig,
        pred_dev: torch.Tensor,
        target_dev: torch.Tensor,
        primary_input: torch.Tensor,
        primary_key: str,
        target_scale: float | None,
        input_scale: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Denormalize under global_percentile using per-key percentile scales."""
        # A missing scale means the stats file does not match this dataset —
        # denormalized RC/NMAE would be silently wrong, so fail loudly instead.
        if target_scale is None or input_scale is None:
            stats_file = getattr(
                getattr(config, "input_normalization", None),
                "stats_filename",
                "normalization_stats.yaml",
            )
            msg = (
                "global_percentile normalization is configured but "
                f"required scales are missing (target={target_scale}, "
                f"{primary_key}={input_scale}) in "
                f"{config.data.output_dir}/{stats_file}. "
                "Physical-space metrics would be invalid; regenerate the "
                "normalization stats for this dataset."
            )
            raise ValueError(msg)
        pred_phys = pred_dev * target_scale
        target_phys = target_dev * target_scale
        # Input is denormalized with its OWN scale only — never a fallback
        # to target_scale.
        input_phys = primary_input * input_scale
        return pred_phys, target_phys, input_phys

    def _maybe_renormalize_counts(
        self,
        config: ExperimentConfig,
        pred_phys: torch.Tensor,
        input_phys: torch.Tensor,
        body_mask_dev: torch.Tensor,
        prediction_cpu: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rescale the prediction so its summed activity matches the input's.

        The factor is dimensionless, so it is also applied to the (normalized)
        prediction copy used for NPZ export — saved and scored predictions stay
        consistent. A no-op unless ``renormalize_to_input_counts`` is enabled.
        """
        if config.evaluation.renormalize_to_input_counts is not True:
            return pred_phys, prediction_cpu

        from spectro_nn.core.renorm import (
            count_rescale_multiplier,
        )

        ev = config.evaluation
        multiplier = count_rescale_multiplier(
            pred_phys.detach().cpu().numpy(),
            input_phys.detach().cpu().numpy(),
            body_mask_dev.detach().cpu().numpy(),
            scope=ev.renorm_count_scope,
            apply_in_scope=ev.renorm_apply_in_scope,
            feather_voxels=ev.renorm_feather_voxels,
            zero_outside=ev.renorm_zero_outside,
            factor_bounds=ev.renorm_factor_bounds,
            body_mask_key=config.data.body_mask_key,
        )
        # multiplier is a squeezed (D,H,W) map; reshape to each tensor's
        # shape (B=C=1) so metrics and the saved NPZ get the identical scale.
        mult_t = torch.from_numpy(multiplier)
        pred_phys = pred_phys * mult_t.to(pred_phys.device).reshape(pred_phys.shape)
        prediction_cpu = prediction_cpu * mult_t.reshape(prediction_cpu.shape)
        return pred_phys, prediction_cpu
