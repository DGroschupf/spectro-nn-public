"""Evaluation use-case orchestration with metric computation and reporting."""

import gc
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Literal, cast

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset

from spectro_nn.application.evaluator_aggregation import (
    AggregationMixin,
    _EvaluationRunState,
)
from spectro_nn.application.evaluator_metrics import (
    _SMI_METRIC_NAMES,
    _VAA5_TOLERANCE,
    SMI_MAP_KEY,
    EvaluationBatch,
    MetricsMixin,
)
from spectro_nn.application.evaluator_scaling import ScalingMixin
from spectro_nn.application.inference import (
    INFERENCE_PREPROCESSING_VERSION,
    PREPROCESSING_VERSION_KEY,
)
from spectro_nn.config.experiment import ExperimentConfig
from spectro_nn.core.losses.composite import CompositeLoss
from spectro_nn.core.metrics.objective import (
    DEGENERATE_PENALTY_KEY,
    LESION_MIN_VOLUME_KEY,
    LESION_MIN_VOXELS_KEY,
    LESION_SIZE_EXPONENT_KEY,
    compute_objective_terms,
    lesion_each_case_sums,
    weights_mapping,
)
from spectro_nn.core.networks.inference import predict_volume
from spectro_nn.core.results import EvaluationResult
from spectro_nn.core.volume_roles import patient_id_from_path
from spectro_nn.ports.data_port import DataPort

logger = logging.getLogger(__name__)


def _iter_evaluation_batches(
    eval_dataset: object,
) -> Iterable[EvaluationBatch]:
    """Return an evaluation batch iterator for real datasets and test doubles.

    Real map-style datasets are wrapped in a ``DataLoader`` so batching semantics
    stay consistent. Iterable datasets and lightweight test doubles are iterated
    directly, which avoids PyTorch's collation logic from trying to index mocks.
    """
    if isinstance(eval_dataset, IterableDataset):
        return eval_dataset

    if isinstance(eval_dataset, Dataset):
        return DataLoader(
            eval_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
        )

    return cast(Iterable[EvaluationBatch], eval_dataset)


class Evaluator(MetricsMixin, AggregationMixin, ScalingMixin):
    """Evaluation use-case: run a checkpoint over a split and score it.

    VAA, body NMAE and organ RC are always computed; with a lesion map in the
    batch the kidney/lesion region metrics (CNR, RC, NMAE, false hotspot, Dice
    per region) and per-lesion blocks are added. ``docs/evaluation_metrics.md``
    defines every metric.
    """

    def __init__(self, data_port: DataPort) -> None:
        """Initialise the evaluator.

        Args:
            data_port: Source of evaluation datasets.
        """
        self._data_port = data_port

    @staticmethod
    def _npz_path_from_filename_obj(filename_obj: object) -> Path | None:
        if isinstance(filename_obj, (list, tuple)) and filename_obj:
            filename_obj = filename_obj[0]
        if isinstance(filename_obj, (str, bytes)):
            filename_obj = str(filename_obj)
        if isinstance(filename_obj, str) and filename_obj.endswith(".npz"):
            return Path(filename_obj)
        return None

    @staticmethod
    def _path_from_dict_meta(
        batch: EvaluationBatch, keys: tuple[str | None, ...]
    ) -> Path | None:
        for meta_key in keys:
            if meta_key is None:
                continue
            meta = batch.get(meta_key)
            if not isinstance(meta, dict):
                continue
            path = Evaluator._npz_path_from_filename_obj(meta.get("filename_or_obj"))
            if path is not None:
                return path
        return None

    @staticmethod
    def _path_from_tensor_meta(
        batch: EvaluationBatch, keys: tuple[str | None, ...]
    ) -> Path | None:
        for tensor_key in keys:
            if tensor_key is None:
                continue
            tensor = batch.get(tensor_key)
            if tensor is None:
                continue
            meta = getattr(tensor, "meta", None)
            if not isinstance(meta, dict):
                continue
            path = Evaluator._npz_path_from_filename_obj(meta.get("filename_or_obj"))
            if path is not None:
                return path
        return None

    def _extract_input_path(
        self,
        batch: EvaluationBatch,
        config: ExperimentConfig,
    ) -> Path | None:
        preferred_meta = (
            f"{config.data.model_input_keys[0]}_meta_dict"
            if config.data.model_input_keys
            else None
        )
        path = self._path_from_dict_meta(
            batch, (preferred_meta, "input_meta_dict", "target_meta_dict")
        )
        if path is not None:
            return path

        preferred_tensor = (
            config.data.model_input_keys[0] if config.data.model_input_keys else None
        )
        return self._path_from_tensor_meta(batch, (preferred_tensor, "input", "target"))

    def _require_tensor(self, batch: EvaluationBatch, key: str) -> torch.Tensor:
        """Read a required tensor from batch and fail loudly on invalid data."""
        value = batch.get(key)
        if not isinstance(value, torch.Tensor):
            msg = f"evaluation batch key '{key}' must contain a torch.Tensor"
            raise TypeError(msg)
        return value

    def _load_eval_batches(
        self,
        config: ExperimentConfig,
        split: Literal["val", "test"],
    ) -> Iterable[EvaluationBatch]:
        """Load the requested dataset split and expose it as evaluation batches."""
        eval_dataset: Dataset
        if split == "val":
            if config.data.val_path is None:
                msg = "data.val_path is not configured; cannot evaluate the val split"
                raise ValueError(msg)
            eval_dataset = self._data_port.load_validation(config.data.val_path)
        else:
            if config.data.eval_path is None:
                msg = "data.eval_path is not configured; cannot evaluate the test split"
                raise ValueError(msg)
            eval_dataset = self._data_port.load_eval(config.data.eval_path)
        return _iter_evaluation_batches(eval_dataset)

    def _initialize_run_state(
        self,
        config: ExperimentConfig,
        split: Literal["val", "test"],
        metric_names: tuple[str, ...],
        save_inference: bool,
    ) -> _EvaluationRunState:
        """Create mutable accumulator state for a single evaluation run."""
        # The metrics directory exists for every evaluation. It used to be
        # created only under save_inference, so the post-training VAL pass
        # (which deliberately exports no volumes) wrote no metrics.json at all
        # — the split whose numbers you actually compare runs on left nothing
        # on disk, while the held-out test split did.
        metrics_root = config.data.output_dir / "checkpoints" / "evaluation" / split
        metrics_root.mkdir(parents=True, exist_ok=True)
        split_root = config.data.val_path if split == "val" else config.data.eval_path
        inference_root = metrics_root if save_inference else None
        inference_output_dir = str(inference_root) if save_inference else None

        _organ_keys = ["body", "kidney", "bone", "lesion", "combined", "region"]
        organ_metric_values: dict[str, dict[str, list[float]]] = {
            k: {} for k in _organ_keys
        }
        input_organ_metric_values: dict[str, dict[str, list[float]]] = {
            k: {} for k in _organ_keys
        }

        return _EvaluationRunState(
            metrics_root=metrics_root,
            split_root=Path(split_root) if split_root is not None else None,
            output_metric_values={metric_name: [] for metric_name in metric_names},
            input_metric_values={metric_name: [] for metric_name in metric_names},
            delta_metric_values={metric_name: [] for metric_name in metric_names},
            loss_sums={},
            organ_metric_values=organ_metric_values,
            input_organ_metric_values=input_organ_metric_values,
            per_sample_organ_metrics=[],
            inference_root=inference_root,
            inference_output_dir=inference_output_dir,
            objective_params=weights_mapping(config.optimization.objective_weights),
        )

    def _prepare_model(
        self,
        model: torch.nn.Module | None,
        device: torch.device,
    ) -> torch.nn.Module | None:
        """Move an optional model to the evaluation device and switch to eval mode."""
        if model is None:
            return None

        model_to_eval = model.to(device)
        model_to_eval.eval()
        return model_to_eval

    def _resolve_inference_roi_size(
        self,
        config: ExperimentConfig,
    ) -> tuple[int, int, int]:
        """Resolve 3D ROI used for sliding-window prediction."""
        cropping = getattr(config, "cropping", None)
        if (
            cropping is not None
            and bool(getattr(cropping, "enabled", False))
            and getattr(cropping, "strategy", "none") != "none"
        ):
            patch_size = getattr(cropping, "patch_size", None)
            if isinstance(patch_size, tuple) and len(patch_size) == 3:
                return patch_size

        edge = int(config.training.patch_size)
        return (edge, edge, edge)

    def _predict_batch(
        self,
        model: torch.nn.Module | None,
        model_input: torch.Tensor,
        config: ExperimentConfig,
        body_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict one batch, preferring seam-free full-volume inference.

        Falls back to sliding-window inference automatically when the
        full-volume forward pass exhausts GPU memory. The prediction is zero
        outside ``body_mask``; without a model the input passes through as is.
        """
        if model is None:
            return model_input

        full_volume = bool(getattr(config.evaluation, "full_volume_inference", True))
        overlap = float(getattr(config.evaluation, "inference_overlap", 0.25))
        shifted_enabled = bool(
            getattr(config.evaluation, "use_shifted_window_inference", True)
        )
        cpu_stage_base_prediction = bool(
            getattr(
                config.evaluation,
                "cpu_stage_base_prediction_for_shifted_inference",
                False,
            )
        )

        return predict_volume(
            model=model,
            model_input=model_input,
            roi_size=self._resolve_inference_roi_size(config),
            overlap=overlap,
            shifted_enabled=shifted_enabled,
            full_volume=full_volume,
            cpu_stage_base_prediction=cpu_stage_base_prediction,
            body_mask=body_mask,
        )

    def _accumulate_loss_breakdown(
        self,
        state: _EvaluationRunState,
        breakdown: dict[str, float],
    ) -> None:
        """Add one batch of loss breakdown values to the run state."""
        state.loss_count += 1
        for name, value in breakdown.items():
            state.loss_sums[name] = state.loss_sums.get(name, 0.0) + float(value)

    def _record_metric_values(
        self,
        state: _EvaluationRunState,
        metric_names: tuple[str, ...],
        output_metrics: dict[str, float],
        input_metrics: dict[str, float],
        sample_idx: int = 0,
    ) -> None:
        """Record output, input, and delta metric values for one sample.

        A registered metric that produced no value is a config/data mismatch,
        not a result: silently substituting a default would publish a confident
        0.0 mean for a metric that never ran. Fail on the first sample instead.
        """
        missing = sorted(
            name
            for name in metric_names
            if name not in output_metrics or name not in input_metrics
        )
        if missing:
            hint = (
                f" Metrics {_SMI_METRIC_NAMES} require {SMI_MAP_KEY!r} in "
                "data.passthrough_keys."
                if any(name in _SMI_METRIC_NAMES for name in missing)
                else ""
            )
            msg = (
                f"sample {sample_idx}: metrics {missing} are enabled for this "
                "run but produced no value; their inputs are missing from the "
                f"evaluation batch.{hint}"
            )
            raise RuntimeError(msg)

        for metric_name in metric_names:
            output_value = output_metrics[metric_name]
            input_value = input_metrics[metric_name]
            state.output_metric_values[metric_name].append(output_value)
            state.input_metric_values[metric_name].append(input_value)
            state.delta_metric_values[metric_name].append(output_value - input_value)

    @staticmethod
    def _update_organ_store(
        store: dict[str, dict[str, list[float]]],
        organ_metrics: dict[str, dict[str, float]],
    ) -> None:
        """Append one sample's organ metric values into an accumulator store."""
        for organ_name, metrics in organ_metrics.items():
            organ_store = store.setdefault(organ_name, {})
            for metric_name, value in metrics.items():
                organ_store.setdefault(metric_name, []).append(value)

    @staticmethod
    def _record_objective_terms(
        state: _EvaluationRunState,
        pred: torch.Tensor,
        input_volume: torch.Tensor,
        target: torch.Tensor,
        body_mask: torch.Tensor,
        lesion_map: torch.Tensor | None,
        organ_metrics: dict[str, dict[str, float]] | None,
        input_organ_metrics: dict[str, dict[str, float]] | None,
    ) -> None:
        """Score one case's objective terms, for the prediction and the input.

        The per-case terms become ``EvaluationResult.objective_terms`` — the
        numbers the optimizer scores a trial on, produced by the same function
        the trainer's validation pass runs. Two per-case blocks are also
        written into the organ metrics (unless a metric subset was requested):
        ``other.overshoot``, the positive residual outside kidneys and
        lesions, and ``lesion_each`` with the per-case numerator/denominator
        of the size-weighted per-lesion deviation, so the catalog and the
        per-sample JSON can re-score any cohort without the volumes.
        """
        params = state.objective_params
        min_voxels = max(1, int(params[LESION_MIN_VOXELS_KEY]))
        for volume, cases, blocks in (
            (pred, state.objective_cases, organ_metrics),
            (input_volume, state.input_objective_cases, input_organ_metrics),
        ):
            scored = compute_objective_terms(
                volume, target, body_mask, lesion_map, min_lesion_voxels=min_voxels
            )
            cases.extend(scored)
            if blocks is None or len(scored) != 1:
                continue
            case = scored[0]
            blocks["other"] = {
                "overshoot": case.values.get("false_positive", float("nan"))
            }
            blocks["lesion_ring"] = {"rc": case.values.get("ring_rc", float("nan"))}
            blocks["lesion_each"] = lesion_each_case_sums(
                case,
                size_weight_exponent=params[LESION_SIZE_EXPONENT_KEY],
                min_volume_ml=params[LESION_MIN_VOLUME_KEY],
                degenerate_case_penalty=params[DEGENERATE_PENALTY_KEY],
            )

    def _record_organ_metric_values(
        self,
        state: _EvaluationRunState,
        organ_metrics: dict[str, dict[str, float]],
        input_organ_metrics: dict[str, dict[str, float]],
        sample_idx: int,
        patient_id: str | None,
    ) -> None:
        """Record output and input organ-specific metric values for one sample."""
        self._update_organ_store(state.organ_metric_values, organ_metrics)
        self._update_organ_store(state.input_organ_metric_values, input_organ_metrics)

        if organ_metrics:
            record: dict[str, object] = {
                "sample_idx": sample_idx,
                "patient_id": patient_id,
                "output": organ_metrics,
                "input": input_organ_metrics,
            }
            state.per_sample_organ_metrics.append(record)

    def _maybe_save_inference(
        self,
        batch: EvaluationBatch,
        config: ExperimentConfig,
        prediction: torch.Tensor,
        state: _EvaluationRunState,
    ) -> None:
        """Persist a prediction NPZ when inference export is enabled for the run."""
        if state.inference_root is None:
            return

        input_path = self._extract_input_path(batch, config)
        if input_path is not None:
            scale = self._target_denorm_scale(config)
            self._save_inference_npz(
                input_path,
                prediction,
                state.inference_root,
                target_scale=scale,
                split_root=state.split_root,
            )

    def _process_batch(
        self,
        batch: EvaluationBatch,
        config: ExperimentConfig,
        device: torch.device,
        metric_names: tuple[str, ...],
        state: _EvaluationRunState,
        model: torch.nn.Module | None,
        loss_fn: CompositeLoss | None,
        sample_idx: int = 0,
        target_scale: float | None = None,
        input_scale: float | None = None,
        organ_subset: set[tuple[str, str]] | None = None,
    ) -> None:
        """Process one evaluation batch and update aggregate run state.

        Predictions, masks, and segmentation are moved to ``device`` for the
        metric computations (cheap masked tensor ops on GPU vs. CPU ≫10×).
        Inference export keeps a CPU copy of the prediction for NPZ writing.
        SSIM is the only metric forced to CPU (scikit-image); it is disabled
        by default and skipped when ``compute_ssim`` is False.
        """
        model_input = self._require_tensor(batch, "input")
        target = self._require_tensor(batch, "target")
        seg = self._require_tensor(batch, "seg")
        body_mask = self._require_tensor(batch, "body_mask")

        # lesion_map is optional — kidney/lesion region metrics are skipped when
        # absent.
        raw_lesion_map = batch.get("lesion_map")
        lesion_map_tensor: torch.Tensor | None = None
        if isinstance(raw_lesion_map, torch.Tensor):
            lesion_map_tensor = raw_lesion_map
        logger.debug(
            "Sample %d: lesion_map in_batch=%s",
            sample_idx,
            lesion_map_tensor is not None,
        )

        # SMI map (passthrough key) for rc_smi / rc_smi_body metrics.
        raw_smi_map = batch.get("smi_map")
        smi_map_tensor: torch.Tensor | None = None
        if isinstance(raw_smi_map, torch.Tensor):
            smi_map_tensor = raw_smi_map

        prediction = self._predict_batch(model, model_input, config, body_mask)

        # CPU copy is needed for save_inference; metrics run on `device` to
        # avoid CPU full-volume max_pool3d / std ops which dominate runtime.
        prediction_cpu = prediction.detach().cpu() if prediction.is_cuda else prediction

        # Promote tensors to the evaluation device for loss + metric work.
        pred_dev = prediction.to(device) if prediction.device != device else prediction
        target_dev = target.to(device)
        seg_dev = seg.to(device)
        body_mask_dev = body_mask.to(device)
        lesion_map_dev = (
            lesion_map_tensor.to(device) if lesion_map_tensor is not None else None
        )
        smi_map_dev = smi_map_tensor.to(device) if smi_map_tensor is not None else None

        if loss_fn is not None:
            _, breakdown = loss_fn(
                pred_dev, target_dev, seg_dev, body_mask_dev, lesion_map=lesion_map_dev
            )
            self._accumulate_loss_breakdown(state, breakdown)

        # ---- Denormalize to physical space for metric computation ----
        primary_key = (
            config.data.model_input_keys[0] if config.data.model_input_keys else "input"
        )
        pred_phys, target_phys, input_phys = self._denormalize_to_physical(
            config,
            batch,
            pred_dev,
            target_dev,
            model_input,
            device,
            primary_key,
            target_scale,
            input_scale,
            sample_idx,
        )

        # ---- Optional count (total-activity) renormalization --------------
        pred_phys, prediction_cpu = self._maybe_renormalize_counts(
            config, pred_phys, input_phys, body_mask_dev, prediction_cpu
        )

        # Persist inference AFTER renormalization so the export matches metrics.
        self._maybe_save_inference(batch, config, prediction_cpu, state)

        vaa_tolerance = float(
            getattr(config.evaluation, "vaa_tolerance", _VAA5_TOLERANCE)
        )
        output_metrics = self._compute_metrics(
            pred_phys,
            target_phys,
            body_mask_dev,
            metric_names,
            vaa_tolerance,
            smi_map=smi_map_dev,
        )
        input_metrics = self._compute_metrics(
            input_phys,
            target_phys,
            body_mask_dev,
            metric_names,
            vaa_tolerance,
            smi_map=smi_map_dev,
        )
        self._record_metric_values(
            state, metric_names, output_metrics, input_metrics, sample_idx
        )

        organ_metrics = self._compute_organ_metrics(
            pred_phys,
            target_phys,
            seg_dev,
            body_mask_dev,
            config,
            organ_subset=organ_subset,
            lesion_map=lesion_map_dev,
        )
        input_organ_metrics = self._compute_organ_metrics(
            input_phys,
            target_phys,
            seg_dev,
            body_mask_dev,
            config,
            organ_subset=organ_subset,
            lesion_map=lesion_map_dev,
        )
        if lesion_map_dev is not None and "kidney" in input_organ_metrics:
            logger.debug(
                "Sample %d: input_rc_lesionmap_kidney=%s",
                sample_idx,
                input_organ_metrics.get("kidney", {}).get("rc_lesionmap", "N/A"),
            )
        self._record_objective_terms(
            state,
            pred_phys,
            input_phys,
            target_phys,
            body_mask_dev,
            lesion_map_dev,
            organ_metrics if organ_subset is None else None,
            input_organ_metrics if organ_subset is None else None,
        )
        input_path = self._extract_input_path(batch, config)
        patient_id = (
            patient_id_from_path(input_path, state.split_root)
            if input_path is not None
            else None
        )
        self._record_organ_metric_values(
            state, organ_metrics, input_organ_metrics, sample_idx, patient_id
        )

        del model_input, target, seg, body_mask, raw_lesion_map, raw_smi_map
        del prediction, prediction_cpu, pred_dev, target_dev, seg_dev, body_mask_dev
        del pred_phys, target_phys, input_phys
        if lesion_map_dev is not None:
            del lesion_map_dev
        if smi_map_dev is not None:
            del smi_map_dev
        if device.type == "cuda":
            torch.cuda.empty_cache()

    def _save_inference_npz(
        self,
        input_npz_path: Path,
        prediction: torch.Tensor,
        output_root: Path,
        target_scale: float | None = None,
        split_root: Path | None = None,
    ) -> None:
        # Flat-layout archives all sit directly under the split dir, so
        # parent.name was the split's name for every patient and every export
        # landed in one directory, losing patient identity.
        patient_name = patient_id_from_path(input_npz_path, split_root)
        output_dir = output_root / patient_name
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / input_npz_path.name

        with np.load(input_npz_path) as loaded:
            payload = {name: loaded[name] for name in loaded.files}

        prediction_np = prediction.detach().cpu().numpy().astype(np.float32)
        if target_scale is not None:
            prediction_np = prediction_np * float(target_scale)
            payload["inference_denormalized"] = np.array(True)
            payload["inference_target_scale"] = np.array(
                float(target_scale), dtype=np.float32
            )
        else:
            payload["inference_denormalized"] = np.array(False)
        payload["inference"] = np.squeeze(prediction_np)
        # Same stamp `spectro infer` writes, so downstream consumers can tell a
        # current prediction from one produced before the preprocessing fix.
        # The evaluator always went through the shared transform pipeline, so
        # its exports were never affected — but they must not be mistaken for
        # stale files either.
        payload[PREPROCESSING_VERSION_KEY] = np.array(
            INFERENCE_PREPROCESSING_VERSION, dtype=np.int32
        )
        np.savez_compressed(output_file, **payload)

    def run(
        self,
        config: ExperimentConfig,
        *,
        split: Literal["val", "test"],
        model: torch.nn.Module | None = None,
        loss_fn: CompositeLoss | None = None,
        save_inference: bool = True,
        metric_subset: list[str] | None = None,
    ) -> EvaluationResult:
        """Score a model on one split and aggregate the cohort metrics.

        Args:
            config: Fully validated experiment configuration.
            split: ``"val"`` or ``"test"``. Keyword-only without a default, so
                a forgotten argument can never silently score the test set.
            model: Model to evaluate; ``None`` scores the input itself.
            loss_fn: Loss to report alongside the metrics, if any.
            save_inference: Write per-case prediction NPZs.
            metric_subset: Metric paths to compute (``"vaa"``,
                ``"kidney.cnr_map"``); ``None`` computes all. Skipping metrics
                also skips their dilation passes and SSIM.

        Returns:
            Comparison summaries and aggregated metrics.
        """
        device = torch.device(config.runtime.device)
        metric_names = self._enabled_metric_names(config, metric_subset)
        organ_subset = self._split_organ_subset(metric_subset)
        target_scale = self._target_denorm_scale(config)
        input_scale = self._input_denorm_scale(config)

        eval_batches = self._load_eval_batches(config, split)
        state = self._initialize_run_state(config, split, metric_names, save_inference)
        model_to_eval = self._prepare_model(model, device)

        logger.info(
            "Starting %s evaluation  device=%s  metrics=%s  organ_subset=%s  "
            "save_inference=%s  target_scale=%s  input_scale=%s",
            split,
            config.runtime.device,
            ", ".join(metric_names) if metric_names else "none",
            len(organ_subset) if organ_subset is not None else "all",
            save_inference,
            f"{target_scale:.4g}" if target_scale is not None else "none",
            f"{input_scale:.4g}" if input_scale is not None else "none",
        )

        sample_count = 0
        with torch.no_grad():
            for sample_idx, batch in enumerate(eval_batches):
                logger.debug("  sample %d ...", sample_idx + 1)
                self._process_batch(
                    batch=batch,
                    config=config,
                    device=device,
                    metric_names=metric_names,
                    state=state,
                    model=model_to_eval,
                    loss_fn=loss_fn,
                    sample_idx=sample_idx,
                    target_scale=target_scale,
                    input_scale=input_scale,
                    organ_subset=organ_subset,
                )
                sample_count += 1

        # Eagerly release the evaluation dataset and DataLoader so the
        # full-resolution volumes they reference can be reclaimed before
        # the next training epoch starts.
        del eval_batches
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        logger.info("Evaluated %d samples", sample_count)

        return self._finalize_result(
            state=state,
            metric_names=metric_names,
            split=split,
            compute_dice_enabled=bool(getattr(config.evaluation, "compute_dice", True)),
        )
