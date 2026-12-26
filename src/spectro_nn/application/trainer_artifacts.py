"""Run start and finish of the Trainer: guards, artifacts, tracking, final eval."""

import itertools
import logging
import re
from pathlib import Path

import torch
import yaml

from spectro_nn.application import distributed as dist
from spectro_nn.application.data_precheck import (
    DatasetCheckReport,
    run_dataset_precheck,
)
from spectro_nn.application.trainer_checkpoints import CheckpointMixin
from spectro_nn.config.experiment import (
    ExperimentConfig,
    LossConfig,
)
from spectro_nn.core.losses.composite import CompositeLoss
from spectro_nn.core.result_metrics import (
    serialize_comparison_metrics,
    serialize_organ_metrics,
)
from spectro_nn.core.results import EvaluationResult
from spectro_nn.io.run_artifacts import (
    save_config_json,
    save_data_check,
    save_dataset_names,
)
from spectro_nn.ports.tracking_port import REGISTER_MODEL_TAG

logger = logging.getLogger(__name__)


def _serialize_loss_params(prefix: str, loss_config: LossConfig) -> dict[str, float]:
    """Flatten a loss configuration into tracking-friendly scalar params."""
    return {
        f"{prefix}pvc_weight": loss_config.pvc_weight,
        f"{prefix}dice_weight": loss_config.dice_weight,
        f"{prefix}pvc_weight_l1_body": loss_config.pvc.weight_l1_body,
        f"{prefix}pvc_weight_l1_other": loss_config.pvc.weight_l1_other,
        f"{prefix}pvc_weight_boundary_rmse": loss_config.pvc.weight_boundary_rmse,
        f"{prefix}pvc_weight_l1_kidney": loss_config.pvc.weight_l1_kidney,
        f"{prefix}pvc_weight_l1_lesion": loss_config.pvc.weight_l1_lesion,
        f"{prefix}pvc_weight_false_hotspot": loss_config.pvc.weight_false_hotspot,
        f"{prefix}pvc_weight_metabolic_fidelity": (
            loss_config.pvc.weight_metabolic_fidelity
        ),
        f"{prefix}pvc_weight_focal_frequency": loss_config.pvc.weight_focal_frequency,
    }


#: Timepoint suffix on a per-scan sample name (``patient_042_t96h``). Stripped
#: before the disjointness check, so the same PATIENT appearing in two splits
#: at different timepoints is still caught.
_TIMEPOINT_SUFFIX = re.compile(
    r"_(?:t\d+(?:h|hr|hours)?|\d+(?:h|hr|hours))$", re.IGNORECASE
)


def _patient_stem(name: str) -> str:
    """Sample name reduced to its patient identity."""
    return _TIMEPOINT_SUFFIX.sub("", name)


def _report_split_overlap(
    dataset_names: dict[str, list[str]], strict: bool = False
) -> None:
    """Report when one patient appears in more than one split.

    Nothing checked this: the start-of-run dataset check validates each split's
    contents but never compares them, so the same patient at another timepoint
    landing in both train and val was silent leakage straight into the recovery
    coefficients this project reports. Timepoint suffixes are stripped first,
    because a per-scan split is exactly how that leak happens without any
    sample name repeating.

    Logs at ERROR by default and raises only under
    ``data.check.require_disjoint_splits``. A cohort whose split directories
    restart their numbering — ``train/patient_000`` and ``val/patient_000``
    being different people — is indistinguishable from a real leak by name
    alone, and blocking every run on that guess would be worse than the leak
    it is looking for. Confirm the warning stays silent on your data, then
    turn the flag on.
    """
    stems = {
        split: {_patient_stem(name) for name in names}
        for split, names in dataset_names.items()
        if names
    }
    overlaps: list[str] = []
    for left, right in itertools.combinations(sorted(stems), 2):
        shared = sorted(stems[left] & stems[right])
        if shared:
            shown = ", ".join(shared[:10])
            more = f" (+{len(shared) - 10} more)" if len(shared) > 10 else ""
            overlaps.append(f"{left}/{right}: {shown}{more}")
    if not overlaps:
        return
    msg = (
        "Dataset splits overlap — the same patient appears in more than one "
        "split, which leaks training data into the numbers this run reports: "
        + "; ".join(overlaps)
    )
    if strict:
        raise RuntimeError(msg)
    logger.error(
        "%s. Set data.check.require_disjoint_splits=true to make this fatal, "
        "or ignore it if your split directories restart their numbering.",
        msg,
    )


def _count_npz_samples(path: object) -> int:
    """Count NPZ/subdir entries in path; 0 for non-Path or missing."""
    if not isinstance(path, Path) or not path.exists():
        return 0
    return sum(
        1 for p in path.iterdir() if p.is_dir() or (p.is_file() and p.suffix == ".npz")
    )


class RunArtifactsMixin(CheckpointMixin):
    """Everything a run writes around the training loop."""

    @staticmethod
    def _save_config_json(
        config: ExperimentConfig,
        save_dir: Path,
    ) -> Path:
        """Save full experiment config as JSON in checkpoint directory."""
        return save_config_json(config.model_dump(mode="json"), save_dir)

    def _run_post_training_eval(
        self,
        config: ExperimentConfig,
        model: torch.nn.Module,
        loss_fn: CompositeLoss,
    ) -> tuple[EvaluationResult | None, EvaluationResult | None]:
        val_result: EvaluationResult | None = None
        test_result: EvaluationResult | None = None

        if self._evaluator is None:
            return val_result, test_result

        if config.evaluation.val_after_training:
            val_result = self._evaluator.run(
                config,
                split="val",
                model=model,
                loss_fn=loss_fn,
                save_inference=False,
            )
            logger.info(
                "Post-training val  ssim=%.4f  dice=%.4f  vaa=%.4f",
                val_result.ssim,
                val_result.dice,
                val_result.vaa,
            )
            self._tracking_port.start_run(
                run_name=f"{self._resolve_run_name(config)}-val",
                tags=self._tracking_tags(
                    config,
                    phase="validation",
                    run_type="post_train_val",
                    registers_model=False,
                ),
            )
            metrics = {
                "val_ssim": val_result.ssim,
                "val_dice": val_result.dice,
                "val_vaa": val_result.vaa,
            }
            metrics.update(serialize_comparison_metrics("val", val_result))
            metrics.update(serialize_organ_metrics("val", val_result))
            if val_result.loss_metrics is not None:
                metrics.update(
                    {
                        f"val/{name}": value
                        for name, value in val_result.loss_metrics.items()
                    }
                )
            self._tracking_port.log_metrics(metrics, step=0)
            self._tracking_port.end_run()

        if config.evaluation.final_test_after_training:
            test_result = self._evaluator.run(
                config,
                split="test",
                model=model,
                loss_fn=loss_fn,
                save_inference=True,
            )
            logger.info(
                "Post-training test  ssim=%.4f  dice=%.4f  vaa=%.4f",
                test_result.ssim,
                test_result.dice,
                test_result.vaa,
            )
            self._tracking_port.start_run(
                run_name=f"{self._resolve_run_name(config)}-test",
                tags=self._tracking_tags(
                    config,
                    phase="final_test",
                    run_type="post_train_test",
                    registers_model=False,
                ),
            )
            metrics = {
                "test_ssim": test_result.ssim,
                "test_dice": test_result.dice,
                "test_vaa": test_result.vaa,
            }
            metrics.update(serialize_comparison_metrics("test", test_result))
            metrics.update(serialize_organ_metrics("test", test_result))
            if test_result.loss_metrics is not None:
                metrics.update(
                    {
                        f"test/{name}": value
                        for name, value in test_result.loss_metrics.items()
                    }
                )
            self._tracking_port.log_metrics(metrics, step=0)
            self._tracking_port.end_run()

        return val_result, test_result

    @staticmethod
    def _tracking_tags(
        config: ExperimentConfig,
        *,
        phase: str,
        run_type: str,
        registers_model: bool,
    ) -> dict[str, str]:
        """Build the tag dict for one tracking run.

        ``registers_model`` decides whether the run may create a catalog model
        row. Only the training run itself can (and only when the config allows
        it — a hyperparameter-search trial sets ``tracking.register_model`` to
        False); the metric-only post-training validation/test runs never do.
        """
        return {
            "phase": phase,
            "run_type": run_type,
            "output_dir": str(config.data.output_dir),
            REGISTER_MODEL_TAG: str(
                registers_model and config.tracking.register_model
            ).lower(),
        }

    def _build_tracking_params(
        self,
        config: ExperimentConfig,
    ) -> dict[str, object]:
        """Build the flat parameter dict logged to the tracking backend."""
        active_arch = getattr(config.model, str(config.model.name))
        return {
            "model": str(config.model.name),
            "model_in_channels": config.model.in_channels,
            "model_out_channels": config.model.out_channels,
            **{f"arch_{k}": v for k, v in active_arch.model_dump().items()},
            "num_epochs": config.training.num_epochs,
            "batch_size": config.training.batch_size,
            "learning_rate": config.training.learning_rate,
            "patch_size": config.training.patch_size,
            "cache_rate": config.training.cache_rate,
            "num_workers": config.training.num_workers,
            "early_stopping_patience": config.training.early_stopping_patience or -1,
            "cropping_enabled": config.cropping.enabled,
            "cropping_strategy": config.cropping.strategy,
            "cropping_patch_size": str(config.cropping.patch_size),
            "cropping_foreground_prob": config.cropping.foreground_prob,
            "data_output_dir": str(config.data.output_dir),
            "data_train_path": str(config.data.train_path),
            "data_val_path": str(config.data.val_path),
            "data_eval_path": str(config.data.eval_path),
            "data_input_keys": ",".join(config.data.model_input_keys),
            "data_target_key": config.data.target_key,
            "data_seg_key": config.data.seg_key,
            "data_body_mask_key": config.data.body_mask_key,
            "normalization_method": str(config.input_normalization.method),
            "data_train_n_samples": _count_npz_samples(config.data.train_path),
            "data_val_n_samples": _count_npz_samples(config.data.val_path),
            "data_eval_n_samples": _count_npz_samples(config.data.eval_path),
            **_serialize_loss_params("", config.losses),
        }

    def _log_dataset_names_artifact(
        self,
        config: ExperimentConfig,
        checkpoint_dir: Path,
    ) -> None:
        """Write dataset_names.json, and refuse to run on overlapping splits."""
        dataset_names: dict[str, list[str]] = {}
        for split, split_path in [
            ("train", config.data.train_path),
            ("val", config.data.val_path),
            ("eval", config.data.eval_path),
        ]:
            if isinstance(split_path, Path) and split_path.exists():
                dataset_names[split] = sorted(
                    p.stem if p.suffix == ".npz" else p.name
                    for p in split_path.iterdir()
                    if p.is_dir() or (p.is_file() and p.suffix == ".npz")
                )
        _report_split_overlap(
            dataset_names, strict=config.data.check.require_disjoint_splits
        )
        names_path = save_dataset_names(dataset_names, checkpoint_dir)
        self._tracking_port.log_artifact(names_path, artifact_path="config")

    def _finalize_training_artifacts(
        self,
        config: ExperimentConfig,
        final_model: torch.nn.Module,
        final_loss: float,
    ) -> None:
        """Load best weights, log normalization stats, save final checkpoint.

        Called by EVERY rank. Both the load and the save are collectives under
        FSDP — ``load_full_state_dict_into_model`` re-shards the incoming full
        weights and ``_save_model_checkpoint`` gathers them — so guarding the
        whole method with ``is_main_process`` left rank 0 alone in an
        all-gather until the NCCL timeout, and no ``final_model.pt`` was ever
        written. Only the disk/tracking side effects below are rank-0 gated.
        """
        self._load_best_weights(config.data.output_dir / "checkpoints", final_model)
        if dist.is_main_process():
            self._log_normalization_stats(config)
            logger.info("Training complete  final_loss=%.6f", final_loss)
        # Collective under FSDP: the gather inside precedes its own rank-0
        # guard, so every rank must reach this call.
        self._save_model_checkpoint(config, final_model, "final_model")

    def _log_normalization_stats(self, config: ExperimentConfig) -> None:
        """Log the normalization stats artifact and its values (rank 0 only)."""
        stats_path = config.data.output_dir / config.input_normalization.stats_filename
        if not (isinstance(stats_path, Path) and stats_path.exists()):
            return
        self._tracking_port.log_artifact(stats_path, artifact_path="config")
        payload = yaml.safe_load(stats_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            return
        norm_stats = payload.get("stats", {})
        if norm_stats:
            self._tracking_port.log_params(
                {f"norm_{k}": v for k, v in norm_stats.items()}
            )

    @staticmethod
    def _resolve_run_name(config: ExperimentConfig) -> str:
        """Tracking run name: ``tracking.run_name``, else the output dir's name.

        Falls back to ``train-<model>`` when neither is set.
        """
        explicit = getattr(config.tracking, "run_name", None)
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip()
        output_dir = getattr(config.data, "output_dir", None)
        if isinstance(output_dir, Path) and output_dir.name:
            return output_dir.name
        return f"train-{config.model.name}"

    @staticmethod
    def _guard_against_overwrite(config: ExperimentConfig) -> None:
        """Refuse to start when output_dir already holds a prior run.

        Set ``tracking.allow_overwrite: true`` to opt in.  Otherwise raises
        ``RuntimeError`` listing the conflicting artifacts so the user can
        either move them aside or pick a fresh ``data.output_dir``.
        """
        if getattr(config.tracking, "allow_overwrite", False):
            return

        output_dir = config.data.output_dir
        if not isinstance(output_dir, Path) or not output_dir.exists():
            return

        # Anything that would be clobbered by a fresh training run.
        conflict_candidates = [
            output_dir / "checkpoints" / "best_model.pt",
            output_dir / "checkpoints" / "final_model.pt",
            output_dir / "checkpoints" / "config.json",
            output_dir / "checkpoints" / "evaluation",
            output_dir / "normalization_stats.yaml",
            output_dir / "normalization_stats.json",
        ]
        existing = [p for p in conflict_candidates if p.exists()]
        if not existing:
            return

        listing = "\n  ".join(str(p) for p in existing)
        msg = (
            "Refusing to overwrite existing run artifacts in "
            f"{output_dir}.  Found:\n  {listing}\n"
            "Choose a different data.output_dir, archive the old run, or set "
            "tracking.allow_overwrite: true to opt in."
        )
        raise RuntimeError(msg)

    def _run_dataset_precheck(
        self, config: ExperimentConfig
    ) -> DatasetCheckReport | None:
        """Validate the dataset before anything else happens (see ``run``)."""
        report = run_dataset_precheck(config, self._dataset_check_port)
        if report is not None and dist.is_main_process():
            logger.info("%s", report.render())
        return report

    def _write_run_start_artifacts(
        self,
        config: ExperimentConfig,
        checkpoint_dir: Path,
        data_check_report: DatasetCheckReport | None,
    ) -> None:
        """Rank-0 artifacts written before training: config, dataset names, check."""
        config_json_path = self._save_config_json(config, checkpoint_dir)
        self._tracking_port.log_params(self._build_tracking_params(config))
        self._tracking_port.log_artifact(config_json_path, artifact_path="config")
        self._log_dataset_names_artifact(config, checkpoint_dir)
        if data_check_report is not None:
            self._log_data_check_artifact(data_check_report, checkpoint_dir)

    def _log_data_check_artifact(
        self, report: DatasetCheckReport, checkpoint_dir: Path
    ) -> None:
        """Persist ``checkpoints/data_check.json`` next to config.json."""
        path = save_data_check(report.to_dict(), checkpoint_dir)
        self._tracking_port.log_artifact(path, artifact_path="config")
