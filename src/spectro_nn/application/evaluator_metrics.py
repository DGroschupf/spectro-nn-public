"""Per-case metrics of the Evaluator: voxel, region, lesion-map and Dice scores."""

import logging
from collections.abc import Callable

import torch

from spectro_nn.config.experiment import ExperimentConfig
from spectro_nn.core.labels import TOTALSEG_BONE_LABELS, TOTALSEG_KIDNEY_LABELS
from spectro_nn.core.metrics import (
    compute_background_cov,
    compute_background_leakage,
    compute_ccc_region,
    compute_cnr_region,
    compute_contrast_ratio,
    compute_contrast_recovery,
    compute_dice_map,
    compute_false_hotspot,
    compute_gaussblurred_gradient,
    compute_hotcore_rc,
    compute_nmae_body,
    compute_pearson_region,
    compute_recovery_coefficient,
    compute_vaa,
    compute_voxelwise_rc,
    compute_wasserstein_region,
    dilate_mask,
    uniform_background_mask,
)
from spectro_nn.core.metrics.prediction_metrics import single_lesion_metrics

logger = logging.getLogger(__name__)


BatchValue = torch.Tensor | dict[str, object]
EvaluationBatch = dict[str, BatchValue]

_VAA5_TOLERANCE = 0.05

# Batch key holding the raw (unnormalized) SMI reference volume. It reaches the
# evaluator only when listed in ``data.passthrough_keys``.
SMI_MAP_KEY = "smi_map"

# Scalar metrics that need ``SMI_MAP_KEY`` in the batch to be computable.
_SMI_METRIC_NAMES = ("rc_smi", "rc_smi_body", "gaussblurred_gradient_smi")


def _compute_ssim(pred: torch.Tensor, target: torch.Tensor) -> float:
    from skimage.metrics import structural_similarity

    p = pred.detach().cpu().numpy().squeeze()
    t = target.detach().cpu().numpy().squeeze()
    data_range = float(t.max() - t.min()) or 1.0
    return float(structural_similarity(p, t, data_range=data_range))


def _compute_ssim_body(
    pred: torch.Tensor, target: torch.Tensor, body_mask: torch.Tensor
) -> float:
    from skimage.metrics import structural_similarity

    p = pred.detach().cpu().numpy().squeeze()
    t = target.detach().cpu().numpy().squeeze()
    m = (body_mask > 0).detach().cpu().numpy().squeeze().astype(bool)
    data_range = float(t.max() - t.min()) or 1.0
    _, ssim_map = structural_similarity(p, t, data_range=data_range, full=True)
    if not m.any():
        return float(ssim_map.mean())
    return float(ssim_map[m].mean())


def _nan_region_lesion_metrics() -> dict[str, float]:
    """Lesion region metrics when no lesion map is available (all NaN)."""
    return {
        "cnr_map": float("nan"),
        "cnr_map_dilation": float("nan"),
        "cnr_match": float("nan"),
        "rc_lesionmap": float("nan"),
        "nmae_map": float("nan"),
        "contrast": float("nan"),
        "contrast_recovery": float("nan"),
        "false_hotspot": float("nan"),
        "dice": float("nan"),
    }


def _fill_kidney_region_nan(kidney_metrics: dict[str, float]) -> None:
    """Set kidney region ``*_map`` metrics to NaN when no lesion map exists."""
    for key in (
        "cnr_map",
        "cnr_map_dilation",
        "cnr_match",
        "rc_lesionmap",
        "nmae_map",
        "contrast",
        "contrast_recovery",
        "dice",
    ):
        kidney_metrics[key] = float("nan")


def _filter_organ_subset(
    result: dict[str, dict[str, float]],
    organ_subset: set[tuple[str, str]],
) -> dict[str, dict[str, float]]:
    """Drop any organ.metric not in the requested subset; drop empty organs."""
    filtered: dict[str, dict[str, float]] = {}
    for organ, metrics in result.items():
        kept = {m: v for m, v in metrics.items() if (organ, m) in organ_subset}
        if kept:
            filtered[organ] = kept
    return filtered


class MetricsMixin:
    """Compute every per-case metric block from physical-space volumes."""

    def _compute_metrics(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        body_mask: torch.Tensor | None = None,
        metric_names: tuple[str, ...] = (),
        vaa_tolerance: float = _VAA5_TOLERANCE,
        smi_map: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Compute enabled scalar metrics for a single batch."""
        result: dict[str, float] = {}

        if "ssim" in metric_names:
            result["ssim"] = _compute_ssim(pred, target)

        if "ssim_body" in metric_names and body_mask is not None:
            result["ssim_body"] = _compute_ssim_body(pred, target, body_mask)

        if "vaa" in metric_names:
            vaa = compute_vaa(
                pred, target, relative_tolerance=vaa_tolerance, body_mask=body_mask
            )
            result["vaa"] = float(vaa.item())

        # RC against SMI map (passthrough key) instead of ground truth.
        if "rc_smi" in metric_names and smi_map is not None:
            smi_mask = smi_map > 0
            result["rc_smi"] = float(
                compute_recovery_coefficient(pred, smi_map, smi_mask).item()
            )

        if (
            "rc_smi_body" in metric_names
            and smi_map is not None
            and body_mask is not None
        ):
            body_5d = body_mask.unsqueeze(1) if body_mask.ndim == 4 else body_mask
            body_bool = body_5d > 0
            result["rc_smi_body"] = float(
                compute_recovery_coefficient(pred, smi_map, body_bool).item()
            )

        # Gradient agreement against SMI (near-noise-free reference gradients),
        # the SMI-anchored companion to the target-anchored gaussblurred_gradient.
        if "gaussblurred_gradient_smi" in metric_names and smi_map is not None:
            result["gaussblurred_gradient_smi"] = float(
                compute_gaussblurred_gradient(pred, smi_map).item()
            )

        return result

    def _compute_organ_metrics(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        seg: torch.Tensor,
        body_mask: torch.Tensor,
        config: ExperimentConfig,
        organ_subset: set[tuple[str, str]] | None = None,
        lesion_map: torch.Tensor | None = None,
    ) -> dict[str, dict[str, float]]:
        """Organ- and region-level metrics of one batch, ``{group: {metric: v}}``.

        RC on the TotalSegmentator organs and body NMAE are always computed;
        the kidney/lesion region metrics (CNR, RC, NMAE, Dice) come from the
        lesion map and are NaN without one. ``docs/evaluation_metrics.md``
        defines every key.

        Args:
            pred: Prediction ``(B, C, D, H, W)`` in physical units.
            target: Target, same shape and unit.
            seg: TotalSegmentator labels.
            body_mask: Binary body mask.
            config: Experiment configuration.
            organ_subset: ``(group, metric)`` pairs to compute; ``None`` = all.
                Unrequested dilation passes are skipped.
            lesion_map: Multi-label lesion map, or ``None``.
        """
        result: dict[str, dict[str, float]] = {}

        def keep(organ: str, metric: str) -> bool:
            return organ_subset is None or (organ, metric) in organ_subset

        # Gate the (expensive) dilation passes when no dilation-derived metric
        # is requested by the subset.
        need_kidney_dilation = keep("kidney", "cnr_map_dilation") or keep(
            "combined", "cnr_map_dilation"
        )
        need_lesion_dilation = keep("lesion", "cnr_map_dilation") or keep(
            "combined", "cnr_map_dilation"
        )

        seg_5d = seg.unsqueeze(1) if seg.ndim == 4 else seg
        body_5d = (body_mask.unsqueeze(1) if body_mask.ndim == 4 else body_mask).float()
        body_bool = body_5d > 0

        # --- Global RC and body RC (always) ---
        whole_volume = torch.ones_like(pred).bool()
        rc_global = compute_recovery_coefficient(pred, target, whole_volume)
        # Global (unmasked) NMAE, the error-side counterpart of rc_global and
        # the metric ``objective_weights.global_nmae`` charges. Nothing emitted
        # it before: the optimizer read it as the scalar aggregate
        # ``output_metrics_mean["nmae"]``, a name _enabled_metric_names can
        # never produce (it yields only ssim / ssim_body / vaa / the SMI set),
        # so the lookup was always NaN, _nonneg turned that into 0.0, and the
        # ``global_nmae: 0.01`` in nine shipped search configs charged exactly
        # nothing. objective_service.TERMS already named the right place for
        # it -- organ "global", metric "nmae".
        nmae_global = compute_nmae_body(pred, target, whole_volume.float())
        rc_body = compute_recovery_coefficient(pred, target, body_bool)
        # Peak-sensitive companions to the (mean-based, peak-blind) body RC:
        # rc_voxel penalises per-voxel peak error; rc_hotcore measures recovery
        # of the hottest voxels — where a unit-range clip / saturating output
        # shows up while the mean RC stays ~1.
        rc_body_voxel = compute_voxelwise_rc(pred, target, body_bool)
        rc_body_hotcore = compute_hotcore_rc(pred, target, body_bool)
        result["global"] = {
            "rc": float(rc_global.item()),
            "nmae": float(nmae_global.item()),
        }

        # --- NMAE body (always) ---
        nmae = compute_nmae_body(pred, target, body_5d)
        # Noise-robust edge fidelity: gradient agreement after Gaussian smoothing,
        # the validation-time companion to the gaussblurred_gradient loss term.
        gauss_grad = compute_gaussblurred_gradient(pred, target)
        result["body"] = {
            "nmae": float(nmae.item()),
            "rc": float(rc_body.item()),
            "rc_voxel": float(rc_body_voxel.item()),
            "rc_hotcore": float(rc_body_hotcore.item()),
            "gaussblurred_gradient": float(gauss_grad.item()),
            # Uptake-pattern agreement (the metabolic-fidelity loss's
            # validation-time readout): Pearson is scale-blind, CCC charges
            # bias and spread too, Wasserstein compares the value histograms.
            "pearson": float(compute_pearson_region(pred, target, body_5d).item()),
            "ccc": float(compute_ccc_region(pred, target, body_5d).item()),
            "wasserstein": float(
                compute_wasserstein_region(pred, target, body_5d).item()
            ),
        }

        # --- Background leakage (always) ---
        # Out-of-body artifacts: the target is ~0 outside the body, so any
        # predicted signal there is spurious. Normalized by in-body activity.
        bkg_leakage = compute_background_leakage(pred, target, body_5d)
        result["background"] = {"leakage": float(bkg_leakage.item())}

        # --- Background noise (needs the lesion map) ---
        # COV of the image over the uniform tissue: body voxels a margin away
        # from every kidney, lesion and the skin, where the simulated truth is
        # one constant and any spread is noise. Without the label map the
        # uniform region is unknown, so the metric is NaN, not guessed.
        if keep("background", "cov"):
            result["background"]["cov"] = MetricsMixin._background_cov(
                pred, body_5d, lesion_map
            )

        # --- RC kidney (always) ---
        kidney_t = torch.tensor(
            TOTALSEG_KIDNEY_LABELS, device=seg.device, dtype=seg.dtype
        )
        kidney_mask = torch.isin(seg_5d, kidney_t)
        rc_kidney = compute_recovery_coefficient(pred, target, kidney_mask)
        kidney_bg = (body_bool & ~kidney_mask).float()
        cnr_kidney_seg = compute_cnr_region(pred, kidney_mask.float(), kidney_bg)
        kidney_metrics: dict[str, float] = {
            "rc_seg": float(rc_kidney.item()),
            "cnr_seg": float(cnr_kidney_seg.item()),
        }

        # --- RC bone (always) ---
        bone_t = torch.tensor(TOTALSEG_BONE_LABELS, device=seg.device, dtype=seg.dtype)
        bone_mask = torch.isin(seg_5d, bone_t)
        rc_bone = compute_recovery_coefficient(pred, target, bone_mask)
        result["bone"] = {"rc_seg": float(rc_bone.item())}

        # --- Kidney/lesion region metrics (from the multi-label lesion map) ---
        # Region masks come from the lesion map: label 1/2 = left/right kidney,
        # >= 3 = individual lesions. RC keys use the ``rc_lesionmap`` prefix to
        # mark this mask source, distinct from the seg-mask ``rc_seg`` above.
        result.update(
            self._region_blocks(
                pred,
                target,
                body_bool,
                body_5d,
                config,
                lesion_map,
                kidney_metrics,
                need_kidney_dilation=need_kidney_dilation,
                need_lesion_dilation=need_lesion_dilation,
                keep=keep,
            )
        )
        result["kidney"] = kidney_metrics

        # --- Lesion map metrics (individual kidneys + lesions if available) ---
        result.update(self._per_lesion_map_blocks(pred, target, body_bool, lesion_map))

        # Filter to subset: drop any organ.metric not requested.  Empty organ
        # blocks are removed so per-organ aggregation never accumulates an
        # untracked key.
        if organ_subset is not None:
            result = _filter_organ_subset(result, organ_subset)

        return result

    def _region_blocks(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        body_bool: torch.Tensor,
        body_5d: torch.Tensor,
        config: ExperimentConfig,
        lesion_map: torch.Tensor | None,
        kidney_metrics: dict[str, float],
        *,
        need_kidney_dilation: bool,
        need_lesion_dilation: bool,
        keep: Callable[[str, str], bool],
    ) -> dict[str, dict[str, float]]:
        """Return the lesion/combined/region blocks and fill kidney map metrics.

        When ``lesion_map`` is absent the kidney/lesion region metrics are NaN.
        """
        if lesion_map is None:
            _fill_kidney_region_nan(kidney_metrics)
            return {
                "lesion": _nan_region_lesion_metrics(),
                "combined": {
                    "cnr_map": float("nan"),
                    "cnr_map_dilation": float("nan"),
                },
            }

        lesion_region_5d = (
            lesion_map.unsqueeze(1) if lesion_map.ndim == 4 else lesion_map
        )
        kidney_region = ((lesion_region_5d == 1) | (lesion_region_5d == 2)).float()
        lesion_region = (lesion_region_5d >= 3).float()
        dilation_radius = config.evaluation.cnr_dilation_radius

        cnr_kidney, cnr_kidney_dilation = self._fill_kidney_region_metrics(
            pred,
            target,
            body_bool,
            kidney_region,
            need_kidney_dilation,
            dilation_radius,
            kidney_metrics,
        )
        lesion_metrics, cnr_lesion, cnr_lesion_dilation = self._lesion_region_metrics(
            pred,
            target,
            body_bool,
            lesion_region,
            need_lesion_dilation,
            dilation_radius,
        )

        blocks: dict[str, dict[str, float]] = {
            "lesion": lesion_metrics,
            # Combined: always set so per-organ aggregation counts stay aligned.
            # NaN propagates when lesion VOI is empty for a patient.
            "combined": {
                "cnr_map": float(((cnr_kidney + cnr_lesion) / 2.0).item()),
                "cnr_map_dilation": float(
                    ((cnr_kidney_dilation + cnr_lesion_dilation) / 2.0).item()
                ),
            },
        }
        # Per-region Dice. Each region thresholds the prediction against its own
        # peak: the kidneys are far hotter than most lesions, so a single
        # threshold taken from the kidney+lesion union is set by kidney and small
        # lesions never clear it, quietly turning the score into a kidney-only
        # metric.
        threshold_fraction = config.evaluation.dice_threshold_fraction
        window_dilation = config.evaluation.dice_window_dilation
        # Each region's scoring window excludes the OTHER region. The window is
        # dilated by window_dilation voxels, and a lesion sitting inside (or
        # within that radius of) a kidney let every kidney voxel clear
        # threshold_fraction of the lesion's own peak and join the predicted
        # mask — so a perfect prediction and one that had erased the lesion
        # scored identically.
        if keep("kidney", "dice"):
            kidney_metrics["dice"] = self._region_dice(
                pred,
                kidney_region,
                body_5d,
                threshold_fraction,
                window_dilation,
                exclude=lesion_region,
            )
        if keep("lesion", "dice"):
            lesion_metrics["dice"] = self._region_dice(
                pred,
                lesion_region,
                body_5d,
                threshold_fraction,
                window_dilation,
                exclude=kidney_region,
            )

        if keep("region", "dice"):
            # Union Dice over kidney+lesion, kept because it is what the legacy
            # top-level ``dice`` scalar mirrors. Dominated by kidney for the
            # reason above — read the per-region values instead.
            region_active = (kidney_region.bool() | lesion_region.bool()).float()
            blocks["region"] = {
                "dice": self._region_dice(
                    pred, region_active, body_5d, threshold_fraction, window_dilation
                )
            }
        return blocks

    @staticmethod
    def _background_cov(
        image: torch.Tensor,
        body_5d: torch.Tensor,
        lesion_map: torch.Tensor | None,
    ) -> float:
        """Noise COV of ``image`` over the uniform background, NaN without a map."""
        if lesion_map is None:
            return float("nan")
        lesion_5d = lesion_map.unsqueeze(1) if lesion_map.ndim == 4 else lesion_map
        region = uniform_background_mask(body_5d, lesion_5d > 0)
        return float(compute_background_cov(image, region).item())

    @staticmethod
    def _region_dice(
        pred: torch.Tensor,
        region: torch.Tensor,
        body_5d: torch.Tensor,
        threshold_fraction: float,
        window_dilation: int,
        exclude: torch.Tensor | None = None,
    ) -> float:
        """Dice for one region, NaN when that region is absent for this patient.

        ``compute_dice_map`` reports 0.0 for an empty region, which would drag
        the cohort mean down once for every patient who simply has no lesions.
        NaN keeps them out of the aggregate instead, matching how the other
        ``*_map`` metrics treat a missing VOI.
        """
        if region.sum() <= 0:
            return float("nan")
        return float(
            compute_dice_map(
                pred,
                region,
                body_mask=body_5d,
                threshold_fraction=threshold_fraction,
                window_dilation=window_dilation,
                exclude_mask=exclude,
            ).item()
        )

    def _fill_kidney_region_metrics(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        body_bool: torch.Tensor,
        kidney_region: torch.Tensor,
        need_dilation: bool,
        dilation_radius: int,
        kidney_metrics: dict[str, float],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Populate kidney lesion-map-based metrics; return (cnr, cnr_dilation)."""
        kidney_bg = body_bool & ~kidney_region.bool()
        cnr_kidney = compute_cnr_region(pred, kidney_region, kidney_bg)
        cnr_kidney_dilation = pred.new_tensor(float("nan"))
        if need_dilation:
            # Ring-exclusion CNR: signal = original mask; background = body
            # minus the dilated mask so partial-volume spillover voxels in
            # the buffer ring don't contaminate the background std.
            kidney_dilated = dilate_mask(kidney_region, dilation_radius)
            cnr_kidney_dilation = compute_cnr_region(
                pred,
                kidney_region,
                body_bool & ~kidney_dilated.bool(),
            )
        rc_map_kidney = compute_recovery_coefficient(pred, target, kidney_region.bool())
        nmae_map_kidney = compute_nmae_body(pred, target, kidney_region)
        # CNR-match: distance from the target's own region CNR. Anchors the
        # objective to the ground-truth contrast (match, don't inflate);
        # raw CNR alone is gamed by oversmoothing the background.
        cnr_kidney_target = compute_cnr_region(target, kidney_region, kidney_bg)
        cnr_match_kidney = (cnr_kidney - cnr_kidney_target).abs()
        kidney_metrics["cnr_map"] = float(cnr_kidney.item())
        kidney_metrics["cnr_map_dilation"] = float(cnr_kidney_dilation.item())
        kidney_metrics["cnr_match"] = float(cnr_match_kidney.item())
        kidney_metrics["rc_lesionmap"] = float(rc_map_kidney.item())
        kidney_metrics["rc_lesionmap_voxel"] = float(
            compute_voxelwise_rc(pred, target, kidney_region.bool()).item()
        )
        kidney_metrics["rc_lesionmap_hotcore"] = float(
            compute_hotcore_rc(pred, target, kidney_region.bool()).item()
        )
        kidney_metrics["nmae_map"] = float(nmae_map_kidney.item())
        # Contrast recovery: predicted region/background contrast relative to
        # the target's. Noise-blind (unlike CNR) and rescale-invariant; 1.0 =
        # PVC fully restored the contrast the partial-volume effect smears.
        kidney_metrics["contrast"] = float(
            compute_contrast_ratio(pred, kidney_region, kidney_bg).item()
        )
        kidney_metrics["contrast_recovery"] = float(
            compute_contrast_recovery(pred, target, kidney_region, kidney_bg).item()
        )
        return cnr_kidney, cnr_kidney_dilation

    def _lesion_region_metrics(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        body_bool: torch.Tensor,
        lesion_region: torch.Tensor,
        need_dilation: bool,
        dilation_radius: int,
    ) -> tuple[dict[str, float], torch.Tensor, torch.Tensor]:
        """Return lesion region metrics and its (cnr, cnr_dilation) tensors."""
        cnr_lesion = pred.new_tensor(float("nan"))
        cnr_lesion_dilation = pred.new_tensor(float("nan"))
        if lesion_region.sum() <= 0:
            return (
                {
                    "cnr_map": float("nan"),
                    "cnr_map_dilation": float("nan"),
                    "cnr_match": float("nan"),
                    "rc_lesionmap": float("nan"),
                    "rc_lesionmap_voxel": float("nan"),
                    "rc_lesionmap_hotcore": float("nan"),
                    "nmae_map": float("nan"),
                    "contrast": float("nan"),
                    "contrast_recovery": float("nan"),
                    "false_hotspot": float("nan"),
                },
                cnr_lesion,
                cnr_lesion_dilation,
            )

        lesion_bg = body_bool & ~lesion_region.bool()
        false_hotspot = compute_false_hotspot(pred, target, lesion_bg)
        cnr_lesion = compute_cnr_region(pred, lesion_region, lesion_bg)
        if need_dilation:
            lesion_dilated = dilate_mask(lesion_region, dilation_radius)
            cnr_lesion_dilation = compute_cnr_region(
                pred,
                lesion_region,
                body_bool & ~lesion_dilated.bool(),
            )
        rc_map_lesion = compute_recovery_coefficient(pred, target, lesion_region.bool())
        nmae_map_lesion = compute_nmae_body(pred, target, lesion_region)
        cnr_lesion_target = compute_cnr_region(target, lesion_region, lesion_bg)
        cnr_match_lesion = (cnr_lesion - cnr_lesion_target).abs()
        lesion_metrics = {
            "cnr_map": float(cnr_lesion.item()),
            "cnr_map_dilation": float(cnr_lesion_dilation.item()),
            "cnr_match": float(cnr_match_lesion.item()),
            "rc_lesionmap": float(rc_map_lesion.item()),
            "rc_lesionmap_voxel": float(
                compute_voxelwise_rc(pred, target, lesion_region.bool()).item()
            ),
            "rc_lesionmap_hotcore": float(
                compute_hotcore_rc(pred, target, lesion_region.bool()).item()
            ),
            "nmae_map": float(nmae_map_lesion.item()),
            "contrast": float(
                compute_contrast_ratio(pred, lesion_region, lesion_bg).item()
            ),
            "contrast_recovery": float(
                compute_contrast_recovery(pred, target, lesion_region, lesion_bg).item()
            ),
            "false_hotspot": float(false_hotspot.item()),
        }
        return lesion_metrics, cnr_lesion, cnr_lesion_dilation

    def _per_lesion_map_blocks(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        body_bool: torch.Tensor,
        lesion_map: torch.Tensor | None,
    ) -> dict[str, dict[str, float]]:
        """Return per-organ blocks (left/right kidney, individual lesions)."""
        if lesion_map is None:
            return {}
        lesion_5d = lesion_map.unsqueeze(1) if lesion_map.ndim == 4 else lesion_map
        blocks: dict[str, dict[str, float]] = {}

        # Left kidney (label 1)
        left_kidney_mask = (lesion_5d == 1).float()
        if left_kidney_mask.sum() > 0:
            rc_left = compute_recovery_coefficient(
                pred, target, left_kidney_mask.bool()
            )
            nmae_left = compute_nmae_body(pred, target, left_kidney_mask)
            blocks["kidney_left"] = {
                "rc_lesionmap": float(rc_left.item()),
                "nmae_map": float(nmae_left.item()),
            }

        # Right kidney (label 2)
        right_kidney_mask = (lesion_5d == 2).float()
        if right_kidney_mask.sum() > 0:
            rc_right = compute_recovery_coefficient(
                pred, target, right_kidney_mask.bool()
            )
            nmae_right = compute_nmae_body(pred, target, right_kidney_mask)
            blocks["kidney_right"] = {
                "rc_lesionmap": float(rc_right.item()),
                "nmae_map": float(nmae_right.item()),
            }

        # Individual lesions (labels 3+)
        lesion_labels = torch.unique(lesion_5d[lesion_5d > 2])
        for lesion_idx, lesion_label in enumerate(lesion_labels, 1):
            lesion_mask = (lesion_5d == lesion_label).float()
            n_voxels = int(lesion_mask.sum().item())
            if n_voxels > 0:
                blocks[f"lesion_{lesion_idx}"] = single_lesion_metrics(
                    pred, target, body_bool, lesion_mask, n_voxels
                )
        return blocks

    @staticmethod
    def _passthrough_keys(config: ExperimentConfig) -> tuple[str, ...]:
        """Return configured eval-only passthrough keys as plain strings."""
        raw = getattr(getattr(config, "data", None), "passthrough_keys", ())
        try:
            return tuple(str(key) for key in raw)
        except TypeError:  # non-iterable (e.g. a test double)
            return ()

    @staticmethod
    def _target_key(config: ExperimentConfig) -> str | None:
        """Return the configured target volume key, or None if unset."""
        volumes = getattr(getattr(config, "data", None), "volumes", None)
        target = getattr(volumes, "target", None)
        return target if isinstance(target, str) else None

    def _enabled_metric_names(
        self,
        config: ExperimentConfig,
        metric_subset: list[str] | None = None,
    ) -> tuple[str, ...]:
        """Return scalar metric names enabled by config flags, filtered by subset."""
        names: list[str] = []
        if getattr(config.evaluation, "compute_ssim", False):
            names.append("ssim")
            names.append("ssim_body")
        if getattr(config.evaluation, "compute_vaa", True):
            names.append("vaa")
        # SMI-based metrics need the raw ``smi_map`` volume, which only reaches
        # the evaluator as a ``data.passthrough_keys`` entry. Registering them
        # without it used to record a per-sample default and report a confident
        # 0.0 for metrics that were never computed, so gate on the config and
        # say so out loud when they are skipped.
        if SMI_MAP_KEY in self._passthrough_keys(config):
            names.extend(_SMI_METRIC_NAMES)
        elif self._target_key(config) == SMI_MAP_KEY:
            # The SMI metrics are a second reference next to a different
            # target; with smi_map as the target they would only repeat the
            # target-anchored ones, so skipping them loses nothing.
            logger.info(
                "SMI metrics (%s) skipped: the target already is %r, so the "
                "regular metrics score against it.",
                ", ".join(_SMI_METRIC_NAMES),
                SMI_MAP_KEY,
            )
        else:
            logger.info(
                "SMI metrics (%s) not registered: %r is not in "
                "data.passthrough_keys. Add it to evaluate against the SMI "
                "reference volume.",
                ", ".join(_SMI_METRIC_NAMES),
                SMI_MAP_KEY,
            )
        if metric_subset is not None:
            wanted = {m for m in metric_subset if "." not in m}
            names = [n for n in names if n in wanted]
        return tuple(names)
