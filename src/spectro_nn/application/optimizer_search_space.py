"""Search-space sampling for the Optimizer: turn a trial into a config."""

import logging
from typing import Literal, cast

import optuna

from spectro_nn.application.optimizer_feasibility import (
    _INFEASIBLE_OOM_ATTR,
    _INFEASIBLE_OOM_AXES,
    _INFEASIBLE_OOM_POINT_ATTR,
    _INFEASIBLE_OOM_VRAM_ATTR,
    FeasibilityMixin,
    _memory_guard,
)
from spectro_nn.config.experiment import ExperimentConfig

logger = logging.getLogger(__name__)


# The study MINIMISES quantitative-accuracy error: how far the lesion-map
# recovery coefficient (RC) deviates from the ideal 1.0 in kidneys and bone-met
# lesions, plus global denoising error (body NMAE). A missing VOI (NaN RC)
# contributes zero penalty so patients without a lesion do not skew the
# search. The term weights live in config.optimization.objective_weights so
# they are stored with every trial and can be ablated without code edits.

# (search_space attr, optuna param name, target attr on losses.pvc). Each is an
# optional float sub-loss weight suggested only when the search space sets it.
_PVC_WEIGHT_SPECS: tuple[tuple[str, str, str], ...] = (
    ("pvc_l1_body_weight", "pvc_l1_body_weight", "weight_l1_body"),
    ("pvc_l1_other_weight", "pvc_l1_other_weight", "weight_l1_other"),
    ("pvc_l1_kidney_weight", "pvc_l1_kidney_weight", "weight_l1_kidney"),
    ("pvc_l1_lesion_weight", "pvc_l1_lesion_weight", "weight_l1_lesion"),
    ("pvc_l2_body_weight", "pvc_l2_body_weight", "weight_l2_body"),
    ("pvc_l2_other_weight", "pvc_l2_other_weight", "weight_l2_other"),
    ("pvc_l2_kidney_weight", "pvc_l2_kidney_weight", "weight_l2_kidney"),
    ("pvc_l2_lesion_weight", "pvc_l2_lesion_weight", "weight_l2_lesion"),
    ("pvc_false_hotspot_weight", "pvc_false_hotspot_weight", "weight_false_hotspot"),
    ("rc_loss_weight", "rc_loss_weight", "weight_rc"),
    ("pvc_boundary_rmse_weight", "pvc_boundary_rmse_weight", "weight_boundary_rmse"),
    ("pvc_gradient_weight", "pvc_gradient_weight", "weight_gradient"),
    (
        "pvc_gaussblurred_gradient_weight",
        "pvc_gaussblurred_gradient_weight",
        "weight_gaussblurred_gradient",
    ),
    (
        "pvc_activity_conservation_weight",
        "pvc_activity_conservation_weight",
        "weight_activity_conservation",
    ),
    (
        "pvc_masked_gradient_weight",
        "pvc_masked_gradient_weight",
        "weight_masked_gradient",
    ),
    (
        "pvc_metabolic_fidelity_weight",
        "pvc_metabolic_fidelity_weight",
        "weight_metabolic_fidelity",
    ),
    (
        "pvc_focal_frequency_weight",
        "pvc_focal_frequency_weight",
        "weight_focal_frequency",
    ),
)

# (search_space attr, optuna param name, target attr on the model config). Each
# is an optional integer model hyperparameter, applied only when present.
# model_num_filters/model_num_blocks are handled separately by
# _suggest_architecture_size (coupled sampling + memory-frontier clamp).
_MODEL_INT_SPECS: tuple[tuple[str, str, str], ...] = (
    ("model_num_layers", "model_num_layers", "num_layers"),
    ("model_num_heads", "model_num_heads", "num_heads"),
    ("model_window_size", "model_window_size", "window_size"),
    ("model_state_dim", "model_state_dim", "state_dim"),
    ("model_expansion_factor", "model_expansion_factor", "expansion_factor"),
)


class SearchSpaceMixin(FeasibilityMixin):
    """Sample every searched parameter and apply it to the trial's config."""

    @staticmethod
    def _suggest_float(
        trial: optuna.Trial,
        name: str,
        min_value: float,
        max_value: float,
        *,
        log: bool,
        step: float | None,
    ) -> float:
        """Suggest a float hyperparameter with optional log scale and step."""
        if step is None:
            return trial.suggest_float(name, min_value, max_value, log=log)
        return trial.suggest_float(name, min_value, max_value, step=step, log=log)

    @staticmethod
    def _apply_if_present(target: object, attribute: str, value: int) -> None:
        """Set an attribute on target if it exists."""
        if hasattr(target, attribute):
            setattr(target, attribute, value)

    def _suggest_regularization(
        self,
        trial: optuna.Trial,
        trial_config: ExperimentConfig,
    ) -> None:
        """Sample optimizer type and weight decay, when the study asks for them.

        Null ranges keep the composed ``training`` values for every trial, so
        adding these dimensions to one study does not start varying the
        regulariser in an architecture-only search.
        """
        search = trial_config.optimization.search_space
        if search.optimizer_type_choices is not None:
            # Optuna hands back a broad type; the field is a Literal and the
            # choices are validated as one by the schema, so the narrowing is
            # safe and keeps an unbuildable name from ever reaching the config.
            trial_config.training.optimizer_type = cast(
                'Literal["adam", "adamw"]',
                trial.suggest_categorical(
                    "optimizer_type", search.optimizer_type_choices
                ),
            )
        if search.weight_decay is not None:
            trial_config.training.weight_decay = self._suggest_float(
                trial,
                "weight_decay",
                search.weight_decay.min,
                search.weight_decay.max,
                log=search.weight_decay.log,
                step=search.weight_decay.step,
            )

    def _suggest_and_apply_search_space(
        self,
        trial: optuna.Trial,
        trial_config: ExperimentConfig,
    ) -> None:
        """Apply configured search space suggestions to a trial config."""
        search = trial_config.optimization.search_space

        trial_config.training.learning_rate = self._suggest_float(
            trial,
            "learning_rate",
            search.learning_rate.min,
            search.learning_rate.max,
            log=search.learning_rate.log,
            step=search.learning_rate.step,
        )
        self._suggest_regularization(trial, trial_config)
        # Only suggested when the study asks for them; otherwise the composed
        # ``losses`` values stand for every trial. See the note on
        # OptimizationSearchSpaceConfig.pvc_weight — sampling these implicitly
        # is what let an architecture-only search vary its loss too.
        for weight_attr in ("pvc_weight", "dice_weight"):
            spec = getattr(search, weight_attr)
            if spec is not None:
                setattr(
                    trial_config.losses,
                    weight_attr,
                    self._suggest_float(
                        trial,
                        weight_attr,
                        spec.min,
                        spec.max,
                        log=spec.log,
                        step=spec.step,
                    ),
                )

        if search.lr_scheduler_type_choices is not None:
            trial_config.training.lr_scheduler.scheduler_type = (
                trial.suggest_categorical(
                    "lr_scheduler_type", search.lr_scheduler_type_choices
                )
            )

        if search.warmup_fraction is not None:
            warmup_fraction = self._suggest_float(
                trial,
                "warmup_fraction",
                search.warmup_fraction.min,
                search.warmup_fraction.max,
                log=search.warmup_fraction.log,
                step=search.warmup_fraction.step,
            )
            trial_config.training.lr_scheduler.warmup_epochs = max(
                1, round(warmup_fraction * trial_config.training.num_epochs)
            )

        if search.lr_scheduler_pct_start is not None:
            # The warm-up knob OneCycleLR actually reads (trainer.py builds it
            # with pct_start; warmup_epochs above only reaches warmup_cosine).
            trial_config.training.lr_scheduler.pct_start = self._suggest_float(
                trial,
                "lr_scheduler_pct_start",
                search.lr_scheduler_pct_start.min,
                search.lr_scheduler_pct_start.max,
                log=search.lr_scheduler_pct_start.log,
                step=search.lr_scheduler_pct_start.step,
            )

        if search.batch_size_choices is not None:
            trial_config.training.batch_size = trial.suggest_categorical(
                "batch_size", search.batch_size_choices
            )

        model_cfg = getattr(trial_config.model, str(trial_config.model.name), None)
        patch_choices = search.resolved_patch_size_choices(
            base_num_blocks=getattr(model_cfg, "num_blocks", None)
        )
        if patch_choices:
            sz = trial.suggest_categorical("patch_size", patch_choices)
            trial_config.training.patch_size = sz
            trial_config.cropping.patch_size = (sz, sz, sz)

        if search.cropping_strategy_choices is not None:
            trial_config.cropping.strategy = trial.suggest_categorical(
                "cropping_strategy", search.cropping_strategy_choices
            )

        if search.gradient_clip_norm is not None:
            trial_config.training.gradient_clip_norm = self._suggest_float(
                trial,
                "gradient_clip_norm",
                search.gradient_clip_norm.min,
                search.gradient_clip_norm.max,
                log=search.gradient_clip_norm.log,
                step=search.gradient_clip_norm.step,
            )

        self._suggest_pvc_weights(trial, search, trial_config.losses.pvc)

        selected_model_config = getattr(
            trial_config.model,
            str(trial_config.model.name),
            None,
        )
        if selected_model_config is None:
            return

        self._suggest_architecture_size(
            trial, search, selected_model_config, trial_config
        )
        self._suggest_model_int_params(trial, search, selected_model_config)

        if search.model_use_batchnorm_choices is not None and hasattr(
            selected_model_config,
            "use_batchnorm",
        ):
            selected_model_config.use_batchnorm = trial.suggest_categorical(
                "model_use_batchnorm",
                search.model_use_batchnorm_choices,
            )

        if search.model_activation_choices is not None and hasattr(
            selected_model_config,
            "activation",
        ):
            selected_model_config.activation = trial.suggest_categorical(
                "model_activation",
                search.model_activation_choices,
            )

    def _suggest_pvc_weights(
        self,
        trial: optuna.Trial,
        search: object,
        pvc: object,
    ) -> None:
        """Apply every configured optional PVC sub-loss weight in one pass."""
        for spec_attr, param_name, target in _PVC_WEIGHT_SPECS:
            spec = getattr(search, spec_attr)
            if spec is not None:
                setattr(
                    pvc,
                    target,
                    self._suggest_float(
                        trial,
                        param_name,
                        spec.min,
                        spec.max,
                        log=spec.log,
                        step=spec.step,
                    ),
                )

    @staticmethod
    def _memory_safe_filters_high(
        trial: optuna.Trial,
        blocks: int,
        low: int,
        high: int,
        step: int,
        my_vram_gb: float | None,
        patch: int,
        batch: int,
    ) -> int:
        """Clamp ``high`` below any filter count already proven infeasible here.

        Uses *dominance*, not a scalar footprint proxy. A recorded OOM at
        ``(f, b, p, bs)`` constrains the current candidate only when that point
        is no larger on every other axis (``b <= blocks``, ``p <= patch``,
        ``bs <= batch``); memory is monotone non-decreasing in each axis, so
        under that condition any ``num_filters >= f`` must OOM too, and the
        highest safe suggestion is one grid step below ``f``.

        The previous version compared the scalar ``filters * 2**blocks``
        (bottleneck channel count) across *all* recorded OOMs. That understates
        the wide-and-shallow corner badly — parameters grow as
        ``filters**2 * 4**blocks`` while the level-0 activations
        (``filters * patch**3 * batch``, the dominant term at a 192-cubed patch)
        do not shrink with depth at all — so a single OOM at 256 filters x 2
        blocks recorded a *smaller* budget than a feasible 96x4 and clamped
        every deeper architecture in the study down to ``low`` for good. On
        search_arch_v7 that would have deleted the 96x4 region v5's winner
        lives in, permanently, from the second trial onward.

        A fleet can be heterogeneous (e.g. a workstation used to pre-explore
        the space, then a cluster with far more VRAM continuing the same
        study): an OOM record only binds a suggestion if the machine that hit
        it had *at least as much* memory as the one suggesting now — a
        smaller-VRAM failure proves nothing about a bigger-VRAM machine's
        ceiling. A record with unknown VRAM (or an unknown current device) is
        kept, matching the original single-fleet behaviour.
        """
        candidate = {"blocks": blocks, "patch": patch, "batch": batch}
        dominating_filters = [
            point["filters"]
            for past in trial.study.get_trials(deepcopy=False)
            if (point := SearchSpaceMixin._oom_point(past, candidate, my_vram_gb))
            is not None
            and all(point[axis] <= candidate[axis] for axis in candidate)
        ]
        if not dominating_filters:
            return high
        safe_filters = min(dominating_filters) - step
        safe_filters -= (safe_filters - low) % step  # snap down to the step grid
        if safe_filters < low:
            # The recorded OOM point proves the whole offered range infeasible.
            # Silently returning `low` turned suggest_int into a SINGLE-POINT
            # distribution — the width axis of the architecture search died for
            # the rest of the study, on every worker that resumed the journal,
            # with no log line and no user_attr. That is a study-configuration
            # problem (or a bogus OOM record), not something to round away.
            logger.error(
                "Memory-clamp floor reached: an OOM at filters=%d makes the "
                "whole offered range %d..%d infeasible for this depth. "
                "Pruning this trial instead of collapsing model_num_filters to "
                "a constant — lower optimization.search_space.model_num_filters"
                ".min, or check whether that OOM record is a host-RAM failure "
                "misattributed to the GPU.",
                min(dominating_filters),
                low,
                high,
            )
            raise optuna.exceptions.TrialPruned
        return max(low, min(high, safe_filters))

    @staticmethod
    def _oom_point(
        past: optuna.trial.FrozenTrial,
        candidate: dict[str, int],
        my_vram_gb: float | None,
    ) -> dict[str, int] | None:
        """The (filters, blocks, patch, batch) point a past trial OOMed at.

        ``None`` when the trial was not an OOM prune, when its OOM happened on a
        machine with less VRAM than the one asking (a smaller-VRAM failure
        proves nothing about a bigger-VRAM ceiling), or when no architecture can
        be recovered from it at all.

        Records written before the dominance clamp carry no point attr, so they
        fall back to ``params``, which hold filters/blocks only; patch and batch
        are then assumed equal to the candidate's. That is exactly the
        assumption the old scalar proxy made, and every study predating this
        pinned both.
        """
        if not past.user_attrs.get(_INFEASIBLE_OOM_ATTR):
            return None
        past_vram = past.user_attrs.get(_INFEASIBLE_OOM_VRAM_ATTR)
        if not (my_vram_gb is None or past_vram is None or past_vram >= my_vram_gb):
            return None

        point = past.user_attrs.get(_INFEASIBLE_OOM_POINT_ATTR)
        if isinstance(point, dict) and all(
            point.get(axis) is not None for axis in _INFEASIBLE_OOM_AXES
        ):
            return {axis: int(point[axis]) for axis in _INFEASIBLE_OOM_AXES}

        if "model_num_filters" not in past.params:
            return None
        return {
            "filters": int(past.params["model_num_filters"]),
            "blocks": int(past.params.get("model_num_blocks", candidate["blocks"])),
            "patch": candidate["patch"],
            "batch": candidate["batch"],
        }

    def _suggest_architecture_size(
        self,
        trial: optuna.Trial,
        search: object,
        model_cfg: object,
        trial_config: ExperimentConfig,
    ) -> None:
        """Suggest model_num_blocks then model_num_filters, coupled + memory-clamped.

        Depth is suggested first so filters can react to it: below
        ``model_num_filters_wide_max_blocks`` a shallow net can afford the
        wider ``model_num_filters_wide`` range, otherwise it uses the normal
        ``model_num_filters`` range. Either way the resulting upper bound is
        then clamped to whatever this machine's VRAM tier has already learned
        is safe via ``_memory_safe_filters_high``.
        """
        blocks_spec = getattr(search, "model_num_blocks", None)
        blocks = getattr(model_cfg, "num_blocks", None)
        if blocks_spec is not None:
            blocks = trial.suggest_int(
                "model_num_blocks",
                blocks_spec.min,
                blocks_spec.max,
                step=blocks_spec.step,
                log=blocks_spec.log,
            )
            self._apply_if_present(model_cfg, "num_blocks", blocks)

        filters_spec = getattr(search, "model_num_filters", None)
        wide_spec = getattr(search, "model_num_filters_wide", None)
        wide_max_blocks = getattr(search, "model_num_filters_wide_max_blocks", None)
        if (
            wide_spec is not None
            and blocks is not None
            and wide_max_blocks is not None
            and blocks <= wide_max_blocks
        ):
            filters_spec = wide_spec
        if filters_spec is None:
            return

        high = filters_spec.max
        # The dominance clamp narrows `high` from recorded OOMs, which changes
        # this parameter's support between trials — the exact defect that got
        # model_num_filters_wide removed (TPE fits its estimator against the
        # CURRENT trial's bounds). It is worth that cost only as a last line of
        # defence. With the memory guard on there is a better one: infeasible
        # points are refused up front and reported as constraint violations, so
        # the clamp is switched off and the support stays fixed.
        guard = _memory_guard(trial_config)
        guard_active = guard is not None and guard.enabled
        if blocks is not None and not guard_active:
            my_vram_gb = self._current_vram_gb(self._trial_device(trial_config))
            high = self._memory_safe_filters_high(
                trial,
                blocks,
                filters_spec.min,
                high,
                filters_spec.step,
                my_vram_gb,
                patch=trial_config.training.patch_size,
                batch=trial_config.training.batch_size,
            )
        filters = trial.suggest_int(
            "model_num_filters",
            filters_spec.min,
            high,
            step=filters_spec.step,
            log=filters_spec.log,
        )
        self._apply_if_present(model_cfg, "num_filters", filters)

    def _suggest_model_int_params(
        self,
        trial: optuna.Trial,
        search: object,
        model_cfg: object,
    ) -> None:
        """Apply every configured optional integer model hyperparameter."""
        for spec_attr, param_name, target in _MODEL_INT_SPECS:
            spec = getattr(search, spec_attr)
            if spec is not None:
                self._apply_if_present(
                    model_cfg,
                    target,
                    trial.suggest_int(
                        param_name,
                        spec.min,
                        spec.max,
                        step=spec.step,
                        log=spec.log,
                    ),
                )
