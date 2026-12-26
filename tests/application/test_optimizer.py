"""Unit tests for the hyperparameter optimization use-case."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import optuna
import pytest

from spectro_nn.application.optimizer import Optimizer, _update_best_metrics
from spectro_nn.application.optimizer_feasibility import trial_constraints
from spectro_nn.application.trainer import StepTimeBudgetError
from spectro_nn.config.experiment import (
    FloatSearchSpaceConfig,
    IntSearchSpaceConfig,
    OptimizationSearchSpaceConfig,
    PVCLossConfig,
    SwinFIRConfig,
    UnetConfig,
)
from spectro_nn.core.results import TrainingResult


class TestOptimizer:
    def test_optimizer_initialization(self) -> None:
        """Optimizer should accept and store dependencies."""
        trainer = MagicMock()
        evaluator = MagicMock()
        optimization_port = MagicMock()
        tracking_port = MagicMock()

        optimizer = Optimizer(
            trainer=trainer,
            evaluator=evaluator,
            optimization_port=optimization_port,
            tracking_port=tracking_port,
        )

        assert optimizer._trainer is trainer
        assert optimizer._evaluator is evaluator
        assert optimizer._optimization_port is optimization_port
        assert optimizer._tracking_port is tracking_port

    def test_optimizer_raises_when_optimization_disabled(self) -> None:
        """Optimizer.run should raise when optimization is not enabled."""
        trainer = MagicMock()
        evaluator = MagicMock()
        optimization_port = MagicMock()
        tracking_port = MagicMock()

        optimizer = Optimizer(
            trainer=trainer,
            evaluator=evaluator,
            optimization_port=optimization_port,
            tracking_port=tracking_port,
        )

        config = MagicMock()
        config.optimization.enabled = False

        with pytest.raises(AssertionError):
            optimizer.run(config)

    def test_optimizer_calls_optimization_port_optimize(self) -> None:
        """Optimizer should call optimization_port.optimize with objective."""
        trainer = MagicMock()
        evaluator = MagicMock()
        optimization_port = MagicMock()
        optimization_port.optimize.return_value = {"learning_rate": 0.001}
        tracking_port = MagicMock()

        optimizer = Optimizer(
            trainer=trainer,
            evaluator=evaluator,
            optimization_port=optimization_port,
            tracking_port=tracking_port,
        )

        config = MagicMock()
        config.optimization.enabled = True
        config.optimization.enabled = True
        config.optimization.n_trials = 5
        config.optimization.study_name = "test-study"

        optimizer.run(config)
        optimization_port.optimize.assert_called_once()

    def test_optimizer_logs_best_params_to_tracking(self) -> None:
        """Optimizer should log best params to tracking after optimization."""
        trainer = MagicMock()
        evaluator = MagicMock()
        optimization_port = MagicMock()
        best_params = {"learning_rate": 0.001, "pvc_weight": 1.5}
        optimization_port.optimize.return_value = best_params
        tracking_port = MagicMock()

        optimizer = Optimizer(
            trainer=trainer,
            evaluator=evaluator,
            optimization_port=optimization_port,
            tracking_port=tracking_port,
        )

        config = MagicMock()
        config.optimization.enabled = True
        config.optimization.n_trials = 1
        config.optimization.study_name = "test-study"

        optimizer.run(config)

        # Verify tracking was used
        assert tracking_port.start_run.called
        assert tracking_port.log_params.called
        assert tracking_port.end_run.called

    def test_optimizer_applies_search_space_to_trial_config(self) -> None:
        """Optimizer objective should apply suggested params into trial config."""

        class FakeTrial:
            # _memory_safe_filters_high scans study history for OOM-tagged
            # trials; no trials recorded means the clamp is a no-op.
            study = MagicMock(get_trials=MagicMock(return_value=[]))

            def suggest_float(
                self,
                name: str,
                _min: float,
                _max: float,
                *,
                log: bool = False,
                step: float | None = None,
            ) -> float:
                _ = (log, step)
                values = {
                    "learning_rate": 0.0005,
                    "pvc_weight": 1.3,
                    "dice_weight": 0.7,
                    "rc_loss_weight": 2.2,
                }
                return values[name]

            def suggest_int(
                self,
                name: str,
                _min: int,
                _max: int,
                *,
                step: int = 1,
                log: bool = False,
            ) -> int:
                _ = (step, log)
                values = {
                    "model_num_filters": 96,
                    "model_num_blocks": 5,
                }
                return values[name]

            def suggest_categorical(self, name: str, _choices: list[bool]) -> bool:
                assert name == "model_use_batchnorm"
                return False

            def report(self, _value: float, step: int) -> None:
                assert step >= 0

            def should_prune(self) -> bool:
                return False

            def set_user_attr(self, _key: str, _value: float) -> None:
                pass

        trainer = MagicMock()
        train_result = MagicMock()
        train_result.train_loss = 0.123
        trainer.run.return_value = train_result

        evaluator = MagicMock()
        eval_result = MagicMock()
        eval_result.dice = 0.8
        eval_result.ssim = 0.9
        eval_result.psnr = 20.0
        eval_result.vaa = 90.0
        # Real organ metrics so the objective resolves to a real float (a bare
        # MagicMock leaks into the %.6f objective log and errors once a handler
        # formats eagerly, making the test order-dependent).
        eval_result.organ_metrics_mean = {
            "kidney": {"rc_lesionmap": 1.0},
            "lesion": {"rc_lesionmap": 1.0},
            "body": {"nmae": 0.0},
        }
        evaluator.run.return_value = eval_result

        optimization_port = MagicMock()

        def optimize_side_effect(
            objective: object,
            n_trials: int,
            timeout: float | None = None,
        ) -> dict[str, float]:
            assert n_trials == 1
            objective(FakeTrial())
            return {"learning_rate": 0.0005}

        optimization_port.optimize.side_effect = optimize_side_effect
        tracking_port = MagicMock()

        optimizer = Optimizer(
            trainer=trainer,
            evaluator=evaluator,
            optimization_port=optimization_port,
            tracking_port=tracking_port,
        )

        config = MagicMock()
        config.optimization.enabled = True
        config.optimization.n_trials = 1
        config.optimization.study_name = "test-study"
        # CPU short-circuits the GPU pre-flight probe, and no fixed-weight
        # pruning ruler is under test here.
        config.runtime.device = "cpu"
        config.optimization.prune_reference_loss = None
        # Real weight floats so the objective resolves to a real float instead
        # of a MagicMock leaking into the %.6f objective log (order-dependent).
        config.optimization.objective_weights.kidney_rc = 1.0
        config.optimization.objective_weights.lesion_rc = 1.0
        config.optimization.objective_weights.kidney_rc_hotcore = 0.0
        config.optimization.objective_weights.lesion_rc_hotcore = 0.0
        config.optimization.objective_weights.kidney_cnr_match = 0.0
        config.optimization.objective_weights.lesion_cnr_match = 0.0
        config.optimization.objective_weights.body_nmae = 1.0
        config.optimization.objective_weights.global_nmae = 0.0
        config.optimization.objective_weights.background = 0.0

        search = MagicMock()
        search.learning_rate.min = 1e-5
        search.learning_rate.max = 1e-2
        search.learning_rate.log = True
        search.learning_rate.step = None
        search.pvc_weight.min = 0.1
        search.pvc_weight.max = 2.0
        search.pvc_weight.log = False
        search.pvc_weight.step = None
        search.dice_weight.min = 0.1
        search.dice_weight.max = 2.0
        search.dice_weight.log = False
        search.dice_weight.step = None
        search.rc_loss_weight.min = 0.1
        search.rc_loss_weight.max = 4.0
        search.rc_loss_weight.log = False
        search.rc_loss_weight.step = None
        search.pvc_gradient_weight = None
        search.pvc_gaussblurred_gradient_weight = None
        search.pvc_boundary_rmse_weight = None
        search.pvc_activity_conservation_weight = None
        search.pvc_masked_gradient_weight = None
        # Optional fields not exercised here; None so they are skipped instead
        # of resolving to truthy MagicMock auto-attributes.
        # (Regularisation has its own test: TestRegularisationSearchSpace.)
        search.weight_decay = None
        search.optimizer_type_choices = None
        search.lr_scheduler_type_choices = None
        search.warmup_fraction = None
        search.lr_scheduler_pct_start = None
        search.batch_size_choices = None
        search.gradient_clip_norm = None
        search.resolved_patch_size_choices.return_value = None
        search.cropping_strategy_choices = None
        search.pvc_l1_body_weight = None
        search.pvc_l1_other_weight = None
        search.pvc_l1_kidney_weight = None
        search.pvc_l1_lesion_weight = None
        search.pvc_l2_body_weight = None
        search.pvc_l2_other_weight = None
        search.pvc_l2_kidney_weight = None
        search.pvc_l2_lesion_weight = None
        search.pvc_false_hotspot_weight = None
        search.pvc_metabolic_fidelity_weight = None
        search.pvc_focal_frequency_weight = None
        search.model_num_filters.min = 32
        search.model_num_filters.max = 128
        search.model_num_filters.step = 32
        search.model_num_filters.log = False
        search.model_num_blocks.min = 3
        search.model_num_blocks.max = 6
        search.model_num_blocks.step = 1
        search.model_num_blocks.log = False
        search.model_num_filters_wide = None
        search.model_num_filters_wide_max_blocks = None
        search.model_num_layers = None
        search.model_num_heads = None
        search.model_window_size = None
        search.model_state_dim = None
        search.model_expansion_factor = None
        search.model_use_batchnorm_choices = [True, False]
        search.model_activation_choices = None
        config.optimization.search_space = search

        config.training.learning_rate = 0.001
        config.losses.pvc_weight = 1.0
        config.losses.dice_weight = 1.0
        config.losses.pvc.weight_rc = 1.0
        config.evaluation.val_after_training = True
        config.evaluation.final_test_after_training = True
        config.model.name = "unet"
        config.model.unet.num_filters = 64
        config.model.unet.num_blocks = 4
        config.model.unet.use_batchnorm = True

        optimizer.run(config)

        trial_config = trainer.run.call_args[0][0]
        assert trial_config.training.learning_rate == 0.0005
        assert trial_config.losses.pvc.weight_rc == 2.2
        assert trial_config.model.unet.num_filters == 96
        assert trial_config.model.unet.num_blocks == 5
        assert trial_config.model.unet.use_batchnorm is False

    def test_objective_prunes_trial_on_cuda_oom(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A CUDA OOM during training prunes the trial instead of crashing."""
        import optuna
        import torch

        trainer = MagicMock()
        trainer.run.side_effect = torch.cuda.OutOfMemoryError("out of memory")
        evaluator = MagicMock()
        optimization_port = MagicMock()
        tracking_port = MagicMock()

        optimizer = Optimizer(
            trainer=trainer,
            evaluator=evaluator,
            optimization_port=optimization_port,
            tracking_port=tracking_port,
        )
        # Focused test: skip the search-space suggestion machinery.
        monkeypatch.setattr(
            optimizer, "_suggest_and_apply_search_space", lambda *a, **k: None
        )

        class FakeTrial:
            number = 0

            def report(self, *_args: object, **_kwargs: object) -> None:
                pass

            def should_prune(self) -> bool:
                return False

            def set_user_attr(self, *_args: object, **_kwargs: object) -> None:
                pass

        captured: dict[str, bool] = {}

        def optimize_side_effect(
            objective: object, n_trials: int, timeout: float | None = None
        ) -> dict[str, float]:
            try:
                objective(FakeTrial())
            except optuna.exceptions.TrialPruned:
                captured["pruned"] = True
            return {}

        optimization_port.optimize.side_effect = optimize_side_effect

        config = MagicMock()
        config.optimization.enabled = True
        config.optimization.n_trials = 1
        config.optimization.study_name = "test-study"
        # CPU short-circuits the GPU pre-flight probe, so the OOM this test
        # raises comes from the training call it is actually about.
        config.runtime.device = "cpu"

        optimizer.run(config)

        assert captured.get("pruned") is True
        trainer.run.assert_called_once()

    def test_trials_never_register_a_catalog_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Each trial trains with tracking.register_model disabled.

        The catalog holds finished models; a trial's checkpoint is deleted the
        moment the trial ends, so it must not produce a model row.
        """
        trainer = MagicMock()
        trainer.run.side_effect = RuntimeError("stop after the config is captured")
        optimization_port = MagicMock()

        optimizer = Optimizer(
            trainer=trainer,
            evaluator=MagicMock(),
            optimization_port=optimization_port,
            tracking_port=MagicMock(),
        )
        monkeypatch.setattr(
            optimizer, "_suggest_and_apply_search_space", lambda *a, **k: None
        )

        class FakeTrial:
            number = 3

            def report(self, *_args: object, **_kwargs: object) -> None:
                pass

            def should_prune(self) -> bool:
                return False

        def optimize_side_effect(
            objective: object, n_trials: int, timeout: float | None = None
        ) -> dict[str, float]:
            with pytest.raises(RuntimeError):
                objective(FakeTrial())
            return {}

        optimization_port.optimize.side_effect = optimize_side_effect

        config = MagicMock()
        config.optimization.enabled = True
        config.optimization.n_trials = 1
        config.optimization.study_name = "test-study"
        config.runtime.device = "cpu"
        config.tracking.register_model = True

        optimizer.run(config)

        trial_config = trainer.run.call_args[0][0]
        assert trial_config.tracking.register_model is False
        # The base config the user composed is untouched.
        assert config.tracking.register_model is True

    def test_trials_never_write_a_resume_bundle(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Each trial trains with the latest.pt interval disabled.

        `_cleanup_trial_artifacts` deletes the trial's checkpoint dir at trial
        end and a preempted worker marks its trial PRUNED rather than resuming
        it, so the bundle is write amplification nothing ever reads.
        """
        trainer = MagicMock()
        trainer.run.side_effect = RuntimeError("stop after the config is captured")
        optimization_port = MagicMock()

        optimizer = Optimizer(
            trainer=trainer,
            evaluator=MagicMock(),
            optimization_port=optimization_port,
            tracking_port=MagicMock(),
        )
        monkeypatch.setattr(
            optimizer, "_suggest_and_apply_search_space", lambda *a, **k: None
        )

        class FakeTrial:
            number = 3

            def report(self, *_args: object, **_kwargs: object) -> None:
                pass

            def should_prune(self) -> bool:
                return False

        def optimize_side_effect(
            objective: object, n_trials: int, timeout: float | None = None
        ) -> dict[str, float]:
            with pytest.raises(RuntimeError):
                objective(FakeTrial())
            return {}

        optimization_port.optimize.side_effect = optimize_side_effect

        config = MagicMock()
        config.optimization.enabled = True
        config.optimization.n_trials = 1
        config.optimization.study_name = "test-study"
        config.runtime.device = "cpu"
        config.training.resume_checkpoint_every = 1

        optimizer.run(config)

        trial_config = trainer.run.call_args[0][0]
        assert trial_config.training.resume_checkpoint_every == 0
        # The base config the user composed is untouched.
        assert config.training.resume_checkpoint_every == 1

    def test_slow_step_becomes_a_constraint_violation_not_a_score(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A wall-clock blowout is infeasibility, not badness.

        The trial must be PRUNED with its overshoot published as a constraint,
        never handed a poor objective value: the architecture fits and trains
        correctly, it is only unrunnable at this speed on this CUDA/cuDNN
        build. Scoring it would teach TPE a shape the objective does not have.
        """
        trainer = MagicMock()
        trainer.run.side_effect = StepTimeBudgetError(
            step=1, elapsed_s=164.0, budget_s=30.0
        )
        optimization_port = MagicMock()

        optimizer = Optimizer(
            trainer=trainer,
            evaluator=MagicMock(),
            optimization_port=optimization_port,
            tracking_port=MagicMock(),
        )
        monkeypatch.setattr(
            optimizer, "_suggest_and_apply_search_space", lambda *a, **k: None
        )

        recorded: dict[str, float] = {}

        class FakeTrial:
            number = 7
            user_attrs = recorded

            def set_user_attr(self, key: str, value: object) -> None:
                recorded[key] = value

            def report(self, *_args: object, **_kwargs: object) -> None:
                pass

            def should_prune(self) -> bool:
                return False

        def optimize_side_effect(
            objective: object, n_trials: int, timeout: float | None = None
        ) -> dict[str, float]:
            with pytest.raises(optuna.exceptions.TrialPruned):
                objective(FakeTrial())
            return {}

        optimization_port.optimize.side_effect = optimize_side_effect

        config = MagicMock()
        config.optimization.enabled = True
        config.optimization.n_trials = 1
        config.optimization.study_name = "test-study"
        config.optimization.multi_objective = False
        config.runtime.device = "cpu"

        optimizer.run(config)

        assert recorded["slow_step_violation_s"] == pytest.approx(134.0)
        assert recorded["slow_step_elapsed_s"] == pytest.approx(164.0)
        # And the constraint reads it back as infeasible on that component.
        frozen = SimpleNamespace(user_attrs=recorded)
        assert trial_constraints(frozen) == (0.0, pytest.approx(134.0))

    def test_run_aborts_worker_on_cuda_context_loss(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A driver fault stops the study and exits non-zero, never prunes.

        A dead CUDA context cannot be recovered in-process; the worker must
        die so the SLURM restart loop relaunches it with a fresh context,
        rather than pruning every remaining trial on a broken GPU.
        """
        from spectro_nn.application.gpu_health import CudaContextLostError

        trainer = MagicMock()
        trainer.run.side_effect = RuntimeError("CUDA driver error: unknown error")
        evaluator = MagicMock()
        optimization_port = MagicMock()
        tracking_port = MagicMock()

        optimizer = Optimizer(
            trainer=trainer,
            evaluator=evaluator,
            optimization_port=optimization_port,
            tracking_port=tracking_port,
        )
        monkeypatch.setattr(
            optimizer, "_suggest_and_apply_search_space", lambda *a, **k: None
        )

        study = MagicMock()

        class FakeTrial:
            number = 0

            def __init__(self) -> None:
                self.study = study

            def report(self, *_args: object, **_kwargs: object) -> None:
                pass

            def should_prune(self) -> bool:
                return False

        captured: dict[str, object] = {}

        def optimize_side_effect(
            objective: object, n_trials: int, timeout: float | None = None
        ) -> dict[str, float]:
            # Mirrors the adapter's catch=(Exception,): the study records the
            # trial as FAILED and returns instead of propagating.
            try:
                objective(FakeTrial())
            except Exception as exc:  # noqa: BLE001
                captured["error"] = exc
            return {}

        optimization_port.optimize.side_effect = optimize_side_effect

        config = MagicMock()
        config.optimization.enabled = True
        config.optimization.n_trials = 1
        config.optimization.study_name = "test-study"
        config.runtime.device = "cpu"

        with pytest.raises(CudaContextLostError):
            optimizer.run(config)

        assert isinstance(captured.get("error"), CudaContextLostError)
        study.stop.assert_called_once()
        tracking_port.start_run.assert_not_called()

    def test_preflight_prune_streak_aborts_worker(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An endless pre-flight prune streak is treated as a dead GPU.

        Backstop for a sticky failure whose message neither the classifier nor
        the health probe recognises: no real search space prunes this many
        architectures in a row before training.
        """
        import optuna
        import torch

        from spectro_nn.application import optimizer_feasibility
        from spectro_nn.application.gpu_health import CudaContextLostError

        optimizer = Optimizer(
            trainer=MagicMock(),
            evaluator=MagicMock(),
            optimization_port=MagicMock(),
            tracking_port=MagicMock(),
        )
        monkeypatch.setattr(
            optimizer_feasibility, "_MAX_CONSECUTIVE_PREFLIGHT_PRUNES", 2
        )
        # The probe is not the subject here: report the context as healthy so
        # only the streak can end the run.
        monkeypatch.setattr(
            optimizer_feasibility, "cuda_context_healthy", lambda _device: True
        )
        monkeypatch.setattr(
            Optimizer, "_trial_device", staticmethod(lambda _cfg: torch.device("cuda"))
        )
        monkeypatch.setattr(
            optimizer_feasibility,
            "build_model",
            MagicMock(side_effect=torch.cuda.OutOfMemoryError("CUDA out of memory")),
        )

        trial_config = MagicMock()
        pruned = 0
        for trial_number in range(3):
            try:
                optimizer._preflight_memory_check(
                    MagicMock(), trial_config, trial_number
                )
            except optuna.exceptions.TrialPruned:
                pruned += 1
            except CudaContextLostError:
                break

        assert pruned == 2


class TestObjectivePenalties:
    """Objective terms must measure the model, not the trial's own loss config."""

    @staticmethod
    def _make_optimizer() -> Optimizer:
        return Optimizer(
            trainer=MagicMock(),
            evaluator=MagicMock(),
            optimization_port=MagicMock(),
            tracking_port=MagicMock(),
        )

    @staticmethod
    def _config(**weight_overrides: float) -> MagicMock:
        names = (
            "kidney_rc",
            "lesion_rc",
            "kidney_rc_hotcore",
            "lesion_rc_hotcore",
            "kidney_rc_voxel",
            "lesion_rc_voxel",
            "body_rc",
            "body_rc_voxel",
            "kidney_cnr_match",
            "lesion_cnr_match",
            "kidney_crc",
            "lesion_crc",
            "body_nmae",
            "global_nmae",
            "background",
            "false_positive",
        )
        # Everything off by default so each test isolates one term.
        weights = SimpleNamespace(
            **{
                **dict.fromkeys(names, 0.0),
                "degenerate_case_penalty": 1.0,
                **weight_overrides,
            }
        )
        config = MagicMock()
        config.optimization.objective_weights = weights
        return config

    def test_false_positive_term_ignores_the_trials_own_loss_weight(self) -> None:
        """The false-hotspot penalty must come from the evaluation metric.

        PVCLoss returns exactly 0.0 for ``loss_false_hotspot`` whenever the
        trial sampled ``weight_false_hotspot <= 0``. Scoring the objective on
        that component let such a trial collect the whole ``false_positive``
        term for free without predicting fewer false hotspots — an objective
        leak in every study that searches that weight down to 0.
        """
        eval_result = MagicMock()
        eval_result.organ_metrics_mean = {"lesion": {"false_hotspot": 0.4}}
        eval_result.output_metrics_mean = {"nmae": 0.0}
        # What a trial that switched the loss term off reports: a hard zero.
        eval_result.loss_metrics = {"loss_false_hotspot": 0.0}

        _recovery, denoise = self._make_optimizer()._compute_penalties(
            eval_result, self._config(false_positive=1.0)
        )

        assert denoise == pytest.approx(0.4)

    def test_rc_penalty_does_not_let_patients_cancel_out(self) -> None:
        """|1 - mean(RC)| would score a wildly inconsistent model as perfect.

        A cohort of RC 0.5 and RC 1.5 has a mean of exactly 1.0, so the
        cohort-mean formulation reports zero deviation for a model that is 50%
        wrong on every single patient. The per-patient aggregate reports 0.5.
        """
        eval_result = MagicMock()
        eval_result.organ_metrics_mean = {
            "kidney": {"rc_lesionmap": 1.0, "rc_lesionmap_absdev": 0.5}
        }
        eval_result.output_metrics_mean = {"nmae": 0.0}
        eval_result.loss_metrics = {}

        recovery, _denoise = self._make_optimizer()._compute_penalties(
            eval_result, self._config(kidney_rc=1.0)
        )

        assert recovery == pytest.approx(0.5)

    def test_rc_penalty_falls_back_to_cohort_mean_without_absdev(self) -> None:
        """Results predating the per-patient aggregate still score."""
        eval_result = MagicMock()
        eval_result.organ_metrics_mean = {"kidney": {"rc_lesionmap": 0.8}}
        eval_result.output_metrics_mean = {"nmae": 0.0}
        eval_result.loss_metrics = {}

        recovery, _denoise = self._make_optimizer()._compute_penalties(
            eval_result, self._config(kidney_rc=1.0)
        )

        assert recovery == pytest.approx(0.2)


class TestArchitectureSizeSuggestion:
    """Coupled model_num_filters/model_num_blocks suggestion + memory clamp."""

    @staticmethod
    def _make_optimizer() -> Optimizer:
        return Optimizer(
            trainer=MagicMock(),
            evaluator=MagicMock(),
            optimization_port=MagicMock(),
            tracking_port=MagicMock(),
        )

    @staticmethod
    def _oom_trial(
        filters: int,
        blocks: int,
        patch: int = 192,
        batch: int = 4,
        vram_gb: float | None = None,
    ) -> MagicMock:
        """A trial tagged infeasible at a fully specified architecture point."""
        attrs: dict[str, object] = {
            "infeasible_oom": True,
            "infeasible_oom_point": {
                "filters": filters,
                "blocks": blocks,
                "patch": patch,
                "batch": batch,
            },
        }
        if vram_gb is not None:
            attrs["infeasible_oom_vram_gb"] = vram_gb
        return MagicMock(
            user_attrs=attrs,
            params={"model_num_filters": filters, "model_num_blocks": blocks},
        )

    def _clamp(self, trials: list[MagicMock], **kwargs: object) -> int:
        trial = MagicMock()
        trial.study.get_trials.return_value = trials
        defaults = {
            "blocks": 4,
            "low": 64,
            "high": 256,
            "step": 32,
            "my_vram_gb": None,
            "patch": 192,
            "batch": 4,
        }
        return self._make_optimizer()._memory_safe_filters_high(
            trial, **{**defaults, **kwargs}
        )

    def test_deeper_candidate_clamped_below_a_dominated_oom(self) -> None:
        """An OOM at 128x4 bars >=128 filters at every depth >= 4.

        Memory is monotone in depth, so a point that failed at depth 4 must
        also fail at depth 5 — the highest safe suggestion is one grid step
        below the failing width.
        """
        assert self._clamp([self._oom_trial(128, 4)], blocks=5) == 96

    def test_shallower_candidate_not_clamped_by_a_deeper_oom(self) -> None:
        """128 filters failing at depth 4 says nothing about depth 3.

        Depth 3 is strictly smaller on every axis, so it is not dominated and
        the range must stay open.
        """
        assert self._clamp([self._oom_trial(128, 4)], blocks=3) == 256

    def test_wide_shallow_oom_does_not_collapse_the_deep_range(self) -> None:
        """Regression: the wide/shallow corner must not delete deep architectures.

        The old scalar proxy ranked points by ``filters * 2**blocks``, which
        makes 256x2 (=1024) look *cheaper* than 96x4 (=1536) even though the
        level-0 activations (filters * patch**3 * batch) are far larger. One
        OOM at 256x2 therefore clamped every deeper architecture to ``low``,
        deleting the 96x4 region search_arch_v7 exists to explore. Under
        dominance the same record only bars filters >= 256.
        """
        assert self._clamp([self._oom_trial(256, 2)], blocks=4, high=128) == 128

    def test_larger_patch_oom_does_not_bind_a_smaller_patch(self) -> None:
        """An OOM at patch 224 must not clamp a trial training at patch 128."""
        assert self._clamp([self._oom_trial(128, 4, patch=224)], patch=128) == 256

    def test_memory_safe_filters_high_ignores_non_oom_prunes(self) -> None:
        """A Hyperband (performance) prune must not shrink the search space."""
        hyperband_prune = MagicMock(
            user_attrs={}, params={"model_num_filters": 96, "model_num_blocks": 5}
        )
        assert self._clamp([hyperband_prune], blocks=5) == 256

    def test_memory_safe_filters_high_ignores_weaker_machines_oom(self) -> None:
        """A small-VRAM worker's OOM must not clamp a bigger-VRAM worker.

        e.g. pre-exploring the space on a workstation, then continuing the
        same study on a cluster with far more VRAM per GPU.
        """
        weak = self._oom_trial(128, 4, vram_gb=48.0)
        assert self._clamp([weak], blocks=5, my_vram_gb=180.0) == 256

    def test_memory_safe_filters_high_heeds_stronger_machines_oom(self) -> None:
        """A big-VRAM worker's OOM still clamps a smaller-VRAM worker."""
        strong = self._oom_trial(128, 4, vram_gb=180.0)
        assert self._clamp([strong], blocks=5, my_vram_gb=48.0) == 96

    def test_legacy_oom_record_without_point_still_clamps(self) -> None:
        """Records predating the point attr fall back to params.

        Those studies pinned patch and batch, so treating them as equal is the
        same assumption the old scalar proxy made.
        """
        legacy = MagicMock(
            user_attrs={"infeasible_oom": True},
            params={"model_num_filters": 128, "model_num_blocks": 4},
        )
        assert self._clamp([legacy], blocks=5) == 96

    def test_suggest_architecture_size_uses_wide_range_when_shallow(self) -> None:
        """Below the depth threshold, filters sample from the wide range."""
        search = SimpleNamespace(
            model_num_blocks=SimpleNamespace(min=2, max=5, step=1, log=False),
            model_num_filters=SimpleNamespace(min=64, max=128, step=32, log=False),
            model_num_filters_wide=SimpleNamespace(min=64, max=256, step=32, log=False),
            model_num_filters_wide_max_blocks=2,
        )
        model_cfg = SimpleNamespace(num_filters=None, num_blocks=None)
        trial_config = SimpleNamespace(
            runtime=SimpleNamespace(device="cpu"),
            training=SimpleNamespace(patch_size=192, batch_size=4),
        )
        trial = MagicMock()
        trial.study.get_trials.return_value = []
        trial.suggest_int.side_effect = lambda name, low, high, **_kw: (
            2 if name == "model_num_blocks" else high
        )

        self._make_optimizer()._suggest_architecture_size(
            trial, search, model_cfg, trial_config
        )

        assert model_cfg.num_blocks == 2
        assert model_cfg.num_filters == 256  # wide ceiling, not the normal 128

    def test_suggest_architecture_size_uses_normal_range_when_deep(self) -> None:
        """At or above the depth threshold, filters stay on the normal range."""
        search = SimpleNamespace(
            model_num_blocks=SimpleNamespace(min=2, max=5, step=1, log=False),
            model_num_filters=SimpleNamespace(min=64, max=128, step=32, log=False),
            model_num_filters_wide=SimpleNamespace(min=64, max=256, step=32, log=False),
            model_num_filters_wide_max_blocks=2,
        )
        model_cfg = SimpleNamespace(num_filters=None, num_blocks=None)
        trial_config = SimpleNamespace(
            runtime=SimpleNamespace(device="cpu"),
            training=SimpleNamespace(patch_size=192, batch_size=4),
        )
        trial = MagicMock()
        trial.study.get_trials.return_value = []
        trial.suggest_int.side_effect = lambda name, low, high, **_kw: (
            5 if name == "model_num_blocks" else high
        )

        self._make_optimizer()._suggest_architecture_size(
            trial, search, model_cfg, trial_config
        )

        assert model_cfg.num_blocks == 5
        assert model_cfg.num_filters == 128  # normal ceiling, wide range unused


class TestResolveEvalResultSplit:
    """Finding N3: the HPO fallback must score the validation split."""

    @staticmethod
    def _optimizer(evaluator: MagicMock) -> Optimizer:
        return Optimizer(
            trainer=MagicMock(),
            evaluator=evaluator,
            optimization_port=MagicMock(),
            tracking_port=MagicMock(),
        )

    def test_fallback_evaluates_the_validation_split(self) -> None:
        evaluator = MagicMock()
        fresh = MagicMock()
        fresh.vaa, fresh.dice, fresh.ssim = 1.0, 0.5, 0.9
        evaluator.run.return_value = fresh
        train_result = MagicMock()
        train_result.val_metrics = None
        config = MagicMock()

        result = self._optimizer(evaluator)._resolve_eval_result(train_result, config)

        assert result is fresh
        evaluator.run.assert_called_once_with(config, split="val")

    def test_numeric_trainer_metrics_skip_the_fallback(self) -> None:
        evaluator = MagicMock()
        train_result = MagicMock()
        train_result.val_metrics.vaa = 90.0
        train_result.val_metrics.dice = 0.8
        train_result.val_metrics.ssim = 0.9

        optimizer = self._optimizer(evaluator)
        result = optimizer._resolve_eval_result(train_result, MagicMock())

        assert result is train_result.val_metrics
        evaluator.run.assert_not_called()

    def test_evaluator_run_has_no_default_split(self) -> None:
        """The signature itself refuses a split-less call."""
        import inspect

        from spectro_nn.application.evaluator import Evaluator

        param = inspect.signature(Evaluator.run).parameters["split"]
        assert param.kind is inspect.Parameter.KEYWORD_ONLY
        assert param.default is inspect.Parameter.empty


class TestBestMetricsHolder:
    """Which trial's numbers end up in the study's tracking run."""

    @staticmethod
    def _run(scores: list[float], vaas: list[float]) -> dict[str, float] | None:
        holder: dict[str, dict[str, float] | None] = {"metrics": None}
        for i, (score, vaa) in enumerate(zip(scores, vaas, strict=True)):
            _update_best_metrics(
                holder, score, {"vaa": vaa, "dice": 0.5, "train_loss": float(i)}
            )
        return holder["metrics"]

    def test_the_lowest_objective_wins_not_the_highest_vaa(self) -> None:
        """They are different trials, and Optimizer.run logs them together.

        `best_params` is Optuna's lowest-objective trial; the holder fed
        `log_metrics` on the same tracking run. Picking the holder by max VAA
        -- one evaluation metric, not the quantity being minimised -- meant
        that single run described one trial's parameters beside another
        trial's numbers: a model that never existed.
        """
        # Trial 1 has the best (lowest) objective; trial 2 the highest VAA.
        best = self._run(scores=[4.0, 2.0, 9.0], vaas=[10.0, 20.0, 99.0])

        assert best is not None
        assert best["objective"] == pytest.approx(2.0)
        assert best["vaa"] == pytest.approx(20.0)
        assert best["train_loss"] == pytest.approx(1.0)

    def test_a_nan_on_the_first_trial_does_not_latch_the_holder(self) -> None:
        """``nan > x`` and ``x > nan`` are both False.

        compute_vaa returns NaN for a cohort with no relevant voxels, so under
        the max-VAA rule a NaN on trial 0 froze the holder there and no later
        trial could ever displace it -- however much better it scored.
        """
        best = self._run(scores=[5.0, 1.0], vaas=[float("nan"), 80.0])

        assert best is not None
        assert best["objective"] == pytest.approx(1.0)
        assert best["vaa"] == pytest.approx(80.0)

    def test_a_worse_trial_never_displaces_the_best(self) -> None:
        best = self._run(scores=[1.0, 7.0], vaas=[10.0, 99.0])

        assert best is not None
        assert best["objective"] == pytest.approx(1.0)


class TestRegularisationSearchSpace:
    """Weight decay is a search dimension only when a study asks for it.

    Adding a dimension to the schema must not start varying the regulariser
    in every existing study — search_l1_v4 and friends compose no
    ``weight_decay`` range and have to keep sampling exactly what they did.
    """

    def _optimizer(self) -> Optimizer:
        return Optimizer(
            trainer=MagicMock(),
            evaluator=MagicMock(),
            optimization_port=MagicMock(),
            tracking_port=MagicMock(),
        )

    def _config(
        self, weight_decay: object, optimizer_type_choices: object
    ) -> SimpleNamespace:
        return SimpleNamespace(
            training=SimpleNamespace(optimizer_type="adam", weight_decay=0.0),
            optimization=SimpleNamespace(
                search_space=SimpleNamespace(
                    weight_decay=weight_decay,
                    optimizer_type_choices=optimizer_type_choices,
                )
            ),
        )

    def test_null_ranges_leave_the_composed_values_untouched(self) -> None:
        trial = MagicMock()
        config = self._config(None, None)

        self._optimizer()._suggest_regularization(trial, config)

        assert config.training.optimizer_type == "adam"
        assert config.training.weight_decay == 0.0
        trial.suggest_float.assert_not_called()
        trial.suggest_categorical.assert_not_called()

    def test_a_configured_range_is_sampled_and_applied(self) -> None:
        trial = MagicMock()
        trial.suggest_float.return_value = 0.017
        trial.suggest_categorical.return_value = "adamw"
        config = self._config(
            SimpleNamespace(min=1e-6, max=1e-1, log=True, step=None),
            ["adam", "adamw"],
        )

        self._optimizer()._suggest_regularization(trial, config)

        assert config.training.optimizer_type == "adamw"
        assert config.training.weight_decay == pytest.approx(0.017)
        trial.suggest_float.assert_called_once_with(
            "weight_decay", 1e-6, 1e-1, log=True
        )


class TestSwinFIRSearchAxes:
    """The axes search_swinfir adds reach the trial's loss and model config."""

    def _optimizer(self) -> Optimizer:
        return Optimizer(
            trainer=MagicMock(),
            evaluator=MagicMock(),
            optimization_port=MagicMock(),
            tracking_port=MagicMock(),
        )

    def test_new_loss_weights_are_sampled_onto_the_pvc_config(self) -> None:
        # Arrange
        search = OptimizationSearchSpaceConfig(
            pvc_metabolic_fidelity_weight=FloatSearchSpaceConfig(
                min=1e-3, max=1.0, log=True
            ),
            pvc_focal_frequency_weight=FloatSearchSpaceConfig(
                min=0.1, max=100.0, log=True
            ),
        )
        sampled = {
            "pvc_metabolic_fidelity_weight": 0.02,
            "pvc_focal_frequency_weight": 7.5,
        }
        trial = MagicMock()
        trial.suggest_float.side_effect = lambda name, *_, **__: sampled[name]
        pvc = PVCLossConfig()

        # Act
        self._optimizer()._suggest_pvc_weights(trial, search, pvc)

        # Assert
        assert pvc.weight_metabolic_fidelity == pytest.approx(0.02)
        assert pvc.weight_focal_frequency == pytest.approx(7.5)
        assert trial.suggest_float.call_count == 2

    def test_rstb_count_is_sampled_onto_the_selected_swin_config(self) -> None:
        # Arrange
        search = OptimizationSearchSpaceConfig(
            model_num_layers=IntSearchSpaceConfig(min=2, max=4)
        )
        trial = MagicMock()
        trial.suggest_int.return_value = 2
        model_cfg = SwinFIRConfig()

        # Act
        self._optimizer()._suggest_model_int_params(trial, search, model_cfg)

        # Assert
        assert model_cfg.num_layers == 2
        trial.suggest_int.assert_called_once_with(
            "model_num_layers", 2, 4, step=1, log=False
        )

    def test_a_model_without_rstbs_ignores_the_axis(self) -> None:
        # Arrange
        search = OptimizationSearchSpaceConfig(
            model_num_layers=IntSearchSpaceConfig(min=2, max=4)
        )
        trial = MagicMock()
        trial.suggest_int.return_value = 3
        model_cfg = UnetConfig()

        # Act
        self._optimizer()._suggest_model_int_params(trial, search, model_cfg)

        # Assert
        assert not hasattr(model_cfg, "num_layers")


class TestTrialValueIsTheSmoothedSelectionValue:
    """A trial is scored on the number it was selected on, not on one raw pass.

    ``best_model.pt`` is chosen on the median of the last N validation passes;
    the post-training evaluation of that checkpoint is a single raw pass. On
    search_loss_v8b the winner's raw pass sat 0.08 below its smoothed minimum
    while every other finished trial was within 0.013 of its own — the lucky
    dip the smoothing exists to remove had come back through the final score.
    """

    @staticmethod
    def _result(key: str | None, value: float | None) -> TrainingResult:
        return TrainingResult(
            train_loss=0.1, best_selection_metric=value, selection_metric_key=key
        )

    def test_scores_the_smoothed_objective_when_selection_ran_on_it(self) -> None:
        result = self._result("val/objective", 1.277)
        assert Optimizer._selection_scored_value(result, 1.194, 0) == pytest.approx(
            1.277
        )

    def test_falls_back_to_the_raw_pass_when_selection_was_a_loss(self) -> None:
        result = self._result("val/ref/loss_total", 0.02)
        assert Optimizer._selection_scored_value(result, 1.194, 0) == pytest.approx(
            1.194
        )

    def test_falls_back_when_no_pass_produced_a_value(self) -> None:
        result = self._result("val/objective", None)
        assert Optimizer._selection_scored_value(result, 1.194, 0) == pytest.approx(
            1.194
        )

    def test_a_mocked_trainer_result_never_leaks_into_the_value(self) -> None:
        assert Optimizer._selection_scored_value(
            MagicMock(), 1.194, 0
        ) == pytest.approx(1.194)

    def test_the_objective_returns_the_selection_value_and_records_the_raw_pass(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        optimizer = Optimizer(
            trainer=MagicMock(),
            evaluator=MagicMock(),
            optimization_port=MagicMock(),
            tracking_port=MagicMock(),
        )
        eval_result = MagicMock()
        eval_result.vaa, eval_result.dice, eval_result.ssim = 0.5, 0.6, 0.9
        eval_result.objective_terms = {"kidney_rc": 0.02}
        train_result = TrainingResult(
            train_loss=0.1,
            val_metrics=eval_result,
            best_selection_metric=1.277,
            selection_metric_key="val/objective",
        )
        for name, value in {
            "_suggest_and_apply_search_space": None,
            "_memory_guard_check": None,
            "_preflight_memory_check": None,
            "_cleanup_trial_artifacts": None,
            "_free_cuda_memory": None,
            "_train_trial": train_result,
            "_compute_penalties": (0.9, 0.294),
        }.items():
            monkeypatch.setattr(optimizer, name, lambda *a, _v=value, **k: _v)

        attrs: dict[str, object] = {}

        class FakeTrial:
            number = 4

            def set_user_attr(self, key: str, value: object) -> None:
                attrs[key] = value

        config = MagicMock()
        config.optimization.multi_objective = False

        value = optimizer._objective(FakeTrial(), config, {"metrics": None})

        assert value == pytest.approx(1.277)
        assert attrs["final_eval_objective"] == pytest.approx(1.194)
        assert attrs["recovery_penalty"] == pytest.approx(0.9)
        assert attrs["objective_terms"] == {"kidney_rc": 0.02}
