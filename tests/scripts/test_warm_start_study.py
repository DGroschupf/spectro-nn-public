"""The warm start must carry over exactly the trials the restart still trusts.

A restarted study drops an early rung because its verdicts were noise, so the
trials cut there must NOT be copied, while completed trials and trials that
reached the kept rung must arrive with the value the new ASHA rung compares
against — and with the NEW bounds, since TPE keys its grouped search space on
the first distribution it sees per name.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import optuna
import pytest
from optuna.distributions import FloatDistribution
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import FrozenTrial, TrialState, create_trial

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "warm_start_study.py"


def _load_script() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("_warm_start_study", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


warm_start_study = _load_script()

_OLD = {
    "learning_rate": FloatDistribution(5e-6, 2e-4, log=True),
    "pvc_l2_lesion_weight": FloatDistribution(0.0, 2.5),
}


def _trial(
    state: TrialState, value: float, curve: dict[int, float], l2: float
) -> FrozenTrial:
    return create_trial(
        state=state,
        value=value,
        params={"learning_rate": 3e-5, "pvc_l2_lesion_weight": l2},
        distributions=dict(_OLD),
        intermediate_values=curve,
        user_attrs={"recovery_penalty": value / 2},
    )


@pytest.fixture
def source_journal(tmp_path: Path) -> tuple[Path, str]:
    path = tmp_path / "src.journal"
    study = optuna.create_study(
        study_name="src", storage=JournalStorage(JournalFileBackend(str(path)))
    )
    study.add_trial(
        _trial(TrialState.COMPLETE, 1.20, {60: 1.7, 180: 1.10, 299: 1.05}, 2.0)
    )
    study.add_trial(_trial(TrialState.PRUNED, 1.80, {60: 1.8}, 2.4))
    study.add_trial(_trial(TrialState.PRUNED, 1.30, {60: 1.6, 180: 1.30}, 1.0))
    study.add_trial(
        create_trial(
            state=TrialState.FAIL,
            params={"learning_rate": 3e-5, "pvc_l2_lesion_weight": 0.5},
            distributions=dict(_OLD),
            intermediate_values={40: 2.0},
        )
    )
    return path, "src"


@pytest.fixture
def widened_preset(tmp_path: Path) -> Path:
    preset = tmp_path / "opt.yaml"
    preset.write_text(
        "search_space:\n"
        "  learning_rate:\n    min: 0.000005\n    max: 0.0002\n    log: true\n"
        "  pvc_l2_lesion_weight:\n    min: 0.0\n    max: 5.0\n"
        "  search_patch_size: false\n"
    )
    return preset


def _load_target(path: Path) -> optuna.Study:
    return optuna.load_study(
        study_name="dst", storage=JournalStorage(JournalFileBackend(str(path)))
    )


def test_copies_completes_and_rung_reachers_only(
    source_journal: tuple[Path, str], widened_preset: Path, tmp_path: Path
) -> None:
    src, name = source_journal
    dst = tmp_path / "dst.journal"
    report = warm_start_study.warm_start(
        src, name, dst, "dst", rung_step=180, search_space=widened_preset
    )

    assert (report.complete, report.pruned_at_rung) == (1, 1)
    assert (report.dropped_early_pruned, report.dropped_failed) == (1, 1)

    trials = _load_target(dst).trials
    assert [t.state for t in trials] == [TrialState.COMPLETE, TrialState.PRUNED]
    complete, pruned = trials
    assert complete.value == pytest.approx(1.20)
    assert complete.user_attrs["recovery_penalty"] == pytest.approx(0.60)
    assert complete.user_attrs[warm_start_study.SOURCE_NUMBER_ATTR] == 0
    assert complete.user_attrs[warm_start_study.SOURCE_STUDY_ATTR] == "src"
    # A pruned trial's value is its last intermediate, as Optuna records it.
    assert pruned.value == pytest.approx(1.30)
    assert pruned.user_attrs[warm_start_study.SOURCE_NUMBER_ATTR] == 2


def test_rung_entries_carry_the_value_at_the_rung_step(
    source_journal: tuple[Path, str], tmp_path: Path
) -> None:
    src, name = source_journal
    dst = tmp_path / "dst.journal"
    warm_start_study.warm_start(src, name, dst, "dst", rung_step=180, search_space=None)

    complete, pruned = _load_target(dst).trials
    assert complete.system_attrs[warm_start_study.RUNG_KEY] == pytest.approx(1.10)
    assert pruned.system_attrs[warm_start_study.RUNG_KEY] == pytest.approx(1.30)
    # Nothing else from the source's pruner (Hyperband bracket rungs, TPE
    # bookkeeping) leaks across.
    assert set(complete.system_attrs) == {warm_start_study.RUNG_KEY}


def test_no_rungs_leaves_system_attrs_empty(
    source_journal: tuple[Path, str], tmp_path: Path
) -> None:
    src, name = source_journal
    dst = tmp_path / "dst.journal"
    warm_start_study.warm_start(
        src, name, dst, "dst", rung_step=180, search_space=None, with_rungs=False
    )
    assert all(not t.system_attrs for t in _load_target(dst).trials)


def test_rebases_distributions_onto_target_bounds(
    source_journal: tuple[Path, str], widened_preset: Path, tmp_path: Path
) -> None:
    src, name = source_journal
    dst = tmp_path / "dst.journal"
    report = warm_start_study.warm_start(
        src, name, dst, "dst", rung_step=180, search_space=widened_preset
    )

    assert report.rebased_params == ["pvc_l2_lesion_weight"]
    for trial in _load_target(dst).trials:
        assert trial.distributions["pvc_l2_lesion_weight"] == FloatDistribution(
            0.0, 5.0
        )
        # Unchanged bounds are left as they were, including the log flag.
        assert trial.distributions["learning_rate"] == _OLD["learning_rate"]


def test_narrowed_bound_is_refused(
    source_journal: tuple[Path, str], tmp_path: Path
) -> None:
    src, name = source_journal
    preset = tmp_path / "narrow.yaml"
    preset.write_text(
        "search_space:\n  pvc_l2_lesion_weight:\n    min: 0.0\n    max: 1.5\n"
    )
    with pytest.raises(ValueError, match="outside the target bounds"):
        warm_start_study.warm_start(
            src,
            name,
            tmp_path / "dst.journal",
            "dst",
            rung_step=180,
            search_space=preset,
        )


def test_refuses_to_seed_an_existing_study(
    source_journal: tuple[Path, str], tmp_path: Path
) -> None:
    src, name = source_journal
    dst = tmp_path / "dst.journal"
    warm_start_study.warm_start(src, name, dst, "dst", rung_step=180, search_space=None)
    with pytest.raises(FileExistsError):
        warm_start_study.warm_start(
            src, name, dst, "dst", rung_step=180, search_space=None
        )
    assert len(_load_target(dst).trials) == 2


def test_dry_run_writes_nothing(
    source_journal: tuple[Path, str], tmp_path: Path
) -> None:
    src, name = source_journal
    dst = tmp_path / "dst.journal"
    report = warm_start_study.warm_start(
        src, name, dst, "dst", rung_step=180, search_space=None, dry_run=True
    )
    assert report.copied == 2
    assert not dst.exists()


def test_seeded_study_ranks_new_trials_against_copied_rung(
    source_journal: tuple[Path, str], tmp_path: Path
) -> None:
    """The point of the rung entries: ASHA in the new study sees them."""
    src, name = source_journal
    dst = tmp_path / "dst.journal"
    warm_start_study.warm_start(src, name, dst, "dst", rung_step=180, search_space=None)
    study = optuna.create_study(
        study_name="dst",
        storage=JournalStorage(JournalFileBackend(str(dst))),
        load_if_exists=True,
        pruner=optuna.pruners.SuccessiveHalvingPruner(
            min_resource=180, reduction_factor=3
        ),
    )

    def objective(trial: optuna.Trial) -> float:
        trial.suggest_float("learning_rate", 5e-6, 2e-4, log=True)
        trial.suggest_float("pvc_l2_lesion_weight", 0.0, 5.0)
        trial.report(1.25, step=180)  # worse than both copied rung entries
        if trial.should_prune():
            raise optuna.TrialPruned()
        return 1.0

    study.optimize(objective, n_trials=1)
    # Three competitors at the rung (1.10, 1.30, 1.25) with eta 3 keeps only
    # the best; 1.25 is not it.
    assert study.trials[-1].state == TrialState.PRUNED


class TestEnqueueMode:
    """When the objective changed, re-run the best configurations — copy nothing."""

    @pytest.fixture
    def scored_source(self, tmp_path: Path) -> tuple[Path, str]:
        path = tmp_path / "scored.journal"
        study = optuna.create_study(
            study_name="src", storage=JournalStorage(JournalFileBackend(str(path)))
        )
        # (objective, tail): the objective ranking is #1 < #0 < #2, the
        # steady-state ranking #2 < #0 < #1.
        for value, tail, l2 in (
            (1.20, 1.05, 2.0),
            (1.10, 1.15, 1.0),
            (1.30, 1.00, 0.5),
        ):
            study.add_trial(
                _trial(TrialState.COMPLETE, value, {180: 1.4, 260: tail, 299: tail}, l2)
            )
        study.add_trial(_trial(TrialState.PRUNED, 1.8, {60: 1.8}, 2.4))
        return path, "src"

    def test_queues_the_best_by_steady_state_first(
        self, scored_source: tuple[Path, str], tmp_path: Path
    ) -> None:
        src, name = scored_source
        dst = tmp_path / "dst.journal"
        report = warm_start_study.warm_start(
            src, name, dst, "dst", rung_step=180, search_space=None, enqueue=2
        )

        assert report.enqueued == [2, 0]
        assert report.copied == 0
        trials = _load_target(dst).trials
        assert [t.state for t in trials] == [TrialState.WAITING] * 2
        assert trials[0].system_attrs["fixed_params"]["pvc_l2_lesion_weight"] == 0.5
        assert trials[0].user_attrs[warm_start_study.SOURCE_NUMBER_ATTR] == 2
        assert trials[1].user_attrs[warm_start_study.SOURCE_NUMBER_ATTR] == 0

    def test_can_rank_by_objective_instead(
        self, scored_source: tuple[Path, str], tmp_path: Path
    ) -> None:
        src, name = scored_source
        report = warm_start_study.warm_start(
            src,
            name,
            tmp_path / "dst.journal",
            "dst",
            rung_step=180,
            search_space=None,
            enqueue=2,
            rank_by="value",
        )
        assert report.enqueued == [1, 0]

    def test_re_running_does_not_queue_twice(
        self, scored_source: tuple[Path, str], tmp_path: Path
    ) -> None:
        src, name = scored_source
        dst = tmp_path / "dst.journal"
        for _ in range(2):
            warm_start_study.warm_start(
                src, name, dst, "dst", rung_step=180, search_space=None, enqueue=1
            )
        assert len(_load_target(dst).trials) == 1

    def test_queued_configuration_is_what_the_worker_trains_first(
        self, scored_source: tuple[Path, str], tmp_path: Path
    ) -> None:
        src, name = scored_source
        dst = tmp_path / "dst.journal"
        warm_start_study.warm_start(
            src, name, dst, "dst", rung_step=180, search_space=None, enqueue=1
        )
        study = optuna.create_study(
            study_name="dst",
            storage=JournalStorage(JournalFileBackend(str(dst))),
            load_if_exists=True,
        )
        seen: list[float] = []

        def objective(trial: optuna.Trial) -> float:
            trial.suggest_float("learning_rate", 5e-6, 2e-4, log=True)
            seen.append(trial.suggest_float("pvc_l2_lesion_weight", 0.0, 5.0))
            return 1.0

        study.optimize(objective, n_trials=1)
        assert seen == [0.5]
        assert study.trials[0].state == TrialState.COMPLETE

    def test_fixed_parameters_ride_along_on_every_queued_configuration(
        self, scored_source: tuple[Path, str], tmp_path: Path
    ) -> None:
        """A dimension the source never searched is pinned, not sampled.

        search_loss_v8c adds ``weight_decay``; a v8/v8b configuration queued
        without it would get a random decay and stop being a re-run.
        """
        src, name = scored_source
        dst = tmp_path / "dst.journal"
        report = warm_start_study.warm_start(
            src,
            name,
            dst,
            "dst",
            rung_step=180,
            search_space=None,
            enqueue=2,
            fixed={"weight_decay": 1e-6},
        )

        assert report.fixed == {"weight_decay": 1e-6}
        for trial in _load_target(dst).trials:
            fixed = trial.system_attrs["fixed_params"]
            assert fixed["weight_decay"] == 1e-6
            assert fixed["learning_rate"] == 3e-5

    def test_the_cli_parses_and_reports_the_pins(
        self,
        scored_source: tuple[Path, str],
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        src, name = scored_source
        argv = [str(src), name, str(tmp_path / "dst.journal"), "dst", "--enqueue", "1"]

        assert (
            warm_start_study.main([*argv, "--set", "weight_decay=1e-6", "--dry-run"])
            == 0
        )
        assert "weight_decay=1e-06" in capsys.readouterr().out
        assert warm_start_study.main([*argv, "--set", "weight_decay"]) == 1
        assert warm_start_study.main([*argv, "--set", "weight_decay=tiny"]) == 1
        assert (
            warm_start_study.main(
                [
                    str(src),
                    name,
                    str(tmp_path / "x.journal"),
                    "dst",
                    "--set",
                    "weight_decay=1e-6",
                ]
            )
            == 1
        )

    def test_dry_run_queues_nothing(
        self, scored_source: tuple[Path, str], tmp_path: Path
    ) -> None:
        src, name = scored_source
        dst = tmp_path / "dst.journal"
        report = warm_start_study.warm_start(
            src,
            name,
            dst,
            "dst",
            rung_step=180,
            search_space=None,
            enqueue=2,
            dry_run=True,
        )
        assert report.enqueued == [2, 0]
        assert not dst.exists()
