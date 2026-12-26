#!/usr/bin/env python
r"""Seed a new Optuna study from a finished/stopped one's journal.

A restarted search (new study name, new journal, changed pruner or widened
bounds) would otherwise begin with an empty sampler. This copies the trials
that carry real information into the new journal so TPE starts informed and
the ASHA rung already has competitors:

* every COMPLETE trial, with its objective value, params and user attrs;
* every PRUNED trial whose last reported step is >= ``--rung-step``, with its
  last intermediate value as the trial value (what Optuna records natively);
* for both, the intermediate value AT ``--rung-step`` becomes the
  ``completed_rung_0`` system attr, i.e. a SuccessiveHalving rung-0 entry, so
  new trials reaching that rung are ranked against the copied ones. Pass
  ``--no-rungs`` when the selection metric of the new study differs from the
  source's (the values would not be comparable).

Dropped, and reported: FAILed and RUNNING trials, and PRUNED trials cut before
``--rung-step`` (an early rung whose verdict the restart no longer trusts).

Distributions are REBASED onto the target study's bounds when
``--search-space`` names the target's optimization preset: TPE with
``group=True`` keys its search space on the first distribution it sees per
parameter name, so copied trials still carrying the old bounds would pin the
sampler to the old box for the whole study. Only float ``min``/``max``/``log``
entries are rebased; other params keep their source distribution. A copied
value outside the new bounds is an error — this script only supports widening.

Copying scores is only valid while the OBJECTIVE is unchanged. When the new
study scores differently (search_loss_v8 -> v8b), ``--enqueue N`` instead
queues the N best finished source CONFIGURATIONS as the target's first
trials, to be trained again and scored on the new axis; nothing else is
copied. ``--rank-by tail`` (default) orders the source's finished trials by
the mean of their intermediate values from ``--tail-from`` on — the
steady-state selection value — rather than by objective, because a source
whose objective was decided by terms its selection never optimised is better
witnessed by what trained well than by what scored well. ``--set NAME=VALUE``
pins a parameter the source study never had (search_loss_v8c adds
``weight_decay``) on every queued configuration, so the re-run stays a re-run
of that configuration instead of sampling the new axis at random.

Usage:
    python scripts/warm_start_study.py SRC.journal src-study DST.journal dst-study \
        [--search-space configs/hydra/optimization/<preset>.yaml] \
        [--rung-step 180] [--no-rungs] [--dry-run]
    python scripts/warm_start_study.py SRC.journal src-study DST.journal dst-study \
        --enqueue 8 [--rank-by tail|value] [--tail-from 250] [--set NAME=VALUE ...]

In copy mode the destination study must not exist yet (re-running would
double the trials); enqueueing skips configurations already queued. The worker
that later opens the destination with ``load_if_exists: true`` simply
continues from the copied or queued trials.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import optuna
import yaml
from optuna.distributions import BaseDistribution, FloatDistribution
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import FrozenTrial, TrialState, create_trial

RUNG_KEY = "completed_rung_0"
SOURCE_STUDY_ATTR = "warm_start_source_study"
SOURCE_NUMBER_ATTR = "warm_start_source_number"


@dataclass
class WarmStartReport:
    """What was copied and what was dropped, for the summary line."""

    complete: int = 0
    pruned_at_rung: int = 0
    dropped_early_pruned: int = 0
    dropped_failed: int = 0
    dropped_running: int = 0
    rebased_params: list[str] = field(default_factory=list)
    #: Source trial numbers queued for re-evaluation (``--enqueue`` mode).
    enqueued: list[int] = field(default_factory=list)
    #: ``--set`` parameters pinned on every queued configuration.
    fixed: dict[str, float] = field(default_factory=dict)

    @property
    def copied(self) -> int:
        """Trials copied, complete or pruned at a rung."""
        return self.complete + self.pruned_at_rung


def load_float_search_space(preset_path: Path) -> dict[str, FloatDistribution]:
    """Float distributions declared under ``search_space`` in an optimization preset.

    Entries without ``min``/``max`` (categorical lists, boolean switches such
    as ``search_patch_size``) are skipped; the caller keeps the source
    distribution for those.
    """
    raw = yaml.safe_load(preset_path.read_text()) or {}
    space = raw.get("search_space") or {}
    result: dict[str, FloatDistribution] = {}
    for name, spec in space.items():
        if not isinstance(spec, dict) or "min" not in spec or "max" not in spec:
            continue
        result[name] = FloatDistribution(
            low=float(spec["min"]),
            high=float(spec["max"]),
            log=bool(spec.get("log", False)),
        )
    return result


def _rebase_distributions(
    trial: FrozenTrial,
    target_space: dict[str, FloatDistribution],
    report: WarmStartReport,
) -> dict[str, BaseDistribution]:
    """Swap the trial's float distributions for the target study's bounds."""
    rebased: dict[str, BaseDistribution] = {}
    for name, source_dist in trial.distributions.items():
        target_dist = target_space.get(name)
        if target_dist is None or not isinstance(source_dist, FloatDistribution):
            rebased[name] = source_dist
            continue
        value = trial.params[name]
        if not target_dist._contains(target_dist.to_internal_repr(value)):
            raise ValueError(
                f"trial {trial.number}: {name}={value!r} lies outside the target "
                f"bounds [{target_dist.low}, {target_dist.high}] — this script only "
                "supports widening; narrow the bound after the warm start instead"
            )
        if source_dist != target_dist and name not in report.rebased_params:
            report.rebased_params.append(name)
        rebased[name] = target_dist
    return rebased


def _select(trial: FrozenTrial, rung_step: int, report: WarmStartReport) -> bool:
    """Decide whether a source trial carries information worth copying."""
    if trial.state == TrialState.COMPLETE:
        report.complete += 1
        return True
    if trial.state == TrialState.PRUNED:
        last_step = max(trial.intermediate_values) if trial.intermediate_values else -1
        if last_step >= rung_step:
            report.pruned_at_rung += 1
            return True
        report.dropped_early_pruned += 1
        return False
    if trial.state == TrialState.RUNNING:
        report.dropped_running += 1
    else:
        report.dropped_failed += 1
    return False


def _rung_value(trial: FrozenTrial, rung_step: int) -> float | None:
    """The intermediate value reported exactly at the rung step, if any."""
    return trial.intermediate_values.get(rung_step)


def build_seed_trials(
    source: optuna.Study,
    rung_step: int,
    target_space: dict[str, FloatDistribution] | None,
    with_rungs: bool,
) -> tuple[list[FrozenTrial], WarmStartReport]:
    """Turn the source study's informative trials into seed trials."""
    report = WarmStartReport()
    seeds: list[FrozenTrial] = []
    for trial in source.trials:
        if not _select(trial, rung_step, report):
            continue
        distributions = (
            _rebase_distributions(trial, target_space, report)
            if target_space
            else dict(trial.distributions)
        )
        user_attrs = dict(trial.user_attrs)
        user_attrs[SOURCE_STUDY_ATTR] = source.study_name
        user_attrs[SOURCE_NUMBER_ATTR] = trial.number
        system_attrs: dict[str, object] = {}
        rung_value = _rung_value(trial, rung_step)
        if with_rungs and rung_value is not None:
            system_attrs[RUNG_KEY] = rung_value
        if trial.state == TrialState.COMPLETE:
            value = trial.value
        else:
            # Optuna stores a pruned trial's last intermediate as its value.
            _, value = max(trial.intermediate_values.items())
        seeds.append(
            create_trial(
                state=trial.state,
                value=value,
                params=dict(trial.params),
                distributions=distributions,
                user_attrs=user_attrs,
                system_attrs=system_attrs,
                intermediate_values=dict(trial.intermediate_values),
            )
        )
    return seeds, report


def _tail_score(trial: FrozenTrial, tail_from: int) -> float:
    """Mean intermediate value from ``tail_from`` on; the objective if none."""
    tail = [
        value for step, value in trial.intermediate_values.items() if step >= tail_from
    ]
    if tail:
        return sum(tail) / len(tail)
    return float("inf") if trial.value is None else float(trial.value)


def best_source_trials(
    source: optuna.Study, n: int, rank_by: str, tail_from: int
) -> list[FrozenTrial]:
    """The ``n`` best COMPLETE trials of ``source`` under the chosen ranking."""
    complete = [
        t
        for t in source.trials
        if t.state == TrialState.COMPLETE and t.value is not None
    ]
    if rank_by == "value":
        complete.sort(key=lambda t: float(t.value or 0.0))
    elif rank_by == "tail":
        complete.sort(key=lambda t: _tail_score(t, tail_from))
    else:
        raise ValueError(f"unknown ranking {rank_by!r}; expected 'tail' or 'value'")
    return complete[:n]


def _open_target(
    target_journal: Path, target_study: str, direction: str, *, must_be_new: bool
) -> optuna.Study:
    target_journal.parent.mkdir(parents=True, exist_ok=True)
    target_storage = JournalStorage(JournalFileBackend(str(target_journal)))
    existing = {s.study_name for s in optuna.get_all_study_summaries(target_storage)}
    if must_be_new and target_study in existing:
        raise FileExistsError(
            f"study {target_study!r} already exists in {target_journal}; "
            "refusing to add the seed trials twice"
        )
    return optuna.create_study(
        study_name=target_study,
        storage=target_storage,
        direction=direction,
        load_if_exists=not must_be_new,
    )


def warm_start(
    source_journal: Path,
    source_study: str,
    target_journal: Path,
    target_study: str,
    rung_step: int,
    search_space: Path | None,
    with_rungs: bool = True,
    dry_run: bool = False,
    enqueue: int | None = None,
    rank_by: str = "tail",
    tail_from: int = 250,
    fixed: Mapping[str, float] | None = None,
) -> WarmStartReport:
    """Seed ``target_study`` from ``source_study``.

    Copy mode (default): the informative trials with their scores. Enqueue
    mode (``enqueue=N``): only the N best finished configurations, queued as
    WAITING trials to be trained and scored again, each with ``fixed`` laid
    over its parameters (a dimension the source did not search).
    """
    source_storage = JournalStorage(JournalFileBackend(str(source_journal)))
    source = optuna.load_study(study_name=source_study, storage=source_storage)
    if len(source.directions) != 1:
        raise ValueError("multi-objective studies are not supported")
    direction = source.direction.name.lower()

    if enqueue is not None:
        report = WarmStartReport(fixed=dict(fixed or {}))
        chosen = best_source_trials(source, enqueue, rank_by, tail_from)
        report.enqueued = [t.number for t in chosen]
        if dry_run:
            return report
        target = _open_target(
            target_journal, target_study, direction, must_be_new=False
        )
        for trial in chosen:
            target.enqueue_trial(
                {**trial.params, **report.fixed},
                user_attrs={
                    SOURCE_STUDY_ATTR: source.study_name,
                    SOURCE_NUMBER_ATTR: trial.number,
                },
                skip_if_exists=True,
            )
        return report

    target_space = load_float_search_space(search_space) if search_space else None
    seeds, report = build_seed_trials(source, rung_step, target_space, with_rungs)
    if dry_run:
        return report
    target = _open_target(target_journal, target_study, direction, must_be_new=True)
    for seed in seeds:
        target.add_trial(seed)
    return report


def _format_report(
    report: WarmStartReport, rung_step: int, dry_run: bool, enqueue: int | None
) -> str:
    if enqueue is not None:
        verb = "would queue" if dry_run else "queued"
        numbers = ", ".join(f"#{n}" for n in report.enqueued) or "none"
        line = f"{verb} {len(report.enqueued)} source configurations: {numbers}"
        if report.fixed:
            pins = ", ".join(f"{k}={v:g}" for k, v in report.fixed.items())
            line += f" (with {pins})"
        return line
    verb = "would copy" if dry_run else "copied"
    lines = [
        f"{verb} {report.copied} trials: {report.complete} complete, "
        f"{report.pruned_at_rung} pruned at/after step {rung_step}",
        f"dropped: {report.dropped_early_pruned} pruned before step {rung_step}, "
        f"{report.dropped_failed} failed, {report.dropped_running} running",
    ]
    if report.rebased_params:
        lines.append("rebased distributions: " + ", ".join(report.rebased_params))
    return "\n".join(lines)


def parse_fixed_params(items: Sequence[str]) -> dict[str, float]:
    """``NAME=VALUE`` pairs from ``--set``, as floats."""
    fixed: dict[str, float] = {}
    for item in items:
        name, sep, raw = item.partition("=")
        if not sep or not name:
            raise ValueError(f"--set expects NAME=VALUE, got {item!r}")
        try:
            fixed[name] = float(raw)
        except ValueError as exc:
            raise ValueError(f"--set {name}: {raw!r} is not a number") from exc
    return fixed


def main(argv: list[str] | None = None) -> int:
    """Copy finished trials from a source study into a target study."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source_journal", type=Path)
    parser.add_argument("source_study")
    parser.add_argument("target_journal", type=Path)
    parser.add_argument("target_study")
    parser.add_argument(
        "--search-space",
        type=Path,
        default=None,
        help="target optimization preset YAML; float bounds in it replace the "
        "copied trials' distributions (only widening is allowed)",
    )
    parser.add_argument(
        "--rung-step",
        type=int,
        default=180,
        help="step of the target study's first rung; pruned trials cut before "
        "it are dropped, values reported at it become rung entries",
    )
    parser.add_argument(
        "--no-rungs",
        action="store_true",
        help="copy trials without rung entries (selection metric changed)",
    )
    parser.add_argument(
        "--enqueue",
        type=int,
        default=None,
        metavar="N",
        help="instead of copying trials, queue the N best finished source "
        "configurations to be re-run under the target's objective",
    )
    parser.add_argument(
        "--rank-by",
        choices=("tail", "value"),
        default="tail",
        help="--enqueue ranking: steady-state selection value (tail) or objective",
    )
    parser.add_argument(
        "--tail-from",
        type=int,
        default=250,
        help="first step of the steady-state window for --rank-by tail",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="--enqueue only: pin a parameter the source study did not search "
        "(e.g. weight_decay=1e-6) on every queued configuration, so the re-run "
        "stays a re-run instead of sampling the new axis at random",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        fixed = parse_fixed_params(args.set)
        if fixed and args.enqueue is None:
            raise ValueError("--set only applies to --enqueue")
        report = warm_start(
            args.source_journal,
            args.source_study,
            args.target_journal,
            args.target_study,
            rung_step=args.rung_step,
            search_space=args.search_space,
            with_rungs=not args.no_rungs,
            dry_run=args.dry_run,
            enqueue=args.enqueue,
            rank_by=args.rank_by,
            tail_from=args.tail_from,
            fixed=fixed,
        )
    except (ValueError, FileExistsError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(_format_report(report, args.rung_step, args.dry_run, args.enqueue))
    return 0


if __name__ == "__main__":
    sys.exit(main())
