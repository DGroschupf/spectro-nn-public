#!/usr/bin/env python
"""Seed a fresh search study with another search's COMPLETE trials.

Optuna's TPE sampler builds its model purely from trial history, so a new
study starts cold no matter how much prior search work already exists under a
different study_name/storage. This re-plays one search's finished trials into
another's storage via ``study.add_trial`` — TPE treats them exactly like
trials it ran itself, so the destination study (e.g. v6) starts warm instead
of re-discovering what the source (e.g. v5) already found.

Only COMPLETE trials are seeded: a PRUNED trial's intermediate value is noisy
relative to the final objective (that is what the fixed-weight pruning ruler
is for, not a value to warm-start on), and RUNNING trials have no value yet.

Idempotent: each seeded trial is tagged with where it came from, so running
this twice does not duplicate trials in the destination study's history.

Storage paths come from each experiment's config, which resolves
``data.output_dir`` through ``auto_data`` — i.e. per machine. Seeding across
machines (a study that ran on the cluster into one that will run on nuk)
therefore needs ``--from-journal`` / ``--to-journal`` to name the files
directly.

Usage:
    uv run python scripts/seed_v6_from_v5.py
    uv run python scripts/seed_v6_from_v5.py --dry-run
    # cross-machine: seed from a downloaded cluster journal
    uv run python scripts/seed_v6_from_v5.py \
        --from-journal ~/Downloads/search_l1_v5_final.journal \
        --to-journal   ./v6_seeded.journal
"""

from __future__ import annotations

import argparse
from pathlib import Path

import optuna

from spectro_nn.adapters.optuna_adapter import _build_journal_storage, _resolve_storage
from spectro_nn.cli.app import compose_config


def _journal_storage(path: str) -> optuna.storages.BaseStorage:
    """Journal storage for an explicit filesystem path."""
    return _build_journal_storage(str(Path(path).expanduser().resolve()))


_SEEDED_FROM_STUDY = "seeded_from_study"
_SEEDED_FROM_TRIAL = "seeded_from_trial"


def main() -> int:
    """Seed the v6 study with the finished v5 trials."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--from-experiment", default="archived/search_l1_v5")
    parser.add_argument("--to-experiment", default="archived/search_l1_v6")
    parser.add_argument(
        "--from-journal",
        default=None,
        help="Explicit path to the SOURCE journal, overriding the experiment's "
        "configured storage. Needed whenever the source study ran on a "
        "different machine than this one: data.output_dir is resolved by "
        "`auto_data` per host, so a cluster study's journal is not where a "
        "nuk/mac run would look for it.",
    )
    parser.add_argument(
        "--to-journal",
        default=None,
        help="Explicit path for the DESTINATION journal, overriding the "
        "experiment's configured storage. Use it to build the seeded study "
        "somewhere it can be copied from, rather than on the host that will "
        "eventually run the search.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be seeded without writing to the destination study.",
    )
    args = parser.parse_args()

    from_config = compose_config(
        [f"+experiment={args.from_experiment}"], attach_file_log=False
    )
    to_config = compose_config(
        [f"+experiment={args.to_experiment}"], attach_file_log=False
    )
    from_opt, to_opt = from_config.optimization, to_config.optimization

    from_storage = (
        _journal_storage(args.from_journal)
        if args.from_journal
        else _resolve_storage(from_opt.storage)
    )
    to_storage = (
        _journal_storage(args.to_journal)
        if args.to_journal
        else _resolve_storage(to_opt.storage)
    )

    if args.from_journal and not Path(args.from_journal).exists():
        print(f"ERROR: source journal not found: {args.from_journal}")
        return 2

    try:
        from_study = optuna.load_study(
            study_name=from_opt.study_name, storage=from_storage
        )
    except KeyError:
        print(
            f"ERROR: study {from_opt.study_name!r} not found in the source "
            f"storage.\n"
            f"  Looked in: {args.from_journal or from_opt.storage}\n"
            f"  If the source search ran on another machine, pass "
            f"--from-journal with the path to its journal file."
        )
        return 2
    completed = [
        t
        for t in from_study.get_trials(deepcopy=False)
        if t.state == optuna.trial.TrialState.COMPLETE
    ]
    print(f"{from_opt.study_name}: {len(completed)} COMPLETE trial(s) to seed")

    if args.dry_run:
        for t in completed:
            print(f"  #{t.number} value={t.value:.4f} params={t.params}")
        return 0

    to_study = optuna.create_study(
        study_name=to_opt.study_name,
        storage=to_storage,
        direction="minimize",
        load_if_exists=True,
    )
    already_seeded = {
        (t.user_attrs.get(_SEEDED_FROM_STUDY), t.user_attrs.get(_SEEDED_FROM_TRIAL))
        for t in to_study.get_trials(deepcopy=False)
    }

    seeded = skipped = 0
    for t in completed:
        if (from_opt.study_name, t.number) in already_seeded:
            skipped += 1
            continue
        to_study.add_trial(
            optuna.trial.create_trial(
                params=t.params,
                distributions=t.distributions,
                value=t.value,
                state=optuna.trial.TrialState.COMPLETE,
                user_attrs={
                    _SEEDED_FROM_STUDY: from_opt.study_name,
                    _SEEDED_FROM_TRIAL: t.number,
                },
            )
        )
        seeded += 1

    print(
        f"seeded {seeded} new trial(s) into {to_opt.study_name} "
        f"({skipped} already seeded, skipped)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
