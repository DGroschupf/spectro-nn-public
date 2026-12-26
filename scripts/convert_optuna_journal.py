"""Convert an Optuna JournalStorage file to SQLite for optuna-dashboard.

The distributed search writes to an NFS-safe journal file; optuna-dashboard
needs an RDB backend. This script copies every study found in the journal
into a SQLite database next to it (or a custom --output path) and can launch
the dashboard directly.

Usage:
    python scripts/convert_optuna_journal.py <study.journal>
    python scripts/convert_optuna_journal.py <study.journal> --output dash.db
    python scripts/convert_optuna_journal.py <study.journal> --dashboard
"""

import argparse
import sys
from pathlib import Path

import optuna
from optuna.exceptions import DuplicatedStudyError
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend


def convert(journal_path: Path, sqlite_path: Path, overwrite: bool) -> list[str]:
    """Copy all studies from a journal file into a SQLite database.

    Returns the names of the studies that were copied.
    """
    journal_storage = JournalStorage(JournalFileBackend(str(journal_path)))
    sqlite_url = f"sqlite:///{sqlite_path}"

    if overwrite and sqlite_path.exists():
        sqlite_path.unlink()

    copied: list[str] = []
    for summary in optuna.get_all_study_summaries(storage=journal_storage):
        try:
            optuna.copy_study(
                from_study_name=summary.study_name,
                from_storage=journal_storage,
                to_storage=sqlite_url,
                to_study_name=summary.study_name,
            )
            copied.append(summary.study_name)
            print(f"Copied study '{summary.study_name}' ({summary.n_trials} trials)")
        except DuplicatedStudyError:
            print(
                f"Study '{summary.study_name}' already exists in {sqlite_path} "
                "— skipped (use --overwrite to rebuild)",
                file=sys.stderr,
            )
    return copied


def main() -> int:
    """Convert a study journal to SQLite for optuna-dashboard."""
    parser = argparse.ArgumentParser(
        description="Convert an Optuna JournalStorage file to SQLite "
        "for optuna-dashboard."
    )
    parser.add_argument("journal", type=Path, help="Path to the study.journal file")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="SQLite output path (default: optuna_dashboard.db next to journal)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete an existing SQLite DB before converting",
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Launch optuna-dashboard on the converted DB",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port for optuna-dashboard (default: 8080)",
    )
    args = parser.parse_args()

    if not args.journal.is_file():
        print(f"Journal file not found: {args.journal}", file=sys.stderr)
        return 2

    sqlite_path = args.output or args.journal.parent / "optuna_dashboard.db"
    copied = convert(args.journal, sqlite_path, overwrite=args.overwrite)

    if not copied and not sqlite_path.exists():
        print("No studies found in journal — nothing converted.", file=sys.stderr)
        return 1

    print(f"SQLite DB ready: {sqlite_path}")

    if args.dashboard:
        from optuna_dashboard import run_server

        print(f"Starting optuna-dashboard on http://127.0.0.1:{args.port}")
        run_server(f"sqlite:///{sqlite_path}", port=args.port)
    else:
        print(f"Dashboard: optuna-dashboard sqlite:///{sqlite_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
