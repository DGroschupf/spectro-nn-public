"""Module entrypoint so the CLI runs via ``python -m spectro_nn.main <cmd>``.

Mirrors the ``spectro`` console script; used by subprocess callers (frontend
services, SLURM scripts) that prefer ``-m`` over the installed entrypoint.
"""

from spectro_nn.cli.app import run


def main() -> None:
    """Run the unified ``spectro`` Typer app."""
    run()


if __name__ == "__main__":
    main()
