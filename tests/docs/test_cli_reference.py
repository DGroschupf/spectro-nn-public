"""Every ``spectro`` command has a page, and every flag appears on it."""

from __future__ import annotations

from collections.abc import Callable

import click
import typer

from spectro_nn.cli.app import app

from .conftest import DOCS_DIR


def _commands() -> dict[str, click.Command]:
    group = typer.main.get_command(app)
    assert isinstance(group, click.Group)
    return {
        name: command for name, command in group.commands.items() if not command.hidden
    }


def _long_flags(command: click.Command) -> set[str]:
    flags: set[str] = set()
    for param in command.params:
        if isinstance(param, click.Option) and not param.hidden:
            flags.update(
                o for o in (*param.opts, *param.secondary_opts) if o.startswith("--")
            )
    return flags - {"--help"}


def test_every_command_has_a_page() -> None:
    pages = DOCS_DIR / "cli"
    missing = sorted(n for n in _commands() if not (pages / f"{n}.md").is_file())
    assert not missing, f"no docs/cli/<command>.md for: {missing}"


def test_every_command_is_in_the_cli_index(read_doc: Callable[[str], str]) -> None:
    index = read_doc("cli/index.md")
    missing = sorted(n for n in _commands() if f"`spectro {n}`" not in index)
    assert not missing, f"docs/cli/index.md does not list: {missing}"


def test_every_flag_is_documented(read_doc: Callable[[str], str]) -> None:
    undocumented: dict[str, list[str]] = {}
    for name, command in _commands().items():
        if isinstance(command, click.Group):
            continue
        page = read_doc(f"cli/{name}.md")
        missing = sorted(f for f in _long_flags(command) if f not in page)
        if missing:
            undocumented[name] = missing
    assert not undocumented, f"flags missing from docs/cli/<command>.md: {undocumented}"


def test_every_db_subcommand_is_documented(read_doc: Callable[[str], str]) -> None:
    db = _commands()["db"]
    assert isinstance(db, click.Group)
    page = read_doc("cli/db.md")
    missing = sorted(
        n for n, c in db.commands.items() if not c.hidden and f"`{n}`" not in page
    )
    assert not missing, f"docs/cli/db.md does not list: {missing}"
