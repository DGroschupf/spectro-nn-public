"""Standalone ``spectro db`` Typer app (no torch); mounted by spectro_nn."""

from spectro_db.cli.app import db_app

__all__ = ["db_app"]
