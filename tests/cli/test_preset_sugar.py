"""Preset-first CLI sugar: a bare first argument becomes +experiment=<name>."""

from __future__ import annotations

from spectro_nn.cli.app import _normalize_overrides


def test_bare_first_arg_becomes_experiment() -> None:
    assert _normalize_overrides(["exp1_l1"]) == ["+experiment=exp1_l1"]


def test_bare_first_arg_with_more_overrides() -> None:
    assert _normalize_overrides(["search_l1_v6", "optimization.n_trials=5"]) == [
        "+experiment=search_l1_v6",
        "optimization.n_trials=5",
    ]


def test_explicit_syntax_untouched() -> None:
    for first in ("+experiment=exp1", "model=unet", "~optimization", "@pkg"):
        assert _normalize_overrides([first, "a=1"]) == [first, "a=1"]


def test_only_first_arg_rewritten() -> None:
    # A bare token later in the list is NOT rewritten (it's a real error the
    # composer should report, not something to guess about).
    assert _normalize_overrides(["model=unet", "exp1"]) == ["model=unet", "exp1"]


def test_empty_and_none() -> None:
    assert _normalize_overrides(None) == []
    assert _normalize_overrides([]) == []
