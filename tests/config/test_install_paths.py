"""Where the config tree and the user's workspace are found on an install."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from spectro_nn.config import install_paths as ip

_REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """A fake package dir and a fake checkout, neither with a config tree yet."""
    packaged = tmp_path / "site-packages" / "spectro_nn" / "_hydra"
    checkout = tmp_path / "repo"
    checkout_hydra = checkout / "configs" / "hydra"
    monkeypatch.setattr(ip, "_PACKAGED_HYDRA", packaged)
    monkeypatch.setattr(ip, "_CHECKOUT_ROOT", checkout)
    monkeypatch.setattr(ip, "_CHECKOUT_HYDRA", checkout_hydra)
    return {
        "packaged": packaged,
        "checkout": checkout,
        "checkout_hydra": checkout_hydra,
    }


def test_a_checkout_reads_its_own_tree(layout: dict[str, Path]) -> None:
    layout["checkout_hydra"].mkdir(parents=True)
    assert ip.hydra_config_dir() == layout["checkout_hydra"]
    assert ip.is_source_checkout()
    assert ip.checkout_root() == layout["checkout"]


def test_an_installed_wheel_reads_the_bundled_copy(layout: dict[str, Path]) -> None:
    """The bundled tree wins even when parents[3] happens to hold a repo."""
    layout["packaged"].mkdir(parents=True)
    layout["checkout_hydra"].mkdir(parents=True)
    assert ip.hydra_config_dir() == layout["packaged"]
    assert not ip.is_source_checkout()
    assert ip.checkout_root() is None


def test_no_tree_at_all_is_a_clear_error(layout: dict[str, Path]) -> None:
    with pytest.raises(FileNotFoundError, match="Reinstall"):
        ip.hydra_config_dir()


def test_the_bundled_path_is_where_the_build_hook_puts_it() -> None:
    """hatch_build.py and install_paths must agree on ``spectro_nn/_hydra``."""
    tree = ast.parse((_REPO_ROOT / "hatch_build.py").read_text(encoding="utf-8"))
    targets = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    expected = ip._PACKAGED_HYDRA.relative_to(ip._PACKAGE_DIR.parent).as_posix()
    assert expected == "spectro_nn/_hydra"
    assert expected in targets
    assert "configs/hydra" in targets


def test_this_repo_runs_as_a_checkout() -> None:
    assert ip.hydra_config_dir() == _REPO_ROOT / "configs" / "hydra"


def test_spectro_home_defaults_to_the_home_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("SPECTRO_HOME", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: tmp_path))
    assert ip.spectro_home() == tmp_path / "spectro-nn"
    monkeypatch.delenv("SPECTRO_CONFIG_DIR", raising=False)
    assert ip.user_config_dir() == tmp_path / "spectro-nn" / "configs"


def test_env_vars_move_home_and_config_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SPECTRO_HOME", str(tmp_path / "ws"))
    monkeypatch.delenv("SPECTRO_CONFIG_DIR", raising=False)
    assert ip.user_config_dir() == tmp_path / "ws" / "configs"
    monkeypatch.setenv("SPECTRO_CONFIG_DIR", str(tmp_path / "elsewhere"))
    assert ip.user_config_dir() == tmp_path / "elsewhere"


def test_searchpath_is_added_only_for_an_existing_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    user = tmp_path / "my configs, v2"
    monkeypatch.setenv("SPECTRO_CONFIG_DIR", str(user))
    assert ip.hydra_searchpath_overrides() == []
    user.mkdir()
    (override,) = ip.hydra_searchpath_overrides()
    # Quoted, so a space or a comma cannot split the override.
    assert override == f"hydra.searchpath=['file://{user.resolve().as_posix()}']"


def test_experiment_dirs_lists_the_users_after_the_shipped(
    layout: dict[str, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (layout["packaged"] / "experiment").mkdir(parents=True)
    user = tmp_path / "user"
    monkeypatch.setenv("SPECTRO_CONFIG_DIR", str(user))
    assert ip.experiment_dirs() == [layout["packaged"] / "experiment"]
    (user / "experiment").mkdir(parents=True)
    assert ip.experiment_dirs() == [
        layout["packaged"] / "experiment",
        user / "experiment",
    ]


def test_new_presets_go_to_the_checkout_else_the_user_dir(
    layout: dict[str, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SPECTRO_CONFIG_DIR", str(tmp_path / "user"))
    layout["checkout_hydra"].mkdir(parents=True)
    assert ip.writable_experiment_dir() == layout["checkout_hydra"] / "experiment"
    layout["packaged"].mkdir(parents=True)
    assert ip.writable_experiment_dir() == tmp_path / "user" / "experiment"
