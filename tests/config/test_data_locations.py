"""Tests for machine-aware dataset location detection."""

from __future__ import annotations

import textwrap
from collections.abc import Iterator
from pathlib import Path

import pytest

from spectro_nn.config import data_locations as dl


def _write_machine(dir_: Path, name: str, root: str) -> None:
    (dir_ / f"{name}.yaml").write_text(
        textwrap.dedent(
            f"""\
            training_data_root: {root}
            training_data: dataset
            output_dir: {root}/outputs
            volumes:
              input: [recon_noisy_act_conc, rho_map]
              target: true_act_conc
              seg: segmentation
              body_mask: segmentation_body
              lesion_map: lesion_map
              passthrough: []
            check:
              mode: schema
            """
        ),
        encoding="utf-8",
    )


def _write_local(dir_: Path) -> None:
    (dir_ / "local.yaml").write_text(
        textwrap.dedent(
            """\
            training_data_root: ${spectro_home:training_data}
            training_data: synthetic_pvc
            output_dir: ${spectro_home:outputs/hydra-run}
            """
        ),
        encoding="utf-8",
    )


@pytest.fixture(autouse=True)
def _no_workspace_override(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Detect as an unconfigured host would: the session pins SPECTRO_HOME."""
    monkeypatch.delenv("SPECTRO_HOME", raising=False)
    dl._load.cache_clear()
    dl.detect_locations.cache_clear()
    yield
    # Drop the fake results so later tests re-detect the real machine.
    dl._load.cache_clear()
    dl.detect_locations.cache_clear()


@pytest.fixture
def fake_configs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Three machine configs; only ``here`` has an existing training_data_root."""
    cfg_dir = tmp_path / "data"
    cfg_dir.mkdir()
    here = tmp_path / "present" / "dataset"
    here.mkdir(parents=True)
    _write_machine(cfg_dir, "cluster", "/data2/does-not-exist/dataset")
    _write_machine(cfg_dir, "nuk", "/data/does-not-exist/dataset")
    _write_machine(cfg_dir, "mac", str(here))
    _write_local(cfg_dir)

    monkeypatch.setattr(dl, "_DATA_CONFIG_DIR", cfg_dir)
    monkeypatch.setattr(dl, "_CANDIDATES", ("cluster", "nuk", "mac"))
    dl._load.cache_clear()
    dl.detect_locations.cache_clear()
    yield here
    # Drop the fake results so later tests re-detect the real machine.
    dl._load.cache_clear()
    dl.detect_locations.cache_clear()


def test_detect_picks_the_machine_whose_root_resolves_furthest(
    fake_configs: Path,
) -> None:
    assert dl.active_machine() == "mac"
    assert dl.detect_locations()["training_data_root"] == str(fake_configs)


def test_a_complete_root_beats_a_longer_one_that_stops_short(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ranking on absolute depth compares part counts across unequal lengths.

    The three shipped roots are 6, 9 and 8 parts long, so a longer path could
    win by being long. On a host carrying the complete mac dataset while the
    NUK share is mounted one level short of its dataset directory, both score
    depth 8, the tie fell to whichever candidate is listed first, and `nuk`
    was chosen over a `mac` config whose every component exists -- the run
    then pointed at a training_data directory that is not there.

    Here `short` resolves completely and `long` stops one component short,
    with `long` listed first and reaching the greater absolute depth.
    """
    cfg_dir = tmp_path / "data"
    cfg_dir.mkdir()

    complete = tmp_path / "a" / "b" / "dataset"
    complete.mkdir(parents=True)
    deeper_but_partial = tmp_path / "x" / "y" / "z" / "w" / "v" / "dataset"
    deeper_but_partial.parent.mkdir(parents=True)  # everything but the leaf

    _write_machine(cfg_dir, "long", str(deeper_but_partial))
    _write_machine(cfg_dir, "short", str(complete))
    monkeypatch.setattr(dl, "_DATA_CONFIG_DIR", cfg_dir)
    monkeypatch.setattr(dl, "_CANDIDATES", ("long", "short"))
    dl._load.cache_clear()
    dl.detect_locations.cache_clear()

    assert dl._existing_depth(deeper_but_partial) > dl._existing_depth(complete), (
        "test is moot unless the partial path is absolutely deeper"
    )
    assert dl.active_machine() == "short"

    dl._load.cache_clear()
    dl.detect_locations.cache_clear()


def test_resolver_returns_values_and_rejects_internal_keys(
    fake_configs: Path,
) -> None:
    assert dl._resolve_key("output_dir") == f"{fake_configs}/outputs"
    assert dl._resolve_key("volumes") == {
        "input": ["recon_noisy_act_conc", "rho_map"],
        "target": "true_act_conc",
        "seg": "segmentation",
        "body_mask": "segmentation_body",
        "lesion_map": "lesion_map",
        "passthrough": [],
    }
    with pytest.raises(KeyError):
        dl._resolve_key("_machine")


def test_resolver_walks_dotted_keys(fake_configs: Path) -> None:
    assert dl._resolve_key("volumes.target") == "true_act_conc"
    assert dl._resolve_key("volumes.input") == ["recon_noisy_act_conc", "rho_map"]
    assert dl._resolve_key("check.mode") == "schema"


@pytest.mark.parametrize(
    "key", ["volumes.nope", "output_dir.deeper", "_machine.x", "missing.leaf"]
)
def test_resolver_rejects_unknown_dotted_keys(fake_configs: Path, key: str) -> None:
    with pytest.raises(KeyError, match="unknown data key"):
        dl._resolve_key(key)


@pytest.fixture
def foreign_host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Site configs none of which is present, plus ``local``; returns the home."""
    cfg_dir = tmp_path / "data"
    cfg_dir.mkdir()
    _write_machine(cfg_dir, "cluster", "/data2/none/dataset")
    _write_machine(cfg_dir, "nuk", "/data/none/dataset")
    _write_local(cfg_dir)
    home = tmp_path / "home"
    monkeypatch.setattr(dl, "_DATA_CONFIG_DIR", cfg_dir)
    monkeypatch.setattr(dl, "_CANDIDATES", ("cluster", "nuk"))
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: home))
    return home


def test_detection_falls_back_to_the_local_workspace_off_every_site(
    foreign_host: Path,
) -> None:
    assert dl.active_machine() == "local"
    loc = dl.detect_locations()
    assert loc["training_data_root"] == str(
        foreign_host / "spectro-nn" / "training_data"
    )
    assert loc["output_dir"] == str(
        foreign_host / "spectro-nn" / "outputs" / "hydra-run"
    )


def test_spectro_home_moves_the_local_workspace(
    foreign_host: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SPECTRO_HOME", str(tmp_path / "ws"))
    assert dl.detect_locations()["training_data_root"] == str(
        tmp_path / "ws" / "training_data"
    )


def test_spectro_home_wins_over_a_present_site(
    fake_configs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit workspace is intent; the site laptop can still opt in."""
    monkeypatch.setenv("SPECTRO_HOME", str(tmp_path / "ws"))
    assert dl.active_machine() == "local"


def test_a_site_whose_home_is_absent_does_not_claim_the_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another user's Mac has ``/Users`` but not the site user's home.

    Only two parts of the site root exist, which used to outrank the one part
    of ``/data2`` and ``/data`` — so every foreign Mac trained against someone
    else's home directory.
    """
    cfg_dir = tmp_path / "data"
    cfg_dir.mkdir()
    users = tmp_path / "Users"
    users.mkdir()
    site_root = users / "site-user" / "dev" / "training_data"
    _write_machine(cfg_dir, "mac", str(site_root))
    _write_local(cfg_dir)
    monkeypatch.setattr(dl, "_DATA_CONFIG_DIR", cfg_dir)
    monkeypatch.setattr(dl, "_CANDIDATES", ("mac",))
    # Pretend tmp_path is `/`: only `/` and `/Users` exist.
    monkeypatch.setattr(
        dl, "_existing_depth", lambda path: 2 if path == site_root else 0
    )

    assert dl.active_machine() == "local"
