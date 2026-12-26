"""Workstation auto-detection: env authority, hostname hint, local fallback."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from spectro_db.io import paths
from spectro_db.io.paths import WorkstationRegistry


@pytest.fixture
def sites_present(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A workstations config whose nuk and cluster base dirs exist here."""
    cfg = tmp_path / "workstations.yaml"
    (tmp_path / "nuk").mkdir()
    (tmp_path / "cluster").mkdir()
    cfg.write_text(
        yaml.safe_dump(
            {
                "workstations": {
                    "nuk": str(tmp_path / "nuk"),
                    "cluster": str(tmp_path / "cluster"),
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SPECTRO_WORKSTATIONS_CONFIG", str(cfg))
    monkeypatch.delenv("SPECTRO_WORKSTATION", raising=False)
    return tmp_path


def test_env_is_authoritative(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPECTRO_WORKSTATION", "nuk")
    assert paths.current_workstation() == "nuk"
    assert paths.workstation_source() == "env"


def test_hostname_hint_used_when_env_unset(
    sites_present: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        paths.socket, "gethostname", lambda: "nuk-workstation.example.org"
    )
    assert paths.current_workstation() == "nuk"
    assert paths.workstation_source() == "hostname"


def test_srvcore_hostname_maps_to_cluster(
    sites_present: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(paths.socket, "gethostname", lambda: "srvcore3")
    assert paths.current_workstation() == "cluster"
    assert paths.workstation_source() == "hostname"


def test_a_hint_whose_site_is_absent_here_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ "mac" is in most Mac hostnames; only the site Mac has the site base dir."""
    monkeypatch.delenv("SPECTRO_WORKSTATION", raising=False)
    monkeypatch.setenv("SPECTRO_WORKSTATIONS_CONFIG", str(tmp_path / "missing.yaml"))
    monkeypatch.setattr(paths, "DEFAULT_WORKSTATIONS", {"mac": str(tmp_path / "no")})
    monkeypatch.setattr(paths.socket, "gethostname", lambda: "Someones-MacBook-Pro")
    assert paths.current_workstation() == paths.LOCAL_WORKSTATION
    assert paths.workstation_source() == "default"


def test_unknown_hostname_falls_back_to_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SPECTRO_WORKSTATION", raising=False)
    monkeypatch.setenv("SPECTRO_HOME", str(tmp_path / "ws"))
    monkeypatch.setattr(paths.socket, "gethostname", lambda: "random-box-42")
    assert paths.workstation_source() == "default"
    assert paths.current_workstation() == "local"
    registry = WorkstationRegistry.load(config_path=tmp_path / "missing.yaml")
    assert registry.base_dir("local") == tmp_path / "ws"


def test_default_registry_exposes_builtin_ssh_host() -> None:
    reg = WorkstationRegistry.load(config_path=Path("/does/not/exist"))
    assert reg.ssh_host("cluster") == "cluster-login"
    assert reg.ssh_host("mac") is None


def test_mapping_entry_parses_base_dir_and_ssh_host(tmp_path: Path) -> None:
    cfg = tmp_path / "workstations.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "workstations": {
                    "mac": "/plain/string/base",  # string form still supported
                    "cluster": {"base_dir": "/data/base", "ssh_host": "myhost"},
                }
            }
        ),
        encoding="utf-8",
    )
    reg = WorkstationRegistry.load(config_path=cfg)
    assert reg.base_dir("mac") == Path("/plain/string/base")
    assert reg.base_dir("cluster") == Path("/data/base")
    assert reg.ssh_host("cluster") == "myhost"  # overrides the builtin default


def test_spectro_cmd_defaults_to_the_cluster_container() -> None:
    reg = WorkstationRegistry.load(config_path=Path("/does/not/exist"))
    cmd = reg.spectro_cmd("cluster")
    assert cmd is not None
    assert "singularity exec" in cmd and cmd.endswith("python -m spectro_nn.main")
    assert reg.spectro_cmd("mac") is None


def test_mapping_entry_parses_spectro_cmd(tmp_path: Path) -> None:
    cfg = tmp_path / "workstations.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "workstations": {
                    "nuk": {"base_dir": "/data/base", "spectro_cmd": "uv run spectro"},
                }
            }
        ),
        encoding="utf-8",
    )
    reg = WorkstationRegistry.load(config_path=cfg)
    assert reg.spectro_cmd("nuk") == "uv run spectro"
    assert reg.spectro_cmd("cluster") is not None  # default kept


def test_mapping_entry_without_base_dir_raises(tmp_path: Path) -> None:
    cfg = tmp_path / "workstations.yaml"
    cfg.write_text(
        yaml.safe_dump({"workstations": {"cluster": {"ssh_host": "myhost"}}}),
        encoding="utf-8",
    )
    with pytest.raises(paths.WorkstationError):
        WorkstationRegistry.load(config_path=cfg)
