"""Functional tests for spectro_ui.services.catalog_service (no Streamlit server).

Streamlit's cache decorators execute fine outside ``streamlit run``; we clear
the resource/data caches between tests so each gets its own temp registry.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import streamlit as st
import yaml

from spectro_db.io.store import connect, default_db_path
from spectro_db.services.catalog import Catalog
from spectro_ui.services import catalog_service as cat


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    mac, cluster = tmp_path / "mac", tmp_path / "cluster"
    mac.mkdir()
    cluster.mkdir()
    cfg = tmp_path / "workstations.yaml"
    cfg.write_text(
        yaml.safe_dump({"workstations": {"mac": str(mac), "cluster": str(cluster)}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("SPECTRO_WORKSTATION", "mac")
    monkeypatch.setenv("SPECTRO_WORKSTATIONS_CONFIG", str(cfg))
    # The built-in `local` workstation lives under SPECTRO_HOME; keep it absent
    # like nuk, so only the two configured bases are present here.
    monkeypatch.setenv("SPECTRO_HOME", str(tmp_path / "no-workspace"))
    # Reset Streamlit caches so registry()/reads pick up this test's config.
    cat.registry.clear()
    st.cache_data.clear()
    return {"mac": mac, "cluster": cluster}


def _seed_model(base: Path, machine: str, model_id: str = "exp1") -> None:
    c = Catalog(connect(default_db_path(base)), machine=machine)
    c.register_model(
        id=model_id,
        alias=f"{model_id}-l1",
        checkpoint_path_relative=f"outputs/{model_id}/best.pt",
        checkpoint_workstation=machine,
        config="model: unet",
        training_machine=machine,
        training_start_datetime="2026-06-25T10:00:00+00:00",
        metrics={"val_loss": 0.1},
    )


def test_workstations_and_default(env: dict[str, Path]) -> None:
    # Config workstations are merged onto the built-in defaults (incl. nuk).
    assert {"cluster", "mac"} <= set(cat.workstations())
    assert cat.default_workstation() == "mac"


def test_local_workstations_only_lists_present_base_dirs(
    env: dict[str, Path],
) -> None:
    # nuk and local come from the built-in defaults; their bases are absent here.
    assert cat.local_workstations() == ["cluster", "mac"]


def test_auto_pick_prefers_env(env: dict[str, Path]) -> None:
    assert cat.auto_pick() == ("mac", "env")


def test_auto_pick_skips_non_local_env(
    env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    # SPECTRO_WORKSTATION names a machine whose base dir is absent here — the
    # sidebar must still open on a usable workstation instead of stopping.
    monkeypatch.setenv("SPECTRO_WORKSTATION", "nuk")
    monkeypatch.setattr(cat, "_filesystem_machine", lambda: None)
    cat.registry.clear()
    assert cat.detection() == ("nuk", "env")
    assert cat.auto_pick()[0] in {"cluster", "mac"}


def test_auto_pick_filesystem_beats_hostname(
    env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The regression: on nuk the hostname hint can match a cluster substring
    # while /data2 is also mounted, so a merely-mounted peer looked local and
    # won. Dataset-path detection is the tiebreaker and must outrank it.
    monkeypatch.delenv("SPECTRO_WORKSTATION", raising=False)
    monkeypatch.setattr(cat, "detection", lambda: ("cluster", "hostname"))
    monkeypatch.setattr(cat, "_filesystem_machine", lambda: "mac")
    assert cat.auto_pick() == ("mac", "filesystem")


def test_auto_pick_hostname_when_filesystem_mute(
    env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SPECTRO_WORKSTATION", raising=False)
    monkeypatch.setattr(cat, "detection", lambda: ("cluster", "hostname"))
    monkeypatch.setattr(cat, "_filesystem_machine", lambda: None)
    assert cat.auto_pick() == ("cluster", "hostname")


def test_auto_pick_falls_back_to_deepest_base_dir(
    env: dict[str, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Alphabetical order would always hand this to "cluster"; the deepest base
    # dir is the better guess for "which machine am I actually on".
    deep = tmp_path / "a" / "b" / "c" / "deep"
    deep.mkdir(parents=True)
    cfg = tmp_path / "deep.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {"workstations": {"cluster": str(tmp_path / "cluster"), "nuk": str(deep)}}
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SPECTRO_WORKSTATIONS_CONFIG", str(cfg))
    monkeypatch.delenv("SPECTRO_WORKSTATION", raising=False)
    monkeypatch.setattr(cat, "detection", lambda: ("cluster", "unknown"))
    monkeypatch.setattr(cat, "_filesystem_machine", lambda: None)
    cat.registry.clear()
    assert cat.auto_pick() == ("nuk", "base-dir")


def test_models_df_reads_seeded(env: dict[str, Path]) -> None:
    _seed_model(env["mac"], "mac")
    df = cat.models_df("mac")
    assert list(df["id"]) == ["exp1"]
    assert df.iloc[0]["alias"] == "exp1-l1"


def test_register_model_via_service(env: dict[str, Path]) -> None:
    ckpt = env["mac"] / "outputs" / "m1" / "best.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"\x00")
    cat.register_model("mac", id="m1", checkpoint_abs=ckpt, metrics={"v": 0.2})
    df = cat.models_df("mac")
    assert "m1" in set(df["id"])
    row = df[df["id"] == "m1"].iloc[0]
    assert row["checkpoint_path_relative"] == "outputs/m1/best.pt"


def test_alias_tag_delete_via_service(env: dict[str, Path]) -> None:
    _seed_model(env["mac"], "mac")
    cat.set_alias("mac", "exp1", "renamed")
    cat.update_tags("mac", "exp1", add=["best"], remove=None)
    df = cat.models_df("mac")
    assert df.iloc[0]["alias"] == "renamed"
    assert "best" in df.iloc[0]["tags"]
    cat.delete_model("mac", "exp1")
    assert cat.models_df("mac").empty


def test_register_npz_via_service(env: dict[str, Path]) -> None:
    npz = env["mac"] / "data" / "p1.npz"
    npz.parent.mkdir(parents=True)
    npz.write_bytes(b"\x00")
    cat.register_npz("mac", "patient1", npz)
    assert "patient1" in set(cat.npz_df("mac")["alias"])


def test_counts(env: dict[str, Path]) -> None:
    _seed_model(env["mac"], "mac")
    assert cat.counts("mac")["models"] == 1


def test_sync_via_service(env: dict[str, Path]) -> None:
    _seed_model(env["cluster"], "cluster", "fromcluster")
    # Materialise the local (mac) DB, then merge cluster into it.
    cat.open_catalog("mac")
    remote_db = cat.db_path_for("cluster")

    preview = cat.sync("mac", remote_db, dry_run=True)
    assert preview.total == 1 and not preview.applied
    assert cat.models_df("mac").empty  # dry-run untouched

    applied = cat.sync("mac", remote_db, dry_run=False)
    assert applied.applied
    assert "fromcluster" in set(cat.models_df("mac")["id"])


def test_snapshot_db_carries_local_rows_to_a_peer(
    env: dict[str, Path], tmp_path: Path
) -> None:
    """The push half: a snapshot of mac merged into cluster brings mac's rows."""
    from spectro_db.services.sync import sync_into

    _seed_model(env["mac"], "mac", "frommac")
    snap = cat.snapshot_db("mac", tmp_path / "push" / "db.sqlite3")
    cat.open_catalog("cluster")  # materialise the peer's DB

    assert not (snap.parent / "db.sqlite3-wal").exists()  # single self-contained file
    report = sync_into(cat.db_path_for("cluster"), snap, machine="cluster")
    assert report.applied and report.total == 1
    assert "frommac" in set(cat.models_df("cluster")["id"])


def test_register_evaluation_via_service(env: dict[str, Path]) -> None:
    _seed_model(env["mac"], "mac")
    cat.register_evaluation(
        "mac", "exp1", {"ssim": 0.9}, evaled_files=[{"folder": "/preds"}]
    )
    df = cat.evaluations_df("mac")
    assert len(df) == 1
    assert df.iloc[0]["model_id"] == "exp1"


def test_migrate_runs_via_service(env: dict[str, Path]) -> None:
    run = env["mac"] / "outputs" / "legacy1" / "checkpoints"
    run.mkdir(parents=True)
    (run / "best_model.pt").write_bytes(b"\x00")
    (run / "config.json").write_text('{"model": "unet"}', encoding="utf-8")

    report = cat.migrate_runs("mac", env["mac"] / "outputs", dry_run=False)
    assert report["models_created"] == 1
    assert "legacy1" in set(cat.models_df("mac")["id"])


def test_resolve_abs_prefers_local_copy_over_recorded_workstation(
    env: dict[str, Path],
) -> None:
    """A run synced from the cluster resolves to the local path, not /cluster.

    The relative path is identical on both machines, so the only signal is
    which one actually has the file — the UI must agree with the ``spectro``
    subprocess, which applies the same rule.
    """
    rel = "outputs/exp1/checkpoints/best.pt"
    local = env["mac"] / rel
    local.parent.mkdir(parents=True)
    local.write_bytes(b"\x00")

    assert cat.resolve_abs("mac", "cluster", rel) == local


def test_resolve_abs_falls_back_to_recorded_workstation_when_not_local(
    env: dict[str, Path],
) -> None:
    rel = "outputs/exp1/checkpoints/best.pt"
    assert cat.resolve_abs("mac", "cluster", rel) == env["cluster"] / rel


def test_resolve_abs_falls_back_for_unknown_active_workstation(
    env: dict[str, Path],
) -> None:
    """An unknown active name must not raise — the recorded path still shows."""
    rel = "outputs/exp1/checkpoints/best.pt"
    assert cat.resolve_abs("nope", "cluster", rel) == env["cluster"] / rel


def test_a_wal_commit_from_another_connection_invalidates_the_cache(
    env: dict[str, Path],
) -> None:
    """A write that never touches catalog.db must still move the cache key.

    The catalog opens WAL (``PRAGMA journal_mode = WAL`` in
    spectro_db.io.store), so a commit lands in ``catalog.db-wal`` and leaves
    the main file's mtime_ns and size byte-identical until a checkpoint. The
    key was ``(path, mtime_ns, size)`` of the main file alone, so
    ``st.cache_data`` kept serving the pre-commit rows: a model registered by
    a training run, or anything ``spectro db sync`` pulled in, stayed
    invisible on the page for the life of the app process.

    Deliberately end-to-end through models_df rather than asserting on
    _db_token: the point is that the page sees the row, and only a real
    Catalog write reproduces the WAL behaviour the token has to track.
    """
    _seed_model(env["mac"], "mac", "first")
    assert list(cat.models_df("mac")["id"]) == ["first"]

    before = cat._db_token("mac")
    _seed_model(env["mac"], "mac", "second")  # its own connection, its own commit
    after = cat._db_token("mac")

    db = default_db_path(env["mac"])
    assert db.with_name(db.name + "-wal").exists(), "not in WAL mode — test is moot"
    assert db.stat().st_mtime_ns == before[1], "main file moved — test is moot"
    assert db.stat().st_size == before[2], "main file moved — test is moot"

    assert after != before
    assert set(cat.models_df("mac")["id"]) == {"first", "second"}
