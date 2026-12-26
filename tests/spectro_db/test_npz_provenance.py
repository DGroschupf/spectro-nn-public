"""NPZ dataset provenance columns, path normalisation, and duplicate guards."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from spectro_db.io.store import SchemaMigrationError, connect, default_db_path
from spectro_db.schema import SCHEMA_VERSION
from spectro_db.services.catalog import (
    Catalog,
    CatalogError,
    DuplicateDatasetError,
    normalize_relative_path,
)


@pytest.fixture
def catalog(tmp_path: Path) -> Catalog:
    conn = connect(default_db_path(tmp_path))
    return Catalog(conn, machine="mac")


def _register(catalog: Catalog, alias: str, rel: str, **kw: object) -> dict:
    return catalog.register_npz(alias=alias, path_relative=rel, workstation="nuk", **kw)


# -- provenance ----------------------------------------------------------------


def test_provenance_columns_roundtrip(catalog: Catalog) -> None:
    stored = _register(
        catalog,
        "p7_t24",
        "artifacts/patient007_t24/network_datasets/np_a1b2c3/data.npz",
        pseudonym="patient007_t24",
        patient_key="patient007",
        timepoint_label="t24",
        hours_post_injection=24.0,
        source_artifact_id="4711",
        npz_schema_version=1,
        real_data=True,
    )
    assert stored["pseudonym"] == "patient007_t24"
    assert stored["patient_key"] == "patient007"
    assert stored["timepoint_label"] == "t24"
    assert stored["hours_post_injection"] == 24.0
    assert stored["source_artifact_id"] == "4711"
    assert stored["npz_schema_version"] == 1
    assert stored["real_data"] == 1


def test_provenance_defaults_to_null(catalog: Catalog) -> None:
    stored = _register(catalog, "legacy", "data/legacy.npz")
    assert stored["pseudonym"] is None
    assert stored["timepoint_label"] is None
    assert stored["real_data"] is None


def test_list_filters_by_patient_and_timepoint(catalog: Catalog) -> None:
    for tp in ("t24", "t48", "t72"):
        _register(
            catalog,
            f"p7_{tp}",
            f"data/p7/{tp}.npz",
            patient_key="patient007",
            timepoint_label=tp,
        )
    _register(
        catalog,
        "p8_t24",
        "data/p8/t24.npz",
        patient_key="patient008",
        timepoint_label="t24",
    )

    got = catalog.list_npz(patient_key="patient007", timepoint_labels=["t24", "t72"])
    assert sorted(d["alias"] for d in got) == ["p7_t24", "p7_t72"]


def test_list_filters_exclude_datasets_without_a_label(catalog: Catalog) -> None:
    _register(catalog, "labelled", "data/a.npz", timepoint_label="t24")
    _register(catalog, "unlabelled", "data/b.npz")
    got = catalog.list_npz(timepoint_labels=["t24"])
    assert [d["alias"] for d in got] == ["labelled"]


def test_list_filters_by_real_data(catalog: Catalog) -> None:
    _register(catalog, "patient", "data/real.npz", real_data=True)
    _register(catalog, "sim", "data/sim.npz", real_data=False)
    assert [d["alias"] for d in catalog.list_npz(real_data=True)] == ["patient"]
    assert [d["alias"] for d in catalog.list_npz(real_data=False)] == ["sim"]


def test_list_patients_is_distinct_and_sorted(catalog: Catalog) -> None:
    _register(catalog, "a", "data/a.npz", patient_key="patient008")
    _register(catalog, "b", "data/b.npz", patient_key="patient007")
    _register(catalog, "c", "data/c.npz", patient_key="patient007")
    _register(catalog, "d", "data/d.npz")
    assert catalog.list_npz_patients() == ["patient007", "patient008"]


# -- path normalisation --------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("./data/p1.npz", "data/p1.npz"),
        ("data//p1.npz", "data/p1.npz"),
        ("data\\p1.npz", "data/p1.npz"),
        ("  data/p1.npz  ", "data/p1.npz"),
    ],
)
def test_normalize_relative_path(raw: str, expected: str) -> None:
    assert normalize_relative_path(raw) == expected


@pytest.mark.parametrize("raw", ["/abs/p1.npz", "../escape.npz", "a/../../b.npz", ""])
def test_normalize_relative_path_rejects_unresolvable(raw: str) -> None:
    with pytest.raises(CatalogError):
        normalize_relative_path(raw)


def test_registration_stores_normalised_path(catalog: Catalog) -> None:
    stored = _register(catalog, "p1", "./data//p1.npz")
    assert stored["path_relative"] == "data/p1.npz"


# -- duplicate / overlap guards ------------------------------------------------


def test_same_path_under_second_alias_is_rejected(catalog: Catalog) -> None:
    _register(catalog, "first", "data/p1.npz")
    with pytest.raises(DuplicateDatasetError, match="overlaps alias 'first'"):
        _register(catalog, "second", "data/p1.npz")


def test_spelling_variants_cannot_bypass_the_duplicate_check(
    catalog: Catalog,
) -> None:
    _register(catalog, "first", "data/p1.npz")
    with pytest.raises(DuplicateDatasetError):
        _register(catalog, "second", "./data//p1.npz")


def test_nested_path_overlap_is_rejected(catalog: Catalog) -> None:
    _register(catalog, "dir", "data/patient007")
    with pytest.raises(DuplicateDatasetError):
        _register(catalog, "file", "data/patient007/t24.npz")


def test_parent_path_overlap_is_rejected(catalog: Catalog) -> None:
    _register(catalog, "file", "data/patient007/t24.npz")
    with pytest.raises(DuplicateDatasetError):
        _register(catalog, "dir", "data/patient007")


def test_same_path_on_another_workstation_is_allowed(catalog: Catalog) -> None:
    _register(catalog, "on_nuk", "data/p1.npz")
    stored = catalog.register_npz(
        alias="on_cluster", path_relative="data/p1.npz", workstation="cluster"
    )
    assert stored["workstation"] == "cluster"


def test_reregistering_same_alias_and_path_is_idempotent(catalog: Catalog) -> None:
    first = _register(catalog, "p1", "data/p1.npz", timepoint_label="t24")
    again = _register(catalog, "p1", "data/p1.npz", timepoint_label="t48")
    assert again["id"] == first["id"]
    assert again["created_at"] == first["created_at"]
    assert again["timepoint_label"] == "t48"
    assert len(catalog.list_npz()) == 1


def test_repointing_an_alias_needs_force(catalog: Catalog) -> None:
    _register(catalog, "p1", "data/p1.npz")
    with pytest.raises(DuplicateDatasetError, match="refusing to re-point"):
        _register(catalog, "p1", "data/other.npz")

    moved = _register(catalog, "p1", "data/other.npz", force=True)
    assert moved["path_relative"] == "data/other.npz"


def test_force_does_not_override_another_aliases_path(catalog: Catalog) -> None:
    _register(catalog, "first", "data/p1.npz")
    _register(catalog, "second", "data/p2.npz")
    with pytest.raises(DuplicateDatasetError):
        _register(catalog, "second", "data/p1.npz", force=True)


def test_deleted_dataset_frees_its_path(catalog: Catalog) -> None:
    _register(catalog, "first", "data/p1.npz")
    catalog.delete_npz("first")
    stored = _register(catalog, "second", "data/p1.npz")
    assert stored["path_relative"] == "data/p1.npz"


# -- migration from v3 ---------------------------------------------------------


_V3_NPZ_TABLE = """
CREATE TABLE npz_datasets (
    id TEXT PRIMARY KEY,
    alias TEXT UNIQUE NOT NULL,
    path_relative TEXT NOT NULL,
    workstation TEXT NOT NULL,
    registered_datetime TEXT NOT NULL,
    registered_machine TEXT NOT NULL,
    metadata TEXT,
    notes TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    updated_machine TEXT NOT NULL,
    deleted_at TEXT
);
"""


def _make_v3_catalog(tmp_path: Path, rows: list[tuple[str, str]]) -> Path:
    """Write a pre-v4 catalog holding *rows* of ``(alias, path_relative)``."""
    db_path = default_db_path(tmp_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.executescript(_V3_NPZ_TABLE)
    for alias, rel in rows:
        conn.execute(
            "INSERT INTO npz_datasets (id, alias, path_relative, workstation, "
            "registered_datetime, registered_machine, created_at, updated_at, "
            "updated_machine) VALUES (?, ?, ?, 'nuk', 'x', 'nuk', 'x', 'x', 'nuk')",
            (alias, alias, rel),
        )
    conn.execute("PRAGMA user_version = 3")
    conn.commit()
    conn.close()
    return db_path


def test_v3_catalog_gains_provenance_columns_on_connect(tmp_path: Path) -> None:
    db_path = _make_v3_catalog(tmp_path, [("old", "data/old.npz")])
    conn = connect(db_path)
    columns = {
        str(r[1]) for r in conn.execute("PRAGMA table_info(npz_datasets)").fetchall()
    }
    assert {"pseudonym", "timepoint_label", "hours_post_injection"} <= columns
    assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION

    catalog = Catalog(conn, machine="mac")
    assert catalog.get_npz("old")["timepoint_label"] is None


def test_migration_reports_pre_existing_duplicates(tmp_path: Path) -> None:
    db_path = _make_v3_catalog(tmp_path, [("a", "data/dup.npz"), ("b", "data/dup.npz")])
    with pytest.raises(SchemaMigrationError, match="delete-npz"):
        connect(db_path)


def test_unique_index_backs_the_service_level_guard(tmp_path: Path) -> None:
    """A raw INSERT bypassing the service still cannot duplicate a live path."""
    conn = connect(default_db_path(tmp_path))
    catalog = Catalog(conn, machine="mac")
    _register(catalog, "first", "data/p1.npz")
    row = conn.execute("SELECT * FROM npz_datasets").fetchone()
    columns = dict(row)
    columns["id"] = "deadbeef"
    columns["alias"] = "sneaky"
    cols = ", ".join(columns)
    placeholders = ", ".join("?" for _ in columns)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            f"INSERT INTO npz_datasets ({cols}) VALUES ({placeholders})",
            list(columns.values()),
        )
