"""Catalog service CRUD, overwrite-protection, and cascade tests."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from spectro_db.io.store import connect, default_db_path
from spectro_db.services.catalog import (
    Catalog,
    ModelExistsError,
    NotFoundError,
)


@pytest.fixture
def catalog(tmp_path: Path) -> Catalog:
    conn = connect(default_db_path(tmp_path))
    return Catalog(conn, machine="mac")


def _register_model(catalog: Catalog, model_id: str = "exp1-l1", **kw: object) -> dict:
    defaults = {
        "id": model_id,
        "checkpoint_path_relative": "outputs/exp1/best.pt",
        "checkpoint_workstation": "cluster",
        "config": "model: unet",
        "training_machine": "cluster",
        "training_start_datetime": "2026-06-25T10:00:00+00:00",
    }
    defaults.update(kw)
    return catalog.register_model(**defaults)


def test_register_and_get_by_id_and_alias(catalog: Catalog) -> None:
    _register_model(catalog, alias="exp1", metrics={"val_loss": 0.12})
    by_id = catalog.get_model("exp1-l1")
    by_alias = catalog.get_model("exp1")
    assert by_id["id"] == by_alias["id"] == "exp1-l1"
    assert by_id["metrics"] == {"val_loss": 0.12}


def test_overwrite_blocked_by_default(catalog: Catalog) -> None:
    _register_model(catalog)
    with pytest.raises(ModelExistsError):
        _register_model(catalog, checkpoint_path_relative="outputs/exp1/other.pt")


def test_overwrite_allowed_with_force(catalog: Catalog) -> None:
    _register_model(catalog)
    updated = _register_model(
        catalog, checkpoint_path_relative="outputs/exp1/v2.pt", force=True
    )
    assert updated["checkpoint_path_relative"] == "outputs/exp1/v2.pt"


def test_overwrite_allowed_when_flag_set(catalog: Catalog) -> None:
    _register_model(catalog, allow_overwrite=True)
    updated = _register_model(catalog, allow_overwrite=True, metrics={"val_loss": 0.05})
    assert updated["metrics"] == {"val_loss": 0.05}


def test_created_at_preserved_on_overwrite(catalog: Catalog) -> None:
    first = _register_model(catalog, allow_overwrite=True)
    second = _register_model(catalog, allow_overwrite=True, notes="redo")
    assert second["created_at"] == first["created_at"]
    assert second["updated_at"] >= first["updated_at"]


def test_tags_add_remove(catalog: Catalog) -> None:
    _register_model(catalog)
    catalog.update_tags("exp1-l1", add=["best", "prod"])
    catalog.update_tags("exp1-l1", remove=["prod"])
    assert catalog.get_model("exp1-l1")["tags"] == ["best"]
    assert catalog.list_models(tag="best")


def test_inference_links_to_model(catalog: Catalog) -> None:
    _register_model(catalog)
    inf = catalog.register_inference(
        model_ref="exp1-l1",
        input_path_relative="data/p1.npz",
        input_workstation="mac",
        output_path_relative="out/p1_pred.npz",
        output_workstation="mac",
        input_alias="patient1",
    )
    assert inf["model_id"] == "exp1-l1"
    assert catalog.list_inferences(model_ref="exp1-l1")[0]["id"] == inf["id"]


def test_delete_cascades_to_inferences_and_evals(catalog: Catalog) -> None:
    _register_model(catalog)
    inf = catalog.register_inference(
        model_ref="exp1-l1",
        input_path_relative="data/p1.npz",
        input_workstation="mac",
        output_path_relative="out/p1_pred.npz",
        output_workstation="mac",
    )
    catalog.register_evaluation(
        model_ref="exp1-l1",
        inference_id=inf["id"],
        metrics={"kidney_rc": 0.92},
    )
    catalog.delete_model("exp1-l1")
    assert catalog.list_inferences() == []
    assert catalog.list_evaluations() == []
    with pytest.raises(NotFoundError):
        catalog.get_model("exp1-l1")


def _register_salience(catalog: Catalog, **kw: object) -> dict:
    defaults = {
        "model_ref": "exp1-l1",
        "input_path_relative": "data/p1.npz",
        "input_workstation": "mac",
        "map_path_relative": "out/salience/p1_salience.npz",
        "map_workstation": "mac",
        "overlay_path_relative": "out/salience/p1_salience.png",
        "target": "kidney",
        "method": "vanilla",
        "input_alias": "patient1",
    }
    defaults.update(kw)
    return catalog.register_salience(**defaults)  # type: ignore[arg-type]


def test_salience_links_to_model(catalog: Catalog) -> None:
    _register_model(catalog)
    sal = _register_salience(catalog, method="smoothgrad", samples=8, noise=0.2)
    assert sal["model_id"] == "exp1-l1"
    assert sal["samples"] == 8
    listed = catalog.list_salience(model_ref="exp1-l1")
    assert [s["id"] for s in listed] == [sal["id"]]
    assert catalog.get_salience(sal["id"])["target"] == "kidney"


def test_salience_rerun_replaces_same_map(catalog: Catalog) -> None:
    _register_model(catalog)
    first = _register_salience(catalog)
    again = _register_salience(catalog, overlay_path_relative=None)
    assert again["id"] == first["id"]
    assert again["created_at"] == first["created_at"]
    assert len(catalog.list_salience()) == 1


def test_salience_filters_by_target(catalog: Catalog) -> None:
    _register_model(catalog)
    _register_salience(catalog)
    _register_salience(
        catalog, target="lesion", map_path_relative="out/salience/p2_salience.npz"
    )
    assert len(catalog.list_salience()) == 2
    assert len(catalog.list_salience(target="lesion")) == 1
    assert catalog.list_salience(machine="cluster") == []


def test_salience_requires_existing_model(catalog: Catalog) -> None:
    with pytest.raises(NotFoundError):
        _register_salience(catalog)


def test_delete_salience_is_leaf_only(catalog: Catalog) -> None:
    _register_model(catalog)
    sal = _register_salience(catalog)
    catalog.delete_salience(sal["id"])
    assert catalog.list_salience() == []
    assert catalog.get_model("exp1-l1")["id"] == "exp1-l1"
    with pytest.raises(NotFoundError):
        catalog.delete_salience(sal["id"])


def test_delete_model_cascades_to_salience(catalog: Catalog) -> None:
    _register_model(catalog)
    _register_salience(catalog)
    catalog.delete_model("exp1-l1")
    assert catalog.list_salience() == []


def test_npz_alias_roundtrip(catalog: Catalog) -> None:
    catalog.register_npz(
        alias="patient1_recon1e8",
        path_relative="data/patient1.npz",
        workstation="mac",
        metadata={"shape": [128, 128, 128]},
    )
    got = catalog.get_npz("patient1_recon1e8")
    assert got["metadata"] == {"shape": [128, 128, 128]}


def test_delete_npz(catalog: Catalog) -> None:
    catalog.register_npz(
        alias="patient1_recon1e8", path_relative="data/p1.npz", workstation="mac"
    )
    catalog.delete_npz("patient1_recon1e8")
    assert catalog.list_npz() == []
    with pytest.raises(NotFoundError):
        catalog.get_npz("patient1_recon1e8")


def test_delete_evaluation_is_leaf_only(catalog: Catalog) -> None:
    _register_model(catalog)
    catalog.register_evaluation(model_ref="exp1-l1", metrics={"kidney_rc": 0.9})
    ev = catalog.list_evaluations()[0]
    catalog.delete_evaluation(ev["id"])
    assert catalog.list_evaluations() == []
    # model itself untouched
    assert catalog.get_model("exp1-l1")["id"] == "exp1-l1"


def test_delete_evaluation_missing_raises(catalog: Catalog) -> None:
    with pytest.raises(NotFoundError):
        catalog.delete_evaluation("does-not-exist")


def test_delete_hp_search(catalog: Catalog) -> None:
    catalog.register_hp_search(search_name="hp-v1", search_config="space: l1")
    catalog.delete_hp_search("hp-v1")
    assert catalog.list_hp_searches() == []
    with pytest.raises(NotFoundError):
        catalog.get_hp_search("hp-v1")


def test_inference_requires_existing_model(catalog: Catalog) -> None:
    with pytest.raises(NotFoundError):
        catalog.register_inference(
            model_ref="missing",
            input_path_relative="x.npz",
            input_workstation="mac",
            output_path_relative="y.npz",
            output_workstation="mac",
        )


def test_hp_search_register_and_replace(catalog: Catalog) -> None:
    catalog.register_hp_search(
        search_name="hp-v1",
        search_config="space: l1",
        best_value=0.9,
        best_params={"lr": 1e-3},
    )
    catalog.register_hp_search(
        search_name="hp-v1", search_config="space: l1", best_value=0.95
    )
    got = catalog.get_hp_search("hp-v1")
    assert got["best_value"] == 0.95
    assert len(catalog.list_hp_searches()) == 1


def test_purge_hpo_trial_models_removes_only_trial_rows(catalog: Catalog) -> None:
    """Legacy '<search>-trial_00042' rows go; real models stay."""
    _register_model(catalog, model_id="exp1-l1")
    _register_model(catalog, model_id="exp1-search-l1-trial_00007")
    _register_model(catalog, model_id="exp1-search-l1-trial_00042")
    # Not a generated trial id: the digits are not the whole suffix.
    _register_model(catalog, model_id="unet-trial_run_v2")

    deleted = catalog.purge_hpo_trial_models()

    assert sorted(deleted) == [
        "exp1-search-l1-trial_00007",
        "exp1-search-l1-trial_00042",
    ]
    remaining = {m["id"] for m in catalog.list_models()}
    assert remaining == {"exp1-l1", "unet-trial_run_v2"}


def test_purge_hpo_trial_models_dry_run_keeps_rows(catalog: Catalog) -> None:
    """--dry-run reports the same ids without touching the catalog."""
    _register_model(catalog, model_id="exp1-search-l1-trial_00007")

    reported = catalog.purge_hpo_trial_models(dry_run=True)

    assert reported == ["exp1-search-l1-trial_00007"]
    assert len(catalog.list_models()) == 1


def test_foreign_keys_enforced(catalog: Catalog) -> None:
    # Sanity: PRAGMA foreign_keys is actually on for this connection.
    conn: sqlite3.Connection = catalog._conn
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1


def test_config_path_pointer_round_trips(catalog: Catalog) -> None:
    """A model's config pointer (for inference) survives a get_model round trip."""
    _register_model(
        catalog,
        config_path_relative="outputs/exp1/checkpoints/config.json",
        config_workstation="cluster",
    )
    got = catalog.get_model("exp1-l1")
    assert got["config_path_relative"] == "outputs/exp1/checkpoints/config.json"
    assert got["config_workstation"] == "cluster"


class TestReRegisterKeepsChildRows:
    """Re-registering a model must not destroy what was measured about it.

    ``_upsert`` used ``INSERT OR REPLACE``, which resolves a UNIQUE conflict by
    DELETING the conflicting row. With ``PRAGMA foreign_keys = ON`` and
    ``ON DELETE CASCADE`` that delete took every evaluation, inference and
    salience row with it — hard deletes, no tombstone, nothing logged beyond a
    plain UPSERT entry. ``_derive_model_id`` carries no timestamp, so re-running
    a preset that pins its output_dir with allow_overwrite wiped its own
    measurement history.
    """

    @staticmethod
    def _counts(catalog: Catalog) -> dict[str, int]:
        return {
            table: catalog._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("models", "inferences", "evaluations", "salience_maps")
        }

    def test_foreign_keys_are_actually_on(self, catalog: Catalog) -> None:
        """Without this the failure mode is unreachable and the test is vacuous."""
        assert catalog._conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1

    def test_evaluations_survive_a_re_registration(self, catalog: Catalog) -> None:
        _register_model(catalog)
        catalog.register_evaluation(
            model_ref="exp1-l1",
            metrics={"kidney_rc_lesionmap": 0.94, "body_nmae": 0.11},
        )
        assert self._counts(catalog)["evaluations"] == 1

        _register_model(catalog, force=True)

        assert self._counts(catalog)["evaluations"] == 1
        stored = catalog._conn.execute("SELECT metrics FROM evaluations").fetchall()
        assert "kidney_rc_lesionmap" in stored[0][0]

    def test_the_row_is_updated_in_place(self, catalog: Catalog) -> None:
        _register_model(catalog, config="model: unet")

        _register_model(catalog, config="model: swinunetr", force=True)

        assert self._counts(catalog)["models"] == 1
        assert catalog.get_model("exp1-l1")["config"] == "model: swinunetr"
