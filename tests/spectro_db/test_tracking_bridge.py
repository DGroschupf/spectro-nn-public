"""SqliteTrackingAdapter behaviour against a fake CatalogPort (no torch)."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from spectro_nn.adapters import sqlite_tracking_adapter as tracking_module
from spectro_nn.adapters.sqlite_tracking_adapter import SqliteTrackingAdapter
from spectro_nn.ports.tracking_port import REGISTER_MODEL_TAG


class _FakeCatalog:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def register_trained_model(self, **kw: object) -> None:
        self.calls.append(kw)

    def register_evaluation(self, **kw: object) -> None:  # pragma: no cover
        ...

    def resolve_model_checkpoint(self, ref: str) -> Path:  # pragma: no cover
        return Path(ref)

    def resolve_npz_input(self, ref: str) -> Path:  # pragma: no cover
        return Path(ref)


def _run(adapter: SqliteTrackingAdapter, *, with_checkpoint: bool) -> None:
    adapter.start_run("run-1", tags={"phase": "final"})
    adapter.log_params({"lr": 0.001, "model": "unet"})
    adapter.log_metrics({"train_loss": 0.5}, step=0)
    adapter.log_metrics({"train_loss": 0.2, "val_loss": 0.25}, step=1)
    if with_checkpoint:
        adapter.log_artifact(Path("/base/outputs/exp1/best_model.pt"), "models")
    adapter.end_run()


def test_registers_model_on_end_run() -> None:
    catalog = _FakeCatalog()
    adapter = SqliteTrackingAdapter(
        catalog, model_id="exp1", training_machine="cluster", allow_overwrite=True
    )
    _run(adapter, with_checkpoint=True)

    assert len(catalog.calls) == 1
    call = catalog.calls[0]
    assert call["model_id"] == "exp1"
    assert call["checkpoint_path"] == Path("/base/outputs/exp1/best_model.pt")
    assert call["metrics"] == {"train_loss": 0.2, "val_loss": 0.25}
    assert call["allow_overwrite"] is True
    assert len(call["training_losses"]) == 2


def test_skips_registration_without_checkpoint() -> None:
    catalog = _FakeCatalog()
    adapter = SqliteTrackingAdapter(
        catalog, model_id="exp1", training_machine="cluster"
    )
    _run(adapter, with_checkpoint=False)
    assert catalog.calls == []


def test_run_opting_out_never_registers_a_model() -> None:
    """A run tagged register_model=false stays out of the catalog.

    This is how search trials and the metric-only post-training val/test runs
    are kept out of `models`, which records finished models only.
    """
    catalog = _FakeCatalog()
    adapter = SqliteTrackingAdapter(
        catalog, model_id="exp1-search-l1", training_machine="cluster"
    )
    adapter.start_run(
        "trial",
        tags={
            "output_dir": "/base/outputs/exp1-search-l1/trial_00007",
            REGISTER_MODEL_TAG: "false",
        },
    )
    adapter.log_metrics({"train/epoch_loss": 0.3}, step=0)
    adapter.log_artifact(Path("/base/.../trial_00007/checkpoints/final_model.pt"))
    adapter.end_run()

    assert catalog.calls == []


def test_opt_out_does_not_leak_into_the_next_run() -> None:
    """The flag is per-run: the following untagged run registers normally."""
    catalog = _FakeCatalog()
    adapter = SqliteTrackingAdapter(
        catalog, model_id="exp1", training_machine="cluster"
    )
    adapter.start_run("trial", tags={REGISTER_MODEL_TAG: "false"})
    adapter.log_artifact(Path("/base/outputs/exp1/best_model.pt"))
    adapter.end_run()
    _run(adapter, with_checkpoint=True)

    assert [c["model_id"] for c in catalog.calls] == ["exp1"]


def test_per_trial_output_dir_yields_unique_registration_id() -> None:
    """Runs sharing one adapter register under distinct ids/aliases.

    Search trials opt out of registration entirely; this remains the safety
    net for any other run that shares an adapter and does register.
    """
    catalog = _FakeCatalog()
    adapter = SqliteTrackingAdapter(
        catalog,
        model_id="exp1-search-l1",
        training_machine="cluster",
        allow_overwrite=True,
    )
    adapter.start_run(
        "trial",
        tags={"output_dir": "/base/outputs/exp1-search-l1/trial_00007"},
    )
    adapter.log_metrics({"train/epoch_loss": 0.3}, step=0)
    adapter.log_artifact(Path("/base/.../trial_00007/checkpoints/final_model.pt"))
    adapter.end_run()

    assert len(catalog.calls) == 1
    call = catalog.calls[0]
    assert call["model_id"] == "exp1-search-l1-trial_00007"
    assert call["alias"] == "exp1-search-l1-trial_00007"


def test_base_run_keeps_plain_model_id() -> None:
    """A normal run (output_dir basename == model_id) is unaffected."""
    catalog = _FakeCatalog()
    adapter = SqliteTrackingAdapter(
        catalog, model_id="exp1", training_machine="cluster", allow_overwrite=True
    )
    adapter.start_run("run", tags={"output_dir": "/base/outputs/exp1"})
    adapter.log_artifact(Path("/base/outputs/exp1/best_model.pt"))
    adapter.end_run()

    assert catalog.calls[0]["model_id"] == "exp1"
    assert catalog.calls[0]["alias"] == "exp1"


def test_tracking_failure_does_not_propagate() -> None:
    class _Boom(_FakeCatalog):
        def register_trained_model(self, **kw: object) -> None:
            raise RuntimeError("db down")

    adapter = SqliteTrackingAdapter(
        _Boom(), model_id="exp1", training_machine="cluster"
    )
    _run(adapter, with_checkpoint=True)  # must not raise


class _LockedCatalog(_FakeCatalog):
    """Fails the first ``failures`` registrations with ``error``."""

    def __init__(self, failures: int, error: Exception) -> None:
        super().__init__()
        self.failures = failures
        self.error = error
        self.attempts = 0

    def register_trained_model(self, **kw: object) -> None:
        self.attempts += 1
        if self.attempts <= self.failures:
            raise self.error
        super().register_trained_model(**kw)


@pytest.fixture
def slept(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record the retry waits instead of sleeping them."""
    waits: list[float] = []
    monkeypatch.setattr(tracking_module.time, "sleep", waits.append)
    return waits


def test_lock_error_at_end_of_run_is_retried_until_it_registers(
    slept: list[float],
) -> None:
    """Three jobs finishing close together lost their rows to one lock error."""
    catalog = _LockedCatalog(2, sqlite3.OperationalError("locking protocol"))
    adapter = SqliteTrackingAdapter(catalog, model_id="exp1", training_machine="c")

    _run(adapter, with_checkpoint=True)

    assert catalog.attempts == 3
    assert [c["model_id"] for c in catalog.calls] == ["exp1"]
    assert slept == [5.0, 10.0]


def test_a_lock_that_never_clears_gives_up_with_the_repair_command(
    slept: list[float], caplog: pytest.LogCaptureFixture
) -> None:
    catalog = _LockedCatalog(99, sqlite3.OperationalError("database is locked"))
    adapter = SqliteTrackingAdapter(catalog, model_id="exp1", training_machine="c")
    adapter.start_run("run-1", tags={"output_dir": "/base/outputs/exp1"})
    adapter.log_artifact(Path("/base/outputs/exp1/best_model.pt"), "models")

    with caplog.at_level("WARNING"):
        adapter.end_run()  # must not raise into the training loop

    assert catalog.attempts == 5
    assert len(slept) == 4
    assert "register_finished_run.py /base/outputs/exp1" in caplog.text


def test_other_errors_are_not_retried(slept: list[float]) -> None:
    catalog = _LockedCatalog(1, ValueError("model exists"))
    adapter = SqliteTrackingAdapter(catalog, model_id="exp1", training_machine="c")

    _run(adapter, with_checkpoint=True)

    assert catalog.attempts == 1
    assert catalog.calls == []
    assert slept == []


class ModelExistsError(RuntimeError):
    """Stands in for spectro_db's error of the same name (matched by name)."""


def _finish(adapter: SqliteTrackingAdapter, run_dir: Path) -> None:
    """One finished run writing into *run_dir*."""
    run_dir.mkdir(parents=True, exist_ok=True)
    adapter.start_run(run_dir.name, tags={"output_dir": str(run_dir)})
    adapter.log_params({"lr": 0.001})
    adapter.log_metrics({"train/epoch_loss": 0.4, "train/l_mf": 0.1}, step=0)
    adapter.log_artifact(run_dir / "checkpoints" / "final_model.pt", "models")
    adapter.end_run()


def test_row_is_saved_next_to_the_run_while_it_is_written(tmp_path: Path) -> None:
    """A job killed during the write still leaves its row on disk."""
    run_dir = tmp_path / "outputs" / "exp1"
    seen: list[bool] = []

    class _Watching(_FakeCatalog):
        def register_trained_model(self, **kw: object) -> None:
            seen.append((run_dir / tracking_module.PENDING_RECORD_NAME).is_file())
            super().register_trained_model(**kw)

    _finish(
        SqliteTrackingAdapter(_Watching(), model_id="exp1", training_machine="c"),
        run_dir,
    )

    assert seen == [True]
    assert not (run_dir / tracking_module.PENDING_RECORD_NAME).exists()


def test_a_failed_write_keeps_the_whole_row(
    tmp_path: Path, slept: list[float], caplog: pytest.LogCaptureFixture
) -> None:
    """The kept row is exactly what the write would have stored."""
    run_dir = tmp_path / "outputs" / "exp1"
    catalog = _LockedCatalog(99, sqlite3.OperationalError("locking protocol"))
    adapter = SqliteTrackingAdapter(catalog, model_id="exp1", training_machine="c")

    with caplog.at_level("WARNING"):
        _finish(adapter, run_dir)

    pending = run_dir / tracking_module.PENDING_RECORD_NAME
    record = tracking_module.read_pending_record(pending)
    assert record["model_id"] == "exp1"
    assert record["checkpoint_path"] == run_dir / "checkpoints" / "final_model.pt"
    assert record["training_losses"] == [
        {"step": 0, "train/epoch_loss": 0.4, "train/l_mf": 0.1}
    ]
    assert "failed to register model 'exp1'" in caplog.text
    assert str(pending) in caplog.text


def test_the_next_run_in_the_folder_writes_a_left_behind_row(
    tmp_path: Path, slept: list[float]
) -> None:
    outputs = tmp_path / "outputs"
    _finish(
        SqliteTrackingAdapter(
            _LockedCatalog(99, sqlite3.OperationalError("locking protocol")),
            model_id="old",
            training_machine="c",
        ),
        outputs / "old",
    )
    catalog = _FakeCatalog()

    _finish(
        SqliteTrackingAdapter(catalog, model_id="new", training_machine="c"),
        outputs / "new",
    )

    assert [c["model_id"] for c in catalog.calls] == ["new", "old"]
    assert catalog.calls[1]["training_losses"][0]["train/l_mf"] == 0.1
    assert list(outputs.glob(f"*/{tracking_module.PENDING_RECORD_NAME}")) == []


def _left_behind(outputs: Path, machine: str = "c") -> Path:
    """A pending row that run ``old``, trained on *machine*, left in *outputs*."""
    (outputs / "old").mkdir(parents=True)
    pending = outputs / "old" / tracking_module.PENDING_RECORD_NAME
    tracking_module._write_pending_record(
        pending,
        {
            "model_id": "old",
            "checkpoint_path": "/x/final_model.pt",
            "training_machine": machine,
        },
    )
    return pending


def test_a_left_behind_row_the_catalog_already_has_is_dropped(tmp_path: Path) -> None:
    """E.g. registered by hand with register_finished_run.py meanwhile."""
    outputs = tmp_path / "outputs"
    pending = _left_behind(outputs)

    class _Has(_FakeCatalog):
        def register_trained_model(self, **kw: object) -> None:
            if kw["model_id"] == "old":
                raise ModelExistsError("Model 'old' already exists")
            super().register_trained_model(**kw)

    _finish(
        SqliteTrackingAdapter(_Has(), model_id="new", training_machine="c"),
        outputs / "new",
    )

    assert not pending.exists()


def test_a_row_another_machine_left_is_not_written_here(tmp_path: Path) -> None:
    """A run dir rsynced over from nuk keeps its row for nuk to write."""
    outputs = tmp_path / "outputs"
    pending = _left_behind(outputs, machine="nuk")
    catalog = _FakeCatalog()

    _finish(
        SqliteTrackingAdapter(catalog, model_id="new", training_machine="cluster"),
        outputs / "new",
    )

    assert [c["model_id"] for c in catalog.calls] == ["new"]
    assert pending.is_file()


def test_a_left_behind_row_that_still_fails_stays(tmp_path: Path) -> None:
    outputs = tmp_path / "outputs"
    pending = _left_behind(outputs)

    class _Refuses(_FakeCatalog):
        def register_trained_model(self, **kw: object) -> None:
            if kw["model_id"] == "old":
                raise RuntimeError("outside the workstation base")
            super().register_trained_model(**kw)

    catalog = _Refuses()
    _finish(
        SqliteTrackingAdapter(catalog, model_id="new", training_machine="c"),
        outputs / "new",
    )

    assert [c["model_id"] for c in catalog.calls] == ["new"]
    assert pending.is_file()
