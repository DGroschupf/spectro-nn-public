"""``orchestration.launcher``: which launch path a plan takes, and the spawn
hand-off that marshals rank 0's loss back through a temp file."""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from spectro_nn.application.distributed import _LaunchPlan
from spectro_nn.core.results import TrainingResult
from spectro_nn.orchestration import launcher


def _config(seed: int = 7) -> MagicMock:
    config = MagicMock()
    config.runtime.seed = seed
    return config


def _result(loss: float = 0.25) -> TrainingResult:
    return TrainingResult(train_loss=loss, val_metrics=None, test_metrics=None)


def test_free_port_is_bindable() -> None:
    port = launcher._find_free_port()
    assert 1024 <= port <= 65535
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", port))


class TestRunTrainingDistributed:
    @pytest.fixture
    def calls(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, MagicMock]:
        mocks = {
            name: MagicMock(name=name)
            for name in ("seed_everything", "init_process_group_from_env", "cleanup")
        }
        for name, mock in mocks.items():
            monkeypatch.setattr(launcher, name, mock)
        mocks["_run_once"] = MagicMock(return_value=_result())
        monkeypatch.setattr(launcher, "_run_once", mocks["_run_once"])
        mocks["_spawn"] = MagicMock(return_value=_result(0.5))
        monkeypatch.setattr(launcher, "_spawn", mocks["_spawn"])
        return mocks

    def test_single_seeds_then_runs_in_process(
        self, calls: dict[str, MagicMock], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(launcher, "resolve_plan", lambda _c: _LaunchPlan("single"))
        config = _config(seed=11)

        result = launcher.run_training_distributed(config)

        calls["seed_everything"].assert_called_once_with(11)
        calls["_run_once"].assert_called_once_with(config, resume=False)
        calls["init_process_group_from_env"].assert_not_called()
        assert result.train_loss == 0.25

    def test_resume_does_not_reseed(
        self, calls: dict[str, MagicMock], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """RNG state comes from the saved bundle; reseeding would restart the
        shuffling sequence the run was in the middle of."""
        monkeypatch.setattr(launcher, "resolve_plan", lambda _c: _LaunchPlan("single"))

        launcher.run_training_distributed(_config(), resume=True)

        calls["seed_everything"].assert_not_called()
        calls["_run_once"].assert_called_once()
        assert calls["_run_once"].call_args.kwargs["resume"] is True

    def test_env_initialises_the_group_and_always_cleans_up(
        self, calls: dict[str, MagicMock], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(launcher, "resolve_plan", lambda _c: _LaunchPlan("env"))
        calls["_run_once"].side_effect = RuntimeError("boom")
        config = _config()

        with pytest.raises(RuntimeError, match="boom"):
            launcher.run_training_distributed(config)

        calls["init_process_group_from_env"].assert_called_once_with(config)
        calls["cleanup"].assert_called_once()

    def test_spawn_delegates_with_the_planned_process_count(
        self, calls: dict[str, MagicMock], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            launcher, "resolve_plan", lambda _c: _LaunchPlan("spawn", nprocs=4)
        )
        config = _config()

        result = launcher.run_training_distributed(config, resume=True)

        calls["_spawn"].assert_called_once_with(config, 4, resume=True)
        calls["_run_once"].assert_not_called()
        assert result.train_loss == 0.5


class TestSpawn:
    def test_reads_rank_zero_loss_and_removes_the_handoff_file(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        handoff: list[Path] = []

        def fake_spawn(fn: object, args: tuple, nprocs: int, join: bool) -> None:
            del fn, join
            _config_arg, procs, addr, port, result_path, resume = args
            assert (procs, addr, resume) == (nprocs, "127.0.0.1", False)
            assert isinstance(port, int)
            handoff.append(Path(result_path))
            Path(result_path).write_text(json.dumps({"train_loss": 0.125}))

        monkeypatch.setattr(launcher.mp, "spawn", fake_spawn)

        result = launcher._spawn(_config(), nprocs=2)

        assert result.train_loss == 0.125
        assert result.val_metrics is None
        assert not handoff[0].exists(), "temp hand-off file must be cleaned up"

    def test_carries_a_preemption_back_to_the_parent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Ctrl+C in spawn mode must still end in the resume hint, not "finished"."""

        def fake_spawn(fn: object, args: tuple, nprocs: int, join: bool) -> None:
            del fn, nprocs, join
            result_path = args[4]
            Path(result_path).write_text(
                json.dumps({"train_loss": 0.25, "preempted": True})
            )

        monkeypatch.setattr(launcher.mp, "spawn", fake_spawn)

        assert launcher._spawn(_config(), nprocs=2).preempted is True

    def test_a_missing_handoff_falls_back_to_zero_with_a_warning(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setattr(launcher.mp, "spawn", lambda *a, **k: None)
        # The parent pre-creates the file; a worker that never wrote leaves it
        # empty, which is not valid JSON.
        with caplog.at_level("WARNING", logger=launcher.__name__):
            result = launcher._spawn(_config(), nprocs=1)

        assert result.train_loss == 0.0
        assert "Could not read spawned rank-0 training result" in caplog.text


class TestSpawnWorker:
    @pytest.fixture
    def worker_env(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, MagicMock]:
        for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
            monkeypatch.delenv(name, raising=False)
        mocks = {
            "init": MagicMock(),
            "cleanup": MagicMock(),
            "run": MagicMock(return_value=_result(0.75)),
        }
        monkeypatch.setattr(launcher, "init_process_group_from_env", mocks["init"])
        monkeypatch.setattr(launcher, "cleanup", mocks["cleanup"])
        monkeypatch.setattr(launcher, "_run_once", mocks["run"])
        return mocks

    def test_main_rank_publishes_its_loss(
        self,
        worker_env: dict[str, MagicMock],
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setattr(launcher, "is_main_process", lambda: True)
        result_path = tmp_path / "result.json"

        launcher._spawn_worker(0, _config(), 2, "127.0.0.1", 12345, str(result_path))

        assert os.environ["RANK"] == "0"
        assert os.environ["WORLD_SIZE"] == "2"
        assert os.environ["MASTER_PORT"] == "12345"
        assert json.loads(result_path.read_text()) == {
            "train_loss": 0.75,
            "preempted": False,
        }
        worker_env["cleanup"].assert_called_once()

    def test_other_ranks_write_nothing_and_still_clean_up(
        self,
        worker_env: dict[str, MagicMock],
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setattr(launcher, "is_main_process", lambda: False)
        result_path = tmp_path / "result.json"

        launcher._spawn_worker(1, _config(), 2, "127.0.0.1", 12345, str(result_path))

        assert os.environ["LOCAL_RANK"] == "1"
        assert not result_path.exists()
        worker_env["cleanup"].assert_called_once()

    def test_cleanup_runs_even_when_training_fails(
        self, worker_env: dict[str, MagicMock], tmp_path: Path
    ) -> None:
        worker_env["run"].side_effect = RuntimeError("cuda gone")

        with pytest.raises(RuntimeError, match="cuda gone"):
            launcher._spawn_worker(0, _config(), 1, "127.0.0.1", 1, str(tmp_path / "r"))

        worker_env["cleanup"].assert_called_once()
