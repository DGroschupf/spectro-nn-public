"""Unit tests for the DataLoader worker runtime limits.

These guard the fix for the cluster crash ``received 0 items of ancdata`` /
``Pin memory thread exited unexpectedly``: file-descriptor exhaustion when
many persistent workers ship shared-memory tensors over a Unix socket.
"""

import resource
import signal
from collections.abc import Iterator

import pytest
import torch.multiprocessing as mp

from spectro_nn.application import worker_runtime


@pytest.fixture(autouse=True)
def _reset_module_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Undo the once-per-process guard and any strategy change."""
    monkeypatch.setattr(worker_runtime, "_configured", False)
    original = mp.get_sharing_strategy()
    yield
    mp.set_sharing_strategy(original)


class TestConfigureDataloaderWorkers:
    def test_no_workers_leaves_strategy_untouched(self) -> None:
        before = mp.get_sharing_strategy()
        worker_runtime.configure_dataloader_workers(0)
        assert mp.get_sharing_strategy() == before

    def test_workers_switch_to_file_system_sharing(self) -> None:
        worker_runtime.configure_dataloader_workers(4)
        assert mp.get_sharing_strategy() == "file_system"

    def test_env_override_selects_strategy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # macOS exposes only file_system; file_descriptor is Linux-only.
        if "file_descriptor" not in mp.get_all_sharing_strategies():
            pytest.skip("file_descriptor sharing unavailable on this platform")
        monkeypatch.setenv("SPECTRO_SHARING_STRATEGY", "file_descriptor")
        worker_runtime.configure_dataloader_workers(4)
        assert mp.get_sharing_strategy() == "file_descriptor"

    def test_unknown_strategy_keeps_current(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SPECTRO_SHARING_STRATEGY", "not_a_strategy")
        before = mp.get_sharing_strategy()
        worker_runtime.configure_dataloader_workers(4)
        assert mp.get_sharing_strategy() == before

    def test_raises_soft_open_file_limit_to_hard(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        applied: list[tuple[int, int]] = []
        monkeypatch.setattr(
            worker_runtime.resource,
            "getrlimit",
            lambda _: (1024, 65536),
        )
        monkeypatch.setattr(
            worker_runtime.resource,
            "setrlimit",
            lambda _, limits: applied.append(limits),
        )
        worker_runtime.configure_dataloader_workers(4)
        assert applied == [(65536, 65536)]

    def test_open_file_limit_failure_is_not_fatal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _refuse(*_args: object) -> None:
            raise ValueError("not permitted")

        monkeypatch.setattr(
            worker_runtime.resource, "getrlimit", lambda _: (1024, 4096)
        )
        monkeypatch.setattr(worker_runtime.resource, "setrlimit", _refuse)
        worker_runtime.configure_dataloader_workers(4)
        assert mp.get_sharing_strategy() == "file_system"

    def test_second_call_is_a_no_op(self, monkeypatch: pytest.MonkeyPatch) -> None:
        worker_runtime.configure_dataloader_workers(4)
        applied: list[str] = []
        monkeypatch.setattr(mp, "set_sharing_strategy", applied.append)
        monkeypatch.setenv("SPECTRO_SHARING_STRATEGY", "file_system")
        worker_runtime.configure_dataloader_workers(8)
        assert applied == []


def test_resource_module_is_available() -> None:
    """The limit lift depends on POSIX RLIMIT_NOFILE."""
    assert hasattr(resource, "RLIMIT_NOFILE")


def test_dataloader_worker_ignores_ctrl_c_and_still_seeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker must outlive Ctrl+C so the main process can finish the epoch."""
    seeded: list[int] = []
    monkeypatch.setattr(worker_runtime, "monai_worker_init_fn", seeded.append)

    worker_runtime.dataloader_worker_init(3)

    assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN
    assert seeded == [3]
