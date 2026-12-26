"""Shared fakes for the frontend tests."""

from __future__ import annotations

from collections.abc import Callable


def fake_ssh(
    out: str = "", err: str = "", rc: int = 0
) -> Callable[..., tuple[str, str, int]]:
    def fake(host: str, cmd: str, timeout: int = 30) -> tuple[str, str, int]:
        return out, err, rc

    return fake


def capturing_ssh(sink: list[str]) -> Callable[..., tuple[str, str, int]]:
    def fake(host: str, cmd: str, timeout: int = 30) -> tuple[str, str, int]:
        sink.append(cmd)
        return "Submitted batch job 42\n", "", 0

    return fake
