"""Path mapping and upload transport of the Downloads page service."""

from __future__ import annotations

from pathlib import Path

import pytest

from spectro_ui.services import download_service as dl


def test_remote_for_mirrors_local_for(tmp_path: Path) -> None:
    root = tmp_path / "outputs"
    remote = "/data/spectro-nn/outputs/exp1/run_a"

    local = dl.local_for(remote, root, "/data/spectro-nn/outputs/")

    assert local == root / "exp1" / "run_a"
    assert dl.remote_for(local, root, "/data/spectro-nn/outputs/") == remote


def test_remote_for_outside_root_falls_back_to_the_folder_name(tmp_path: Path) -> None:
    local = tmp_path / "elsewhere" / "run_b"
    assert dl.remote_for(local, tmp_path / "outputs", "/r") == "/r/run_b"


def test_remote_for_without_a_remote_base_is_none(tmp_path: Path) -> None:
    assert dl.remote_for(tmp_path / "run", tmp_path, "") is None


def test_upload_full_never_overwrites_newer_remote_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: dict[str, object] = {}

    def fake_rsync(src: str, dst: str, **kwargs: object) -> tuple[bool, str]:
        seen.update(src=src, dst=dst, **kwargs)
        return True, "rsync ok"

    monkeypatch.setattr(dl.remote_service, "rsync", fake_rsync)

    ok, _ = dl.upload_full("core", tmp_path / "run", "/r/run/", excludes=["*.pt"])

    assert ok
    assert seen["src"] == f"{tmp_path / 'run'}/"
    assert seen["dst"] == "core:/r/run/"
    assert seen["extra_args"] == ["--update", "--itemize-changes", "--exclude=*.pt"]


def test_patient_index_marks_where_each_patient_exists(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    local = {"p1": tmp_path / "p1.npz", "p2": tmp_path / "p2.npz"}
    monkeypatch.setattr(dl, "local_inferences", lambda _d: local)
    monkeypatch.setattr(dl, "remote_inferences", lambda _h, _r: ["p2.npz", "p3.npz"])
    monkeypatch.setattr(dl, "patient_key", lambda p: Path(p).stem)

    entries = dl.patient_index("core", tmp_path, "/r/run")

    where = {e.key: (e.is_local, e.is_remote) for e in entries}
    assert where == {
        "p1": (True, False),  # local only (e.g. evaluated here, not uploaded)
        "p2": (True, True),
        "p3": (False, True),  # downloadable
    }


@pytest.mark.parametrize(
    ("name", "timepoint", "patient"),
    [
        ("patient-001_recon_smi_-t24.npz", "t24", "patient001"),
        ("patient-001_recon_smi_-t168.npz", "t168", "patient001"),
        ("patient_042_t96h.npz", "t96", "patient042"),
        ("patient_042_48h.npz", "t48", "patient042"),
        ("patient_042.npz", None, "patient042"),  # a trailing id, not a timepoint
        ("patient007.npz", None, "patient007"),
    ],
)
def test_timepoint_and_patient_are_parsed_from_the_filename(
    name: str, timepoint: str | None, patient: str
) -> None:
    path = Path("run/checkpoints/evaluation/test/test") / name

    assert dl.timepoint_label(path) == timepoint
    assert dl.patient_key(path) == patient


def test_patient_index_keeps_every_timepoint_of_a_patient(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """One pseudonym scanned at several timepoints is several files, not one."""
    t24 = tmp_path / "patient-001_x_-t24.npz"
    monkeypatch.setattr(dl.volume_service, "list_run_inferences", lambda _d: [t24])
    monkeypatch.setattr(
        dl,
        "remote_inferences",
        lambda _h, _r: ["patient-001_x_-t168.npz", "patient-001_x_-t24.npz"],
    )

    entries = dl.patient_index("core", tmp_path, "/r/run")

    assert [(e.patient_id, e.timepoint) for e in entries] == [
        ("patient001", "t24"),  # chronological, not lexical (t168 < t24)
        ("patient001", "t168"),
    ]
    assert [(e.is_local, e.is_remote) for e in entries] == [(True, True), (False, True)]


def test_patient_index_without_a_remote_dir_marks_nothing_remote(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(dl, "local_inferences", lambda _d: {"p1": tmp_path / "p1.npz"})

    (entry,) = dl.patient_index("core", tmp_path, None)

    assert entry.is_local and not entry.is_remote


@pytest.mark.parametrize(
    ("itemized", "summary"),
    [
        (
            [
                "cd+++++++++ checkpoints/evaluation/test/previous_20260922-200152/",
                "<f.st...... checkpoints/evaluation/test/metrics.json",
                "<f+++++++++ checkpoints/evaluation/test/eval_20260924-134534.log",
                "  3,012,345 100%   10.00MB/s    0:00:01 (xfr#2, to-chk=0/240)",
            ],
            "uploaded 2 file(s)",
        ),
        (
            ["          0 100%    0.00kB/s    0:00:00 (xfr#0, to-chk=0/240)"],
            "already up to date — nothing newer locally",
        ),
    ],
)
def test_upload_full_reports_how_many_files_went_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, itemized: list[str], summary: str
) -> None:
    def fake_rsync(src: str, dst: str, **kwargs: object) -> tuple[bool, str]:
        for line in itemized:
            kwargs["on_line"](line)  # type: ignore[operator]
        return True, itemized[-1]

    monkeypatch.setattr(dl.remote_service, "rsync", fake_rsync)
    shown: list[str] = []

    ok, msg = dl.upload_full("core", tmp_path, "/r/run", on_line=shown.append)

    assert ok and msg == summary
    assert shown == itemized  # the log still gets every line
