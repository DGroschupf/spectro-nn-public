"""Run ``spectro`` CLI commands in a subprocess and stream their output.

The Streamlit process stays torch-free: heavy compute runs as
``python -m spectro_nn.main <cmd>``. ``SPECTRO_WORKSTATION`` is forwarded so
catalog aliases resolve against, and results are logged into, the right
workstation's catalog.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np
import psutil

from spectro_nn.config.install_paths import checkout_root
from spectro_ui.services import volume_service

# The repo in a source checkout (runs start there, src/ goes on PYTHONPATH);
# None for an installed package, whose CLI is importable as it is.
REPO_ROOT = checkout_root()
_CLI_MODULE = "spectro_nn.main"


def _env(workstation: str) -> dict[str, str]:
    """Subprocess env: src on PYTHONPATH, workstation pinned for the catalog."""
    env = os.environ.copy()
    if REPO_ROOT is not None:
        paths = [str(REPO_ROOT / "src"), str(REPO_ROOT)]
        if env.get("PYTHONPATH"):
            paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(paths)
    env["SPECTRO_WORKSTATION"] = workstation
    return env


def _cwd() -> str | None:
    """Working directory for CLI subprocesses: the repo, else inherited."""
    return str(REPO_ROOT) if REPO_ROOT is not None else None


def _cli(*args: str) -> list[str]:
    """``python -m spectro_nn.main *args`` for this interpreter."""
    return [sys.executable, "-m", _CLI_MODULE, *args]


def _run(
    args: list[str],
    workstation: str,
    on_line: Callable[[str], None],
    timeout: int,
    *,
    proc_holder: dict | None = None,
) -> int:
    """Run ``spectro *args``, stream merged stdout/stderr, return the exit code.

    ``proc_holder`` (a shared ``{"proc": None}`` dict) receives the live
    ``Popen`` right after spawn, so a Stop button on another thread can call
    :func:`terminate_proc_holder`; killing the process closes its pipe, which
    ends the read loop.
    """
    proc = subprocess.Popen(
        _cli(*args),
        cwd=_cwd(),
        env=_env(workstation),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    if proc_holder is not None:
        proc_holder["proc"] = proc
    assert proc.stdout is not None
    for line in proc.stdout:
        on_line(line.rstrip())
    return proc.wait(timeout=timeout)


def terminate_proc_holder(proc_holder: dict) -> bool:
    """Stop-button handler: SIGTERM whatever process *proc_holder* names.

    Safe to call from a different thread than the one running ``_run`` —
    ``Popen.terminate`` is thread-safe. Returns False if nothing is running.
    """
    proc = proc_holder.get("proc")
    if proc is None or proc.poll() is not None:
        return False
    proc.terminate()
    return True


def run_cli(args: list[str], workstation: str) -> int:
    """Run ``spectro *args`` with this process's own stdout/stderr; exit code.

    For the detached eval worker, whose stdout already is its log file: the
    CLI writes there directly, so no pipe sits in between for anyone to drain.
    """
    return subprocess.run(
        _cli(*args),
        cwd=_cwd(),
        env=_env(workstation),
        stdin=subprocess.DEVNULL,
        check=False,
    ).returncode


def infer_args(
    model_ref: str,
    input_ref: str,
    output_dir: Path,
    device: str,
    rescale_to_input: bool,
    *,
    rescale_scope: str = "body",
    rescale_in_scope: bool = False,
    rescale_feather: float = 0.0,
    rescale_zero_outside: bool = False,
) -> list[str]:
    """``spectro infer`` arguments for a catalog model and input (alias or path).

    The count-renorm knobs are forwarded only when ``rescale_to_input`` is set.
    """
    cmd = [
        "infer",
        "--model",
        model_ref,
        "--input",
        input_ref,
        "--output",
        str(output_dir),
        "--device",
        device,
    ]
    if rescale_to_input:
        cmd += ["--rescale-to-input", "--rescale-scope", rescale_scope]
        cmd.append(
            "--rescale-in-scope" if rescale_in_scope else "--no-rescale-in-scope"
        )
        cmd += ["--rescale-feather", str(rescale_feather)]
        cmd.append(
            "--rescale-zero-outside"
            if rescale_zero_outside
            else "--no-rescale-zero-outside"
        )
    else:
        cmd.append("--no-rescale-to-input")
    return cmd


def run_inference(
    workstation: str,
    model_ref: str,
    input_ref: str,
    output_dir: Path,
    device: str,
    rescale_to_input: bool,
    on_line: Callable[[str], None],
    *,
    rescale_scope: str = "body",
    rescale_in_scope: bool = False,
    rescale_feather: float = 0.0,
    rescale_zero_outside: bool = False,
    timeout: int = 7200,
    proc_holder: dict | None = None,
) -> int:
    """Run ``spectro infer`` for a catalog model and input (alias or path).

    The CLI resolves ``model_ref`` (alias/id) to a checkpoint and ``input_ref``
    (NPZ alias or path/folder), and logs each prediction back to the catalog.
    """
    cmd = infer_args(
        model_ref,
        input_ref,
        output_dir,
        device,
        rescale_to_input,
        rescale_scope=rescale_scope,
        rescale_in_scope=rescale_in_scope,
        rescale_feather=rescale_feather,
        rescale_zero_outside=rescale_zero_outside,
    )
    return _run(cmd, workstation, on_line, timeout, proc_holder=proc_holder)


def run_inference_batch(
    workstation: str,
    items: list[tuple[str, str]],
    output_dir: Path,
    device: str,
    rescale_to_input: bool,
    on_line: Callable[[str], None],
    *,
    rescale_scope: str = "body",
    rescale_in_scope: bool = False,
    rescale_feather: float = 0.0,
    rescale_zero_outside: bool = False,
    timeout: int = 7200,
    proc_holder: dict | None = None,
    cancel_event: threading.Event | None = None,
) -> int:
    """Run ``spectro infer`` once per ``(model_ref, input_ref)`` pair.

    Lets each staged timepoint use its own model (patient dosimetry's
    per-timepoint override) while still writing every prediction into the same
    ``output_dir`` — the CLI names outputs ``<stem>_pred.npz``, so distinct
    input filenames never collide regardless of which model produced them.
    Runs every pair even after a failure, so partial predictions stay on disk
    for inspection; returns the first non-zero exit code, or 0 if all passed.
    ``cancel_event`` (a ``threading.Event``), if set between pairs, stops the
    loop early instead of starting the next model/input pair.
    """
    rc = 0
    for model_ref, input_ref in items:
        if cancel_event is not None and cancel_event.is_set():
            break
        on_line(f"== {Path(input_ref).name} (model={model_ref}) ==")
        item_rc = run_inference(
            workstation,
            model_ref,
            input_ref,
            output_dir,
            device,
            rescale_to_input,
            on_line,
            rescale_scope=rescale_scope,
            rescale_in_scope=rescale_in_scope,
            rescale_feather=rescale_feather,
            rescale_zero_outside=rescale_zero_outside,
            timeout=timeout,
            proc_holder=proc_holder,
        )
        if item_rc != 0 and rc == 0:
            rc = item_rc
    return rc


def run_salience(
    workstation: str,
    model_ref: str,
    input_ref: str,
    output_dir: Path,
    device: str,
    on_line: Callable[[str], None],
    *,
    target: str = "whole",
    method: str = "vanilla",
    samples: int = 16,
    noise: float = 0.15,
    also_infer: bool = True,
    make_png: bool = True,
    slices: int = 6,
    timeout: int = 7200,
) -> int:
    """Run ``spectro salience`` for a catalog model + input (alias or path).

    Resolves ``model_ref`` / ``input_ref`` exactly like ``run_inference`` and
    writes ``<stem>_salience.{npz,png}`` under ``output_dir``. The overlay PNG
    is what the Run page shows inline.
    """
    cmd = [
        "salience",
        "--model",
        model_ref,
        "--input",
        input_ref,
        "--output",
        str(output_dir),
        "--device",
        device,
        "--target",
        target,
        "--method",
        method,
        "--samples",
        str(samples),
        "--noise",
        str(noise),
        "--slices",
        str(slices),
    ]
    cmd.append("--also-infer" if also_infer else "--no-also-infer")
    cmd.append("--png" if make_png else "--no-png")
    return _run(cmd, workstation, on_line, timeout)


def run_validate(
    workstation: str,
    overrides: list[str],
    on_line: Callable[[str], None],
    *,
    timeout: int = 300,
) -> int:
    """Run ``spectro validate`` (compose + schema check, no compute).

    Streams the resolved config YAML through *on_line*; exit code 0 means the
    overrides compose cleanly — the Jobs page gates submission on this.
    """
    return _run(["validate", *overrides], workstation, on_line, timeout)


def start_training(
    workstation: str,
    overrides: list[str],
    log_path: Path,
    *,
    command: str = "train",
) -> int:
    """Launch ``spectro train`` (or ``optimize`` for a local search) detached.

    ``start_new_session=True`` puts the child in its own session/process
    group, so it does not receive SIGINT/SIGHUP when the Streamlit server is
    stopped or its terminal closes — training keeps running after the UI is
    gone. Stdout/stderr go straight to *log_path* (not a pipe) since nothing
    stays alive to drain a pipe; the Run page tails the file instead. Returns
    the child PID for status checks / cancellation.
    """
    return _spawn_detached(_cli(command, *overrides), _env(workstation), log_path)


EVAL_WORKER_MODULE = "spectro_ui.services.eval_jobs"
"""Module run as ``python -m`` for a detached evaluation (see its docstring)."""


def start_eval_job(workstation: str, worker_args: list[str], log_path: Path) -> int:
    """Launch the evaluation worker detached, exactly like :func:`start_training`.

    The worker chains ``spectro infer`` → ``spectro eval-preds`` → catalog
    record, so an evaluation outlives the page that started it. Output is
    unbuffered so the log file follows the job line by line — ``eval-preds``
    prints its per-file results without flushing. Returns the worker PID,
    which is also its process group id (see :func:`stop_process_group`).
    """
    env = _env(workstation)
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [sys.executable, "-m", EVAL_WORKER_MODULE, *worker_args]
    return _spawn_detached(cmd, env, log_path)


def _spawn_detached(cmd: list[str], env: dict[str, str], log_path: Path) -> int:
    """Start *cmd* in its own session with output appended to *log_path*."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab", buffering=0) as log_file:
        proc = subprocess.Popen(
            cmd,
            cwd=_cwd(),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    return proc.pid


def pid_running(pid: int) -> bool:
    """Whether *pid* is still actually running on this machine.

    Detached training is never ``wait()``-ed by this process (nothing should
    block on a multi-hour job), so a finished child sits as a zombie rather
    than disappearing — ``os.kill(pid, 0)`` stays truthy for a zombie, which
    would wrongly show "running" forever. ``psutil`` exposes the real state
    so a zombie reads as finished.
    """
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def stop_training(pid: int) -> bool:
    """Send SIGTERM to a detached local training process. Returns success."""
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return False
    return True


def stop_process_group(pid: int) -> bool:
    """SIGTERM a detached job's whole process group. Returns success.

    A detached eval worker is a session leader (``start_new_session``), so its
    group holds the CLI process it is waiting on too — signalling the worker
    alone would orphan a running ``spectro infer``.
    """
    try:
        os.killpg(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def cmdline_contains(pid: int, needle: str) -> bool:
    """Whether live process *pid*'s command line mentions *needle*.

    Tells a job's own process apart from an unrelated one that later reused
    its PID, before the page reports it running or signals it.
    """
    try:
        return needle in " ".join(psutil.Process(pid).cmdline())
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
        return False


MAX_TAIL_BYTES = 4_000_000
"""Cap on how much of a log file a tail read pulls into memory."""


def tail_file(path: Path, n_lines: int = 200) -> str:
    """Last *n_lines* of a local log file (empty string if unreadable/missing).

    Only the tail bytes are read (~400 B/line, capped at ``MAX_TAIL_BYTES``):
    a training log grows without bound and the UI re-reads it on every rerun,
    so reading the whole file would get slower the longer a run lives.
    """
    try:
        size = path.stat().st_size
        want = min(max(n_lines, 1) * 400, MAX_TAIL_BYTES)
        start = max(0, size - want)
        with path.open("rb") as fh:
            fh.seek(start)
            raw = fh.read()
    except OSError:
        return ""
    text = raw.decode("utf-8", errors="replace")
    if start:
        # Reading from a byte offset almost always lands mid-line.
        text = text.split("\n", 1)[-1]
    return "\n".join(text.splitlines()[-n_lines:])


def _to_niivue_axes(arr: np.ndarray) -> np.ndarray:
    """Reorder a model ``(Z, Y, X)`` array to NiiVue's ``(X, Y, Z)`` convention.

    NiiVue, reading a NIfTI with an identity affine, maps dim0->X (sagittal),
    dim1->Y (coronal), dim2->Z (axial): writing a model array as-is would show
    the axial stack as sagittal and vice versa — same fix as
    ``spectro_ui.components.volume_viewer._materialize``.
    """
    return np.ascontiguousarray(arr.transpose(2, 1, 0))


def salience_niftis(npz_path: Path) -> tuple[Path, Path] | None:
    """Materialise a ``*_salience.npz``'s volumes as NIfTI for the 3D viewer.

    Reads the ``salience_input_volume`` (anatomy) and ``salience`` (heatmap)
    arrays written by ``spectro salience`` and writes them next to the npz as
    ``<stem>_input.nii.gz`` / ``<stem>_map.nii.gz`` (identity affine — the data
    has no world-space orientation, only voxel geometry, and int16 with a
    scaling header, see
    :func:`spectro_ui.services.volume_service.as_display_nifti`). Cached:
    skipped if both files already exist, are newer than the npz, and are
    already in that format. Returns ``None`` if the npz predates the
    ``salience_input_volume`` key.
    """
    import nibabel as nib  # heavy — local import

    stem = npz_path.name.removesuffix("_salience.npz")
    out_input = npz_path.with_name(f"{stem}_input.nii.gz")
    out_map = npz_path.with_name(f"{stem}_map.nii.gz")

    npz_mtime = npz_path.stat().st_mtime
    if (
        out_input.exists()
        and out_map.exists()
        and out_input.stat().st_mtime >= npz_mtime
        and out_map.stat().st_mtime >= npz_mtime
        and volume_service.is_display_nifti(out_input)
        and volume_service.is_display_nifti(out_map)
    ):
        return out_input, out_map

    with np.load(npz_path) as data:
        if "salience_input_volume" not in data.files or "salience" not in data.files:
            return None
        base = np.asarray(data["salience_input_volume"], dtype=np.float32)
        sal = np.asarray(data["salience"], dtype=np.float32)

    nib.save(volume_service.as_display_nifti(_to_niivue_axes(base)), str(out_input))
    nib.save(volume_service.as_display_nifti(_to_niivue_axes(sal)), str(out_map))
    return out_input, out_map


def salience_lesion_nifti(npz_path: Path) -> Path | None:
    """Materialise a salience npz's ``lesion_map`` as a binary NIfTI overlay.

    Thresholded to {0, 1} (voxels >= 1 -> 1, else 0) for the
    ``niivue_viewer.LESION_COLORMAP_NAME`` black/grey step colormap. Label
    convention (spectro_nn.core.losses.pvc): 0 = background, 1/2 = kidneys
    (left/right), >= 3 = lesions — >= 1 so both kidneys show, not just one.
    Returns ``None`` if the npz has neither a ``lesion_maps`` nor
    ``lesion_map`` key (not every input has one; on-disk npz commonly use the
    plural — see ``spectro_nn.cli._dosimetry._pick_key``). Cached like
    :func:`salience_niftis`.
    """
    import nibabel as nib  # heavy — local import

    stem = npz_path.name.removesuffix("_salience.npz")
    out_lesion = npz_path.with_name(f"{stem}_lesion.nii.gz")

    npz_mtime = npz_path.stat().st_mtime
    if (
        out_lesion.exists()
        and out_lesion.stat().st_mtime >= npz_mtime
        and volume_service.is_display_nifti(out_lesion)
    ):
        return out_lesion

    with np.load(npz_path) as data:
        key = next((k for k in ("lesion_maps", "lesion_map") if k in data.files), None)
        if key is None:
            return None
        lesion = np.squeeze(np.asarray(data[key], dtype=np.float32))
    if lesion.ndim != 3:
        return None

    lesion_bin = _to_niivue_axes((lesion >= 1.0).astype(np.float32))
    nib.save(volume_service.as_display_nifti(lesion_bin), str(out_lesion))
    return out_lesion


def run_eval_preds(
    workstation: str,
    folder_preds: Path,
    output_json: Path,
    on_line: Callable[[str], None],
    *,
    timeout: int = 7200,
) -> int:
    """Run ``spectro eval-preds`` (metric-only) on a folder of prediction NPZs."""
    cmd = eval_preds_args(folder_preds, output_json)
    return _run(cmd, workstation, on_line, timeout)


def eval_preds_args(
    folder_preds: Path,
    output_json: Path,
    workers: int = 0,
    config: Path | None = None,
) -> list[str]:
    """``spectro eval-preds`` arguments: score *folder_preds* into *output_json*.

    *workers* is the CLI's process count; the default ``0`` lets it size the
    pool to the free cores and memory. *config* is the model's run
    ``config.json``: without it the CLI guesses the target and input keys and
    scores the objective with default weights.
    """
    args = [
        "eval-preds",
        "--folder-preds",
        str(folder_preds),
        "--output",
        str(output_json),
        "--workers",
        str(workers),
    ]
    if config is not None:
        args += ["--config", str(config)]
    return args


def run_dosimetry(
    workstation: str,
    folder: Path,
    output: Path,
    on_line: Callable[[str], None],
    *,
    true_source: str = "auto",
    with_dose: bool = False,
    real_data: bool = False,
    voxel_size_mm: float = 4.0,
    timeout: int = 3600,
    proc_holder: dict | None = None,
) -> int:
    """Run ``spectro dosimetry`` on a folder of timepoint NPZs."""
    cmd = [
        "dosimetry",
        "--folder",
        str(folder),
        "--output",
        str(output),
        "--true-source",
        true_source,
        "--dose" if with_dose else "--no-dose",
        "--voxel-size-mm",
        str(voxel_size_mm),
    ]
    if real_data:
        cmd.append("--real-data")
    return _run(cmd, workstation, on_line, timeout, proc_holder=proc_holder)
