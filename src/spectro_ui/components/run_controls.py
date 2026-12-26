"""Pieces every "launch something" page needs, spelled the same way once.

Train / Inference / Dosimetry / Evaluate all start a ``spectro`` subprocess
against the workstation picked in the sidebar, and all of them used to repeat
the same header, the same "no models yet" guard and the same alias-or-path
input — each with slightly different wording. They live here instead, so the
four pages read as one tool.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath

import pandas as pd
import streamlit as st

from spectro_ui.services import catalog_service as cat
from spectro_ui.services import metric_service

DEVICES: tuple[str, ...] = ("auto", "cuda", "cpu")
"""Device choices offered by every run page; ``auto`` picks CUDA when present."""


def page_header(title: str, icon: str, caption: str) -> str:
    """Title + workstation badge + caption. Returns the active workstation.

    Every subprocess is launched with ``SPECTRO_WORKSTATION`` set to the
    returned name, so the badge is not decoration — it says which catalog the
    run will be logged to.
    """
    st.title(f"{icon} {title}")
    _, pick_reason = cat.auto_pick()
    workstation = cat.active_workstation()
    with st.container(horizontal=True, vertical_alignment="center"):
        st.badge(workstation, icon=":material/dns:", color="blue")
        st.caption(caption)
    if pick_reason in ("base-dir", "fallback"):
        st.warning(
            "This workstation was a fallback guess — set `SPECTRO_WORKSTATION` "
            "so runs are logged to the right catalog.",
            icon=":material/warning:",
        )
    return workstation


def models_or_stop(models: pd.DataFrame) -> list[str]:
    """Catalog model ids, or an explanatory box + ``st.stop()`` when empty."""
    ids = models["id"].tolist() if not models.empty else []
    if not ids:
        st.info(
            "No models in the catalog yet — train one, or register an existing "
            "run directory on the **Import** page.",
            icon=":material/inventory_2:",
        )
        st.stop()
    return ids


def npz_source(prefix: str, aliases: list[str], *, label: str = "Input") -> str:
    """Alias-or-path picker for an NPZ input, shared by inference and salience."""
    mode = st.segmented_control(
        f"{label} source",
        options=["NPZ alias", "Path / folder"],
        default="NPZ alias" if aliases else "Path / folder",
        required=True,
        key=f"{prefix}_mode",
    )
    if mode == "NPZ alias":
        if not aliases:
            st.caption(
                "No NPZ aliases registered — switch to Path / folder, or "
                "register datasets on the Import page."
            )
            return ""
        return st.selectbox("NPZ alias", options=aliases, key=f"{prefix}_alias")
    return st.text_input(
        "Path to a .npz file or a folder of .npz",
        value="",
        key=f"{prefix}_path",
        icon=":material/folder:",
    )


def model_run_dir(models: pd.DataFrame, workstation: str, model_id: str) -> Path | None:
    """Training run dir of a catalog model — its checkpoint's grandparent.

    Mirrors ``runs_service._run_dir``: a checkpoint lives at
    ``<output_dir>/checkpoints/<file>.pt``, so its grandparent is the model's
    ``data.output_dir`` — the directory after-training evaluation writes into.
    The run dir itself is resolved, not the checkpoint: a run downloaded
    without its ``.pt`` files still lives here, not on the training machine.
    A run downloaded elsewhere under this workstation's outputs (e.g.
    ``outputs/hydra-run/hydra-run/<run>``) is found by name before falling
    back to the recorded machine's path.
    """
    row = models[models["id"] == model_id] if not models.empty else models
    if row.empty:
        return None
    r = row.iloc[0]
    rel = PurePosixPath(str(r["checkpoint_path_relative"])).parent.parent
    try:
        run_dir = cat.resolve_abs(
            workstation, str(r["checkpoint_workstation"]), str(rel)
        )
        if run_dir.exists():
            return run_dir
        found = metric_service.locate_run_dir(
            cat.outputs_base_for(workstation), rel.name
        )
    except Exception:  # noqa: BLE001 — a default output dir is best-effort
        return None
    return found or run_dir
