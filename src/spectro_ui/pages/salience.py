"""Salience — browse the salience maps registered in the catalog and view them.

Every ``spectro salience`` run started with a catalog model alias records a row
in the catalog's ``salience_maps`` table (CLI: ``spectro db list-salience``).
This page lists those rows, shows the overlay montage PNG, and renders the
map on the anatomy in the NiiVue 3D viewer — the same layers the Run page
shows right after a run, but reachable later without re-running anything.

Maps produced outside that flow (plain ``--model /path/to.pt``, or files
rsynced in from another machine) can be adopted into the catalog at the bottom
of the page.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from spectro_ui.components.niivue_viewer import (
    LESION_COLORMAP_NAME,
    SALIENCE_COLORMAP_NAME,
    ViewerOptions,
    VolumeSpec,
    render_viewer,
)
from spectro_ui.config import init_session_defaults, local_outputs_dir
from spectro_ui.services import catalog_service as cat
from spectro_ui.services import compute_service

init_session_defaults()

st.title(":material/flashlight_on: Salience")
st.caption(
    "Gradient saliency maps registered in the catalog: which input voxels "
    "drive the model's predicted activity in a region. Run new ones on "
    "**Run → Inference → Salience**."
)

workstation = cat.active_workstation()
st.caption(f"Workstation **{workstation}** — DB `{cat.db_path_for(workstation)}`")

records = cat.salience_records(workstation)


def _resolve(row: dict, ws_key: str, path_key: str) -> Path | None:
    """Absolute path for a stored ``(workstation, relative)`` pair, else None."""
    rel = row.get(path_key)
    ws = row.get(ws_key)
    if not rel or not ws:
        return None
    try:
        return cat.resolve_abs(workstation, str(ws), str(rel))
    except Exception:  # noqa: BLE001 — unknown workstation is just "unresolvable"
        return None


def _label(row: dict) -> str:
    """Compact one-line identity for a salience row in the picker."""
    stem = Path(str(row["map_path_relative"])).name.removesuffix("_salience.npz")
    return (
        f"{stem} · {row['model_id']} · {row['target']}/{row['method']} · "
        f"{str(row['salience_datetime'])[:19]}"
    )


# ===========================================================================
# Registered maps
# ===========================================================================
if not records:
    st.info(
        "No salience maps registered yet. Run one on **Run → Inference → Salience** "
        "with a catalog model (a run started from a checkpoint *path* is not "
        "logged), or adopt existing files below."
    )
else:
    model_ids = sorted({str(r["model_id"]) for r in records})
    targets = sorted({str(r["target"]) for r in records})
    f1, f2 = st.columns(2)
    pick_models = f1.multiselect("Model", options=model_ids, key="sal_pg_models")
    pick_targets = f2.multiselect(
        "Target region", options=targets, key="sal_pg_targets"
    )

    shown = [
        r
        for r in records
        if (not pick_models or str(r["model_id"]) in pick_models)
        and (not pick_targets or str(r["target"]) in pick_targets)
    ]
    st.dataframe(
        cat.salience_df(workstation).pipe(
            lambda df: df[df["id"].isin([r["id"] for r in shown])]
        ),
        width="stretch",
        hide_index=True,
    )

    if not shown:
        st.info("No maps match the filters.")
        st.stop()

    by_id = {str(r["id"]): r for r in shown}
    picked_id = st.selectbox(
        "Map",
        options=list(by_id),
        format_func=lambda i: _label(by_id[i]),
        key="sal_pg_pick",
    )
    row = by_id[picked_id]

    map_path = _resolve(row, "map_workstation", "map_path_relative")
    overlay_path = _resolve(row, "map_workstation", "overlay_path_relative")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Target", str(row["target"]))
    m2.metric("Method", str(row["method"]))
    m3.metric("Samples", row.get("samples") or "—")
    m4.metric("Noise", row.get("noise") if row.get("noise") is not None else "—")
    st.caption(
        f"model `{row['model_id']}` · input "
        f"`{row['input_workstation']}:{row['input_path_relative']}` · computed on "
        f"**{row['salience_machine']}**"
    )
    st.caption(f"map `{map_path or '(unresolvable path)'}`")

    if map_path is None or not map_path.is_file():
        st.warning(
            "The map file is not present on this machine — it was written on "
            f"**{row['map_workstation']}**. Pull it with the **Downloads** page "
            "(or rsync the output dir) to view it here."
        )
        if st.button("Delete this record", key="sal_pg_delete_missing"):
            cat.delete_salience(workstation, picked_id)
            st.rerun()
        st.stop()

    # --- overlay montage ---------------------------------------------------
    if overlay_path is not None and overlay_path.is_file():
        st.subheader("Overlay montage")
        st.image(str(overlay_path), caption=overlay_path.name, width="stretch")
    else:
        st.caption("No overlay PNG registered for this map (run was `--no-png`).")

    # --- 3D viewer ---------------------------------------------------------
    st.subheader("3D viewer")
    v1, v2, v3 = st.columns(3)
    layout = v1.selectbox(
        "Layout", options=["single", "side_by_side"], key="sal_pg_layout"
    )
    render_mode = v2.selectbox(
        "Mode", options=["slice", "render", "mip"], key="sal_pg_mode"
    )
    opacity = v3.slider("Salience opacity", 0.0, 1.0, 0.6, 0.05, key="sal_pg_opacity")

    try:
        niftis = compute_service.salience_niftis(map_path)
        lesion_nii = compute_service.salience_lesion_nifti(map_path)
    except (OSError, ValueError) as exc:
        st.error(f"Could not materialise the volumes for the viewer: {exc}")
        st.stop()

    if niftis is None:
        st.warning(
            "This npz predates the `salience_input_volume` key — re-run the "
            "salience mapping to view it in 3D (the montage above still works)."
        )
    else:
        input_nii, map_nii = niftis
        specs = [
            VolumeSpec(path=input_nii, name="input", colormap="gray", colorbar=False),
            VolumeSpec(
                path=map_nii,
                name="salience",
                colormap=SALIENCE_COLORMAP_NAME,
                opacity=float(opacity),
            ),
        ]
        if lesion_nii is not None:
            specs.append(
                VolumeSpec(
                    path=lesion_nii,
                    name="lesion",
                    colormap=LESION_COLORMAP_NAME,
                    opacity=0.6,
                )
            )
        render_viewer(
            specs,
            options=ViewerOptions(
                layout=layout,  # type: ignore[arg-type]
                render_mode=render_mode,  # type: ignore[arg-type]
                height_px=560,
            ),
        )

    with st.expander("Record"):
        st.json({k: v for k, v in row.items() if v is not None})
        if st.button("Delete this record", key="sal_pg_delete"):
            cat.delete_salience(workstation, picked_id)
            st.success("Deleted (the files on disk are kept).")
            st.rerun()

# ===========================================================================
# Adopt maps that were produced outside the catalog flow
# ===========================================================================
with st.expander("Register salience files from a directory"):
    st.caption(
        "Scans a directory for `*_salience.npz` and links each one to a catalog "
        "model. Use it for runs started from a checkpoint path, or for files "
        "copied in from another machine."
    )
    models_df = cat.models_df(workstation)
    model_options = models_df["id"].tolist() if not models_df.empty else []
    if not model_options:
        st.caption("No models in the catalog yet — register one on the Import page.")
    else:
        scan_dir = st.text_input(
            "Directory",
            value=str(local_outputs_dir() / "salience_out"),
            key="sal_pg_scan_dir",
        )
        adopt_model = st.selectbox(
            "Model", options=model_options, key="sal_pg_adopt_model"
        )
        a1, a2 = st.columns(2)
        adopt_target = a1.selectbox(
            "Target region",
            options=["whole", "body", "kidney", "lesion"],
            key="sal_pg_adopt_target",
            help="What the maps in this directory were computed for — stored as "
            "provenance, nothing is recomputed.",
        )
        adopt_method = a2.selectbox(
            "Method", options=["vanilla", "smoothgrad"], key="sal_pg_adopt_method"
        )

        found: list[Path] = []
        scan_path = Path(scan_dir).expanduser() if scan_dir else None
        if scan_path is not None and scan_path.is_dir():
            found = sorted(scan_path.glob("*_salience.npz"))
            st.caption(f"{len(found)} `*_salience.npz` file(s) found.")
        elif scan_dir:
            st.caption("Directory does not exist on this machine.")

        if found and st.button("Register these maps", type="primary"):
            registered, skipped = 0, []
            for npz_path in found:
                stem = npz_path.name.removesuffix("_salience.npz")
                png = npz_path.with_name(f"{stem}_salience.png")
                # The source npz is not stored in the output; fall back to the
                # map itself so the row still carries a resolvable input path.
                source = npz_path.with_name(f"{stem}.npz")
                try:
                    cat.register_salience(
                        workstation,
                        model_ref=adopt_model,
                        input_abs=source if source.is_file() else npz_path,
                        map_abs=npz_path,
                        overlay_abs=png if png.is_file() else None,
                        target=adopt_target,
                        method=adopt_method,
                        input_alias=stem,
                    )
                except Exception as exc:  # noqa: BLE001 — report, keep going
                    skipped.append(f"{npz_path.name}: {exc}")
                else:
                    registered += 1
            if registered:
                st.success(f"Registered {registered} salience map(s).")
            for msg in skipped:
                st.warning(msg)
            if registered:
                st.rerun()
