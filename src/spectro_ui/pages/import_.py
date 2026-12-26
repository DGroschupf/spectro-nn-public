"""Import — every way data enters (or is edited in) the catalog.

Primary flow: point at a training-run directory (or an outputs root for bulk)
and register everything it holds in one action — model, evaluation
(``metrics.json``), inferences (``*_pred.npz``) and HP search
(``search_results.json``). Manual per-object forms and edit/delete live in the
remaining tabs. Browsing is on the Catalog page.
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

from spectro_ui.services import catalog_service as cat

st.title(":material/upload: Import")
st.caption("Bring models, runs, datasets and results into the catalog.")

workstation = cat.active_workstation()
st.caption(f"Target: **{workstation}** — `{cat.db_path_for(workstation)}`")


def _error(exc: Exception) -> None:
    """Render a domain error without crashing the page."""
    st.error(str(exc))


def _show_report(report: dict) -> None:
    """Counts as metric chips + warnings list."""
    pairs = [(k, v) for k, v in report.items() if isinstance(v, int)]
    cols = st.columns(max(len(pairs), 1))
    for col, (key, val) in zip(cols, pairs, strict=False):
        col.metric(key.replace("_", " "), val)
    for warning in report.get("warnings") or []:
        st.warning(warning)


(
    tab_run_dir,
    tab_datasets,
    tab_model,
    tab_results,
    tab_edit,
) = st.tabs(
    [
        "From run dir",
        "Datasets (NPZ)",
        "Model",
        "Inference / Evaluation",
        "Edit / delete",
    ]
)

# ===========================================================================
# 1 — From run dir (primary)
# ===========================================================================
with tab_run_dir:
    st.markdown(
        "Auto-detects everything in a training-run directory: checkpoint → "
        "**model**, `metrics.json` → **evaluation**, `*_pred.npz` → "
        "**inferences**, `search_results.json` → **HP search**. "
        "Preview first, then register."
    )
    scope = st.segmented_control(
        "Scope",
        options=["Single run dir", "Outputs root (bulk)"],
        default="Single run dir",
        required=True,
        key="import_scope",
    )
    path_str = st.text_input(
        "Run dir" if scope == "Single run dir" else "Outputs root",
        value="",
        help=f"Absolute path under the '{workstation}' base dir.",
        key="import_run_path",
    )
    col_prev, col_reg = st.columns(2)
    ready = bool(path_str.strip()) and Path(path_str.strip()).is_dir()
    if path_str.strip() and not ready:
        st.error(f"Directory not found: `{path_str.strip()}`")

    def _ingest(dry_run: bool) -> dict:
        target = Path(path_str.strip())
        if scope == "Single run dir":
            return cat.ingest_run_dir(workstation, target, dry_run=dry_run)
        return cat.migrate_runs(workstation, target, dry_run=dry_run)

    if col_prev.button("Preview (dry-run)", disabled=not ready):
        try:
            _show_report(_ingest(dry_run=True))
        except Exception as exc:  # noqa: BLE001 - surface inline
            _error(exc)
    if col_reg.button("Register", type="primary", disabled=not ready):
        try:
            _show_report(_ingest(dry_run=False))
            st.success("Registered — see the Catalog page.")
        except Exception as exc:  # noqa: BLE001
            _error(exc)

# ===========================================================================
# 2 — Datasets (NPZ): single alias + spectro-DB / folder batch
# ===========================================================================
with tab_datasets:
    with st.expander("➕ Register a single NPZ under an alias"):
        with st.form("add_npz"):
            npz_alias = st.text_input("Alias *")
            npz_path = st.text_input("Absolute path to .npz *")
            npz_submit = st.form_submit_button("Register NPZ")
        if npz_submit:
            if not npz_alias or not npz_path:
                st.warning("Alias and path are required.")
            else:
                try:
                    cat.register_npz(workstation, npz_alias, Path(npz_path))
                    st.success(f"Registered '{npz_alias}'.")
                except Exception as exc:  # noqa: BLE001
                    _error(exc)

    st.markdown("**Batch discovery** — from the spectro pipeline DB or a folder scan.")

    # spectro's ``network_prep`` stage writes every archive under this fixed
    # name (its ``output_filename`` default), so the file name carries no
    # patient identity — the sidecars below do.
    _NPZ_FILENAME = "data.npz"
    # Provenance sidecar written next to the archive by ``network_prep``, plus
    # the artifact manifest spectro's Executor drops in the same folder. Read
    # as JSON so this page stays numpy-free — same contract as the
    # ``spectro db register-npz`` CLI.
    _PROVENANCE_SIDECAR = "provenance.json"
    _ARTIFACT_MANIFEST = "artifact_manifest.json"
    _PROVENANCE_KEYS = (
        "pseudonym",
        "patient_key",
        "timepoint_label",
        "hours_post_injection",
        "npz_schema_version",
        "real_data",
    )

    def _read_json(path: Path) -> dict:
        """Return *path* parsed as a JSON object, or {} if unusable."""
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return raw if isinstance(raw, dict) else {}

    def _read_provenance(npz_path: Path) -> dict:
        """Provenance columns recorded beside *npz_path*, {} if absent.

        Missing or malformed sidecars must never block registering a dataset
        that predates them — provenance enriches the catalog, it is not a
        precondition.
        """
        folder = Path(npz_path).parent
        raw = _read_json(folder / _PROVENANCE_SIDECAR)
        prov = {k: raw[k] for k in _PROVENANCE_KEYS if raw.get(k) is not None}
        artifact_id = _read_json(folder / _ARTIFACT_MANIFEST).get("artifact_id")
        if artifact_id is not None:
            prov["source_artifact_id"] = str(artifact_id)
        return prov

    def _alias_stem(candidate: dict, prov: dict, seen: set[str]) -> str:
        """Unique, human-readable stem for one candidate archive.

        Every archive is named ``data.npz``, so the file stem carries no
        identity: prefer the timepoint-scoped pseudonym from the provenance
        sidecar, fall back to the containing folder, and suffix the artifact id
        when two archives still collide (PVC / noise variants of one timepoint).
        """
        stem = str(prov.get("pseudonym") or "").strip()
        if not stem:
            stem = str(candidate.get("alias_stem") or "").strip()
        if not stem or stem == Path(_NPZ_FILENAME).stem:
            stem = Path(candidate["npz_path"]).parent.name
        base = stem
        artifact_id = candidate.get("artifact_id") or prov.get("source_artifact_id")
        if stem in seen and artifact_id is not None:
            stem = f"{base}_a{artifact_id}"
        suffix = 2
        while stem in seen:
            stem = f"{base}_{suffix}"
            suffix += 1
        seen.add(stem)
        return stem

    def _make_rows(
        candidates: list[dict], existing_aliases: set[str], prefix: str
    ) -> list[dict]:
        """Convert raw candidate dicts to preview rows."""
        rows = []
        seen: set[str] = set()
        for c in candidates:
            npz = Path(c["npz_path"])
            prov = _read_provenance(npz)
            if c.get("artifact_id") is not None:
                prov.setdefault("source_artifact_id", str(c["artifact_id"]))
            stem = _alias_stem(c, prov, seen)
            alias = f"{prefix}{stem}" if prefix else stem
            rows.append(
                {
                    "register": alias not in existing_aliases and npz.is_file(),
                    "alias": alias,
                    "stem": stem,
                    "exists_on_disk": npz.is_file(),
                    "timepoint": str(prov.get("timepoint_label") or "-"),
                    "real_data": bool(prov.get("real_data")),
                    "already_registered": alias in existing_aliases,
                    "_path": str(npz),
                    "_provenance": prov,
                }
            )
        return rows

    def _query_spectro_db(db_path: Path) -> list[dict]:
        """All live ``network_prep`` artifacts in the spectro pipeline DB.

        spectro records network-prep output as ``artifacts`` rows — one folder
        per archive, several per patient (timepoints, PVC / noise variants).
        ``stage_type`` and ``status`` are SQLAlchemy enum columns declared
        without ``values_callable``, so they hold the enum *names*; both
        spellings are accepted in case that changes.
        """
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                """
                SELECT p.pseudonym, a.id AS artifact_id, a.path AS artifact_dir
                FROM Patients p
                JOIN artifacts a ON a.patient_id = p.id
                WHERE a.stage_type IN ('NETWORK_PREP', 'network_prep')
                  AND a.status IN ('ACTIVE', 'active')
                  AND a.deleted_at IS NULL
                ORDER BY p.pseudonym, a.id
                """
            ).fetchall()
        finally:
            conn.close()
        return [
            {
                "alias_stem": r["pseudonym"],
                "npz_path": str(Path(r["artifact_dir"]) / _NPZ_FILENAME),
                "pseudonym": r["pseudonym"],
                "artifact_id": r["artifact_id"],
            }
            for r in rows
        ]

    def _scan_folder(folder: Path) -> list[dict]:
        """Recursively scan folder for .npz files."""
        return [
            {"alias_stem": f.stem, "npz_path": str(f)}
            for f in sorted(folder.rglob("*.npz"))
        ]

    mode_spectro, mode_folder = st.tabs(["From spectro DB", "From folder scan"])

    with mode_spectro:
        env_db = os.environ.get("DB_URL", "")
        default_db_path = (
            env_db[len("sqlite:///") :] if env_db.startswith("sqlite:///") else ""
        )
        col_db, col_prefix_s = st.columns([3, 1])
        with col_db:
            spectro_db_input = st.text_input(
                "spectro DB path (.sqlite / .db)",
                value=default_db_path,
                placeholder="/path/to/spectro_pipeline.db",
                key="spectro_db_input",
                help="Path to the spectro SQLite database. "
                "Set DB_URL env var (sqlite:////abs/path) to auto-fill.",
            )
        with col_prefix_s:
            alias_prefix_s = st.text_input(
                "Alias prefix", placeholder="e.g. v2/", key="prefix_s"
            )
        if st.button("🔍 Query spectro DB", type="primary", key="scan_db"):
            db_path = Path(spectro_db_input.strip())
            if not db_path.is_file():
                st.error(f"DB not found: `{db_path}`")
            else:
                try:
                    raw = _query_spectro_db(db_path)
                    existing = {
                        r["alias"] for r in cat.open_catalog(workstation).list_npz()
                    }
                    st.session_state["register_rows"] = _make_rows(
                        raw, existing, alias_prefix_s.strip()
                    )
                    st.session_state["register_mode"] = "db"
                    st.session_state["register_source"] = str(db_path)
                    st.session_state["register_prefix"] = alias_prefix_s.strip()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Query failed: {exc}")

    with mode_folder:
        col_path, col_prefix_f = st.columns([3, 1])
        with col_path:
            folder_input = st.text_input(
                "spectro output folder",
                placeholder="/path/to/spectro-nn/data/network_prep_output",
                key="folder_input",
            )
        with col_prefix_f:
            alias_prefix_f = st.text_input(
                "Alias prefix", placeholder="e.g. v2/", key="prefix_f"
            )
        if st.button("🔍 Scan folder", type="primary", key="scan_folder"):
            folder = Path(folder_input.strip())
            if not folder.is_dir():
                st.error(f"Folder not found: `{folder}`")
            else:
                raw = _scan_folder(folder)
                existing = {
                    r["alias"] for r in cat.open_catalog(workstation).list_npz()
                }
                st.session_state["register_rows"] = _make_rows(
                    raw, existing, alias_prefix_f.strip()
                )
                st.session_state["register_mode"] = "folder"
                st.session_state["register_source"] = str(folder)
                st.session_state["register_prefix"] = alias_prefix_f.strip()

    rows: list[dict] = st.session_state.get("register_rows", [])
    if rows:
        source = st.session_state.get("register_source", "")
        mode = st.session_state.get("register_mode", "")
        prefix = st.session_state.get("register_prefix", "")

        n_new = sum(
            1 for r in rows if not r["already_registered"] and r["exists_on_disk"]
        )
        n_missing = sum(1 for r in rows if not r["exists_on_disk"])
        n_exists = sum(1 for r in rows if r["already_registered"])
        st.caption(
            f"**{len(rows)}** file(s) found from `{source}` — "
            f"**{n_new}** new, **{n_exists}** already in catalog"
            + (f", **{n_missing}** missing on disk" if n_missing else "")
        )

        display_cols = [
            "register",
            "alias",
            "stem",
            "exists_on_disk",
            "timepoint",
            "real_data",
            "already_registered",
        ]
        edited = st.data_editor(
            pd.DataFrame(rows)[display_cols],
            column_config={
                "register": st.column_config.CheckboxColumn("Register", default=True),
                "exists_on_disk": st.column_config.CheckboxColumn(
                    "On disk", disabled=True
                ),
                "already_registered": st.column_config.CheckboxColumn(
                    "In catalog", disabled=True
                ),
                "timepoint": st.column_config.TextColumn("Timepoint", disabled=True),
                "real_data": st.column_config.CheckboxColumn(
                    "Real data", disabled=True
                ),
            },
            hide_index=True,
            width="stretch",
            key="register_editor",
        )
        selected = edited[edited["register"]].index.tolist()
        st.caption(f"{len(selected)} file(s) selected for registration.")
        if st.button(
            f"Register {len(selected)} dataset(s)",
            type="primary",
            disabled=len(selected) == 0,
        ):
            ok: list[str] = []
            errors: list[str] = []
            catalog = cat.open_catalog(workstation)
            reg = cat.registry()
            try:
                for idx in selected:
                    row = rows[idx]
                    try:
                        rel = reg.to_relative(workstation, Path(row["_path"]))
                        catalog.register_npz(
                            alias=row["alias"],
                            path_relative=rel,
                            workstation=workstation,
                            **(row.get("_provenance") or {}),
                        )
                        ok.append(row["alias"])
                    except Exception as exc:  # noqa: BLE001
                        errors.append(f"`{row['alias']}`: {exc}")
            finally:
                catalog.close()
                cat.bust_cache()
            if ok:
                shown = ", ".join(ok[:5]) + ("…" if len(ok) > 5 else "")
                st.success(f"Registered {len(ok)} dataset(s): {shown}")
            for err in errors:
                st.error(err)
            if ok:
                existing = {
                    r["alias"] for r in cat.open_catalog(workstation).list_npz()
                }
                raw = (
                    _query_spectro_db(Path(source))
                    if mode == "db"
                    else _scan_folder(Path(source))
                )
                st.session_state["register_rows"] = _make_rows(raw, existing, prefix)
                st.rerun()

# ===========================================================================
# 3 — Model (manual fallback)
# ===========================================================================
with tab_model:
    st.markdown("Manually register a checkpoint that has no standard run layout.")
    with st.form("add_model"):
        mid = st.text_input("Model id *")
        ckpt = st.text_input(
            "Checkpoint absolute path *",
            help=f"Must sit under the '{workstation}' base dir.",
        )
        config_src = st.text_input(
            "Run dir / config for inference",
            help="Training run dir (with checkpoints/config.json) or a config "
            "file. Stored so inference loads this model's config + "
            "normalization stats instead of guessing from the checkpoint path.",
        )
        alias = st.text_input("Alias")
        metrics_file = st.text_input(
            "Metrics JSON file path",
            help="Path to a metrics.json. Takes precedence over the pasted field.",
        )
        metrics_raw = st.text_area(
            "Metrics (JSON)",
            value="",
            help='Paste a JSON object, e.g. {"val_loss": 0.42}.',
        )
        notes = st.text_input("Notes")
        col_a, col_b = st.columns(2)
        allow_overwrite = col_a.checkbox("allow_overwrite (future)")
        force = col_b.checkbox("force (replace now)")
        submitted = st.form_submit_button("Register model")
    if submitted:
        try:
            if metrics_file.strip():
                mpath = Path(metrics_file.strip())
                if not mpath.is_file():
                    st.error(f"Metrics file not found: `{mpath}`")
                    st.stop()
                metrics = json.loads(mpath.read_text(encoding="utf-8"))
            elif metrics_raw.strip():
                metrics = json.loads(metrics_raw)
            else:
                metrics = None
            if not mid or not ckpt:
                st.warning("Model id and checkpoint path are required.")
            else:
                cat.register_model(
                    workstation,
                    id=mid,
                    checkpoint_abs=ckpt,
                    alias=alias or None,
                    config_src=config_src.strip() or None,
                    metrics=metrics,
                    notes=notes or None,
                    allow_overwrite=allow_overwrite,
                    force=force,
                )
                st.success(f"Registered '{mid}'.")
        except json.JSONDecodeError as exc:
            st.error(f"Metrics is not valid JSON: {exc}")
        except Exception as exc:  # noqa: BLE001
            _error(exc)

# ===========================================================================
# 4 — Inference / Evaluation records (manual fallback)
# ===========================================================================
with tab_results:
    models = cat.models_df(workstation)
    model_ids = models["id"].tolist() if not models.empty else []
    if not model_ids:
        st.caption("Register a model first — both record types link to one.")
    else:
        st.subheader("Log an existing inference output")
        with st.form("add_inference"):
            inf_model = st.selectbox("Model *", options=model_ids)
            inf_input = st.text_input("Input NPZ absolute path *")
            inf_output = st.text_input("Prediction NPZ absolute path *")
            inf_alias = st.text_input("Input alias (optional)")
            inf_notes = st.text_input("Notes", key="inf_notes")
            inf_submit = st.form_submit_button("Register inference")
        if inf_submit:
            if not inf_input or not inf_output:
                st.warning("Input and output paths are required.")
            else:
                try:
                    cat.register_inference(
                        workstation,
                        model_ref=inf_model,
                        input_abs=Path(inf_input),
                        output_abs=Path(inf_output),
                        input_alias=inf_alias or None,
                        notes=inf_notes or None,
                    )
                    st.success("Inference recorded.")
                except Exception as exc:  # noqa: BLE001
                    _error(exc)

        st.subheader("Record an evaluation from a metrics.json")
        with st.form("add_evaluation"):
            ev_model = st.selectbox("Model *", options=model_ids, key="ev_model")
            ev_metrics_file = st.text_input("metrics.json absolute path *")
            ev_notes = st.text_input("Notes", key="ev_notes")
            ev_submit = st.form_submit_button("Register evaluation")
        if ev_submit:
            mpath = Path(ev_metrics_file.strip())
            if not mpath.is_file():
                st.error(f"File not found: `{mpath}`")
            else:
                try:
                    metrics = json.loads(mpath.read_text(encoding="utf-8"))
                    if not isinstance(metrics, dict):
                        st.error("metrics.json must hold a JSON object.")
                    else:
                        cat.register_evaluation(
                            workstation,
                            ev_model,
                            metrics,
                            evaled_files=[{"metrics_json": str(mpath)}],
                            notes=ev_notes or None,
                        )
                        st.success("Evaluation recorded.")
                except (json.JSONDecodeError, OSError) as exc:
                    st.error(f"Could not read metrics: {exc}")
                except Exception as exc:  # noqa: BLE001
                    _error(exc)

# ===========================================================================
# 5 — Edit / delete
# ===========================================================================
with tab_edit:
    models = cat.models_df(workstation)
    model_ids = models["id"].tolist() if not models.empty else []
    if not model_ids:
        st.caption("No models in the catalog yet.")
    else:
        target = st.selectbox("Model", options=model_ids, key="model_action_target")
        col1, col2 = st.columns(2)
        with col1:
            new_alias = st.text_input("New alias", key="alias_input")
            if st.button("Set alias") and new_alias:
                try:
                    cat.set_alias(workstation, target, new_alias)
                    st.success("Alias set.")
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    _error(exc)
            add_tags = st.text_input("Add tags (comma-separated)", key="add_tags")
            remove_tags = st.text_input(
                "Remove tags (comma-separated)", key="remove_tags"
            )
            if st.button("Apply tags"):
                try:
                    cat.update_tags(
                        workstation,
                        target,
                        add=[t.strip() for t in add_tags.split(",") if t.strip()],
                        remove=[t.strip() for t in remove_tags.split(",") if t.strip()],
                    )
                    st.success("Tags updated.")
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    _error(exc)
        with col2:
            st.warning("Delete is a soft tombstone; it propagates on next sync.")
            confirm = st.checkbox("Yes, delete this model + its inferences/evals")
            if st.button("Delete model", type="primary", disabled=not confirm):
                try:
                    cat.delete_model(workstation, target)
                    st.success(f"Deleted '{target}'.")
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    _error(exc)

    inferences = cat.inferences_df(workstation)
    if not inferences.empty:
        with st.expander("Delete an inference", icon=":material/delete:"):
            inf_id = st.selectbox(
                "Inference id", options=inferences["id"].tolist(), key="inf_target"
            )
            if st.checkbox("Confirm delete", key="inf_confirm") and st.button(
                "Delete inference"
            ):
                try:
                    cat.delete_inference(workstation, inf_id)
                    st.success("Deleted.")
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    _error(exc)
