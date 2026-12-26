"""Compare — cross-run analysis of metrics, per-sample breakdowns and configs.

Sources are catalog runs resolved to a local run dir, catalog ``evaluations``
rows (metrics live in the DB, no download needed) and ad-hoc ``metrics.json``
paths.  Both on-disk schemas are handled — the trainer/evaluator layout and
the flat evaluate-preds one — so anything the pipeline writes can be charted
here.  This page absorbed the former standalone Evaluate page; comparing one
source is just selecting one.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from spectro_ui.components import (
    log_view,
    run_controls,
    run_selector,
)
from spectro_ui.components import metric_charts as charts
from spectro_ui.config import (
    METRICS_JSON_NAME,
    init_session_defaults,
    local_outputs_dir,
    test_data_dir,
)
from spectro_ui.services import catalog_service as cat
from spectro_ui.services import (
    colors,
    compute_service,
    metric_service,
    prefs_service,
    runs_service,
)
from spectro_ui.services import download_service as dl
from spectro_ui.services import metric_catalog as mcat
from spectro_ui.services import metric_source_service as msrc
from spectro_ui.services import objective_service as objective
from spectro_ui.services import thesis_score_service as thesis

init_session_defaults()

st.title(":material/compare: Compare")

local_root = local_outputs_dir()
remote_base = st.session_state.get("remote_outputs_base", "")
remote_host = st.session_state["remote_db_host"]


# ---------------------------------------------------------------------------
# Selection helpers — pinned metrics are applied through session_state rather
# than the widget ``default=``, which Streamlit ignores once the key exists.
# Values that vanished from ``options`` are dropped so a stale pin cannot
# crash the widget.
# ---------------------------------------------------------------------------


def seed_selection(
    widget_key: str, saved: list[str], options: list[str], fallback: list[str]
) -> None:
    """Pre-fill a multiselect from saved picks in *options*, else *fallback*."""
    current = st.session_state.get(widget_key)
    if current is None:
        current = [m for m in saved if m in options] or fallback
    st.session_state[widget_key] = [m for m in current if m in options]


def pin_button(container, category: str, values: list[str], key: str) -> None:  # noqa: ANN001
    """Pin button that reports a failed write instead of pretending to save."""
    if container.button(
        "Pin",
        key=key,
        icon=":material/star:",
        help=f"Reuse these metrics as the {category} default",
    ):
        error = prefs_service.set_favorite_metrics(local_root, category, values)
        if error:
            st.error(f"Could not save favorites → {error}")
        else:
            st.toast(
                f"Pinned {len(values)} {category} metric(s)",
                icon=":material/star:",
            )


def run_test_set_evaluation(
    model_ref: str, test_input: str, output_dir: Path, device: str
) -> None:
    """Inference over a test folder, then metrics, then add it as a source.

    Two subprocesses rather than one: ``spectro inference`` writes prediction
    NPZs and ``spectro eval-preds`` scores them, which is the same pair the
    Evaluate page runs and the same pair after-training evaluation runs
    internally.  Predictions are nested one level deeper than metrics.json
    (``…/test/*.npz``) because that is the layout the download and volume
    services expect from a training-time evaluation.
    """
    metrics_path = output_dir / METRICS_JSON_NAME
    npz_dir = output_dir / "test"

    infer = log_view.stream(
        lambda on_line: compute_service.run_inference(
            cat.active_workstation(),
            model_ref,
            test_input,
            npz_dir,
            device,
            False,
            on_line,
        ),
        label="Inference",
        key="cmp_eval_infer",
    )
    if not infer.ok:
        return

    scored = log_view.stream(
        lambda on_line: compute_service.run_eval_preds(
            cat.active_workstation(), npz_dir, metrics_path, on_line
        ),
        label="Metrics",
        key="cmp_eval",
    )
    if not scored.ok or not metrics_path.is_file():
        return

    # Registering it as a path source is what makes the result show up in
    # every tab immediately, without waiting for a catalog sync.
    error = prefs_service.add_extra_source(
        local_root, f"{model_ref} (test set)", str(metrics_path)
    )
    if error:
        st.error(f"Scored, but could not add it as a source → {error}")
        return
    try:
        cat.register_evaluation(
            cat.active_workstation(),
            model_ref,
            metric_service.load_metrics_json(output_dir) or {},
            evaled_files=[{"folder": test_input}],
            notes=f"test-set eval from Compare → {output_dir}",
        )
    except Exception as exc:  # noqa: BLE001 — the source is added either way
        st.warning(f"Not recorded in the catalog: {exc}", icon=":material/warning:")
    st.rerun()


all_runs = runs_service.runs_overview()
if all_runs.empty:
    st.info("No runs available.")
    st.stop()

all_runs = run_selector.enrich_runs(all_runs)
runs = run_selector.apply_filters(
    all_runs, local_root, key_prefix="compare", default_include_eval=True
)

if runs.empty:
    st.info("No runs match filters.")
    st.stop()

sel = run_selector.sidebar_run_multiselect(
    runs, local_root, key="compare_runs", default_count=2
)

selected = runs[runs["label"].isin(sel)].copy() if sel else runs.iloc[0:0].copy()

# Resolve run dirs (local), with inline metrics download for missing ones.
resolved: dict[str, Path] = {}
run_id_by_label: dict[str, str] = {}
missing_rows: list[pd.Series] = []
for _, row in selected.iterrows():
    rd = dl.resolve_local(local_root, row, remote_base)
    if rd is None:
        missing_rows.append(row)
    else:
        resolved[row["label"]] = rd
        run_id_by_label[row["label"]] = row["run_id"]

if missing_rows:
    with st.container(border=True):
        st.warning(f"{len(missing_rows)} selected run(s) not downloaded locally.")
        st.caption(
            "Grab just the metrics JSONs (small) to compare now, or fetch "
            "full folders in the **Download Center**."
        )
        for row in missing_rows:
            cands = dl.remote_candidates(row, remote_base)
            remote_dir = dl.resolve_remote(remote_host, cands) if cands else None
            cols = st.columns([3, 2])
            cols[0].markdown(
                f"**{row['label']}** — "
                + (f"`{remote_dir}`" if remote_dir else "not found remotely")
            )
            if remote_dir and cols[1].button(
                "Download metrics",
                key=f"cmp_dl_{row['run_id']}",
                icon=":material/download:",
            ):
                target = dl.local_for(remote_dir, local_root, remote_base)
                with st.spinner(f"Downloading metrics for {row['label']}…"):
                    ok, msg = dl.download_metadata(remote_host, remote_dir, target)
                if ok:
                    st.rerun()
                else:
                    st.error(f"Download failed: {msg}")

# ---------------------------------------------------------------------------
# Build sources: catalog runs on disk + saved ad-hoc paths + catalog evals
# ---------------------------------------------------------------------------

sources: list[msrc.MetricSource] = []
with st.spinner("Loading metrics…"):
    for label, run_dir in resolved.items():
        sources.append(
            msrc.from_run_dir(
                label,
                run_dir,
                run_id=run_id_by_label.get(label),
                per_sample_override=prefs_service.get_per_sample_override(
                    local_root, label
                ),
            )
        )

    for entry in prefs_service.list_extra_sources(local_root):
        sources.append(
            msrc.from_metrics_path(
                entry.get("label") or Path(entry["metrics_path"]).parent.name,
                entry["metrics_path"],
                per_sample_override=entry.get("per_sample_path")
                or prefs_service.get_per_sample_override(
                    local_root, entry.get("label", "")
                ),
            )
        )

    catalog_evals = st.session_state.get("compare_catalog_evals") or {}
    for eval_label, raw in catalog_evals.items():
        sources.append(
            msrc.from_catalog_metrics(
                eval_label,
                raw,
                per_sample_override=prefs_service.get_per_sample_override(
                    local_root, eval_label
                ),
            )
        )

# ---------------------------------------------------------------------------
# Sources panel — status per source, per-sample wiring, ad-hoc adds
# ---------------------------------------------------------------------------

with st.expander(
    f"🗂 Sources ({len(sources)}) — status, per-sample files, add by path",
    expanded=not sources,
):
    if sources:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "source": s.label,
                        "origin": s.origin,
                        "schema": "evaluate-preds" if s.is_evalpreds else "evaluator",
                        "metrics": "ok" if s.payload else (s.error or "missing"),
                        "per-sample": (
                            f"{len(s.per_sample.records)} record(s) "
                            f"[{s.per_sample.schema}]"
                            if s.per_sample.ok
                            else (s.per_sample.error or "missing")
                        ),
                        "per-sample path": str(s.per_sample.path or ""),
                    }
                    for s in sources
                ]
            ),
            width="stretch",
            hide_index=True,
        )

    st.subheader("Attach a per_sample_metrics.json")
    st.caption(
        "The evaluator writes it next to metrics.json, so it is normally found "
        "automatically. Point at it here when the run was registered without "
        "one, or when the file lives elsewhere."
    )
    if sources:
        ps_cols = st.columns([2, 4, 1, 1])
        ps_target = ps_cols[0].selectbox(
            "Source", options=[s.label for s in sources], key="ps_override_target"
        )
        ps_path = ps_cols[1].text_input(
            "Absolute path",
            value=prefs_service.get_per_sample_override(local_root, ps_target) or "",
            key="ps_override_path",
            label_visibility="visible",
        )
        if ps_cols[2].button("Attach", key="ps_override_save"):
            candidate = Path(ps_path).expanduser()
            if not candidate.is_file():
                st.error(f"Not a file: {candidate}")
            else:
                probe = metric_service.load_per_sample(None, candidate)
                if not probe.ok:
                    st.error(f"Unusable per-sample file → {probe.error}")
                else:
                    error = prefs_service.set_per_sample_override(
                        local_root, ps_target, str(candidate)
                    )
                    if error:
                        st.error(f"Could not save override → {error}")
                    else:
                        st.toast(
                            f"Attached {len(probe.records)} record(s) [{probe.schema}]",
                            icon=":material/link:",
                        )
                        st.rerun()
        if ps_cols[3].button("Detach", key="ps_override_clear"):
            prefs_service.clear_per_sample_override(local_root, ps_target)
            st.rerun()

    st.subheader("Add a metrics.json by path")
    add_cols = st.columns([2, 4, 1])
    new_label = add_cols[0].text_input("Label", value="", key="src_add_label")
    new_path = add_cols[1].text_input(
        "Absolute path to metrics.json", value="", key="src_add_path"
    )
    if add_cols[2].button("Add", key="src_add_btn"):
        candidate = Path(new_path).expanduser()
        if not candidate.is_file():
            st.error(f"Not a file: {candidate}")
        else:
            label = new_label.strip() or candidate.parent.name or candidate.stem
            probe = msrc.from_metrics_path(label, str(candidate))
            if probe.error:
                st.error(f"Unusable metrics file → {probe.error}")
            else:
                error = prefs_service.add_extra_source(
                    local_root, label, str(candidate)
                )
                if error:
                    st.error(f"Could not save source → {error}")
                else:
                    st.rerun()

    saved_sources = prefs_service.list_extra_sources(local_root)
    if saved_sources:
        rm_cols = st.columns([2, 1])
        rm_label = rm_cols[0].selectbox(
            "Saved path sources",
            options=[s.get("label", "?") for s in saved_sources],
            key="src_rm_label",
        )
        if rm_cols[1].button("Remove", key="src_rm_btn"):
            prefs_service.remove_extra_source(local_root, rm_label)
            st.rerun()

    st.subheader("Score a model on a test set")
    st.caption(
        "Runs inference over a folder of test NPZs and scores the predictions, "
        "then adds the result here as a source. This is the path for a model "
        "that has never been evaluated — a single run is a complete answer on "
        "the Ranking tab, which scores the uncorrected input on the same "
        "scale."
    )
    eval_models = cat.models_df(cat.active_workstation())
    if eval_models.empty:
        st.caption(
            "No models in the catalog yet — train one, or register an "
            "existing run directory on the Import page."
        )
    else:
        ev_model_ids = eval_models["id"].tolist()
        run_cols = st.columns([3, 4, 2])
        eval_model = run_cols[0].selectbox(
            "Model", options=ev_model_ids, key="cmp_eval_model"
        )
        eval_input = run_cols[1].text_input(
            "Folder of test NPZs",
            value=str(test_data_dir()),
            key="cmp_eval_input",
            icon=":material/folder:",
            help="Ground truth included, same layout as training.",
        )
        eval_device = run_cols[2].selectbox(
            "Device", options=run_controls.DEVICES, key="cmp_eval_device"
        )
        eval_run_dir = run_controls.model_run_dir(
            eval_models, cat.active_workstation(), eval_model
        )
        # Same layout after-training evaluation writes, so the metrics land
        # where resolve_local already looks for this model's run.
        eval_out = (
            eval_run_dir / "checkpoints" / "evaluation" / "test"
            if eval_run_dir is not None
            else local_root / "eval_out" / str(eval_model)
        )
        st.caption(f"Writes to `{eval_out}`")
        if st.button(
            "Run evaluation and add as a source",
            type="primary",
            icon=":material/fact_check:",
            disabled=not (eval_input and eval_model),
            key="cmp_eval_go",
        ):
            run_test_set_evaluation(
                str(eval_model), eval_input, eval_out, str(eval_device)
            )
        else:
            log_view.replay("cmp_eval", label="Last test-set evaluation log")

    st.subheader("Add a catalog evaluation")
    st.caption("Evaluations whose metrics live in the DB — no run folder needed.")
    evals_df = cat.evaluations_df(cat.active_workstation())
    if evals_df.empty:
        st.caption("No evaluations in the catalog yet.")
    else:
        evals_df = evals_df.copy()
        evals_df["_label"] = (
            evals_df["id"].astype(str).str[:8]
            + " — "
            + evals_df["model_id"].astype(str)
            + " ("
            + evals_df["evaluation_datetime"].astype(str).str[:19]
            + ")"
        )
        ev_cols = st.columns([4, 1, 1])
        ev_pick = ev_cols[0].selectbox(
            "Evaluation", options=evals_df["_label"].tolist(), key="cmp_eval_pick"
        )
        if ev_cols[1].button("Add", key="cmp_eval_add"):
            row = evals_df[evals_df["_label"] == ev_pick].iloc[0]
            store = dict(st.session_state.get("compare_catalog_evals") or {})
            store[str(row["model_id"])] = row["metrics"]
            st.session_state["compare_catalog_evals"] = store
            st.rerun()
        if ev_cols[2].button("Clear added", key="cmp_eval_clear"):
            st.session_state["compare_catalog_evals"] = {}
            st.rerun()

usable = [s for s in sources if s.payload]
if not usable:
    st.info(
        "No metrics loaded. Select runs in the sidebar, or add a metrics.json "
        "by path in **Sources** above."
    )
    st.stop()

failed = [s for s in sources if not s.payload]
for src in failed:
    st.warning(f"**{src.label}** — no metrics loaded: {src.error}")

color_key_by_label = {s.label: (s.run_id or s.label) for s in usable}
color_map = colors.run_color_map(color_key_by_label)
src_color_map = colors.source_dashed_color_map(color_key_by_label)

aggregate = msrc.payloads(usable)

st.caption(
    f"Comparing **{len(usable)} source(s)** · "
    + " · ".join(f"{s.label} ({s.origin})" for s in usable)
)

(
    tab_overview,
    tab_rank,
    tab_dist,
    tab_gain,
    tab_lesion,
    tab_guide,
    tab_configs,
    tab_curves,
) = st.tabs(
    [
        "Overview",
        "Ranking",
        "Distributions",
        "Improvement",
        "Lesion size",
        "Metric guide",
        "Configs",
        "Training curves",
    ]
)

# ---------------------------------------------------------------------------
# Per-patient records, loaded once — Overview, Distributions, Improvement and
# Lesion size all read the same frame.  Sources without a
# ``per_sample_metrics.json`` fall back to the aggregate means in Overview
# rather than blanking every tab.
# ---------------------------------------------------------------------------
per_frames: list[pd.DataFrame] = []
per_problems: list[str] = []
for src in usable:
    if not src.per_sample.ok:
        per_problems.append(f"**{src.label}** — {src.per_sample.error}")
        continue
    frame = metric_service.per_sample_dataframe_for(src.per_sample)
    if frame.empty:
        per_problems.append(
            f"**{src.label}** — {len(src.per_sample.records)} record(s) at "
            f"`{src.per_sample.path}` produced no numeric rows "
            f"(schema: {src.per_sample.schema})"
        )
        continue
    frame.insert(0, "run", src.label)
    per_frames.append(frame)

per_df = pd.concat(per_frames, ignore_index=True) if per_frames else pd.DataFrame()
if per_df.empty:
    pooled_df = per_df
else:
    per_df["series"] = per_df["run"] + per_df["source"].map(
        {"output": " (pred)", "input": " (input)"}
    ).fillna("")
    # ``lesion_1`` is the first lesion *of that patient*, so the index means
    # something different for everyone — pooling those blocks across a cohort
    # averages unrelated lesions.  They are kept out of every view except the
    # lesion-size curve, which plots them individually against their volume.
    pooled_df = per_df[~per_df["organ"].map(mcat.is_lesion_instance)].copy()

gains_df = charts.gain_frame(pooled_df)
has_per_patient = not pooled_df.empty

if per_problems and has_per_patient:
    # Only reported when *everything* was missing before, so a run that failed
    # to load beside one that succeeded just vanished from Overview, Ranking,
    # Distributions and Improvement with no explanation — leaving a two-run
    # comparison silently showing one.
    st.warning(
        f"{len(per_problems)} of {len(usable)} sources have no per-patient "
        "records and are missing from Overview, Ranking, Distributions and "
        "Improvement. They still appear under aggregate means.",
        icon=":material/scatter_plot:",
    )
    for problem in per_problems:
        st.caption(problem)


def per_patient_missing_note() -> None:
    """Explain an empty distribution view with its fix, not a bare caption."""
    st.info(
        "This view needs per-patient records. Attach a "
        "`per_sample_metrics.json` under **Sources → Attach a "
        "per_sample_metrics.json** above — the evaluator writes one next to "
        "`metrics.json`.",
        icon=":material/scatter_plot:",
    )
    for problem in per_problems:
        st.caption(problem)


def available_pairs(frame: pd.DataFrame) -> list[tuple[str, str]]:
    """``(region, metric)`` pairs present in a tidy frame, anatomically sorted."""
    if frame.empty:
        return []
    pairs = {
        (str(organ), str(metric))
        for organ, metric in zip(frame["organ"], frame["metric"], strict=True)
    }
    return sorted(pairs, key=lambda pair: (mcat.organ_sort_key(pair[0]), pair[1]))


_PICKER_DEFAULT_REGIONS = ("kidney", "lesion", "body", "global")


def metric_picker(
    frame: pd.DataFrame, key_prefix: str, max_default: int = 4
) -> list[tuple[str, str]]:
    """Region → family → metric selection, returning ``(region, metric)`` pairs.

    A flat multiselect over ~46 alphabetically sorted names makes finding
    "the kidney recovery numbers" a search problem.  Narrowing by region and
    by what the metric measures leaves a list short enough to read, and the
    default lands on the headline set instead of whatever sorts first.
    """
    pairs = available_pairs(frame)
    if not pairs:
        return []
    organs = mcat.sort_organs(sorted({organ for organ, _ in pairs}))
    families = [
        family
        for family in mcat.FAMILY_ORDER
        if any(mcat.resolve(metric).family == family for _, metric in pairs)
    ]

    with st.container(border=True):
        row = st.columns([3, 3, 5])
        region_default = [o for o in _PICKER_DEFAULT_REGIONS if o in organs]
        chosen_organs = row[0].multiselect(
            "Regions",
            options=organs,
            default=region_default or organs[:2],
            format_func=mcat.organ_label,
            key=f"{key_prefix}_organs",
        )
        chosen_families = row[1].multiselect(
            "Measures",
            options=families,
            format_func=lambda f: mcat.FAMILY_LABEL[f],
            help="Leave empty for all.",
            key=f"{key_prefix}_families",
        )
        pool = [
            pair
            for pair in pairs
            if pair[0] in chosen_organs
            and (not chosen_families or mcat.resolve(pair[1]).family in chosen_families)
        ]
        by_label = {mcat.qualified_label(o, m): (o, m) for o, m in pool}
        headline = [
            mcat.qualified_label(o, m) for o, m in mcat.headline_defaults(set(pool))
        ]
        options = list(by_label)
        seed_selection(
            f"{key_prefix}_metrics",
            prefs_service.get_favorite_metrics(local_root, key_prefix),
            options,
            (headline or options)[:max_default],
        )
        picked = row[2].multiselect(
            "Metrics", options=options, key=f"{key_prefix}_metrics"
        )
        pin_button(row[2], key_prefix, picked, f"pin_{key_prefix}")
    return [by_label[label] for label in picked]


# ---------------------------------------------------------------------------
# Metric guide: formula + plain-language meaning + illustrative
# gauge for every metric this app can show. Purely reference material — the
# gauge "example" values are made up, not read from any selected source.
# ---------------------------------------------------------------------------
_GUIDE_DIRECTION_LABEL = {
    "lower": ":material/arrow_downward: Lower is better",
    "higher": ":material/arrow_upward: Higher is better",
    "close_to_1": ":material/target: Closer to 1 is better",
}

_METRIC_GUIDE: dict[str, list[dict]] = {
    "Global (whole volume)": [
        {
            "id": "nmae",
            "name": "NMAE — Normalized Mean Absolute Error",
            "formula": r"\text{NMAE} = \dfrac{\text{mean}_{\text{body}}\,"
            r"|pred - target|}{\text{mean}_{\text{body}}\,|target| "
            r"+ \epsilon}",
            "desc": (
                "Average voxel-by-voxel error inside the body, scaled by how "
                "much true activity is there. Because it's normalized, a "
                "high-dose and a low-dose scan can be compared on the same "
                "scale."
            ),
            "direction": "lower",
            "vmin": 0.0,
            "vmax": 0.5,
            "ideal": 0.0,
            "example": 0.08,
        },
        {
            "id": "mae",
            "name": "MAE — Mean Absolute Error",
            "formula": r"\text{MAE} = \text{mean}\,|pred - target|",
            "desc": (
                "The most basic error metric: average absolute difference per "
                "voxel, in the image's own physical units. Unlike NMAE it "
                "isn't rescaled, so it can't be compared across scans with "
                "very different activity levels."
            ),
            "direction": "lower",
            "vmin": 0.0,
            "vmax": 1.0,
            "ideal": 0.0,
            "example": 0.15,
        },
        {
            "id": "rmse",
            "name": "RMSE — Root Mean Squared Error",
            "formula": r"\text{RMSE} = \sqrt{\text{mean}\big((pred-target)^2\big)}",
            "desc": (
                "Same idea as MAE, but errors are squared before averaging, "
                "so a few big misses hurt the score more than many small "
                "ones."
            ),
            "direction": "lower",
            "vmin": 0.0,
            "vmax": 1.0,
            "ideal": 0.0,
            "example": 0.22,
        },
        {
            "id": "vaa",
            "name": "VAA — Voxel Activity Agreement",
            "formula": r"\text{VAA} = 100 \times \dfrac{\#\{v : |pred_v - target_v| / "
            r"|target_v| < 5\%\}}{\#\{\text{relevant voxels}\}}",
            "desc": (
                "Percentage of voxels where the prediction lands within 5% "
                'of the true value. A quick, intuitive "how many voxels did '
                'the model basically get right" number.'
            ),
            "direction": "higher",
            "vmin": 0.0,
            "vmax": 100.0,
            "ideal": 100.0,
            "example": 82.0,
            "suffix": "%",
        },
        {
            "id": "leakage",
            "name": "Background leakage",
            "formula": r"\text{leakage} = \dfrac{\text{mean}_{\text{outside body}}"
            r"\,|pred|}{\text{mean}_{\text{inside body}}\,|target| "
            r"+ \epsilon}",
            "desc": (
                "True activity only exists inside the patient's body, so "
                "anything the model predicts outside it is a hallucinated "
                "artifact. Should sit at (or very near) zero."
            ),
            "direction": "lower",
            "vmin": 0.0,
            "vmax": 0.2,
            "ideal": 0.0,
            "example": 0.02,
        },
        {
            "id": "gradient",
            "name": "Blurred-gradient L1 (edge/shape fidelity)",
            "formula": r"L_{\nabla} = \text{mean}\,\big|\,\nabla(G_\sigma * pred) - "
            r"\nabla(G_\sigma * target)\,\big|",
            "desc": (
                "Both volumes are lightly Gaussian-blurred (to ignore noise) "
                "before comparing their edges. Measures whether organ "
                "boundaries and shapes line up, not just raw intensity."
            ),
            "direction": "lower",
            "vmin": 0.0,
            "vmax": 0.2,
            "ideal": 0.0,
            "example": 0.03,
        },
        {
            "id": "dice",
            "name": "Dice (hot-region overlap)",
            "formula": r"\text{Dice} = \dfrac{2\,|P \cap T|}{|P| + |T|}, \quad "
            r"P = \{v : pred_v \ge 0.4\,\widehat{\max}\,pred\}, \;\; "
            r"T = \text{lesion map (kidney} \cup \text{lesion)}",
            "desc": (
                "**T** is the ground-truth lesion map itself (kidney + lesion "
                "labels) — not a thresholded copy of the target. **P** is the "
                "prediction thresholded at 40% of its own peak *inside that "
                "region* (the 99.9th percentile rather than the raw max, so a "
                "single hot voxel can't set the threshold) — the same "
                "fixed-percentage rule used to delineate a clinical VOI. "
                "Because the threshold is fixed rather than matched to "
                "the region's size, predicting a region that is too large or "
                "too small both cost Dice. 1.0 = the predicted hot region is "
                "exactly the labelled one.\n\n"
                "Reported per region as `kidney.dice` and `lesion.dice`, each "
                "thresholded on its own peak. The kidneys are far hotter than "
                "most lesions, so one shared threshold would be set by kidney "
                "and dim lesions would never clear it. `region.dice` is the "
                "older kidney∪lesion number, kept because the flat top-level "
                "`dice` mirrors it — prefer the per-region values."
            ),
            "direction": "higher",
            "vmin": 0.0,
            "vmax": 1.0,
            "ideal": 1.0,
            "example": 0.75,
        },
        {
            "id": "ssim",
            "name": "SSIM — Structural Similarity",
            "formula": r"\text{SSIM}(x,y) = \dfrac{(2\mu_x\mu_y + c_1)"
            r"(2\sigma_{xy} + c_2)}"
            r"{(\mu_x^2+\mu_y^2+c_1)(\sigma_x^2+\sigma_y^2+c_2)}",
            "desc": (
                "Compares local brightness, contrast and texture patch-by-"
                "patch instead of voxel-by-voxel, which tracks *perceived* "
                "similarity better than raw pixel error. `ssim_body` is the "
                "same formula averaged only over body voxels."
            ),
            "direction": "higher",
            "vmin": 0.0,
            "vmax": 1.0,
            "ideal": 1.0,
            "example": 0.88,
        },
        {
            "id": "pearson",
            "name": "Pearson r — uptake correlation",
            "formula": r"r = \dfrac{\text{cov}_{\text{body}}(pred,\,target)}"
            r"{\sigma_{pred}\,\sigma_{target}}",
            "desc": (
                "Do hot voxels stay hot and cold voxels stay cold? Measures "
                "whether the *pattern* of uptake inside the body is right, "
                "but ignores its level: a prediction at half the true "
                "activity still scores 1. Read it next to CCC."
            ),
            "direction": "higher",
            "vmin": 0.0,
            "vmax": 1.0,
            "ideal": 1.0,
            "example": 0.95,
        },
        {
            "id": "ccc",
            "name": "CCC — Concordance Correlation",
            "formula": r"\text{CCC} = \dfrac{2\,\text{cov}(pred,\,target)}"
            r"{\sigma_{pred}^2 + \sigma_{target}^2 + "
            r"(\mu_{pred} - \mu_{target})^2}",
            "desc": (
                "Lin's concordance: Pearson plus a penalty for being off in "
                "level or in spread. Reaches 1 only when prediction and "
                "target are identical, so a global bias or a squashed "
                "dynamic range lowers it where Pearson stays high."
            ),
            "direction": "higher",
            "vmin": 0.0,
            "vmax": 1.0,
            "ideal": 1.0,
            "example": 0.9,
        },
        {
            "id": "wasserstein",
            "name": "Wasserstein distance — uptake histogram",
            "formula": r"W_1 = \dfrac{\text{mean}_i\,\big|\,pred_{(i)} - "
            r"target_{(i)}\big|}{\text{mean}_{\text{body}}\,|target| + \epsilon}",
            "desc": (
                "Sorts the body voxels of each volume and compares the two "
                "value lists, so it scores the *histogram* of activity, not "
                "where it sits. Catches a compressed or shifted dynamic "
                "range — peaks clipped, background lifted — that a voxel "
                "error can average away. Same scale as NMAE."
            ),
            "direction": "lower",
            "vmin": 0.0,
            "vmax": 0.5,
            "ideal": 0.0,
            "example": 0.05,
        },
    ],
    "Organ & lesion": [
        {
            "id": "rc",
            "name": "RC — Recovery Coefficient",
            "formula": r"\text{RC} = \dfrac{\text{mean}_{\text{organ}}(pred)}"
            r"{\text{mean}_{\text{organ}}(target)}",
            "desc": (
                "Does the model recover the right *average* activity level "
                "inside an organ or lesion? 1.0 means the average matches "
                "exactly; below 1 means the model under-predicts uptake, "
                "above 1 means it over-predicts."
            ),
            "direction": "close_to_1",
            "vmin": 0.0,
            "vmax": 2.0,
            "ideal": 1.0,
            "example": 1.05,
        },
        {
            "id": "rc_voxel",
            "name": "Voxelwise RC",
            "formula": r"\overline{RC}_{\text{voxel}} = \text{mean}_{v \,\in\, "
            r"\text{organ},\; target_v > 5\%\max(target)}"
            r"\left(\dfrac{pred_v}{target_v}\right)",
            "desc": (
                "Region-average RC can hide a clipped hot core inside a "
                "correct-looking regional mean. This averages the ratio at "
                "*each* voxel instead, so a suppressed peak pulls the score "
                "down directly."
            ),
            "direction": "close_to_1",
            "vmin": 0.0,
            "vmax": 2.0,
            "ideal": 1.0,
            "example": 0.9,
        },
        {
            "id": "rc_hotcore",
            "name": "Hot-core RC",
            "formula": r"RC_{\text{hot}} = \dfrac{\text{mean}_{v\,\in\,\text{top 1\%}}"
            r"(pred_v)}{\text{mean}_{v\,\in\,\text{top 1\%}}(target_v)}",
            "desc": (
                "Same RC formula, restricted to only the hottest 1% of "
                "voxels in the region — the peak uptake a saturating output "
                "layer would clip first."
            ),
            "direction": "close_to_1",
            "vmin": 0.0,
            "vmax": 2.0,
            "ideal": 1.0,
            "example": 0.85,
        },
        {
            "id": "false_hotspot",
            "name": "False hotspot",
            "formula": r"\text{FH} = \dfrac{\text{mean}_{\text{non-lesion}}"
            r"\big(\max(pred-target,\,0)\big)}"
            r"{\text{mean}_{\text{non-lesion}}\,|target| + \epsilon}",
            "desc": (
                'Spurious "hot" activity the model invents inside the '
                "body but outside any real lesion — false positives that RC "
                "and NMAE alone wouldn't catch."
            ),
            "direction": "lower",
            "vmin": 0.0,
            "vmax": 0.3,
            "ideal": 0.0,
            "example": 0.03,
        },
        {
            "id": "cnr",
            "name": "CNR — Contrast-to-Noise Ratio",
            "formula": r"\text{CNR} = \dfrac{\big|\,\text{mean}"
            r"(image_{\text{region}}) - \text{mean}(image_{\text{bg}})\,\big|}"
            r"{\text{std}(image_{\text{bg}})}",
            "desc": (
                "How clearly a hot region stands out above background "
                "noise. No fixed target — bigger just means a sharper, "
                "less noisy separation from the surrounding tissue."
            ),
            "direction": "higher",
            "vmin": 0.0,
            "vmax": 10.0,
            "ideal": None,
            "example": 4.5,
        },
        {
            "id": "crc",
            "name": "CRC — Contrast Recovery Coefficient",
            "formula": r"\text{CRC} = \dfrac{C_{pred}}{C_{target}}, \quad "
            r"C = \dfrac{\text{mean}(image_{\text{region}})}"
            r"{\text{mean}(image_{\text{bg}})}",
            "desc": (
                "Ratio of the prediction's region/background contrast to "
                "the target's. Unlike RC it's noise-blind and invariant to "
                "a global rescale — it isolates how much of the true "
                "contrast (the thing partial-volume correction restores) "
                "made it into the prediction."
            ),
            "direction": "close_to_1",
            "vmin": 0.0,
            "vmax": 2.0,
            "ideal": 1.0,
            "example": 0.92,
        },
    ],
}


def _gauge_steps(vmin: float, vmax: float, direction: str) -> list[dict]:
    """Beginner-friendly red/amber/green bands for a metric's illustrative gauge."""
    span = vmax - vmin
    green, amber, red = "#c8e6c9", "#ffe0b2", "#ffcdd2"
    if direction == "lower":
        return [
            {"range": [vmin, vmin + 0.3 * span], "color": green},
            {"range": [vmin + 0.3 * span, vmin + 0.6 * span], "color": amber},
            {"range": [vmin + 0.6 * span, vmax], "color": red},
        ]
    if direction == "higher":
        return [
            {"range": [vmin, vmin + 0.4 * span], "color": red},
            {"range": [vmin + 0.4 * span, vmin + 0.7 * span], "color": amber},
            {"range": [vmin + 0.7 * span, vmax], "color": green},
        ]
    return [  # close_to_1
        {"range": [vmin, vmin + 0.35 * span], "color": red},
        {"range": [vmin + 0.35 * span, vmin + 0.45 * span], "color": amber},
        {"range": [vmin + 0.45 * span, vmin + 0.55 * span], "color": green},
        {"range": [vmin + 0.55 * span, vmin + 0.65 * span], "color": amber},
        {"range": [vmin + 0.65 * span, vmax], "color": red},
    ]


def _metric_gauge(spec: dict) -> go.Figure:
    """Illustrative gauge for one metric card — example value, not real data."""
    gauge: dict = {
        "axis": {"range": [spec["vmin"], spec["vmax"]]},
        "bar": {"color": "#1f77b4", "thickness": 0.3},
        "steps": _gauge_steps(spec["vmin"], spec["vmax"], spec["direction"]),
    }
    if spec.get("ideal") is not None:
        gauge["threshold"] = {
            "line": {"color": "#333333", "width": 3},
            "thickness": 0.85,
            "value": spec["ideal"],
        }
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=spec["example"],
            number={"suffix": spec.get("suffix", "")},
            gauge=gauge,
        )
    )
    fig.update_layout(height=170, margin={"l": 25, "r": 25, "t": 15, "b": 10})
    return fig


with tab_guide:
    st.caption(
        "What each metric measures, its formula, and roughly what a good "
        "value looks like — for building intuition, not for reading this "
        "run's numbers (those live in the other tabs)."
    )
    st.info(
        "Metric names in the app often carry a suffix that says *which "
        "region* the formula ran over, not a different formula: `_body` "
        "(inside the body mask), `_map`/`_lesionmap` (an organ/lesion "
        "region), `_voxel` (per-voxel average, see Voxelwise RC below), "
        "`_hotcore` (hottest 1% of the region, see Hot-core RC below), or "
        "an organ name like `_kidney`. The one exception is `_smi`, which "
        "computes RC / the blurred-gradient metric against a similarity-map "
        "reference volume instead of the raw target.",
        icon=":material/lightbulb:",
    )

    group_choice = st.segmented_control(
        "Category",
        options=list(_METRIC_GUIDE.keys()),
        default=next(iter(_METRIC_GUIDE)),
        key="guide_group",
        label_visibility="collapsed",
    )
    if not group_choice:
        group_choice = next(iter(_METRIC_GUIDE))

    guide_cols = st.columns(2)
    for i, spec in enumerate(_METRIC_GUIDE[group_choice]):
        with guide_cols[i % 2], st.container(border=True):
            st.markdown(f"##### {spec['name']}")
            st.caption(_GUIDE_DIRECTION_LABEL[spec["direction"]])
            st.latex(spec["formula"])
            st.write(spec["desc"])
            st.plotly_chart(
                _metric_gauge(spec), width="stretch", key=f"guide_gauge_{spec['id']}"
            )
            st.caption("Illustrative example value — not this run's data.")

    st.caption(
        "Also shown elsewhere: **contrast ratio** "
        "(`C = mean(region) / mean(background)`) — a building block used to "
        "compute CRC above, not scored on its own."
    )


# ---------------------------------------------------------------------------
# Overview — the front page: where the cohort sits on the metrics that decide
# whether a run is usable for dosimetry, and by how much it beat the input.
# ---------------------------------------------------------------------------


def headline_tile(tile: charts.Headline) -> None:
    """One scorecard tile: where the cohort sits, and what it improved on.

    Two different questions get two different channels, because conflating
    them is how a tile lies.  The *badge* grades the median against the
    metric's own target — a run that improved on a hopeless input is still a
    bad run.  The *delta* keeps Streamlit's own green/red, so it answers only
    "did the model move this patient group the right way versus the
    uncorrected input", which is what a delta means everywhere else in the
    app.
    """
    note = f"{tile.spec.blurb}\n\n{tile.spread_text}"
    if tile.input_median == tile.input_median:  # not NaN
        note += (
            f"\n\nUncorrected input: {tile.input_text} → prediction {tile.value_text}."
        )
    if tile.total:
        note += f"\n\nImproved in {tile.improved}/{tile.total} patients."
    if tile.spec.ideal is not None:
        tolerance = tile.spec.tolerance_or_default
        note += (
            f"\n\nTarget {tile.spec.format(tile.spec.ideal)}; "
            f"{tile.status_text} (score {tile.score:.2f}). On target within "
            f"{tolerance / 3:.3g} of the target, far off beyond "
            f"{2 * tolerance / 3:.3g}."
        )
    st.metric(
        f"{tile.label} :{tile.status_color}-badge[{tile.status_text}]",
        tile.value_text,
        delta=tile.delta_text,
        # Not "vs. input <value>": the delta is a median of per-patient
        # *distances closed*, so pairing it with a raw input median invites an
        # addition that does not hold — the median of differences is not the
        # difference of medians, and for a ratio-to-1 metric the two are not
        # even in the same direction. The input median lives in the tooltip.
        delta_description="toward target vs. input" if tile.delta_text else None,
        help=note,
        border=True,
        # One bar per patient, not a time series: the point is to show whether
        # the median describes a tight cohort or hides an outlier.
        chart_data=tile.values or None,
        chart_type="bar",
        width=280,
    )


with tab_overview:
    if has_per_patient:
        st.caption(
            "Median across patients, one bar per patient in each tile. Two "
            "separate readings: the **badge** grades the median against the "
            "metric's own target, while the green/red **delta** is the median "
            "gain over the uncorrected input — sign-normalized, so positive "
            "always means the model helped whichever way the metric points. "
            "A tile can be green on the delta and still badged *far off*: the "
            "model improved a bad input without reaching the target."
        )
        no_tiles: list[str] = []
        for src in usable:
            headline = charts.headline_rows(pooled_df, src.label)
            if not headline:
                no_tiles.append(src.label)
                continue
            with st.container(border=True):
                st.markdown(f"**{src.label}**")
                with st.container(horizontal=True):
                    for tile in headline:
                        headline_tile(tile)
        if no_tiles:
            st.caption(
                "No headline metric found in: "
                + ", ".join(no_tiles)
                + " — their per-patient records carry none of the "
                "kidney/lesion/body keys the scorecard is built from."
            )
    else:
        per_patient_missing_note()

    st.subheader("Scorecard")
    st.caption(
        "Every metric on one absolute 0–1 axis: 1.0 sits exactly on the "
        "metric's target, 0.0 a full tolerance away from it. The hollow "
        "marker is where the uncorrected input sat and the filled one where "
        "the prediction landed, so the bar between them is the gap the model "
        "actually closed. Metrics that want to go up, go down, or land on 1.0 "
        "share the scale, and a run's score does not move when another run is "
        "added."
    )
    if has_per_patient:
        score_axes = metric_picker(pooled_df, "radar", max_default=6)
        st.plotly_chart(
            charts.scorecard_figure(pooled_df, score_axes, color_map),
            width="stretch",
            key="cmp_scorecard",
        )
        gaps = charts.axis_coverage(pooled_df, score_axes)
        if gaps:
            # A run with no value for a metric has no marker on that row, which
            # looks exactly like a chart that only plots one run.
            st.caption(
                ":material/info: A row with fewer markers than runs is a "
                "missing metric, not a hidden run — "
                + " · ".join(
                    f"**{run}** has no {', '.join(axes)}" for run, axes in gaps.items()
                )
            )
        with st.expander("Same scores as a radar", icon=":material/radar:"):
            st.plotly_chart(
                charts.profile_radar_figure(pooled_df, score_axes, color_map),
                width="stretch",
                key="cmp_radar",
            )
    else:
        st.caption("Needs per-patient records.")

    with st.expander(
        "Aggregate means from metrics.json — every source, no per-patient file needed",
        expanded=not has_per_patient,
        icon=":material/table_chart:",
    ):
        agg_df = metric_service.aggregate_dataframe_multi(aggregate)
        organ_df = metric_service.organ_dataframe_multi(aggregate)
        agg_blocks: list[pd.DataFrame] = []
        if not agg_df.empty:
            scalar_block = agg_df.copy()
            scalar_block["organ"] = "global"
            agg_blocks.append(scalar_block)
        if not organ_df.empty:
            agg_blocks.append(organ_df.copy())

        if not agg_blocks:
            st.caption("No aggregate metrics in the selected sources.")
        else:
            flat = pd.concat(agg_blocks, ignore_index=True)
            flat["axis"] = [
                mcat.qualified_label(organ, metric)
                for organ, metric in zip(flat["organ"], flat["metric"], strict=True)
            ]
            source_kind = (
                st.segmented_control(
                    "Source",
                    options=["pred", "input", "delta"],
                    default="pred",
                    key="agg_source",
                    label_visibility="collapsed",
                )
                or "pred"
            )
            shown = flat[flat["source"] == source_kind]
            axes_all = sorted(shown["axis"].unique().tolist())
            seed_selection(
                "agg_axes",
                prefs_service.get_favorite_metrics(local_root, "aggregate"),
                axes_all,
                axes_all[:8],
            )
            agg_cols = st.columns([6, 1])
            agg_axes = agg_cols[0].multiselect(
                "Metrics", options=axes_all, key="agg_axes"
            )
            pin_button(agg_cols[1], "aggregate", agg_axes, "pin_aggregate")
            if agg_axes:
                view = shown[shown["axis"].isin(agg_axes)]
                fig = px.bar(
                    view,
                    x="axis",
                    y="value",
                    color="run",
                    error_y="std",
                    barmode="group",
                    color_discrete_map=color_map,
                    title=f"Aggregate means — {source_kind}",
                )
                if source_kind == "delta":
                    fig.add_hline(
                        y=0,
                        line={"color": "rgba(130,130,130,0.9)", "width": 1},
                        annotation_text="no change vs input",
                        annotation_position="top left",
                    )
                fig.update_layout(
                    height=430,
                    xaxis_title=None,
                    legend={"orientation": "h", "y": -0.4, "title": None},
                )
                st.plotly_chart(fig, width="stretch", key="cmp_agg")
                st.dataframe(
                    view.pivot_table(
                        index="axis", columns="run", values=["value", "std"]
                    ),
                    width="stretch",
                )


# ---------------------------------------------------------------------------
# Ranking — the search objective, recomputed here.  This is the one view that
# works with a single source selected: the objective is absolute, and the
# uncorrected input is scored on the same scale, so "how good is this model"
# has an answer without a second model to compare it against.
# ---------------------------------------------------------------------------
_OBJECTIVE_PRESET_DEFAULT = "search_loss_v8c"


def objective_weight_controls() -> dict[str, float]:
    """Preset picker plus per-term overrides, returning the resolved weights.

    Presets are the ``objective_weights`` blocks of the real optimization
    configs, so ranking under one answers "which of these would that study
    have picked" rather than "which looks better under weights I invented".
    """
    presets = objective.weight_presets()
    options = sorted(presets)
    default_index = (
        options.index(_OBJECTIVE_PRESET_DEFAULT)
        if _OBJECTIVE_PRESET_DEFAULT in options
        else 0
    )
    with st.container(border=True):
        head = st.columns([3, 5])
        preset = (
            head[0].selectbox(
                "Weights",
                options=options,
                index=default_index,
                key="obj_preset",
                help="From configs/hydra/optimization/*.yaml — the weights "
                "those studies actually minimised.",
            )
            if options
            else None
        )
        weights = objective.resolve_weights(presets.get(preset or "", {}))
        head[1].caption(
            "Terms the preset leaves out fall back to the schema default, "
            "exactly as Hydra composition hands them to the optimizer. "
            "Weight 0 drops a term from the score and from the chart."
        )

        with st.expander("Adjust the weights", icon=":material/tune:"):
            st.caption(
                "Re-ranks live. Changes are not written back to any config — "
                "this is for asking what a different weighting would pick."
            )
            grid = st.columns(4)
            for i, term in enumerate(objective.TERMS):
                weights[term.weight_key] = grid[i % 4].number_input(
                    term.label,
                    min_value=0.0,
                    value=float(weights[term.weight_key]),
                    step=0.1,
                    format="%.3g",
                    key=f"obj_w_{term.weight_key}_{preset}",
                )
    return weights


def render_search_objective() -> None:
    """The Optuna search objective, recomputed over the loaded runs."""
    st.caption(
        "The objective the hyperparameter search minimises, recomputed "
        "over these runs — a weighted sum of recovery penalties "
        "(|1 − RC| and friends) and denoise penalties (NMAE, leakage, "
        "false hotspots). **Lower is better; 0 is a perfect model.** "
        "Deviations are taken per patient before averaging, so an "
        "overshooting patient cannot cancel an undershooting one."
    )
    obj_weights = objective_weight_controls()
    same_terms = st.toggle(
        "Score every run on the same terms",
        value=True,
        key="obj_common_terms",
        help="A term no run measured contributes 0 penalty. Left on, a "
        "term that only *some* runs measured is dropped for everyone, so "
        "the ranking compares like with like. Turn it off to score each "
        "run on everything it has — the way the optimizer scores a single "
        "trial.",
    )
    dropped_terms: list[str] = []
    if same_terms:
        obj_weights, dropped_terms = objective.common_term_weights(
            pooled_df, obj_weights
        )
    ranked = objective.ranking(pooled_df, obj_weights)

    if ranked.empty:
        st.info(
            "None of the selected sources carries the metrics the "
            "objective scores (kidney/lesion RC, body NMAE, background "
            "leakage, …).",
            icon=":material/info:",
        )
    else:
        best = ranked.iloc[0]
        with st.container(horizontal=True):
            st.metric(
                "Best objective",
                f"{best['objective']:.3f}",
                delta=(
                    f"-{best['improvement']:.3f}"
                    if best["improvement"] == best["improvement"]
                    else None
                ),
                delta_color="inverse",
                delta_description="removed from the input's penalty",
                help=f"{best['run']} — recovery {best['recovery']:.3f}, "
                f"denoise {best['denoise']:.3f}.",
                border=True,
                width=280,
            )
            st.metric(
                "Leader",
                str(best["run"]),
                help="Lowest total penalty under the weights above.",
                border=True,
                width=340,
            )
            st.metric(
                "Terms measured",
                f"{int(best['measured_terms'])}/{int(best['weighted_terms'])}",
                help="A weighted term whose metric is missing scores 0 — "
                "the optimizer does the same, but in a ranking it "
                "flatters the run that measured less. Check this before "
                "trusting a close result.",
                border=True,
                width=220,
            )

        st.plotly_chart(
            charts.objective_ranking_figure(ranked, color_map),
            width="stretch",
            key="cmp_objective_rank",
        )

        if dropped_terms:
            st.info(
                "Dropped for everyone, because not every run measured "
                "them: "
                + ", ".join(objective.TERM_BY_KEY[term].label for term in dropped_terms)
                + ". Every run above is scored on the same "
                f"{int(ranked.iloc[0]['weighted_terms'])} terms.",
                icon=":material/balance:",
            )

        partial = ranked[ranked["measured_terms"] < ranked["weighted_terms"]]
        if not partial.empty:
            st.warning(
                "Scored on fewer terms than the weighting asks for: "
                + ", ".join(
                    f"{row.run} ({row.measured_terms}/{row.weighted_terms})"
                    for row in partial.itertuples()
                )
                + ". A missing term counts as zero penalty, so these "
                "totals are optimistic.",
                icon=":material/warning:",
            )

        st.subheader("What the score is made of")
        st.caption(
            "A total says which run won; the segments say whether it won "
            "on recovery or on being quiet, and which single term is "
            "carrying the loss."
        )
        obj_terms = objective.term_frame(pooled_df, obj_weights)
        breakdown_source = (
            st.segmented_control(
                "Side",
                options=["output", "input"],
                default="output",
                key="obj_breakdown_source",
                label_visibility="collapsed",
                format_func=lambda s: {
                    "output": "Prediction",
                    "input": "Uncorrected input",
                }[s],
            )
            or "output"
        )
        st.plotly_chart(
            charts.objective_breakdown_figure(obj_terms, breakdown_source),
            width="stretch",
            key="cmp_objective_terms",
        )

        with st.expander("Leaderboard table", icon=":material/table_chart:"):
            st.dataframe(
                ranked,
                width="stretch",
                hide_index=True,
                column_config={
                    "run": st.column_config.TextColumn("source"),
                    "objective": st.column_config.NumberColumn(
                        "objective", format="%.4f", help="Lower is better."
                    ),
                    "input_objective": st.column_config.NumberColumn(
                        "input",
                        format="%.4f",
                        help="What the uncorrected input scores.",
                    ),
                    "improvement": st.column_config.NumberColumn(
                        "removed",
                        format="%.4f",
                        help="Penalty the model took off the input.",
                    ),
                    "recovery": st.column_config.NumberColumn(
                        "recovery", format="%.4f"
                    ),
                    "denoise": st.column_config.NumberColumn("denoise", format="%.4f"),
                    "measured_terms": st.column_config.NumberColumn("measured"),
                    "weighted_terms": st.column_config.NumberColumn("weighted"),
                },
            )

        with st.expander("Per-term penalties", icon=":material/functions:"):
            st.dataframe(
                obj_terms[obj_terms["source"] == breakdown_source][
                    [
                        "run",
                        "label",
                        "group",
                        "weight",
                        "penalty",
                        "contribution",
                        "measured",
                    ]
                ].sort_values(["run", "contribution"], ascending=[True, False]),
                width="stretch",
                hide_index=True,
                column_config={
                    "label": st.column_config.TextColumn("term"),
                    "penalty": st.column_config.NumberColumn(format="%.4f"),
                    "contribution": st.column_config.NumberColumn(format="%.4f"),
                },
            )


# ---------------------------------------------------------------------------
# Thesis score — recovery ranks, body calibration and overshoot are limits.
# The search objective above trades them linearly against recovery, which is
# how a run can win it while losing lesions.
# ---------------------------------------------------------------------------
_THESIS_R_LATEX = {
    False: (
        r"R = \frac{\overline{e_c / e_c^{\,\mathrm{in}}}"
        r" + w_K\, e_K / e_K^{\,\mathrm{in}}}{1 + w_K}"
    ),
    True: (
        r"R = \frac{\overline{e_c / e_c^{\,\mathrm{in}}}"
        r" + w_K\, e_K / e_K^{\,\mathrm{in}}"
        r" + w_{\mathrm{ring}}\, e_{\mathrm{ring}} / e_{\mathrm{ring}}^{\,\mathrm{in}}}"
        r"{1 + w_K + w_{\mathrm{ring}}}"
    ),
}
_THESIS_S_LATEX = (
    r"S = R + P\,\Big[\big(B/\tau_B - 1\big)_+"
    r" + \big(W / (\tau_W\, W^{\mathrm{in}}) - 1\big)_+\Big]"
)


def thesis_score_controls(with_ring: bool) -> thesis.ThesisParams:
    """Tolerances and weights, defaulting to the searches' re-scoring."""
    suffix = "ring" if with_ring else "plain"
    defaults = thesis.ThesisParams()
    with st.expander("Tolerances and weights", icon=":material/tune:"):
        st.caption(
            "The defaults are the values the configuration searches were "
            "re-scored with, fixed before any ranking was read. Changes "
            "re-rank live and are not saved."
        )
        grid = st.columns(5 if with_ring else 4)
        tau_body = grid[0].number_input(
            "Body RC tolerance",
            min_value=0.01,
            value=defaults.tau_body,
            step=0.01,
            format="%.2f",
            key=f"thesis_tau_body_{suffix}",
            help="Largest mean per-case |1 − body RC| inside the limits.",
        )
        tau_overshoot = grid[1].number_input(
            "Overshoot tolerance (× input)",
            min_value=0.05,
            value=defaults.tau_overshoot_rel,
            step=0.05,
            format="%.2f",
            key=f"thesis_tau_overshoot_{suffix}",
            help="Largest overshoot outside the organs, as a share of the "
            "run's uncorrected input.",
        )
        kidney_weight = grid[2].number_input(
            "Kidney weight",
            min_value=0.0,
            value=defaults.kidney_weight,
            step=0.1,
            format="%.2f",
            key=f"thesis_w_kidney_{suffix}",
            help="Kidneys against the mean of the three lesion classes (weight 1).",
        )
        penalty = grid[3].number_input(
            "Violation penalty",
            min_value=0.0,
            value=defaults.penalty,
            step=1.0,
            format="%.1f",
            key=f"thesis_penalty_{suffix}",
            help="Added to S per unit of relative excess over a tolerance: 10 "
            "makes a 10 % excess cost 1.0, the input's whole recovery error.",
        )
        ring_weight = (
            grid[4].number_input(
                "Ring weight",
                min_value=0.0,
                value=defaults.ring_weight,
                step=0.1,
                format="%.2f",
                key="thesis_w_ring",
                help="Peri-lesion ring against the mean of the lesion classes.",
            )
            if with_ring
            else defaults.ring_weight
        )
    return thesis.ThesisParams(
        tau_body=float(tau_body),
        tau_overshoot_rel=float(tau_overshoot),
        kidney_weight=float(kidney_weight),
        ring_weight=float(ring_weight),
        penalty=float(penalty),
        with_ring=with_ring,
    )


def thesis_formula(with_ring: bool) -> None:
    """The score's definition, where the numbers are read."""
    with st.expander("How the score is built", icon=":material/functions:"):
        st.latex(_THESIS_R_LATEX[with_ring])
        st.latex(_THESIS_S_LATEX)
        ring_line = (
            "; $e_{\\mathrm{ring}}$ the same for the peri-lesion ring"
            if with_ring
            else ""
        )
        st.markdown(
            "- $e_c$: mean $|1-\\mathrm{RC}|$ over every lesion of size class "
            "$c$ (1–5, 5–10, ≥ 10 ml) in the cohort, each lesion once; a "
            "lesion without a finite RC counts 1.\n"
            f"- $e_K$: mean per-case $|1-\\mathrm{{RC}}|$ of the kidneys{ring_line}.\n"
            "- $B$: mean per-case $|1-\\mathrm{RC}|$ of the body. $W$: mean "
            "overshoot outside the organs. ${}^{\\mathrm{in}}$: the run's own "
            "uncorrected input.\n"
            "- Each run is normalised by its own input, so runs scored on "
            "different cases (a timepoint specialist, a recon arm) compare as "
            "shares of their own input's error."
        )


def thesis_notes(scored: pd.DataFrame, unscored: pd.DataFrame, with_ring: bool) -> None:
    """Say what a score could not check, beside the score."""
    rebased = scored[scored["note"].astype(str) != ""]
    if not rebased.empty:
        st.info(
            "Reference input: "
            + "; ".join(f"**{row.run}** {row.note}" for row in rebased.itertuples())
            + ".",
            icon=":material/compare_arrows:",
        )
    unchecked = scored[~scored["overshoot_checked"].astype(bool)]
    if not unchecked.empty:
        st.warning(
            "Overshoot not measured, so its limit was not checked: "
            + ", ".join(unchecked["run"])
            + ". These evaluations predate the `other` block; re-evaluate "
            "them to check the limit.",
            icon=":material/warning:",
        )
    classes = len(thesis.LESION_CLASSES)
    thin = scored[scored["lesion_classes"] < classes]
    if not thin.empty:
        st.warning(
            "Size classes without lesions, left out of R: "
            + ", ".join(
                f"{row.run} ({row.lesion_classes}/{classes})"
                for row in thin.itertuples()
            ),
            icon=":material/warning:",
        )
    if not unscored.empty:
        ring_hint = (
            " The ring block (`lesion_ring`) is only in evaluations made with "
            "the ring code; re-evaluate a run to add it."
            if with_ring
            else ""
        )
        st.info(
            "Not scored: "
            + "; ".join(
                f"**{row.run}** — {row.reason}" for row in unscored.itertuples()
            )
            + "."
            + ring_hint,
            icon=":material/info:",
        )


def thesis_table(ranked: pd.DataFrame, with_ring: bool) -> None:
    """Every number behind the chart, unscored runs included."""
    parts = ["r_1to5ml", "r_5to10ml", "r_ge10ml", "r_kidney"]
    errors = ["e_1to5ml", "e_5to10ml", "e_ge10ml", "e_kidney"]
    if with_ring:
        parts.append("r_ring")
        errors.append("e_ring")
    columns = [
        "rank",
        "run",
        "S",
        "R",
        "penalty",
        "limits",
        "body_dev",
        "overshoot",
        "overshoot_limit",
        *parts,
        *errors,
        "n_1to5ml",
        "n_5to10ml",
        "n_ge10ml",
        "cases",
        "reference",
        "note",
        "reason",
    ]
    ratio_help = "Error left, as a share of the reference input's (1 = no change)."
    number = {
        column: st.column_config.NumberColumn(format="%.3f")
        for column in ("S", "R", "penalty", "body_dev", "overshoot", "overshoot_limit")
    }
    number.update(
        {
            c: st.column_config.NumberColumn(format="%.3f", help=ratio_help)
            for c in parts
        }
    )
    number.update({c: st.column_config.NumberColumn(format="%.3f") for c in errors})
    with st.expander("Leaderboard table", icon=":material/table_chart:"):
        st.dataframe(
            ranked[columns],
            width="stretch",
            hide_index=True,
            column_config={
                **number,
                "body_dev": st.column_config.NumberColumn(
                    "B", format="%.3f", help="Mean per-case |1 − body RC|."
                ),
                "overshoot": st.column_config.NumberColumn(
                    "W", format="%.3f", help="Mean overshoot outside the organs."
                ),
                "overshoot_limit": st.column_config.NumberColumn(
                    "W limit", format="%.3f", help="Tolerance × the input's overshoot."
                ),
                "penalty": st.column_config.NumberColumn(
                    "limit penalty", format="%.3f"
                ),
            },
        )


def thesis_reference_controls(datasets: pd.DataFrame, suffix: str) -> dict[str, str]:
    """Which runs are scored against another run's input, and whose."""
    runs = [str(run) for run in datasets["run"]]
    if not runs:
        return {}
    reference, others = thesis.default_references(datasets)
    dataset_of = {
        str(run): dataset if isinstance(dataset, str) else "dataset unknown"
        for run, dataset in zip(datasets["run"], datasets["dataset"], strict=True)
    }
    with st.expander(
        "Reference input", icon=":material/compare_arrows:", expanded=bool(others)
    ):
        st.caption(
            "R divides each error by an uncorrected input's. A run whose input "
            "comes from another reconstruction would be measured against a "
            "different baseline, so it is scored against the reference run's "
            "input instead, matched case by case (patient and time point); "
            "cases the reference does not have are left out of that run's "
            "score. The dataset in the case ids tells the inputs apart, and "
            "runs on another dataset than most are preselected."
        )
        cols = st.columns([2, 3])
        chosen_ref = cols[0].selectbox(
            "Reference input",
            options=runs,
            index=runs.index(reference) if reference in runs else 0,
            key=f"thesis_ref_{suffix}",
            format_func=lambda run: f"{run} · {dataset_of.get(run, '')}",
            help="The run whose uncorrected input is the baseline. Runs on the "
            "same dataset share one input, so any of them gives the same score.",
        )
        remapped = cols[1].multiselect(
            "Score against it instead of their own input",
            options=runs,
            default=[run for run in others if run in runs],
            key=f"thesis_remap_{suffix}",
        )
        st.dataframe(
            datasets.assign(
                scored_against=[
                    chosen_ref if run in remapped and run != chosen_ref else "own input"
                    for run in runs
                ]
            ),
            hide_index=True,
            width="stretch",
            column_config={
                "dataset": st.column_config.TextColumn(
                    "input dataset",
                    help="From the case ids; empty if they do not parse.",
                ),
                "scored_against": st.column_config.TextColumn("scored against"),
            },
        )
    return {run: str(chosen_ref) for run in remapped if run != chosen_ref}


def render_thesis_score(
    per_frame: pd.DataFrame, datasets: pd.DataFrame, *, with_ring: bool
) -> None:
    """The thesis objective, version 1 — with the peri-lesion ring if asked.

    *per_frame* must keep the per-lesion blocks: the size classes read them.
    """
    suffix = "ring" if with_ring else "plain"
    ring_sentence = (
        "This version adds the peri-lesion ring — tissue within three steps "
        "outside the lesions, where spill-out lands — as one more recovery "
        "term. "
        if with_ring
        else ""
    )
    st.caption(
        "The thesis objective: rank on lesion and kidney **recovery** only, "
        "and hold body calibration and overshoot to **limits** instead of "
        "trading them against recovery. R is the share of the reference "
        "input's recovery error a run left (input = 1); inside both limits "
        f"S = R, outside them the violation dominates. {ring_sentence}"
        "**Lower is better.**"
    )
    thesis_formula(with_ring)
    params = thesis_score_controls(with_ring)
    references = thesis_reference_controls(datasets, suffix)
    ranked = thesis.scores(thesis.terms_frame(per_frame, references), params)
    is_scored = ranked["scored"].astype(bool)
    scored, unscored = ranked[is_scored], ranked[~is_scored]

    if scored.empty:
        st.info(
            "No run could be scored: "
            + (
                "; ".join(f"{row.run} — {row.reason}" for row in unscored.itertuples())
                or "no per-patient records."
            ),
            icon=":material/info:",
        )
        return

    best = scored.iloc[0]
    with st.container(horizontal=True):
        st.metric(
            "Best thesis score",
            f"{best['S']:.3f}",
            help=f"{best['run']} — R {best['R']:.3f}, limit penalty "
            f"{best['penalty']:.3f}.",
            border=True,
            width=280,
        )
        st.metric(
            "Leader",
            str(best["run"]),
            help="Lowest S under the limits and weights above.",
            border=True,
            width=340,
        )
        st.metric(
            "Inside both limits",
            f"{int(scored['feasible'].astype(bool).sum())}/{len(scored)}",
            help="Runs whose body calibration and overshoot both held; only "
            "these rank on recovery alone.",
            border=True,
            width=220,
        )

    st.plotly_chart(
        charts.thesis_breakdown_figure(thesis.score_parts(ranked, params), ranked),
        width="stretch",
        key=f"cmp_thesis_rank_{suffix}",
    )
    thesis_notes(scored, unscored, with_ring)

    st.subheader("Recovery against calibration")
    st.caption(
        "One gain axis runs through every model: more lesion recovery bought "
        "with a looser body level. The shaded band is the body-RC tolerance; "
        "a cross marks overshoot outside its limit, an open ring overshoot "
        "that was not measured."
    )
    st.plotly_chart(
        charts.thesis_tradeoff_figure(scored, params.tau_body, color_map),
        width="stretch",
        key=f"cmp_thesis_tradeoff_{suffix}",
    )

    with st.expander("Error left per part", icon=":material/bar_chart:"):
        st.caption(
            "Each recovery error as a share of the reference input's, "
            "unweighted: under the line the model removed error, above it the "
            "region got worse than the uncorrected input."
        )
        st.plotly_chart(
            charts.thesis_components_figure(scored, with_ring, color_map),
            width="stretch",
            key=f"cmp_thesis_parts_{suffix}",
        )
    thesis_table(ranked, with_ring)


with tab_rank:
    if not has_per_patient:
        per_patient_missing_note()
    else:
        rank_search, rank_thesis, rank_ring = st.tabs(
            ["Search objective", "Thesis score", "Thesis score + ring"]
        )
        with rank_search:
            render_search_objective()
        # From ``per_df``: the size classes need the per-lesion blocks the
        # pooled views leave out. Sliced once for both versions.
        thesis_rows = thesis.relevant_rows(per_df)
        thesis_datasets = thesis.input_datasets(thesis_rows)
        with rank_thesis:
            render_thesis_score(thesis_rows, thesis_datasets, with_ring=False)
        with rank_ring:
            render_thesis_score(thesis_rows, thesis_datasets, with_ring=True)


# ---------------------------------------------------------------------------
# Distributions — the cohort view. One point per patient, because a bar with
# an error whisker cannot say whether a good mean is a tight cohort or two
# outliers cancelling.
# ---------------------------------------------------------------------------
with tab_dist:
    if not has_per_patient:
        per_patient_missing_note()
    else:
        st.caption(
            "One panel per metric, one point per patient. The box is median "
            "and quartiles; the diamond inside it is the mean ±1 SD, so the "
            "number a paper quotes and the number that describes the cohort "
            "are visible together. The dashed line is the metric's ideal and "
            "the green band around it is what counts as on target — a box "
            "sitting inside it needs no further reading. Each run keeps one "
            "colour across every tab; the paler twin of that colour is the "
            "same run's uncorrected input."
        )
        dist_pairs = metric_picker(pooled_df, "dist", max_default=4)
        dist_opts = st.columns([3, 3, 4])
        with_input = dist_opts[0].toggle(
            "Overlay the uncorrected input",
            value=True,
            key="dist_with_input",
            help="Shows what the metric looked like before the model touched it.",
        )
        dist_view = (
            dist_opts[1].segmented_control(
                "View",
                options=["Distribution", "By patient"],
                default="Distribution",
                key="dist_view",
                label_visibility="collapsed",
            )
            or "Distribution"
        )

        if not dist_pairs:
            st.caption("Pick at least one metric above.")
        else:
            wanted_sources = ["output", "input"] if with_input else ["output"]
            scope = pooled_df[pooled_df["source"].isin(wanted_sources)]
            regions_by_metric: dict[str, list[str]] = {}
            for organ, metric in dist_pairs:
                regions_by_metric.setdefault(metric, []).append(organ)

            widest = max(len(regions) for regions in regions_by_metric.values())
            n_cols = 1 if widest > 2 or len(regions_by_metric) == 1 else 2
            grid = st.columns(n_cols)
            for i, (metric, regions) in enumerate(regions_by_metric.items()):
                sub = scope[scope["organ"].isin(regions) & (scope["metric"] == metric)]
                builder = (
                    charts.distribution_figure
                    if dist_view == "Distribution"
                    else charts.per_patient_bar_figure
                )
                grid[i % n_cols].plotly_chart(
                    builder(sub, metric, src_color_map),
                    width="stretch",
                    key=f"dist_{i}_{metric}",
                )

            with st.expander("Cohort summary — median, spread, distance from target"):
                summary = charts.cohort_summary(scope)
                if summary.empty:
                    st.caption("Nothing to summarise.")
                else:
                    keep = set(dist_pairs)
                    summary = summary[
                        [
                            (organ, metric) in keep
                            for organ, metric in zip(
                                summary["organ"], summary["metric"], strict=True
                            )
                        ]
                    ]
                    st.dataframe(
                        summary[
                            [
                                "run",
                                "metric_label",
                                "n",
                                "median",
                                "iqr",
                                "mean",
                                "target",
                                "off_target",
                            ]
                        ].sort_values(["metric_label", "off_target"]),
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "metric_label": st.column_config.TextColumn("metric"),
                            "off_target": st.column_config.NumberColumn(
                                "|median − target|",
                                help="How far the cohort median sits from the "
                                "metric's ideal value. Lower is better for "
                                "every metric here.",
                                format="%.4f",
                            ),
                        },
                    )

            with st.expander("Raw per-patient rows"):
                st.dataframe(scope, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Improvement — did the model help, and did it help everyone? A cohort mean
# answers the first question and hides the second.
# ---------------------------------------------------------------------------
with tab_gain:
    if not has_per_patient:
        per_patient_missing_note()
    elif gains_df.empty or gains_df["gain"].isna().all():
        st.info(
            "Improvement needs a prediction *and* an input value for the same "
            "patient. The selected sources only carry one of the two.",
            icon=":material/info:",
        )
    else:
        st.caption(
            "Gain is how far the model moved a patient toward the metric's "
            "ideal. It is sign-normalized, so positive always means better "
            "and metrics that point in opposite directions share one axis."
        )
        gain_pairs = metric_picker(pooled_df, "gain", max_default=5)
        if not gain_pairs:
            st.caption("Pick at least one metric above.")
        else:
            wanted = set(gain_pairs)
            selected_gains = gains_df[
                [
                    (organ, metric) in wanted
                    for organ, metric in zip(
                        gains_df["organ"], gains_df["metric"], strict=True
                    )
                ]
            ]
            st.plotly_chart(
                charts.gain_distribution_figure(selected_gains, color_map),
                width="stretch",
                key="gain_box",
            )

            st.subheader("Patient by patient")
            st.caption(
                "A cohort mean can improve while individual patients regress. "
                "Each line is one patient going from their uncorrected input "
                "to the prediction — red means the model made them worse."
            )
            slope_labels = {
                mcat.qualified_label(organ, metric): (organ, metric)
                for organ, metric in gain_pairs
            }
            slope_cols = st.columns([4, 3])
            slope_label = slope_cols[0].selectbox(
                "Metric", options=list(slope_labels), key="slope_metric"
            )
            slope_run = slope_cols[1].selectbox(
                "Run", options=[src.label for src in usable], key="slope_run"
            )
            slope_organ, slope_metric = slope_labels[slope_label]
            st.plotly_chart(
                charts.paired_slope_figure(
                    charts.paired_frame(
                        pooled_df, slope_metric, slope_organ, slope_run
                    ),
                    slope_metric,
                ),
                width="stretch",
                key="gain_slope",
            )

            st.subheader("Which patient is the problem")
            st.caption(
                "A row that is red across the board is the case worth opening "
                "in the viewer. Patients are ordered worst first."
            )
            for src in usable:
                st.plotly_chart(
                    charts.gain_heatmap_figure(selected_gains, src.label),
                    width="stretch",
                    key=f"gain_heat_{src.label}",
                )


# ---------------------------------------------------------------------------
# Lesion size — recovery against lesion volume, the partial-volume curve.
# ---------------------------------------------------------------------------
with tab_lesion:
    lesion_rows = (
        per_df[per_df["organ"].map(mcat.is_lesion_instance)]
        if not per_df.empty
        else per_df
    )
    if lesion_rows.empty:
        st.info(
            "No per-lesion blocks in the selected sources. The evaluator "
            "writes `lesion_1`, `lesion_2`, … only when the dataset carries a "
            "lesion map with labels ≥ 3.",
            icon=":material/scatter_plot:",
        )
    else:
        st.caption(
            "Partial-volume error is a function of size, so one pooled lesion "
            "RC averages a well-recovered 20 mL lesion with a hopeless 0.5 mL "
            "one and describes neither. This is the curve that says where the "
            "correction stops working."
        )
        lesion_metrics = sorted(
            {str(m) for m in lesion_rows["metric"].unique() if m != "volume_ml"}
        )
        default_metric = (
            "rc_lesionmap" if "rc_lesionmap" in lesion_metrics else lesion_metrics[0]
        )
        lesion_metric = st.selectbox(
            "Metric",
            options=lesion_metrics,
            index=lesion_metrics.index(default_metric),
            format_func=lambda m: mcat.resolve(m).label,
            key="lesion_metric",
        )
        st.plotly_chart(
            charts.rc_vs_volume_figure(per_df, lesion_metric, color_map),
            width="stretch",
            key="lesion_curve",
        )
        st.warning(
            "Lesion volumes use the shared SPECT grid constant "
            "(4 mm isotropic, 0.064 mL per voxel). If a run resampled to a "
            "different grid the millilitre axis is scaled wrong — the shape "
            "of the curve still holds, the absolute volumes do not.",
            icon=":material/warning:",
        )
        with st.expander("Per-lesion rows"):
            st.dataframe(
                lesion_rows[lesion_rows["source"] == "output"],
                width="stretch",
                hide_index=True,
            )


# ---------------------------------------------------------------------------
# Configs (param diff) — catalog runs only
# ---------------------------------------------------------------------------
with tab_configs:
    run_sources = [s for s in usable if s.has_run_history]
    if not run_sources:
        st.caption("No catalog runs selected — params come from the run registry.")
    else:
        params_by_run = {
            s.label: runs_service.run_params(s.run_id) for s in run_sources
        }
        cfg_df = metric_service.config_params_dataframe(params_by_run)
        if cfg_df.empty:
            st.caption("No params logged for selected runs.")
        else:
            diff_only = st.checkbox("Show differing params only", value=True)
            if diff_only:
                cfg_df = cfg_df[cfg_df["differs"]]
            st.dataframe(
                cfg_df.style.apply(
                    lambda r: [
                        "background-color: #fff3cd" if r["differs"] else "" for _ in r
                    ],
                    axis=1,
                )
                if not cfg_df.empty
                else cfg_df,
                width="stretch",
            )

# ---------------------------------------------------------------------------
# Training curves — catalog runs only
# ---------------------------------------------------------------------------
with tab_curves:
    curve_rows = selected[selected["label"].isin(run_id_by_label)]
    metric_sets: list[set[str]] = [
        set(runs_service.list_metric_keys(row["run_id"]))
        for _, row in curve_rows.iterrows()
    ]
    curve_metric_keys = sorted(set.union(*metric_sets)) if metric_sets else []

    if not curve_metric_keys:
        st.caption("No training metric history available for selected runs.")
    else:
        seed_selection(
            "curve_metrics",
            prefs_service.get_favorite_metrics(local_root, "training"),
            curve_metric_keys,
            curve_metric_keys[:2],
        )

        ctrl_cols = st.columns([3, 1, 1, 1])
        curve_choice = ctrl_cols[0].multiselect(
            "Metrics",
            options=curve_metric_keys,
            key="curve_metrics",
        )
        smoothing = ctrl_cols[1].slider(
            "EMA smoothing",
            0.0,
            0.99,
            0.0,
            0.05,
            help="0 = raw",
            key="curve_smooth",
        )
        log_y = ctrl_cols[2].checkbox("Log Y", value=False, key="curve_log_y")
        pin_button(ctrl_cols[3], "training", curve_choice, "curve_pin")

        if not curve_choice:
            st.caption("Pick at least one metric.")
        else:
            st.caption(metric_service.metric_direction_caption(curve_choice))
            # Best-epoch lookups per run
            best_epochs: dict[str, float | None] = {}
            if "best_train_epoch" in curve_metric_keys:
                be_df = runs_service.latest_metrics_bulk(
                    curve_rows["run_id"].tolist(),
                    ["best_train_epoch"],
                )
                for _, row in be_df.iterrows():
                    best_epochs[row["run_id"]] = row["value"]

            for metric in curve_choice:
                fig = go.Figure()
                for _, row in curve_rows.iterrows():
                    hist: pd.DataFrame = runs_service.metric_history(
                        row["run_id"], metric
                    )
                    if hist.empty:
                        continue
                    col = color_map.get(row["label"], "#888888")
                    # Raw faint trace when smoothing is active
                    if smoothing > 0:
                        fig.add_trace(
                            go.Scatter(
                                x=hist["step"],
                                y=hist["value"],
                                mode="lines",
                                name=f"{row['label']} (raw)",
                                line={"color": col, "width": 1},
                                opacity=0.25,
                                showlegend=False,
                            )
                        )
                        y = hist["value"].ewm(alpha=1 - smoothing).mean()
                    else:
                        y = hist["value"]
                    fig.add_trace(
                        go.Scatter(
                            x=hist["step"],
                            y=y,
                            mode="lines",
                            name=row["label"],
                            line={"color": col, "width": 2},
                        )
                    )
                    be = best_epochs.get(row["run_id"])
                    if be is not None:
                        fig.add_vline(
                            x=float(be),
                            line={"color": col, "width": 1, "dash": "dash"},
                            opacity=0.6,
                        )

                fig.update_layout(
                    title=metric,
                    xaxis_title="step",
                    yaxis_title=metric,
                    height=380,
                    legend={
                        "orientation": "h",
                        "yanchor": "bottom",
                        "y": 1.02,
                        "xanchor": "right",
                        "x": 1,
                    },
                )
                if log_y:
                    fig.update_yaxes(type="log")
                st.plotly_chart(fig, width="stretch", key=f"curve_{metric}")
