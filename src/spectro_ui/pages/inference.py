"""Inference — run a catalog model over an NPZ, or explain it with salience.

Both tabs drive the ``spectro`` CLI in a subprocess (Streamlit stays
torch-free) and register what they produce back into the catalog, so a
prediction or a salience map made here is browsable on the Catalog / Salience
pages without a manual import step.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from spectro_ui.components import log_view, run_controls
from spectro_ui.components.niivue_viewer import (
    LESION_COLORMAP_NAME,
    SALIENCE_COLORMAP_NAME,
    ViewerOptions,
    VolumeSpec,
    render_viewer,
)
from spectro_ui.config import local_outputs_dir
from spectro_ui.services import catalog_service as cat
from spectro_ui.services import compute_service

workstation = run_controls.page_header(
    "Inference",
    ":material/bolt:",
    "Predictions and salience maps are logged to this workstation's catalog.",
)

models = cat.models_df(workstation)
model_ids = run_controls.models_or_stop(models)
npz = cat.npz_df(workstation)
npz_aliases = npz["alias"].tolist() if not npz.empty else []

tab_infer, tab_salience = st.tabs(
    [":material/bolt: Predict", ":material/blur_on: Salience"]
)


# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------


def _rescale_shaping() -> dict[str, object]:
    """Extra knobs that only mean anything once rescaling is on."""
    with st.expander("Rescale shaping", icon=":material/tune:"):
        scope = st.segmented_control(
            "Count scope",
            options=["body", "volume"],
            default="body",
            required=True,
            help="Region the input/pred count sums are taken over.",
        )
        in_scope = st.checkbox(
            "Apply factor only inside body",
            value=False,
            help="Scale only within the scope mask so in-body activity matches "
            "the input; out-of-body keeps the network scale.",
        )
        fc1, fc2 = st.columns(2)
        feather = fc1.number_input(
            "Feather (voxels)",
            min_value=0.0,
            value=0.0,
            step=1.0,
            disabled=not in_scope,
            help="Taper the factor back to 1.0 over this distance past the "
            "skin (0 = hard cut). Needs in-body apply.",
        )
        with fc2.container(vertical_alignment="bottom", height="stretch"):
            zero_outside = st.checkbox(
                "Fade values to zero outside",
                value=False,
                disabled=not in_scope,
                help="Fade predicted values to zero across the feather band.",
            )
    return {
        "rescale_scope": scope or "body",
        "rescale_in_scope": bool(in_scope),
        "rescale_feather": float(feather),
        "rescale_zero_outside": bool(zero_outside),
    }


with tab_infer:
    with st.container(border=True):
        st.markdown("**Model & input**")
        model_ref = st.selectbox("Model", options=model_ids, key="infer_model")
        input_ref = run_controls.npz_source("infer", npz_aliases)

    with st.container(border=True):
        st.markdown("**Output**")
        oc1, oc2 = st.columns([3, 1])
        output_dir = oc1.text_input(
            "Output directory",
            value=str(local_outputs_dir() / "inference_out"),
            icon=":material/folder:",
        )
        device = oc2.selectbox("Device", options=run_controls.DEVICES)
        rescale = st.checkbox(
            "Rescale to input counts",
            value=False,
            help="Rescale prediction total activity to match input image counts.",
        )
        shaping = _rescale_shaping() if rescale else {}

    if st.button(
        "Run inference",
        type="primary",
        icon=":material/bolt:",
        disabled=not (input_ref and output_dir),
    ):
        log_view.stream(
            lambda on_line: compute_service.run_inference(
                workstation,
                model_ref,
                input_ref,
                Path(output_dir),
                device,
                rescale,
                on_line,
                **shaping,  # type: ignore[arg-type]
            ),
            label="Inference",
            key="infer",
            success="Predictions written and registered in the catalog "
            "(Catalog page → Inferences).",
        )
    else:
        log_view.replay("infer", label="Last inference log")


# ---------------------------------------------------------------------------
# Salience
# ---------------------------------------------------------------------------


def _salience_viewer(output_dir: Path) -> None:
    """Overlay PNGs and a NiiVue view of every salience map just written."""
    pngs = sorted(output_dir.glob("*_salience.png"))
    if pngs:
        st.subheader("Overlays")
        for png in pngs:
            st.image(str(png), caption=png.name, width="stretch")
    else:
        st.caption(
            "No overlay PNG found — check the log above (a folder input writes "
            "one PNG per file into the output directory)."
        )

    npzs = sorted(output_dir.glob("*_salience.npz"))
    if not npzs:
        return
    st.subheader("3D viewer")
    for npz_path in npzs:
        niftis = compute_service.salience_niftis(npz_path)
        if niftis is None:
            continue
        input_nii, map_nii = niftis
        specs = [
            VolumeSpec(path=input_nii, name="input", colormap="gray", colorbar=False),
            VolumeSpec(
                path=map_nii,
                name="salience",
                colormap=SALIENCE_COLORMAP_NAME,
                opacity=0.6,
            ),
        ]
        lesion_nii = compute_service.salience_lesion_nifti(npz_path)
        if lesion_nii is not None:
            specs.append(
                VolumeSpec(
                    path=lesion_nii,
                    name="lesion",
                    colormap=LESION_COLORMAP_NAME,
                    opacity=0.6,
                )
            )
        with st.expander(npz_path.name, expanded=len(npzs) == 1):
            render_viewer(specs, options=ViewerOptions(layout="single", height_px=520))


with tab_salience:
    st.caption(
        "Gradient saliency: which input voxels drive the predicted activity in "
        "a region. Writes *_salience.npz plus an overlay PNG and registers each "
        "map in the catalog (browse them on **Analyze → Salience**)."
    )
    with st.container(border=True):
        st.markdown("**Model & input**")
        sal_model = st.selectbox("Model", options=model_ids, key="sal_model")
        sal_input = run_controls.npz_source("sal", npz_aliases)
        sal_output_dir = st.text_input(
            "Output directory",
            value=str(local_outputs_dir() / "salience_out"),
            key="sal_output",
            icon=":material/folder:",
        )

    with st.container(border=True):
        st.markdown("**Attribution**")
        c1, c2, c3 = st.columns(3)
        sal_target = c1.selectbox(
            "Target region",
            options=["whole", "body", "kidney", "lesion"],
            help="Region whose predicted activity the salience explains. body "
            "needs a body mask; kidney/lesion need the lesion_map array.",
        )
        sal_method = c2.selectbox("Method", options=["vanilla", "smoothgrad"])
        sal_device = c3.selectbox(
            "Device", options=run_controls.DEVICES, key="sal_device"
        )

        sal_samples, sal_noise = 16, 0.15
        if sal_method == "smoothgrad":
            sc1, sc2 = st.columns(2)
            sal_samples = int(
                sc1.number_input("SmoothGrad samples", min_value=1, value=16, step=1)
            )
            sal_noise = float(
                sc2.number_input(
                    "Noise (fraction of range)", min_value=0.0, value=0.15, step=0.05
                )
            )

        oc1, oc2 = st.columns(2)
        sal_slices = int(
            oc1.number_input("Montage slices", min_value=1, value=6, step=1)
        )
        with oc2.container(vertical_alignment="bottom", height="stretch"):
            sal_also_infer = st.checkbox(
                "Also store the prediction",
                value=True,
                help="Add the model's inference output to the salience npz.",
            )

    if st.button(
        "Run salience",
        type="primary",
        icon=":material/blur_on:",
        disabled=not (sal_input and sal_output_dir),
    ):
        sal_res = log_view.stream(
            lambda on_line: compute_service.run_salience(
                workstation,
                sal_model,
                sal_input,
                Path(sal_output_dir),
                sal_device,
                on_line,
                target=sal_target,
                method=sal_method,
                samples=sal_samples,
                noise=sal_noise,
                also_infer=sal_also_infer,
                slices=sal_slices,
            ),
            label="Salience",
            key="salience",
            success="Maps registered in the catalog (see the Salience page).",
        )
        if sal_res.ok:
            _salience_viewer(Path(sal_output_dir))
    else:
        log_view.replay("salience", label="Last salience log")
