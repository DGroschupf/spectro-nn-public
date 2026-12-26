"""Manual: the auto-generated configuration reference.

Renders the same Markdown as ``spectro manual`` (derived from the Pydantic
``ExperimentConfig``), so the UI reference can never drift from the code.
"""

from __future__ import annotations

import streamlit as st

from spectro_nn.config.manual import render_manual

st.title(":material/menu_book: Config manual")

text = render_manual()
st.download_button(
    "Download manual.md",
    text,
    file_name="spectro-manual.md",
    icon=":material/download:",
)
st.markdown(text)
