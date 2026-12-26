#!/usr/bin/env bash
#
# Install spectro-nn the way a new user gets it and run a first session.
# ======================================================================
# Builds the wheel, installs it (with the ui extra) into a fresh virtualenv
# outside this checkout, and from an empty directory runs: --help, presets,
# manual, a user preset from SPECTRO_CONFIG_DIR, synth, check-data, a short
# quickstart training (catalog included) and one headless run of the Streamlit
# app. Anything that only works from the repository (the config tree, the UI
# entrypoint, the data defaults) fails here. Run by CI (smoke_install).
#
# Usage:
#   scripts/smoke_install.sh              # build a wheel from this checkout
#   scripts/smoke_install.sh path/to.whl  # test an existing wheel
#
# uv reads UV_TORCH_BACKEND itself: set it to `cpu` on a machine without a GPU
# to skip the multi-gigabyte CUDA torch wheels.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

if [[ $# -ge 1 ]]; then
  WHEEL="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
else
  uv build --quiet --wheel --out-dir "$WORK/dist" "$ROOT"
  WHEEL="$(ls "$WORK"/dist/*.whl)"
fi

uv venv --quiet --python 3.12 "$WORK/venv"
PY="$WORK/venv/bin/python"
SPECTRO="$WORK/venv/bin/spectro"

echo "== wheel contents"
"$PY" - "$WHEEL" <<'EOF'
import re
import sys
import zipfile

names = zipfile.ZipFile(sys.argv[1]).namelist()
# The NiiVue viewer caches patient volumes in spectro_ui/static/ at runtime.
leaked = [n for n in names if re.search(r"\.(nii|nii\.gz|npz|pt)$|static/(vol|viewer)_", n)]
assert not leaked, f"data files in the wheel: {leaked[:10]}"
assert "spectro_nn/_hydra/base.yaml" in names, "config tree not bundled"
assert "spectro_ui/app.py" in names, "UI not bundled"
assert "spectro_ui/.streamlit/config.toml" in names, "UI settings not bundled"
print(f"ok: {len(names)} files, config tree and UI present, no data files")
EOF

echo "== install"
uv pip install --quiet --python "$PY" "spectro-nn[ui] @ file://$WHEEL"

# A clean, self-contained workspace; nothing inherited from this shell.
export SPECTRO_HOME="$WORK/home"
export SPECTRO_WORKSTATION=local
unset SPECTRO_CONFIG_DIR SPECTRO_WORKSTATIONS_CONFIG SPECTRO_NN_FRONTEND_CONFIG
mkdir -p "$WORK/cwd"
cd "$WORK/cwd"

echo "== first commands"
"$SPECTRO" --help >/dev/null
"$SPECTRO" manual >/dev/null
"$SPECTRO" presets | grep quickstart >/dev/null

echo "== user preset (SPECTRO_CONFIG_DIR default: \$SPECTRO_HOME/configs)"
mkdir -p "$SPECTRO_HOME/configs/experiment"
cat >"$SPECTRO_HOME/configs/experiment/smoke.yaml" <<'EOF'
# @package _global_
# The quickstart, shortened: inherits a shipped preset from the user dir.
defaults:
  - quickstart
  - _self_
training:
  num_epochs: 2
EOF
"$SPECTRO" presets | grep "smoke" >/dev/null

echo "== synth + check-data + train"
"$SPECTRO" synth "$SPECTRO_HOME/training_data" --cases 8 --size 40 >/dev/null
"$SPECTRO" check-data smoke
"$SPECTRO" train smoke
RUN="$SPECTRO_HOME/outputs/hydra-run/quickstart"
test -f "$RUN/checkpoints/best_model.pt"
test -f "$RUN/checkpoints/config.json"
grep -q '"device": "\(cpu\|mps\|cuda\)"' "$RUN/checkpoints/config.json"
test -f "$SPECTRO_HOME/.spectro/db.sqlite3"
"$SPECTRO" db list-models | grep quickstart >/dev/null

echo "== Streamlit hub, headless"
"$PY" - <<'EOF'
from pathlib import Path

import spectro_ui
from streamlit.testing.v1 import AppTest

app = AppTest.from_file(str(Path(spectro_ui.__file__).parent / "app.py"))
app.run(timeout=120)
assert not app.exception, app.exception
print("ok: app.py ran without an exception")
EOF

echo "smoke install: all good"
