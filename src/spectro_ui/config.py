"""Default hosts and paths for the Streamlit frontend."""

from __future__ import annotations

import json
import os
from pathlib import Path

from spectro_nn.config.install_paths import checkout_root, spectro_home

# ---------------------------------------------------------------------------
# Defaults come from config.yaml (see _config_path) so they can be edited
# without touching code; missing keys fall back to the values below. The
# sidebar (Paths & remote) still overrides any of these per session.
# ---------------------------------------------------------------------------

_THIS_DIR = Path(__file__).resolve().parent  # the spectro_ui package

_FALLBACK_REMOTE_HOST = "cluster-login"
_FALLBACK_WORKING_DIR = "/scratch/user/spectro-nn"
_FALLBACK_INFERENCE_HOST = "nuk-workstation"
_FALLBACK_LOCAL_OUTPUTS = "/data/study/spectro-nn/outputs"
_FALLBACK_DATA_INFERENCE = "/data/study/spectro-nn/data_inference"


def _config_path() -> Path | None:
    """First existing config.yaml: env override → this package → repo root."""
    candidates: list[Path] = []
    env = os.environ.get("SPECTRO_NN_FRONTEND_CONFIG")
    if env:
        candidates.append(Path(env).expanduser())
    candidates.append(_THIS_DIR / "config.yaml")
    root = checkout_root()
    if root is not None:
        candidates.append(root / "config.yaml")
    return next((c for c in candidates if c.is_file()), None)


def _load_settings() -> dict:
    path = _config_path()
    if path is None:
        return {}
    try:
        import yaml

        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 — a bad config must not crash the UI
        return {}
    return data if isinstance(data, dict) else {}


_SETTINGS = _load_settings()


def _setting(section: str, key: str, default: str) -> str:
    sec = _SETTINGS.get(section)
    val = sec.get(key) if isinstance(sec, dict) else None
    return str(val) if val not in (None, "") else default


_WORKING_DIR = _setting("remote", "working_dir", _FALLBACK_WORKING_DIR).rstrip("/")

REMOTE_DB_HOST = _setting("remote", "host", _FALLBACK_REMOTE_HOST)
REMOTE_DB_PATH = _setting("remote", "db_path", f"{_WORKING_DIR}/.spectro/db.sqlite3")
REMOTE_OUTPUTS_BASE = _setting("remote", "outputs_base", f"{_WORKING_DIR}/outputs")
REMOTE_INFERENCE_HOST = _setting("remote", "inference_host", _FALLBACK_INFERENCE_HOST)

DEFAULT_LOCAL_OUTPUTS = Path(_setting("local", "outputs_dir", _FALLBACK_LOCAL_OUTPUTS))

DEFAULT_DATA_INFERENCE = Path(
    _setting("local", "data_inference_dir", _FALLBACK_DATA_INFERENCE)
)

# Writable per-user fallback for machines that do not mount /data (laptops):
# the SPECTRO_HOME workspace data=local and the `local` workstation use.
FALLBACK_LOCAL_OUTPUTS = spectro_home() / "outputs"

INFERENCE_NPZ_SUBPATH = "checkpoints/evaluation/test/test"
METRICS_JSON_NAME = "metrics.json"
PER_SAMPLE_METRICS_JSON_NAME = "per_sample_metrics.json"
NORM_STATS_YAML = "normalization_stats.yaml"
NORM_STATS_JSON = "normalization_stats.json"


def session_default(key: str, default: object) -> object:
    """Initialise a session_state key once."""
    import streamlit as st

    if key not in st.session_state:
        st.session_state[key] = default
    return st.session_state[key]


def _is_creatable(path: Path) -> bool:
    """True if ``path`` (or its nearest existing ancestor) is writable.

    Lets us tell the /data host (where the deep path can be created) apart
    from a laptop where ``/`` is read-only and ``/data`` cannot be made.
    """
    anc = path
    while not anc.exists():
        parent = anc.parent
        if parent == anc:
            return False
        anc = parent
    return os.access(anc, os.W_OK)


def _detected_outputs() -> Path | None:
    """Outputs root of the detected workstation (``<base_dir>/outputs``), or None.

    The same root the sidebar derives from the registry and the remote side
    uses (``<working_dir>/outputs``), so a remote run dir maps onto its local
    mirror at the same depth. Not the Hydra ``data.output_dir``: that is
    ``outputs/hydra-run`` on most sites, and downloads mapped relative to it
    landed in ``outputs/hydra-run/hydra-run/<run>``. Guarded: an unreadable
    registry never crashes the UI.
    """
    try:
        from spectro_db.io.paths import WorkstationRegistry, current_workstation

        out = WorkstationRegistry.load().base_dir(current_workstation()) / "outputs"
    except Exception:  # noqa: BLE001 — detection must never break the page
        return None
    return out if _is_creatable(out) else None


def default_local_outputs() -> Path:
    """Pick a sane default outputs dir for the current machine.

    Order: ``SPECTRO_NN_OUTPUTS`` env override → the detected workstation's
    ``<base_dir>/outputs`` (cluster / nuk / mac / local) when creatable here →
    the legacy /data cluster path when creatable → a writable per-user
    fallback. Same code runs on every host without a manual switch.
    """
    env = os.environ.get("SPECTRO_NN_OUTPUTS")
    if env:
        return Path(env).expanduser()
    detected = _detected_outputs()
    if detected is not None:
        return detected
    if _is_creatable(DEFAULT_LOCAL_OUTPUTS):
        return DEFAULT_LOCAL_OUTPUTS
    return FALLBACK_LOCAL_OUTPUTS


def derived_local_outputs(candidate: Path) -> str:
    """Outputs dir for the picked workstation, when usable on this machine.

    The sidebar derives ``local_outputs_dir`` from the active workstation's
    registry base dir; when that path cannot be created here (e.g. the cluster
    base picked while on a laptop) fall back to the auto-detected default.
    """
    if _is_creatable(candidate):
        return str(candidate)
    return str(default_local_outputs())


def _session_pairs() -> dict[str, str]:
    """Session key → config-derived default value."""
    return {
        "local_outputs_dir": str(default_local_outputs()),
        "remote_db_host": REMOTE_DB_HOST,
        "remote_db_path": REMOTE_DB_PATH,
        "remote_outputs_base": REMOTE_OUTPUTS_BASE,
        "remote_inference_host": REMOTE_INFERENCE_HOST,
    }


def init_session_defaults() -> None:
    """Ensure all global session keys exist (safe to call from any page).

    Only fills *missing* keys, so it never touches a value already bound to a
    sidebar widget (which would raise after the widget is instantiated).
    """
    for key, default in _session_pairs().items():
        session_default(key, default)


def seed_session_defaults() -> None:
    """Seed session keys from config, replacing missing *or blank* values.

    Call once in the entrypoint BEFORE the sidebar widgets are created — a
    cleared field (empty string) otherwise sticks for the whole session and
    the config defaults never reapply. Must run before widget instantiation,
    since setting a widget-bound key afterwards raises.
    """
    import streamlit as st

    for key, default in _session_pairs().items():
        cur = st.session_state.get(key)
        if cur is None or (isinstance(cur, str) and not cur.strip()):
            st.session_state[key] = default


def local_outputs_dir() -> Path:
    """Return the configured local outputs dir (blank → config default)."""
    import streamlit as st

    val = st.session_state.get("local_outputs_dir")
    if not val or not str(val).strip():
        return default_local_outputs()
    return Path(str(val))


def data_inference_dir() -> Path:
    """Base dir holding one folder per patient staged for dosimetry.

    Sits beside ``outputs`` on the /data mount by default, so the deep shared
    path stays configurable in ``config.yaml`` (``local.data_inference_dir``)
    without touching code. Where that path cannot exist (any machine without
    the mount), the SPECTRO_HOME workspace holds it instead.
    """
    if _is_creatable(DEFAULT_DATA_INFERENCE):
        return Path(DEFAULT_DATA_INFERENCE)
    return spectro_home() / "data_inference"


def test_data_dir() -> Path:
    """Test split of the auto-detected machine's default training dataset.

    Same source ``data=auto`` composes from (``training_data_root/
    training_data/test``, see ``configs/hydra/data/{cluster,nuk,mac,local}.yaml``) —
    a sane default for post-training evaluation without wiring Hydra.
    """
    try:
        from spectro_nn.config.data_locations import detect_locations

        loc = detect_locations()
        root = Path(str(loc["training_data_root"]))
        dataset = str(loc["training_data"])
    except Exception:  # noqa: BLE001 — detection must never break the UI
        return Path()
    return root / dataset / "test"


def model_test_data_dir(config: dict | str | None) -> Path:
    """Test split a model was trained against, resolved for this machine.

    *config* is the model's catalog config (dict or JSON text) — either the
    nested ``data`` block of a ``config.json`` or the flat ``data_eval_path``
    params the catalog stores. Tried in order: the recorded eval path when it
    exists here; this machine's ``training_data_root`` joined with the model's
    dataset name (a model trained on the cluster finds the same dataset on
    nuk); the ``training_data_root/training_data`` it was trained with. When
    none of those is on disk, the recorded eval path itself — the dataset the
    model was trained on, for the user to repoint — and only a config without
    one falls back to :func:`test_data_dir`.
    """
    data = _data_block(config)
    eval_path = data.get("eval_path")
    dataset = data.get("training_data")
    if not dataset and eval_path:
        # Flat catalog params carry no dataset name: it is the split's parent.
        dataset = Path(str(eval_path)).parent.name

    candidates: list[Path] = []
    if eval_path:
        candidates.append(Path(str(eval_path)))
    if dataset:
        try:
            from spectro_nn.config.data_locations import detect_locations

            local_root = detect_locations()["training_data_root"]
            candidates.append(Path(str(local_root)) / str(dataset) / "test")
        except Exception:  # noqa: BLE001 — detection must never break the UI
            pass
        if data.get("training_data_root"):
            candidates.append(
                Path(str(data["training_data_root"])) / str(dataset) / "test"
            )
    for cand in candidates:
        if cand.is_dir():
            return cand
    return Path(str(eval_path)) if eval_path else test_data_dir()


def _data_block(config: dict | str | None) -> dict:
    """The ``data`` settings of a catalog config, nested or flat (``data_*``)."""
    if isinstance(config, str):
        try:
            config = json.loads(config)
        except ValueError:
            return {}
    if not isinstance(config, dict):
        return {}
    nested = config.get("data")
    if isinstance(nested, dict):
        return nested
    return {k[len("data_") :]: v for k, v in config.items() if k.startswith("data_")}
