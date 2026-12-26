"""Where the configuration and the user's workspace live on this install.

The Hydra config tree is read from one of two places:

* an installed wheel carries a copy at ``spectro_nn/_hydra`` (the hatch
  ``force-include`` of ``configs/hydra`` in ``pyproject.toml``);
* a source checkout (``uv sync``, an editable install) has no such copy and
  reads ``configs/hydra`` at the repo root, so an edited preset applies on the
  next command without reinstalling.

Two per-user locations sit on top of that, each overridable by env var:

* ``SPECTRO_HOME`` (default ``~/spectro-nn``) is the workspace of any machine
  that is not one of the known sites (cluster / nuk / mac):
  ``training_data/``, ``outputs/`` and the catalog under ``.spectro/``.
  ``data=local`` and the ``local`` catalog workstation both resolve under it.
* ``SPECTRO_CONFIG_DIR`` (default ``$SPECTRO_HOME/configs``) holds extra Hydra
  groups laid out like ``configs/hydra`` (``experiment/``, ``data/``, ...). It
  is appended to the Hydra search path, so an installed package picks up the
  user's own presets without anyone editing ``site-packages``.

Stdlib only: imported by the CLI before anything heavy, and by the frontend.
"""

from __future__ import annotations

import os
from pathlib import Path

# src/spectro_nn/config/install_paths.py -> parents[1] == the spectro_nn package.
_PACKAGE_DIR = Path(__file__).resolve().parents[1]
# Target of the force-include in pyproject.toml; only exists in a built wheel.
_PACKAGED_HYDRA = _PACKAGE_DIR / "_hydra"
# parents[3] == the repo root, but only in a source checkout.
_CHECKOUT_ROOT = Path(__file__).resolve().parents[3]
_CHECKOUT_HYDRA = _CHECKOUT_ROOT / "configs" / "hydra"


def is_source_checkout() -> bool:
    """True when running from the repo (editable install), not a built wheel."""
    return not _PACKAGED_HYDRA.is_dir() and _CHECKOUT_HYDRA.is_dir()


def checkout_root() -> Path | None:
    """Repo root when running from a source checkout, else ``None``.

    Only a checkout has ``slurm/``, ``scripts/`` and a writable
    ``configs/hydra``; callers that need those must handle ``None``.
    """
    return _CHECKOUT_ROOT if is_source_checkout() else None


def hydra_config_dir() -> Path:
    """The Hydra config root: the bundled copy, else the checkout's tree.

    Raises:
        FileNotFoundError: If neither exists, i.e. a wheel built without the
            ``force-include`` of ``configs/hydra``.
    """
    if _PACKAGED_HYDRA.is_dir():
        return _PACKAGED_HYDRA
    if _CHECKOUT_HYDRA.is_dir():
        return _CHECKOUT_HYDRA
    msg = (
        f"No Hydra config tree: neither {_PACKAGED_HYDRA} (installed wheel) nor "
        f"{_CHECKOUT_HYDRA} (source checkout) exists. Reinstall spectro-nn."
    )
    raise FileNotFoundError(msg)


def spectro_home() -> Path:
    """Workspace root for machines outside the known sites (``SPECTRO_HOME``)."""
    env = os.environ.get("SPECTRO_HOME")
    return Path(env).expanduser() if env else Path.home() / "spectro-nn"


def eval_preds_input_cache_dir() -> Path:
    """Where ``eval-preds`` caches the model-independent ``input_*`` baseline."""
    return spectro_home() / "cache" / "eval_preds_input"


def user_config_dir() -> Path:
    """Directory of the user's own Hydra groups (``SPECTRO_CONFIG_DIR``).

    May not exist; :func:`hydra_searchpath_overrides` only adds it when it does.
    """
    env = os.environ.get("SPECTRO_CONFIG_DIR")
    return Path(env).expanduser() if env else spectro_home() / "configs"


def hydra_searchpath_overrides() -> list[str]:
    """Hydra overrides that append :func:`user_config_dir` to the search path.

    Empty when the directory does not exist. The primary config dir stays
    first on the search path, so a user preset adds a name but cannot shadow a
    shipped one of the same name.
    """
    user_dir = user_config_dir()
    if not user_dir.is_dir():
        return []
    # Quoted so a path with spaces or '=' survives Hydra's override grammar.
    escaped = user_dir.resolve().as_posix().replace("\\", "\\\\").replace("'", "\\'")
    return [f"hydra.searchpath=['file://{escaped}']"]


def experiment_dirs() -> list[Path]:
    """Every existing ``experiment/`` group dir: shipped first, then the user's."""
    candidates = [hydra_config_dir() / "experiment", user_config_dir() / "experiment"]
    return [path for path in candidates if path.is_dir()]


def writable_experiment_dir() -> Path:
    """Where a newly built preset is saved.

    The checkout's ``configs/hydra/experiment`` (tracked in git, as before) in
    a source checkout; the user config dir otherwise, since an installed
    package's own tree is not the user's to edit.
    """
    root = checkout_root()
    if root is not None:
        return root / "configs" / "hydra" / "experiment"
    return user_config_dir() / "experiment"
