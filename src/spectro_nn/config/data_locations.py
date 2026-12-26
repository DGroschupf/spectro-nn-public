"""Machine-aware dataset location detection.

``configs/hydra/data/{cluster,nuk,mac}.yaml`` describe the *same* dataset on
three known sites — only the path prefixes differ — and ``local.yaml`` is the
workspace of every other machine, under ``SPECTRO_HOME`` (default
``~/spectro-nn``). Instead of passing ``data=cluster`` / ``data=mac`` /
``data=nuk`` by hand (and getting it wrong on the wrong host), this module
detects the active machine and exposes its values through the ``auto_data``
OmegaConf resolver used by ``configs/hydra/data/auto.yaml``:

1. ``SPECTRO_HOME`` set: ``local``. An explicit workspace always wins.
2. Otherwise the best-ranked site whose ``training_data_root`` resolves at
   least :data:`_MIN_SITE_DEPTH` path parts deep.
3. Otherwise ``local``.

Sites are ranked by *how far* ``training_data_root`` resolves, as a fraction
of its own length, rather than by exact existence — so detection still works
before the dataset itself is downloaded: on the site laptop
``/Users/<me>/dev`` exists even if the ``.../network_data/...`` leaf does
not. The fraction matters because the three roots are 6, 9 and 8 parts long
and an absolute depth is not comparable between them; see
:func:`_match_score`.

The depth floor keeps foreign machines off the sites. On anyone else's Mac
``/Users`` exists but ``/Users/<site user>`` does not, so the mac root
reaches depth 2; without the floor that still outranked ``/data2`` and
``/data`` (depth 1) and every run pointed into another person's home.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

from spectro_nn.config.install_paths import hydra_config_dir, spectro_home

_DATA_CONFIG_DIR = hydra_config_dir() / "data"

# Known-site configs, tried in this order on ties (deepest match wins).
_CANDIDATES: tuple[str, ...] = ("cluster", "nuk", "mac")
# Every machine that is none of the sites.
_FALLBACK = "local"
# A site qualifies only when `/`, its mount (or home) and one level below it
# all exist here; see the module docstring.
_MIN_SITE_DEPTH = 3

# Keys that name a machine — excluded from what the resolver injects into the
# strict (extra="forbid") DataConfig.
_INTERNAL_KEYS = frozenset({"_machine"})


@functools.cache
def _load(name: str) -> dict:
    """Load one ``configs/hydra/data/<name>.yaml`` as a plain, resolved dict.

    Resolved so ``local.yaml``'s ``${spectro_home:...}`` paths come back as
    concrete strings, exactly as a ``data=local`` compose would produce them.
    """
    from omegaconf import OmegaConf

    register_data_location_resolver()
    loaded = OmegaConf.to_container(
        OmegaConf.load(_DATA_CONFIG_DIR / f"{name}.yaml"), resolve=True
    )
    return loaded if isinstance(loaded, dict) else {}


def _existing_depth(path: Path) -> int:
    """Depth (number of path parts) of the nearest existing ancestor.

    A path whose mount/home exists scores high; one whose top-level prefix
    is absent on this machine scores ~1 (only ``/`` exists).
    """
    anc = path
    while not anc.exists():
        if anc.parent == anc:  # reached the filesystem root
            return 0
        anc = anc.parent
    return len(anc.parts)


def _match_score(path: Path) -> tuple[float, int]:
    """Rank one candidate root against this filesystem: ``(fraction, depth)``.

    The fraction has to come first. Ranking on :func:`_existing_depth` alone
    compares absolute part counts across paths of different lengths, and the
    three roots are 6, 9 and 8 parts long, so a longer path wins by being
    long. Concretely, on a host carrying the complete mac dataset and the NUK
    share mounted one level short of its dataset directory, both score depth
    8 and the tie goes to whichever is listed first -- so ``nuk`` was picked
    over a ``mac`` config whose every component exists, and the run then
    pointed at a training_data directory that is not there.

    A fully resolving root scores 1.0 and beats every partial match whatever
    its length; among partial matches the absolute depth still breaks ties,
    which keeps the "works before the dataset is downloaded" behaviour the
    module header describes.
    """
    parts = len(path.parts)
    if not parts:
        return (0.0, 0)
    depth = _existing_depth(path)
    return (depth / parts, depth)


def _detect_machine() -> str:
    """Name of the data config for this host; see the module docstring."""
    if os.environ.get("SPECTRO_HOME"):
        return _FALLBACK
    best_name, best_score = _FALLBACK, (-1.0, -1)
    for name in _CANDIDATES:
        score = _match_score(Path(str(_load(name)["training_data_root"])))
        if score[1] >= _MIN_SITE_DEPTH and score > best_score:
            best_name, best_score = name, score
    return best_name


@functools.cache
def detect_locations() -> dict:
    """Return the active machine's data config plus a ``_machine`` marker.

    A known site whose ``training_data_root`` resolves far enough here (see
    :func:`_match_score`), else the ``local`` workspace. Always returns a
    config, so composing never crashes on an unknown machine; a missing
    dataset is reported by the start-of-run dataset check instead.
    """
    name = _detect_machine()
    return {**_load(name), "_machine": name}


def active_machine() -> str:
    """Name of the detected machine (``cluster`` / ``nuk`` / ``mac`` / ``local``)."""
    return str(detect_locations()["_machine"])


def _resolve_key(key: str) -> object:
    """OmegaConf resolver body: one detected data value by (dotted) key name.

    ``volumes.target`` walks nested blocks so ``configs/hydra/data/auto.yaml``
    can interpolate one leaf at a time (a whole-block interpolation would be
    replaced, not merged, by a preset's partial ``volumes:`` override). Flat
    single-segment keys resolve exactly as before.
    """
    head, *rest = key.split(".")
    loc = detect_locations()
    if head in _INTERNAL_KEYS or head not in loc:
        msg = f"auto_data: unknown data key {key!r}"
        raise KeyError(msg)
    value: object = loc[head]
    for part in rest:
        if not isinstance(value, dict) or part not in value:
            msg = f"auto_data: unknown data key {key!r}"
            raise KeyError(msg)
        value = value[part]
    return value


def _resolve_home(sub: str = "") -> str:
    """OmegaConf resolver body: ``SPECTRO_HOME`` joined with ``sub``."""
    home = spectro_home()
    return str(home / sub if sub else home)


def register_data_location_resolver() -> None:
    """Register the ``auto_data`` and ``spectro_home`` resolvers (idempotent).

    Must run before Hydra composes ``data=auto`` or ``data=local`` so
    ``${auto_data:...}`` / ``${spectro_home:...}`` interpolations resolve.
    Called at import of the Hydra entrypoints.
    """
    from omegaconf import OmegaConf

    if not OmegaConf.has_resolver("auto_data"):
        OmegaConf.register_new_resolver("auto_data", _resolve_key)
    if not OmegaConf.has_resolver("spectro_home"):
        OmegaConf.register_new_resolver("spectro_home", _resolve_home)
