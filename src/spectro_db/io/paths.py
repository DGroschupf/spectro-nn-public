"""Workstation-independent path resolution.

The catalog stores every file location as a ``(workstation, relative_path)``
pair so a row written on the cluster resolves correctly after syncing to mac
or nuk. Each workstation maps a logical name (``"mac"``, ``"cluster"``,
``"nuk"``) to its local base directory; absolute paths are reconstructed at
read time as ``base_dir / relative_path``.

Configuration sources, in priority order:

1. ``SPECTRO_WORKSTATIONS_CONFIG`` env var pointing at a YAML file.
2. ``~/.spectro/workstations.yaml``.
3. Built-in :data:`DEFAULT_WORKSTATIONS` fallback, plus the ``local``
   workstation: the ``SPECTRO_HOME`` workspace (default ``~/spectro-nn``) of
   any machine that is none of the known sites.

The active workstation name comes from ``SPECTRO_WORKSTATION``, else a
hostname-substring heuristic whose site base dir exists here, else ``local``.
"""

from __future__ import annotations

import os
import socket
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import yaml

# Every machine that is none of the sites below; its base dir is SPECTRO_HOME.
LOCAL_WORKSTATION = "local"

# Built-in defaults derived from configs/hydra/data/{mac,cluster,nuk}.yaml.
# Override per machine via SPECTRO_WORKSTATIONS_CONFIG or ~/.spectro/workstations.yaml.
DEFAULT_WORKSTATIONS: dict[str, str] = {
    "mac": "/Users/me/data/spectro-nn",
    "cluster": "/scratch/user/spectro-nn",
    "nuk": "/data/study/spectro-nn",
}

# SSH host (``~/.ssh/config`` alias or ``user@host``) used to pull a
# workstation's catalog over rsync when it is not mounted locally. Absence means
# "no known transport" — the Sync UI then asks for the host manually. Override
# via the extended workstations config (see :meth:`WorkstationRegistry.load`).
DEFAULT_SSH_HOSTS: dict[str, str] = {
    "cluster": "cluster-login",
}

# SSH host on which to run inference for a workstation, when it differs from the
# catalog/ssh_host. Absence means "same as ssh_host". Override via the extended
# workstations config (an ``inference_host`` key per entry).
DEFAULT_INFERENCE_HOSTS: dict[str, str] = {
    "nuk": "nuk-workstation",
}

# Shell prefix that runs the spectro CLI on a workstation over ssh, used by
# two-way Sync to merge this machine's catalog into the peer's. The cluster has
# no host Python env, so it goes through the same container the SLURM jobs use
# (slurm/lib.sh). Absence means "cannot merge remotely" — the Sync UI then only
# pulls. Override via the extended workstations config (a ``spectro_cmd`` key).
_CLUSTER_BASE = DEFAULT_WORKSTATIONS["cluster"]
DEFAULT_SPECTRO_CMDS: dict[str, str] = {
    "cluster": (
        f"singularity exec -B {_CLUSTER_BASE}:{_CLUSTER_BASE} "
        f"{_CLUSTER_BASE}/spectro-nn-container.sif "
        f"env PYTHONPATH={_CLUSTER_BASE}/src python -m spectro_nn.main"
    ),
}

# Hostname substrings used to guess the active workstation when
# SPECTRO_WORKSTATION is unset. Checked in insertion order. The env var is the
# authoritative source — set it per machine for anything these hints miss.
_HOSTNAME_HINTS: dict[str, str] = {
    "macbook": "mac",
    "mac": "mac",
    "nuk": "nuk",
    "b200": "cluster",
    "core-": "cluster",
    "srvcore": "cluster",
    "gpu": "cluster",
}


def spectro_home() -> Path:
    """Base dir of the ``local`` workstation (``SPECTRO_HOME``, ``~/spectro-nn``).

    Mirrors :func:`spectro_nn.config.install_paths.spectro_home`, which the
    ``data=local`` config resolves under; duplicated because ``spectro_db``
    does not import ``spectro_nn``.
    """
    env = os.environ.get("SPECTRO_HOME")
    return Path(env).expanduser() if env else Path.home() / "spectro-nn"


def workstation_source() -> str:
    """Describe how :func:`current_workstation` resolves.

    Returns ``"env"`` when ``SPECTRO_WORKSTATION`` is set (authoritative),
    ``"hostname"`` when a hostname hint names a site present here, or
    ``"default"`` when neither applies and ``local`` is used. Lets the UI show
    whether the detected workstation is trustworthy.
    """
    if os.environ.get("SPECTRO_WORKSTATION"):
        return "env"
    if _hostname_workstation() is not None:
        return "hostname"
    return "default"


class WorkstationError(RuntimeError):
    """Raised when a workstation name or path cannot be resolved."""


@dataclass(frozen=True)
class WorkstationRegistry:
    """Maps workstation names to local base directories and ssh transports.

    Attributes:
        base_dirs: Mapping of workstation name to absolute base directory.
        ssh_hosts: Mapping of workstation name to an ssh host used to pull its
            catalog over rsync. Only populated for workstations that declare one.
        inference_hosts: Mapping of workstation name to an ssh host on which to
            run inference, when it differs from ``ssh_hosts``. Only populated for
            workstations that declare one; :meth:`inference_host` falls back to
            the ssh host otherwise.
        spectro_cmds: Mapping of workstation name to the shell prefix that runs
            the spectro CLI there over ssh. Only populated for workstations that
            declare one.
    """

    base_dirs: dict[str, str]
    ssh_hosts: dict[str, str]
    inference_hosts: dict[str, str]
    spectro_cmds: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, config_path: Path | None = None) -> WorkstationRegistry:
        """Load the registry from YAML, falling back to built-in defaults.

        Each workstation entry is either a plain string (the base directory) or
        a mapping ``{base_dir: ..., ssh_host: ..., inference_host: ...,
        spectro_cmd: ...}``; the
        string form is equivalent to a mapping with no ``ssh_host``. Both forms
        may be mixed.

        Args:
            config_path: Explicit YAML file. When ``None`` the env var and
                ``~/.spectro/workstations.yaml`` are tried before defaults.

        Returns:
            A populated registry. Always usable — never raises on missing
            files, only on malformed YAML.
        """
        path = config_path or _discover_config_path()
        base_dirs = {**DEFAULT_WORKSTATIONS, LOCAL_WORKSTATION: str(spectro_home())}
        ssh_hosts = dict(DEFAULT_SSH_HOSTS)
        inference_hosts = dict(DEFAULT_INFERENCE_HOSTS)
        spectro_cmds = dict(DEFAULT_SPECTRO_CMDS)
        for name, entry in _read_workstation_entries(path):
            _apply_entry(
                str(name),
                entry,
                base_dirs,
                {
                    "ssh_host": ssh_hosts,
                    "inference_host": inference_hosts,
                    "spectro_cmd": spectro_cmds,
                },
                path,
            )
        return cls(
            base_dirs=base_dirs,
            ssh_hosts=ssh_hosts,
            inference_hosts=inference_hosts,
            spectro_cmds=spectro_cmds,
        )

    def base_dir(self, workstation: str) -> Path:
        """Return the absolute base directory for *workstation*."""
        try:
            return Path(self.base_dirs[workstation])
        except KeyError as exc:
            known = ", ".join(sorted(self.base_dirs)) or "<none>"
            msg = f"Unknown workstation '{workstation}'. Known: {known}."
            raise WorkstationError(msg) from exc

    def ssh_host(self, workstation: str) -> str | None:
        """Return the ssh host for *workstation*, or ``None`` if none is known."""
        return self.ssh_hosts.get(workstation)

    def inference_host(self, workstation: str) -> str | None:
        """Return the inference ssh host for *workstation*.

        Falls back to :meth:`ssh_host` when no dedicated inference host is
        declared, so a workstation that runs inference on its own catalog host
        needs no extra config. ``None`` only when neither is known.
        """
        return self.inference_hosts.get(workstation) or self.ssh_hosts.get(workstation)

    def spectro_cmd(self, workstation: str) -> str | None:
        """Return the shell prefix that runs the spectro CLI on *workstation*.

        ``None`` when none is declared; two-way Sync then cannot merge on that
        workstation and falls back to pull-only.
        """
        return self.spectro_cmds.get(workstation)

    def resolve(self, workstation: str, relative_path: str) -> Path:
        """Reconstruct the absolute path for a catalog ``(workstation, rel)``."""
        return self.base_dir(workstation) / relative_path

    def to_relative(self, workstation: str, absolute_path: Path) -> str:
        """Convert an absolute path under *workstation* to a stored relative path.

        Raises:
            WorkstationError: If *absolute_path* is not under the workstation
                base directory.
        """
        base = self.base_dir(workstation)
        try:
            rel = Path(absolute_path).resolve().relative_to(base.resolve())
        except ValueError as exc:
            msg = (
                f"Path {absolute_path} is not under workstation '{workstation}' "
                f"base {base}; cannot store a workstation-independent relative path."
            )
            raise WorkstationError(msg) from exc
        # Store POSIX-style separators so paths stay portable across OSes.
        return str(PurePosixPath(rel))


def _read_workstation_entries(path: Path | None) -> list[tuple[object, object]]:
    """Return ``(name, entry)`` pairs from the config file, or ``[]``."""
    if path is None or not path.is_file():
        return []
    loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    workstations = loaded.get("workstations", loaded)
    if not isinstance(workstations, dict):
        msg = f"Malformed workstations config (expected mapping): {path}"
        raise WorkstationError(msg)
    return list(workstations.items())


def _apply_entry(
    key: str,
    entry: object,
    base_dirs: dict[str, str],
    optional: dict[str, dict[str, str]],
    path: Path | None,
) -> None:
    """Merge one workstation entry (string or mapping) into the registry dicts.

    ``optional`` maps each optional entry key (``ssh_host``, ...) to the dict
    it populates; a key absent or empty in the entry keeps the default.
    """
    if not isinstance(entry, dict):
        base_dirs[key] = str(entry)
        return
    base = entry.get("base_dir")
    if base is None:
        msg = f"Workstation '{key}' is missing 'base_dir': {path}"
        raise WorkstationError(msg)
    base_dirs[key] = str(base)
    for field_name, target in optional.items():
        if entry.get(field_name):
            target[key] = str(entry[field_name])


def _discover_config_path() -> Path | None:
    """Return the first existing workstations config path, or ``None``."""
    env = os.environ.get("SPECTRO_WORKSTATIONS_CONFIG")
    if env:
        return Path(env)
    default = Path.home() / ".spectro" / "workstations.yaml"
    return default if default.is_file() else None


def _hostname_workstation() -> str | None:
    """The site a hostname hint names, if that site's base dir exists here.

    The existence check keeps the hints from claiming foreign machines: "mac"
    is in most Mac hostnames and "gpu" in many servers, but only the site
    machines carry the site's base dir.
    """
    hostname = socket.gethostname().lower()
    registry = WorkstationRegistry.load()
    for hint, name in _HOSTNAME_HINTS.items():
        base = registry.base_dirs.get(name)
        if hint.lower() in hostname and base is not None and Path(base).exists():
            return name
    return None


def current_workstation() -> str:
    """Identify the workstation this process runs on.

    Resolution order:

    1. ``SPECTRO_WORKSTATION`` env var (authoritative).
    2. Hostname substring heuristic (:data:`_HOSTNAME_HINTS`), for a site
       whose base dir exists on this machine.
    3. :data:`LOCAL_WORKSTATION`, the ``SPECTRO_HOME`` workspace.
    """
    env = os.environ.get("SPECTRO_WORKSTATION")
    if env:
        return env
    return _hostname_workstation() or LOCAL_WORKSTATION
