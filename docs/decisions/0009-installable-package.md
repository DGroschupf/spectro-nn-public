# 0009 — Ship configs and UI in the wheel; one SPECTRO_HOME workspace off-site

> **Status:** Accepted · **Date:** 2026-09-21

## Context

spectro-nn ran only from a clone on the lab's three machines. The wheel built
cleanly but was unusable: every config-driven command found `configs/hydra`
via `Path(__file__).parents[3]`, which in `site-packages` is not the repo;
`spectro ui` launched `<repo>/frontend/app.py`, which the wheel did not
contain; and `data=auto` always returned one of the three site configs, so on
anyone else's machine a run pointed at `/Users/<site user>/...` or `/data2/...`.
The catalog's hostname hints matched most Macs (`mac`) and many servers
(`gpu`) the same way. `runtime.device` defaulted to `cuda`.

## Decision

- `configs/hydra` stays where it is — SLURM scripts, docs and presets refer to
  it there. A build hook (`hatch_build.py`) copies it into regular wheels as
  `spectro_nn/_hydra`; editable installs get no copy.
  `spectro_nn.config.install_paths` is the one place that decides which tree
  is read: the bundled copy, else the checkout's.
- The Streamlit app moves from `frontend/` to the `spectro_ui` package under
  `src/`, shipped in the wheel (the `ui` extra brings its dependencies). A
  top-level `frontend` package in `site-packages` would collide with anything
  else of that name. Its Streamlit settings sit next to `app.py`, where
  Streamlit reads them whatever the working directory.
- Any machine that is none of the sites uses one workspace, `SPECTRO_HOME`
  (default `~/spectro-nn`): `data=local` for data and outputs, the `local`
  catalog workstation for the catalog. `data=auto` only picks a site whose
  root resolves at least three path parts deep, and a hostname hint only
  counts when that site's base dir exists here; otherwise both fall back to
  `local`. `SPECTRO_HOME` set means `local` everywhere.
- `SPECTRO_CONFIG_DIR` (default `$SPECTRO_HOME/configs`) is appended to the
  Hydra search path, so an installed package composes the user's own presets.
  The shipped tree stays first: a user preset cannot shadow a shipped name.
- `runtime.device` defaults to `auto` (CUDA, else MPS, else CPU), resolved at
  validation so `config.json` records the device actually used.
- `scripts/smoke_install.sh` (CI job `smoke_install`) builds the wheel,
  installs it outside the checkout and runs a first session.

## Consequences

- `pip install` / `uv tool install` gives a working CLI and hub with no clone
  and no environment variables; the site machines behave as before.
- A preset saved from the hub's Config builder goes to the checkout's
  `configs/hydra/experiment` in a clone, to `SPECTRO_CONFIG_DIR` otherwise.
- The NiiVue viewer caches volumes in the installed package's `static/`
  directory, which must be writable (true in any virtualenv). The wheel build
  excludes those caches explicitly on top of `.gitignore`: they are patient
  data.
- The test suite pins `SPECTRO_HOME` and `SPECTRO_WORKSTATION=local` to a
  temporary workspace for the whole session, so no test reaches a real
  catalog; detection tests unset them per test.
- The site paths remain in the shipped `configs/hydra/data/{cluster,nuk,mac}.yaml`
  and `spectro_db` defaults. They are inert off-site. No license has been
  chosen yet, which blocks publishing the package, not installing it.
