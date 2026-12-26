# 0001 — Layer the package hexagonally and enforce it with a test

> **Status:** Accepted · **Date:** 2026-08-29

## Context

One package trains networks, evaluates them, runs Optuna searches, writes a
catalog, and is driven by a CLI, SLURM scripts and a Streamlit app. Without a
rule, each of those concerns leaks into the others. Tensor math imports
config, the trainer constructs its own tracking backend, and the UI imports
training internals. Each leak makes a unit untestable without the whole stack
(torch, a GPU, a database). A documented layering had existed before, but
nothing checked it, and it had drifted.

## Decision

`src/spectro_nn` is split into `core`, `ports`, `adapters`, `application`,
`orchestration`, `io`, `config` and `cli`, and dependencies point inward only:

- `core` imports nothing else from the package, not even `config`. Where it
  needs a config's shape, it declares a `Protocol` (`core/networks/model_spec.py`,
  `core/losses/loss_spec.py`) that the Pydantic model satisfies structurally.
- `application` depends on `ports`, never on a concrete adapter.
- `cli` and `orchestration` are the only composition roots that wire adapters
  to ports.
- `src/` never imports `frontend/`. The UI shells out to the CLI.

The rule is a table (`ALLOWED`) in `tests/test_layering.py`, which walks the
AST of every module, including lazy imports inside functions, and fails on a
violation.

## Consequences

- Use cases are testable with fake ports, so no database and no GPU are needed.
- Swapping infrastructure is local. Replacing MLflow with the catalog
  ([0002](0002-sqlite-catalog.md)) meant a new adapter and a changed
  composition root, not a trainer rewrite.
- Cost: more indirection (a port and an adapter for each external system), and
  composition code that must be kept thin. New code needs a home decided up
  front. The *Placement checklist* in [Architecture](../architecture.md) is the
  guide.
- Changing a rule is a deliberate edit of `ALLOWED`, reviewed like any code.

## Evidence

- `8fc2eea` — "make the dependency rule true, and enforce it with a test".
- `tests/test_layering.py`; `tests/test_import_weight.py` keeps the config
  layer torch-free, so `spectro manual` / `validate` / `db` and the UI never
  load torch.
- [Architecture](../architecture.md) is the folder-by-folder contract.
