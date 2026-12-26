# 0003 — Compose configs with Hydra's API under a Typer CLI, and validate before compute

> **Status:** Accepted

## Context

Experiments are combinations: a model, a loss balance, a cropping strategy, a
dataset location and an optional search space. Copy-pasted monolithic YAML
files drifted apart. At the same time the tool is a multi-command CLI (`train`,
`optimize`, `infer`, `db`, …), and `@hydra.main` wants to own the process
entry point, argument parsing and working directory. The worst failure mode
was a config typo discovered after a SLURM job had waited hours for a GPU.

## Decision

- Config groups live in `configs/hydra/{model,training,losses,cropping,data,optimization,experiment}`.
  `+experiment=<preset>` bundles a full composition, and a bare first argument
  is shorthand for it (`spectro train exp1`).
- Typer owns the CLI. Each config-driven command calls Hydra's `compose()`
  API, not `@hydra.main`.
- The composed config is validated against the Pydantic `ExperimentConfig`
  (`config/experiment.py`, the single source of truth) before any compute or
  any artifact. Unknown keys are errors (`extra="forbid"`).
- `data=auto` resolves machine-specific paths at compose time (`auto_data`
  resolver), so one preset runs on every machine.
- `spectro manual` and the Hydra structured-config backbone are generated from
  the same schema.

## Consequences

- A typo fails in about a second on the login node, not mid-job.
  `spectro validate` and `--dry-run` show the resolved config without running
  anything.
- The configuration reference cannot drift from the code: it is generated.
- Cost: the `data` node is an untyped YAML dict in Hydra, so a nested leaf must
  exist in `configs/hydra/data/*.yaml` to be overridable without `+`. Presets
  are plain files that can go stale. [Preset catalog](../reference/presets.md)
  records what each is for, and a test keeps it complete.

## Evidence

- `src/spectro_nn/cli/app.py` (compose + validate), `config/hydra_schema.py`,
  `config/manual.py`, `config/data_locations.py`.
- [Hydra guide](../hydra.md), [Config schema decisions](config-schema.md).
