# Decision records

> **Status:** Current · **Audience:** anyone about to change something
> structural and wondering why it is the way it is.

Each record captures one decision that shapes the codebase: the forces behind
it, what was chosen, and what that costs. A record is not rewritten when the
decision changes. It is marked *Superseded by …*, and a new record explains the
change. The code locations and commits cited are where to verify each claim.

| # | Decision | Status |
|---|---|---|
| [0001](0001-hexagonal-architecture.md) | Hexagonal layering, enforced by a test | Accepted |
| [0002](0002-sqlite-catalog.md) | A custom, torch-free SQLite catalog instead of MLflow | Accepted |
| [0003](0003-hydra-compose-under-typer.md) | Hydra's compose API under a Typer CLI, validated before compute | Accepted |
| [0004](0004-one-objective.md) | One objective for pruning, checkpoint selection and the trial score | Accepted |
| [0005](0005-journal-storage.md) | Optuna JournalStorage for distributed searches | Accepted |
| [0006](0006-generated-slurm-scripts.md) | SLURM scripts generated from a hardware matrix | Accepted |
| [0007](0007-volume-roles.md) | Volumes addressed by role through a versioned dataset schema | Accepted |
| [0008](0008-documentation-toolchain.md) | Markdown in the repo, Sphinx + MyST + autoapi for the site | Accepted |
| [0009](0009-installable-package.md) | Configs and UI ship in the wheel; one `SPECTRO_HOME` workspace off-site | Accepted |
| [Config schema](config-schema.md) | Why individual config defaults and fields are what they are | Living record |

## Template

```markdown
# NNNN — Title in the imperative

> **Status:** Proposed | Accepted | Superseded by [NNNN](NNNN-….md) · **Date:** YYYY-MM-DD

## Context
The forces at play: what hurt, what was measured, what constrained the choice.

## Decision
What was chosen, stated so a reviewer can check code against it.

## Consequences
What becomes easier, what becomes harder, and what now has to be maintained.

## Evidence
Commits, files and tests that implement or enforce the decision.
```

```{toctree}
:hidden:
:glob:

0*
config-schema
```
