# `spectro db`

Interact with the `spectro_db` SQLite catalog. The database tracks models, inferences, evaluations, datasets, salience maps, and hyperparameter searches.

The catalog commands live in the standalone `spectro_db` package and are mounted under `spectro db`.

---

## Synopsis

```
spectro db [COMMAND] [OPTIONS]
```

## Commands

- `list-models`: List registered models.
- `show-model`: Show one model with its inferences, evaluations, and salience maps.
- `register-model`: Manually register a model (e.g., a legacy checkpoint).
- `alias`: Assign or change a model's alias.
- `tag-model`: Add or remove tags on a model.
- `delete-model`: Soft-delete a model and cascade-tombstone its inferences + evaluations.
- `purge-trial-models`: Remove model rows left behind by hyperparameter-search trials.
- `list-inferences`: List inference runs.
- `delete-inference`: Soft-delete an inference and its evaluations.
- `list-evaluations`: List evaluations.
- `list-salience`: List registered salience maps.
- `delete-salience`: Soft-delete a salience map record.
- `register-npz`: Register an NPZ file under an alias.
- `list-npz`: List registered NPZ datasets.
- `list-hp-searches`: List hyperparameter searches.
- `show-hp-search`: Show a hyperparameter search in full.
- `jobs`: List submitted jobs.
- `show-job`: Show one job in full.
- `status`: Summarise catalog contents on this workstation.
- `sync`: Merge a remote catalog into the local one (last-write-wins, atomic).
- `migrate-from-runs`: Scan a tree for legacy run dirs and register each as a model.

Run `spectro db <command> --help` for specific options for each command.
