# `spectro check-data`

Validate a dataset against its volume schema — the same check `spectro train`
runs before it writes anything — without training. Never writes to disk.

```
spectro check-data [PRESET] [OVERRIDES]... [--path DIR] [--mode MODE]
                   [--max-patients N] [--split S]... [--strict] [--json]
```

```bash
spectro check-data exp1                       # the composed config's splits
spectro check-data --path /data/ds --mode full   # any directory, every patient
spectro check-data exp1 --split train --json  # machine-readable
```

## What is checked

The check is layered so the cheap tiers run on **every** patient and only the
expensive one is sampled (`adapters/dataset_inspector.NpzDatasetInspector`
feeding the pure rules in `core/dataset_checks`):

| Tier | Scope | Rule (issue code) |
|---|---|---|
| layout | split | directory exists and is one of the three layouts (`missing_split_dir`, `layout`, `empty_split`); patient directories the data adapter would silently drop (`incomplete_patient`) |
| `keys` | every patient | every disk key in `data.volumes` is present — zip central directory only, nothing decompressed (`missing_key`, `unreadable`) |
| `schema` (default) | every patient | volumes agree in shape — `.npy` headers only (`shape_mismatch`) |
| `schema` | `--max-patients` sampled evenly over the split | content: `wrong_ndim`, `nan`, `inf`, `all_zero` (categorical roles exempt), `missing_kidney_labels` (`cropping.kidney_labels`), `empty_body_mask`, `value_range_gap` (opt-in, WARNING) |
| `full` | every patient | the `schema` content rules on all patients |

The report leads with the resolved **role → disk key** table, so the first
thing shown is what the run *thinks* it is loading:

```text
Dataset check (mode=schema, schema=805a73214e0a37)
  role -> disk key
    input        recon_act_conc, rho_map
    target       smi_map
    seg          segmentation
    body_mask    segmentation_body
    lesion_map   lesion_maps
  train: 40 patients, 8 content-checked, 1 errors, 0 warnings
    missing_key (1)
      [ERROR] train/patient_017: missing key 'smi_map' (available: [...])
  Fix the dataset or data.volumes; bypass with data.check.mode=keys / off.
```

## Options

| Option | Default | Meaning |
|---|---|---|
| `PRESET` / `OVERRIDES` | — | Composed like `train`; the split paths come from `data.train_path` / `val_path` / `eval_path`, the schema from `data.volumes`, the policy from `data.check` + `cropping.kidney_labels` |
| `--path DIR` | — | Check `DIR` instead of the config's split paths. A root with `train/` `val/` `test/` checks all three; a bare split directory checks that one. The schema and policy still come from the composed config (`data=auto` when no preset/overrides are given) |
| `--mode` | `schema` | `keys` / `schema` / `full` (see above) |
| `--max-patients` | `8` | Patients per split content-checked in `schema` mode |
| `--split` | config `data.check.splits` (`train`, `val`) or all found under `--path` | Restrict to a split; repeatable (`train` / `val` / `eval`) |
| `--strict` | off | Warnings fail too |
| `--json` | off | Print `DatasetCheckReport.to_dict()` |

Exit codes: **0** clean · **1** issues (warnings too under `--strict`) · **2**
the config did not compose / `--path` missing.

## In training

`spectro train` runs the same check as the **first statement** of
`Trainer.run` (`application/data_precheck.run_dataset_precheck`), before the
overwrite guard, the tracking run and any artifact write, and raises
`DatasetCheckError` on any ERROR. Configure it under `data.check`:

```bash
spectro train exp1 data.check.mode=full            # every patient
spectro train exp1 data.check.max_patients=32
spectro train exp1 data.check.mode=off             # bypass
spectro train exp1 data.check.fail_on_warning=true
```

The report is persisted as `checkpoints/data_check.json` next to
`config.json`. A search (`spectro optimize`) reuses one `Trainer`, so the
check runs once per dataset/schema, not once per trial. The test split
(`eval`) is added to `data.check.splits` automatically when the run is going to
score it (`evaluation.final_test_after_training`).

Two related guards run in the trainer rather than in this check:

- **Split overlap.** When the trainer writes `checkpoints/dataset_names.json` it
  logs, at ERROR, any patient found in more than one split
  (`Trainer._report_split_overlap`; a timepoint suffix such as `_t48h` is
  stripped first, so two scans of one patient count as one). Not fatal by
  default; set `data.check.require_disjoint_splits=true` once you have confirmed
  the split directories do not merely restart their numbering.
- **Non-finite screen.** The normalization-stats percentile pass reads every
  training voxel anyway; it counts non-finite voxels per patient and fails the
  run naming the offenders — covering the patients the `--max-patients` sample
  skipped.
