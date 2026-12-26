# Streamlit frontend — page map

> **Status:** Current · **Audience:** users of `spectro ui`, and anyone
> changing `src/spectro_ui/`.

Launch with `spectro ui` (or `uv run streamlit run src/spectro_ui/app.py` from a checkout). One vocabulary
everywhere: the **spectro_db catalog** (models / inferences / evaluations /
salience maps / datasets / HP searches / jobs).

## Sidebar = the single config surface

Pick **This workstation** and a **Remote peer**. The workstation is
auto-detected (`catalog_service.auto_pick`) from, in order: `SPECTRO_WORKSTATION`,
which machine's dataset paths exist, the hostname, and finally the deepest local
base dir — the caption under the picker names the signal used, and the weaker
ones suggest pinning `SPECTRO_WORKSTATION`. Every host and path the pages use — catalog
DB, outputs base, ssh host, inference host — derives from the workstation
registry (`~/.spectro/workstations.yaml`, see `spectro_db.io.paths`). The
Advanced expander still allows temporary free-text overrides; picker changes
re-derive them.

**"This workstation" must be the machine the app runs on.** Catalog reads are
always local files — nothing is read over ssh. Picking a workstation whose
base dir is not present locally shows an error instead of loading pages; to
see a peer's models, pull them on the **Sync** page (rsync + merge), then
browse them in your own catalog. *Both ways* also pushes your records to the
peer.

## Navigation

| Section | Page | File (`src/spectro_ui/pages/`) | What it does |
|---|---|---|---|
| Browse  | **Catalog** | `catalog.py` | Read-only tables + detail. Selecting model rows pre-fills Compare / Inspect / Evaluate. HP-searches tab shows best params, trial ranking and an optimization-history chart. |
| Run     | **Train** | `train.py` | Compose an experiment preset, review the resolved config, launch `spectro train` / `spectro optimize` detached. Below it: one table of the local runs (running first) with a detail panel — loss chart or HPO dashboard, Stop/Resume, and a log that follows itself while the run lives. |
| Run     | **Inference** | `inference.py` | `spectro infer` for a catalog model and an NPZ (alias or path), plus the Salience tab (gradient attribution + NiiVue overlay). Both register what they produce in the catalog. |
| Run     | **Patient dosimetry** | `dose_run.py` | The only place a dosimetry is computed: stage timepoints → run inference + `spectro dosimetry` per patient in a cancellable background batch → results land in `<root>/<patient>/runs/<run id>/` and are bookmarked for the Dosimetry results page. |
| Run     | **Evaluate** | `evaluate.py` | Score a model on a test-set folder (inference + metrics in one go), or run metric-only `eval-preds` on prediction NPZs. Both record an evaluation linked to a model. Each run is a detached worker (`services/eval_jobs.py`, a `jobs` row of kind `eval (local)`): it survives leaving the page, several run side by side (one per output dir), and the list below the tabs shows state, outcome, Stop and a log that follows itself. |
| Run     | **Jobs (cluster)** | `jobs.py` | Submit sbatch jobs (train / search / finalize / eval), monitor squeue/sacct, tail logs, cancel; remote-inference round-trip (push NPZ → `run_infer.sh` → fetch predictions). Every submission is recorded in the catalog's `jobs` table with its override list + validated config snapshot (`spectro db jobs`). |
| Analyze | **Compare** | `compare.py` | Cross-run metrics from catalog runs, catalog evaluations and ad-hoc `metrics.json` paths (evaluator and `eval-preds` layouts). Tabs: Overview, Ranking (search objective beside the thesis score, with and without the peri-lesion ring term — see [evaluation metrics](evaluation_metrics.md#thesis-score-compare-page)), Distributions, Improvement, Lesion size, Metric guide (formula/direction cards, incl. Pearson, CCC, Wasserstein), Configs, Training curves. |
| Analyze | **Grokking** | `grokking.py` | Weight-norm regime read-out (`core.grokking.analyse`, same as `spectro grok`). Tails `checkpoints/grokking_trace.jsonl` off disk, so it answers for a run that is still training — the catalog only receives per-epoch metrics at `end_run`. |
| Analyze | **Dosimetry results** | `dosimetry.py` | Read-only: pick a result (bookmarked or discovered under the staging root), choose the integration method (fitted / hybrid), Inspect it (Overview, Curves, Radial profile, Fit quality, Regions, Absorbed dose — only when the run used `--dose` — Viewer, Data, Method) or Compare several. Never launches a run. |
| Analyze | **Object analyzer** | `object_analyzer.py` | Per-ROI deep-dive into a dosimetry result: shape complexity plus input / prediction / true activity, cumulated activity and dose for one kidney or lesion. |
| Analyze | **Inspect** | `inspect.py` | 3D slice viewer: single volume, A-vs-B, or patient sweep. |
| Analyze | **Search** | `search_analysis.py` | Optuna study dashboard (`components/hpo_dashboard.py`) for a registered search job — journal read locally or over ssh for a peer's job — or for a `study.journal` / run dir given by path. |
| Analyze | **Salience** | `salience.py` | Browse the `salience_maps` rows written by `spectro salience` (run with a catalog model alias): overlay montage + NiiVue 3D view of the map on the anatomy. Maps produced from a checkpoint path — or copied in from another machine — can be adopted into the catalog from a directory scan at the bottom of the page. |
| Manage  | **Import** | `import_.py` | The only place data enters the catalog: "Add from run dir" (model + evaluation + inferences + HP search in one pass, with dry-run preview), manual per-object forms, NPZ batch discovery, edit/delete. |
| Manage  | **Manage** | `manage.py` | Bulk delete: multi-select rows or wipe a table. Soft tombstones that propagate on the next Sync; no undo. |
| Manage  | **Sync** | `sync.py` | Pick peer + direction. **Pull & merge** (rsyncs first when the peer DB is not a local file) or **Sync both ways**: pull, then push a snapshot and merge it on the peer via its `spectro_cmd`. Dry-run + explicit host/path/command under Advanced. |
| Manage  | **Downloads** | `downloads.py` | Pull run artifacts from the remote outputs base; **Upload** pushes a local run folder back (additive, `--update`: never overwrites newer remote files). |
| Help    | **Config builder / Manual** | `config_builder.py, manual.py` | Compose configs interactively; auto-generated config reference. |

**Run makes something; Analyze reads something.** Nothing under Analyze starts
a job, and every launcher lives on exactly one page — the split that keeps the
dosimetry options from drifting between two forms.

## Dosimetry flow

1. **Run → Patient dosimetry**: pick patients (from catalog patient/timepoint
   provenance) or hand-pick datasets, stage them as symlinks under
   `<root>/<patient>/input`, then run the batch. One run id per click, so a
   re-run with another model sits beside the earlier result instead of
   overwriting it. The batch runs on a background thread: the progress bar,
   the filtered live log and **Stop** stay responsive throughout.
2. Each finished patient is written to `<root>/<patient>/runs/<run id>/
   dosimetry.json` (with a `models.json` manifest folded in, so the result
   knows which model produced which timepoint) and bookmarked.
3. **Analyze → Dosimetry results**: the picker lists bookmarks *and* results
   discovered under the staging root, newest first, labelled
   `patient · models · when`. Bookmarks are keyed by path
   (`src/spectro_ui/services/dose_store.py`) — re-saving a result renames it instead
   of evicting another, and a result whose file has gone is flagged rather
   than silently dropped.

## Logs

Every "read a job's output" surface is `components/log_view.py`'s panel: a
filter box (`error`, `-debug`, terms ANDed), a tail size, an order toggle, a
download button, and — while the job is alive — a **Follow** toggle that
repaints the box on a timer inside its own fragment. Tails are read from the
end of the file, so following a multi-GB training log costs the same as a
fresh one.

## Cluster job flow

1. **Submit** (Jobs page): kind → sbatch template (`run_job.sh`,
   `run_search.sh`, `run_finalize.sh`, `run_eval.sh`, `run_infer.sh`),
   experiment preset, extra overrides. *Validate* runs `spectro validate`
   locally; *Submit* ssh-es `sbatch` on the cluster login node and writes a
   `jobs` row (SLURM id ↔ preset ↔ overrides ↔ config snapshot).
   The cluster runs its **own checkout** — commit + pull before submitting
   config changes; the current cluster git rev is shown on the page.
2. **Monitor**: auto-refreshing `squeue`, sacct state refresh for recorded
   jobs, per-job detail (stored config, log tail, cancel).
3. Training/search jobs register their models/searches in the **cluster**
   catalog; run **Sync** afterwards to pull the records here.

## Remote inference round-trip

Jobs → Remote inference: pick a catalog model, point at (or upload) an NPZ →
it is rsynced to `cluster:<base>/inference_in/<name>/`, `run_infer.sh` runs
`spectro infer` (auto-registers the prediction in the cluster catalog), and
**Fetch results** rsyncs `outputs/inference_out/<name>` back next to your
local outputs. A final Sync pulls the inference record.
