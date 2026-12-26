# `spectro ui`

Launch the Streamlit hub (the `spectro_ui` package, `src/spectro_ui/app.py`).

---

## Synopsis

```
spectro ui [OPTIONS]
```

---

## Options

| Option | Default | Description |
|---|---|---|
| `--host TEXT` | `localhost` | Bind host |
| `--port INT` | `8501` | Bind port |

---

## Examples

```bash
# Default — localhost:8501
spectro ui

# Expose to local network
spectro ui --host 0.0.0.0 --port 8502

# Or, from a source checkout, run the entrypoint directly (identical)
uv run streamlit run src/spectro_ui/app.py
```

---

## Pages

> Updated (2026-09-17): the hub is grouped navigation (`st.navigation` in
> `src/spectro_ui/app.py`); the old Runs / Compute pages are gone. Full page map and
> flows: [../frontend.md](../frontend.md).

| Section | Pages |
|---|---|
| Browse | **Catalog** |
| Run | **Train**, **Inference** (incl. Salience tab), **Patient dosimetry**, **Evaluate**, **Jobs (cluster)** |
| Analyze | **Compare**, **Grokking**, **Dosimetry results**, **Object analyzer**, **Salience**, **Inspect**, **Search** |
| Manage | **Import**, **Manage**, **Sync**, **Downloads** |
| Help | **Config builder**, **Manual** |

The sidebar picks **This workstation** and a **Remote peer**; every host and path
the pages use derives from the workstation registry (`~/.spectro/workstations.yaml`).

---

## Requirements

`streamlit` must be installed — it is in the `ui` extra, which the default
`uv sync` pulls in through the `dev` group and the cluster container
(`uv export --no-dev`) deliberately leaves out. From a package install:
`pip install 'spectro-nn[ui]'`. Without it, `spectro ui` exits 2 and says so.

The hub ships inside the package and its Streamlit settings (theme, static
serving for the NiiVue viewer) sit next to `app.py` in `.streamlit/`, so it
behaves the same whatever directory it is launched from. The viewer caches
the volumes it shows in the package's `static/` directory, which therefore
has to be writable (it is in any virtualenv).

---

## See Also

- [docs/frontend.md](../frontend.md) — page map, dosimetry and cluster job flows
- [docs/cli/manual.md](manual.md) — config reference in the terminal
