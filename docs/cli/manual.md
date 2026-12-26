# `spectro manual`

Print the full, auto-generated configuration reference.

The manual is generated directly from the Pydantic `ExperimentConfig` schema, so
it always reflects the current code and cannot drift. Every field, type, default,
constraint, and enum choice is listed.

---

## Synopsis

```
spectro manual [OPTIONS]
```

---

## Options

| Option | Default | Description |
|---|---|---|
| `--output PATH` | — | Write the manual to a Markdown file instead of stdout |

---

## Examples

```bash
# Print to terminal
spectro manual

# Page through it
spectro manual | less

# Save to a Markdown file
spectro manual --output docs/config-reference.md

# Search for a specific field
spectro manual | grep -A3 renormalize
```

---

## What It Contains

- Every config class (`DataConfig`, `TrainingConfig`, `EvaluationConfig`, etc.)
- All fields with their types, defaults, and validation constraints
- Enum choices (e.g., `LRScheduler`, `ModelName`, `NormalizationMethod`)
- Nested sub-config structures

---

## When to Use

- Checking exact field names before writing overrides
- Exploring what options exist for a group
- Verifying constraint bounds (e.g., `inference_overlap` must be in [0, 1))

The manual is more up-to-date than any static doc because it is generated at
runtime from the live schema.

---

## See Also

- [docs/hydra.md](../hydra.md) — how to apply overrides
- The Streamlit **Manual** page (`spectro ui`) renders the same output interactively
