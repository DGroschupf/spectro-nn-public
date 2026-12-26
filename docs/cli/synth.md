# `spectro synth`

Generate a synthetic PVC training corpus analytically — no SIMIND, no cluster,
seconds per case.

Layers: `cli/app.py::synth` → `application/synth.generate_corpus` (phantom →
forward model → archive) → `core/phantoms.py` (digital phantoms),
`core/pvc_forward.py` (`ForwardSpec`: Gaussian PSF, optional Poisson noise,
optional Richardson–Lucy recovery) and `io/synthetic_dataset.py` (NPZ layout +
`dataset_manifest.json`).

The workflow around it — pretraining, the normalisation caveat, fine-tuning with
`training.init_from_checkpoint` — is in
[../synthetic_pretraining.md](../synthetic_pretraining.md).

---

## Synopsis

```
spectro synth OUT [OPTIONS]
```

Writes `OUT/<name>/{train,val,test}/*.npz` in the format the real corpus uses
(same keys, dtypes and 4 mm grid), so it trains with
`data.training_data_root=OUT data.training_data=<name>` and nothing else.

---

## Options

| Option | Default | Description |
|---|---|---|
| `OUT` | *required* | Dataset root; the corpus goes to `OUT/<name>` |
| `--name TEXT` | `synthetic_pvc` | Dataset directory name under `OUT` |
| `--cases INT` | `64` | Number of phantoms (≥ 1), split into train/val/test |
| `--size INT` | `96` | Cubic grid edge in voxels (≥ 8) |
| `--voxel-mm FLOAT` | `4.0` | Isotropic spacing; 4.0 matches the real pipeline's grid |
| `--fwhm-mm FLOAT` | `10.0` | System resolution (the real system is 8–12 mm FWHM) |
| `--counts-per-ml FLOAT` | — | Poisson noise level. Omit for a **noise-free**, exactly invertible corpus |
| `--recovery-iterations INT` | `0` | Richardson–Lucy steps standing in for the reconstruction's resolution modelling; 0 = raw blur |
| `--seed INT` | `0` | Corpus seed |

The default is deliberately noise-free: only an exactly invertible operator has
a provably-correct solution to converge on, which the grokking probe needs. Add
`--counts-per-ml` once the question becomes "does it transfer".

Exit codes: **0** written · **2** invalid spec or write error.

---

## Examples

```bash
# Noise-free probe corpus
spectro synth /path/to/data --name synth_grok --cases 48

# More realistic: noise + partial resolution recovery
spectro synth /path/to/data --name synth_noisy --cases 128 \
  --counts-per-ml 50 --recovery-iterations 10

# Train on it (the command prints this line after writing)
spectro train +experiment=synth_grok_probe \
  data.training_data_root=/path/to/data data.training_data=synth_grok
```

---

## See Also

- [../synthetic_pretraining.md](../synthetic_pretraining.md) — pretrain → fine-tune, normalisation caveat
- [grok.md](grok.md) — diagnose the regime of the resulting run
- [../grok.md](../grok.md) — the grokking loop end to end
