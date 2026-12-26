# Building the Singularity Container on the Cluster

> **Status:** Current · **Audience:** whoever rebuilds the cluster image.

> Updated (2026-09-17): names the real definition file and image
> (`spectro-nn-container.def` → `spectro-nn-container.sif`), the NGC base image,
> the dependency export, and the OpenCV/NumPy post-build check.

Every SLURM script runs the `spectro` CLI inside this image (`slurm/lib.sh`,
`spectro_exec`). The definition file lives at the repository root.

## What the image contains

`spectro-nn-container.def`:

| Section | Content |
|---|---|
| `From:` | `nvcr.io/nvidia/pytorch:25.04-py3` (NGC PyTorch, CUDA + NCCL) |
| `%files` | `pyproject.toml`, `uv.lock`, `README.md`, `hatch_build.py` → `/app` (the last because the `-e .` line of the export builds the project, and `pyproject.toml` names that build hook) |
| `%post` | `libgl1 libglib2.0-0`; installs `uv`; `uv export --frozen --no-dev \| uv pip install --system -r /dev/stdin`; force-reinstalls `opencv-python-headless>=4.10` |

`uv export --no-dev` excludes the `dev` group and with it the `ui` / `viewer`
extras (Streamlit, napari): the cluster only trains and evaluates. Do not add a
package to `[project.dependencies]` unless a training job imports it. The
repository source itself is not baked in — the job scripts bind-mount the
checkout.

---

## Prerequisites

- `pyproject.toml`, `uv.lock` and `spectro-nn-container.def` of the commit you
  want are on the cluster (the cluster checkout is enough: `git pull` there)
- `singularity` is available on the compute nodes

---

## Step 1: Log into the cluster and go to the checkout

```bash
ssh user@cluster-login
cd /scratch/user/spectro-nn
git pull
```

---

## Step 2: Build on a compute node

```bash
srun --mem=32G --account=my-account --partition=jobs-cpu --cpus-per-task=8 \
  bash -c '
    mkdir -p /tmp/singularity-cache-user /tmp/singularity-tmp-user &&
    export SINGULARITY_CACHEDIR=/tmp/singularity-cache-user &&
    export SINGULARITY_TMPDIR=/tmp/singularity-tmp-user &&
    singularity build --fakeroot /tmp/spectro-nn-container.sif spectro-nn-container.def &&
    cp /tmp/spectro-nn-container.sif /scratch/user/spectro-nn/spectro-nn-container.sif
  '
```

The NGC base image is large; the first build takes a while.

---

## Step 3: Verify the image

The NGC base ships an OpenCV built against NumPy 1.x while the locked
dependencies install NumPy 2, which is why `%post` force-reinstalls
`opencv-python-headless`. Both imports must be silent (no "compiled using NumPy
1.x" ABI traceback):

```bash
singularity exec spectro-nn-container.sif \
  python -c 'import numpy, cv2; print(numpy.__version__, cv2.__version__)'
singularity exec --nv spectro-nn-container.sif \
  python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
singularity exec spectro-nn-container.sif \
  bash -c 'cd /scratch/user/spectro-nn && PYTHONPATH=src python -m spectro_nn.main --help'
```

If an image cannot be rebuilt, the equivalent in-place fix inside a running
container is `pip install --force-reinstall "opencv-python-headless>=4.10"`
(pinning `numpy<2` instead would conflict with `pyproject.toml`'s `numpy>=2,<3`).

---

## When to rebuild

- `uv.lock` or `[project.dependencies]` changed.
- The definition file changed.

Code-only changes need no rebuild — the checkout is mounted at run time.

---

## Notes

- **uv does not need to be installed on the cluster** — the build installs it
  inside the image.
- **Build with `srun`** — building on the login node does not work.
- **`/tmp` is used** for the Singularity cache and tmp dirs because `/data2` is
  not usable for fakeroot builds from compute nodes.
- If the build is killed for memory, raise `--mem` (the NGC layers are unpacked
  under `SINGULARITY_TMPDIR`).
