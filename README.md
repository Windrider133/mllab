# mllab

A small personal toolkit and project template for local machine learning projects.

- The **template** creates a project with a complete, pinned environment (Pixi, PyTorch with CUDA,
  Polars, MLflow, Safetensors, ONNX, tqdm) for Windows and Linux, with telemetry disabled.
- The **package** adds only the glue every project needs: environment checks, data conversion and
  inspection, getting data to the GPU, timing/memory/seeds, run tracking and ONNX export.
  It does not wrap existing libraries; use them directly (the rule is in AGENTS.md).

V1 covers numerical/tabular ML. Planned: V2 (NLP), V3 (images).

## Requirements

- [Pixi](https://pixi.sh)
- git and git-lfs
- NVIDIA driver with CUDA 12 or newer (optional; everything also runs on CPU)

## New project

```
pixi exec copier copy --trust gh:Windrider133/mllab <project-folder>
```

This creates the folder structure and environment, runs `pixi install` and `git init`
(the first commit is yours). Then open the folder in VS Code, select the kernel
`.pixi/envs/default/python.exe` (Windows) or `.pixi/envs/default/bin/python` (Linux)
and start the notebook with `import mllab; mllab.check()`.

Existing project: run the same command with the project folder as target and keep your files
when asked.

## Updating a project

From the project folder, with everything committed:

```
pixi exec copier update --trust
pixi install
```

Copier applies the changes of the newest template version (environment, docs, settings) and
marks conflicts in the files; `pixi install` installs the updated environment and mllab version.
Notebooks and data are never changed: review `git diff`, run the notebook (Restart + Run All),
then commit. New conventions of a version are applied to notebooks by hand or by an agent.

## Package API

| Function | Purpose |
|---|---|
| `check()` | Environment report: OS, GPU/CUDA, package versions, telemetry, encoding |
| `to_parquet(src, dst=None, **options)` | Convert CSV/TSV/JSON/NDJSON/Excel/Feather/Avro/npy/npz/mat/HDF5 to Parquet |
| `overview(data)` | One-table sanity check of a dataset (replaces head/info/describe) |
| `to_tensor(df)` | Polars -> float32 tensor; refuses missing values and text columns |
| `place(*tensors)` | GPU if the data fits in VRAM with headroom, else RAM |
| `batches(*tensors, batch_size=...)` | Mini-batches by indexing, with len() for tqdm |
| `output_line()` | `tqdm(file=...)` target: a notebook line updated in place, saved as it ended |
| `timer(name)` | Time + peak VRAM + RAM of a block, logged to MLflow |
| `cleanup()` | Free memory between runs/trials |
| `seed_globals(seed)` | Seed random/NumPy/PyTorch, optional deterministic mode |
| `setup_mlflow(experiment)` | Local MLflow store inside the project |
| `log_checkpoint()` / `load_checkpoint()` | Safetensors weights in an MLflow run |
| `export_onnx()` / `verify_onnx()` | ONNX export and comparison with PyTorch; one or several inputs |
| `log.info/success/warning/fail` | Uniform ASCII status lines |

Details, conventions and measured lessons: [template/README_MLLAB.md](template/README_MLLAB.md).

## Developing the library

```
pixi install
pixi run test     # pytest; GPU tests are skipped without CUDA
pixi run check
```

Versions are git tags vX.Y.Z; one tag versions both the package and the template.
Release: set the same number as `version` in pyproject.toml, commit, `git tag vX.Y.Z`, then `git push origin main --tags`.
Projects pin the exact commit of the template version they were created or last updated with,
so a project keeps working until it is updated on purpose.

Pins live in two places that must stay identical: `pyproject.toml` (library environment) and
`template/pixi.toml.jinja` (projects); `tests/test_template.py` checks this.

Testing the template locally, before publishing (from `C:\dev`):

```
pixi exec copier copy --trust --data mllab_path=C:/dev/mllab C:\dev\mllab C:\dev\mllab-test
```

`mllab_path` installs the package from the local repository (editable) instead of GitHub. It is
given once, at `copier copy`, and stored in `.copier-answers.yml`, so `copier update` keeps it.
The library repository must be its own git repository with its root in the mllab folder, not a
subfolder of another repository; otherwise Copier silently treats it as a plain folder and the
project cannot be updated. Copier uses the newest git tag, so commit and tag before testing.

## Environment notes

- Versions of all stack packages are pinned and identical on Windows and Linux, except CUDA:
  PyTorch 2.13.0 is built for CUDA 12.8 on Windows and 12.9 on Linux in conda-forge.
- The package declares no dependencies: the environment comes from the template. If Pixi cannot
  map conda packages to PyPI names, declared dependencies would be installed a second time from PyPI.
- Telemetry: `MLFLOW_DISABLE_TELEMETRY=true` and `DO_NOT_TRACK=true` are set in the project
  environment. MLflow accepts `DO_NOT_TRACK` only as `true`, not `1`.
