# Working with this project (mllab)

## Start

1. Open the project folder in VS Code.
2. Select the kernel `.pixi/envs/default/python.exe` (Windows) or `.pixi/envs/default/bin/python` (Linux).
3. First cell: `import mllab; mllab.check()`. GPU, telemetry and encoding should be `[SUCCESS]`.

## Folders

```
data/raw/          original data, tracked in git through Git LFS
data/processed/    derived data (Parquet), NOT in git, recreated by running the notebook
mlflow.db          MLflow run database (local, not in git)
mlartifacts/       MLflow artifacts: checkpoints, ONNX models (local, not in git)
```

Running the notebook from the top recreates everything in `data/processed/`. That is intended:
it also shows when the original data changed.

## Commands

| Command | Purpose |
|---|---|
| `pixi add <package>` | Add a package to this project (recorded in pixi.toml) |
| `pixi run mlflow-ui` | MLflow UI at http://127.0.0.1:5000 (local only) |
| `pixi run check` | Same report as `mllab.check()` |
| `pixi exec copier update --trust`, then `pixi install` | Update to the newest template (commit everything first), then install the updated environment |
Never install packages with pip inside the environment; they would bypass pixi.lock.

## Before committing

- Kernel -> Restart, then Run All. A notebook that only works because of earlier cell state
  (e.g. an import that was later deleted) breaks for everyone else.
- Files over 100 MB cannot go to GitHub without LFS; everything in `data/raw/` uses LFS already.

## Environment settings (pixi activation env)

| Variable | Why |
|---|---|
| `MLFLOW_DISABLE_TELEMETRY=true`, `DO_NOT_TRACK=true` | No usage data leaves the machine |
| `PYTHONUTF8=1` | Same text encoding on Windows and Linux |
| `PYTHONHASHSEED=0` | Same set/dict order of strings in every run |
| `CUBLAS_WORKSPACE_CONFIG=:4096:8` | Needed for deterministic GPU runs |

VS Code kernels get these variables too.

## Typical notebook flow

```python
# cell 1: imports
import mlflow, polars as pl, torch
from torch import nn
from tqdm.auto import tqdm
import mllab

# cell 2: settings (everything adjustable in one place)
CONFIG = {"seed": 42, "epochs": 50, "batch_size": 8192, "lr": 1e-3, "patience": 5}

# data
rng = mllab.seed_globals(CONFIG["seed"])
path = mllab.to_parquet("data/raw/dataset.csv", null_values="?")
mllab.overview(path)
df = pl.read_parquet(path)
X, y = mllab.to_tensor(df.select(FEATURES)), mllab.to_tensor(df[TARGET])
X, y = mllab.place(X, y)

# training
mllab.setup_mlflow("my-experiment")
with mlflow.start_run(run_name="mlp"):
    mlflow.log_params(CONFIG)
    with mllab.timer("train"):
        ...   # loop below
    mllab.log_checkpoint(model.state_dict(), metadata={"epoch": best_epoch})
mllab.cleanup()
```

Training loop with a progress bar pinned at the top of the cell output:

```python
epochs = tqdm(range(CONFIG["epochs"]), unit="epoch",
              bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, ETA {eta:%H:%M}] {postfix}")
for epoch in epochs:
    loss_sum = torch.zeros((), device=X.device)
    for xb, yb in tqdm(mllab.batches(X, y, batch_size=CONFIG["batch_size"], shuffle=True), leave=False):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        loss_sum += loss.detach() * len(xb)      # stays on the GPU, no waiting
    epochs.set_postfix(loss=(loss_sum / len(X)).item(), refresh=False)   # one wait per epoch
    if stop_early:
        epochs.total = epochs.n                   # keeps the bar green instead of red
        break
epochs.close()
```

## Function reference

`to_parquet(src, dst=None, **options)`
- Formats: csv, tsv, txt, json (array or JSON lines), jsonl/ndjson, feather/arrow/ipc, avro,
  parquet, xlsx/xlsm/xlsb/xls/ods, npy, npz, mat, h5/hdf5; text formats also as .gz/.zst/.bz2/.xz.
- Default destination: `data/raw/<sub>/x.csv` -> `data/processed/<sub>/x.parquet`; files outside a
  `raw` folder get the Parquet file next to them. An existing file is overwritten.
- Column types come from the whole file: a late "?" gives a text column instead of an error,
  and `overview()` flags it.
- Table options go to Polars: `null_values="?"`, `separator=";"`, `decimal_comma=True`,
  `encoding="cp1250"` (decoded in memory), `sheet_name="..."`. Array files: `key="name"`,
  `columns=[...]`. HDF5 and MATLAB v7.3 files need `pixi add h5py`.

`overview(data, outlier_iqr=3.0, max_examples=3)`
- Input: Polars DataFrame/LazyFrame, pandas DataFrame or a .parquet path.
- Columns: `dtype`, `nulls`, `null_%`, `max_null_run` (longest run of consecutive missing values
  in row order; sort time series first), `unique`, `min`/`max`/`mean`, `outliers` (outside
  Q1 - k*IQR .. Q3 + k*IQR), `text_len` (min / mean / max characters), `examples`, `warnings`.
- Warnings: empty column, mostly missing, constant, ID-like, NaN values, numbers stored as text
  (with the offending values), decimal comma, dates stored as text, duplicate values in
  free-text columns. Duplicate rows are reported above the table.
- `.frame` is the Polars DataFrame behind the table.

`to_tensor(data, dtype=None)`: float32 by default, booleans become 0/1; raises on missing values
and text columns; warns on NaN.

`place(*tensors, vram_fraction=0.5)`: GPU only if all tensors together fit in that fraction of the
free VRAM; the rest is headroom for the model and temporary buffers. Returns the tensors in the
same order.

`batches(*tensors, batch_size, shuffle=False, drop_last=False, device=None, generator=None)`:
one indexing operation per batch; shuffle permutation built on the CPU; `device=` moves batches
(data in RAM, model on GPU); seeded by `seed_globals()` unless `generator` is given; `len()` known.

`timer(name, log_to_mlflow=True)`: waits for the GPU at start and end; prints time, peak VRAM and
process RAM; in an active MLflow run logs `time_<name>_s`, `peak_vram_<name>_gb`, `ram_<name>_gb`.
An interruption is printed as [WARNING] and the exception continues. A nested timer resets the
outer one's peak VRAM. Results: `.seconds`, `.peak_vram_gb`, `.ram_gb`.

`cleanup()`: flushes the notebook output cache (`Out`), clears the last error's traceback, runs
garbage collection, empties the CUDA cache. Objects still referenced are not freed; RAM given back
to the OS can lag behind.

`seed_globals(seed, deterministic=False)`: seeds random, NumPy's global generator and PyTorch
(CPU and all GPUs); returns a seeded `np.random.Generator`. `deterministic=True` turns on
deterministic algorithms (operations without one only warn) and disables cuDNN autotuning; it
needs `CUBLAS_WORKSPACE_CONFIG`, set by the template. Also pass the seed to every `random_state=`
/ `seed=` argument (scikit-learn, splits, Optuna samplers, Polars sampling).

`setup_mlflow(experiment, root=None)`: store in the current folder; refuses to run while MLflow
telemetry is on.

`log_checkpoint(state_dict, name="model", metadata=None)` / `load_checkpoint(run_id, name="model")`:
`checkpoints/<name>.safetensors` in the active run; several per run with different names;
metadata values are stored as strings.

`export_onnx(model, example, path, dynamic_batch=True)` / `verify_onnx(model, path, inputs, atol=1e-4)`:
`example` is one input tensor, batch first; exporter noise is hidden. `verify_onnx` compares with
ONNX Runtime on the CPU without moving the model and returns `max_abs_diff`, `ok` and timings.

`check()`: prints the report; in a notebook the returned dict is not shown again
(`verbose=False` returns a plain dict). Querying the VRAM starts CUDA.

## Measured lessons

Reference machine: ThinkPad P15 Gen 2, i7-11800H (8 cores / 16 threads), 32 GB DDR4-3200
single-channel, RTX A3000 Laptop 6 GB, Windows 10. Numbers are for this machine; `place()`
decides from the actual free VRAM at run time.

Data processing (60M rows, ~2 GB Parquet; group-by over 1M groups):

| | pandas | Polars |
|---|---|---|
| time | 33.5 s | 5.9 s |
| peak RAM | 6.0 GB | 2.3 GB |

Polars with 8 or 16 threads was equally fast for group-by (memory-bound), 16 threads helped
reading/decompression. DuckDB used ~0.33 GB RAM per thread for the same group-by.

Getting data to the model (small MLP, batch 8192, 60M rows):

| Method | ms/step | epoch |
|---|---|---|
| Row-by-row DataLoader over in-memory tensors | 350 | ~43 min |
| Batches by indexing from RAM | 6.3 | 46 s |
| Whole dataset in VRAM, batches by indexing | 1.8 | 13 s |

- Building the shuffle permutation on the GPU needed ~2 GB of temporary VRAM (peak 4.5 GB
  instead of 2.3 GB); `batches()` builds it on the CPU.
- Waiting for the GPU after every step (`.item()` per step, per-step callbacks) removes the
  CPU/GPU overlap; sum the loss on the GPU and read it once per epoch.
- Keras 3 with the PyTorch backend: 6.5 ms/step vs 1.8 ms for plain PyTorch (3.7x slower)
  on the same model and data.
- `fused=True` in AdamW: epoch 11.2 s instead of ~13 s.
- ONNX Runtime and PyTorch on CPU were equally fast for a small MLP; ONNX is for portability.

Windows specifics:

- A memory-mapped file cannot be deleted; `load_checkpoint()` reads Safetensors fully instead
  of mapping them.
- Without UTF-8 mode, output redirected to a file uses cp1252, which has no c-caron, c-acute,
  d-stroke or check-mark symbols; printing them crashes. Hence ASCII messages and `PYTHONUTF8=1`.
- MLflow prints "job backend does not support Windows" at UI start; harmless.
- conda-forge PyTorch builds for Windows lag behind Linux; versions are pinned to what both have.

## Conventions

The same rules agents follow are in [AGENTS.md](AGENTS.md).

## Deleting a project (Windows)

Environment files are hard links shared by all Pixi projects on the disk. Windows cannot delete a
running program or loaded library under any of its names, so close every VS Code window and
kernel that uses a Pixi environment (also of other projects) before deleting a project folder.

this is a line for testing the copier update command