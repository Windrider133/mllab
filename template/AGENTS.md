# Instructions for coding agents

This is a local machine learning project built on the mllab template. Follow these rules when
reading or changing it. Explain proposed changes to the user; do not change behavior silently.

## Environment

- The environment is managed by Pixi (`pixi.toml`, `pixi.lock`). Add packages with
  `pixi add <name>`; never use pip, never edit `.pixi/`.
- Code must run on Windows and Linux: use `pathlib`, no absolute paths, no shell-specific commands.
- Telemetry stays off. Never enable it. When adding a tool that collects usage data, set its
  opt-out variable in `[activation.env]` (e.g. Ray: `RAY_USAGE_STATS_ENABLED=0`).

## Notebook structure

- One cell with all imports at the top, then one cell with all settings in a `CONFIG` dict
  (seeds, epochs, batch size, learning rate, patience, paths, feature switches).
- New settings go into `CONFIG`, not inline in the cell that uses them.
- Log the settings of every run: `mlflow.log_params(CONFIG)`.

## Output

- Messages in English, ASCII only, no emojis. Use `mllab.log.info/success/warning/fail`
  for status lines ([INFO], [SUCCESS], [WARNING], [FAIL]).
- Do not change `verbose` arguments set by the user; propose it instead.
- Silence only noise the user cannot control with arguments: per-trial INFO logs
  (`optuna.logging.set_verbosity(optuna.logging.WARNING)`), worker process output
  (`ray.init(log_to_driver=False)`), library warnings that are not actionable.

## Data

- Original data lives in `data/raw/` (git, LFS). Convert with `mllab.to_parquet()`; output goes
  to `data/processed/` (not in git). Inspect with `mllab.overview()`.
- Polars is the data library. Use pandas only where a library requires it, converting at the edge.
- Compute expensive steps once per run and reuse the result (in memory or `data/processed/`).

## Training (plain PyTorch)

- `mllab.to_tensor()` for features/targets, `mllab.place()` to decide GPU or RAM,
  `mllab.batches()` for mini-batches.
- Never use a row-by-row `Dataset`/`DataLoader` over tensors already in memory.
- Never read GPU values every step (`.item()`, `float(loss)`); accumulate on the GPU, read once per epoch.
- Optimizers, schedulers, early stopping and models are chosen per project; no Keras.
- `mllab.seed_globals(CONFIG["seed"])` before any GPU work; also pass the seed to every
  `random_state=` / `seed=` argument (scikit-learn, splits, Optuna samplers, Polars sampling).

## Progress, time and memory

- Progress bars: `tqdm.auto`. If a tool has its own progress display (e.g. Optuna's
  `show_progress_bar=True`), enable that instead of adding a second bar.
- Training bar: one outer bar over epochs, created before any output so it stays at the top,
  metrics in `set_postfix(..., refresh=False)`, ETA as clock time in `bar_format`; inner batch
  bar with `leave=False`; on early stopping set `bar.total = bar.n` before closing.
- Wrap every training run or trial in `mllab.timer("<name>")` so all models are timed the same way.
- Call `mllab.cleanup()` between runs/trials. Common leaks: models/tensors kept in lists, dicts or
  attributes; losses summed without `.detach()`; a cell ending with a large object (kept in `Out`);
  a failed cell (its traceback keeps locals alive); figures not closed in loops.

## Tracking and models

- `mllab.setup_mlflow("<experiment>")` once; one MLflow run per model. Hyperparameter studies:
  one parent run with nested runs (`mlflow.start_run(nested=True)`) per trial.
- Save weights with `mllab.log_checkpoint()` (Safetensors), never pickle-based files.
- Plots and ONNX export only for the final model: `mllab.export_onnx()` then `mllab.verify_onnx()`.

## Warn the user, do not fix silently

Point these out and let the user decide:

- Hyperparameters or models selected on the test set.
- Preprocessing (scaling, imputation, feature selection) fitted on the whole dataset before the split.
- Missing values filled using the target.
- Reconstructed or imputed values included in evaluation metrics.
- Models compared on different splits.
- Columns that carry the target indirectly (IDs, links, source, collection time).

## Adopting mllab in an existing project

When the template was applied to an existing project, migrate it in two separate stages and
never mix them: stage 1 moves the project to this stack without changing its methodology;
stage 2 applies improvements the user asks for, only after stage 1 is approved.

### Before changing anything

1. Ask the user to commit the current state, so every change is reviewable as a diff.
   Do not commit yourself.
2. Write an inventory, section by section: what it does, which libraries it uses, its settings
   (seeds, splits, epochs, search spaces) and the results it currently shows.
3. Write a migration plan: what replaces what (table below), what stays, and what has no clear
   equivalent. Wait for the user's approval.

### What replaces what

| Existing | Replacement |
|---|---|
| `!pip install` cells, requirements or conda env files | `pixi add <package>`; remove install cells |
| Colab code (drive mount, `files.upload`/`download`) | files in `data/raw/`; remove |
| pandas `read_*` for loading data | `mllab.to_parquet()` + Polars (pandas only where a library needs it) |
| `head`/`info`/`describe` sanity checks | `mllab.overview()` |
| TensorFlow/Keras models | PyTorch `nn.Module` with the same architecture (see pitfalls) |
| `model.fit` / `model.evaluate` | explicit loop with `mllab.batches()` (pattern in README_MLLAB.md) |
| Keras callbacks (EarlyStopping, ReduceLROnPlateau, ModelCheckpoint) | explicit code in the loop, `torch.optim.lr_scheduler`, `mllab.log_checkpoint()` |
| `tf.data` pipelines | `mllab.to_tensor()` + `mllab.place()` + `mllab.batches()` |
| `.keras`/`.h5`/pickle model files | `mllab.log_checkpoint()`; final model `mllab.export_onnx()` + `mllab.verify_onnx()` |
| TF/Keras seeding, TF log suppression | `mllab.seed_globals()`; remove the suppression code |
| manual timing | `mllab.timer()` |
| `clear_session()`, manual `gc` between trials | `mllab.cleanup()` |
| MLflow server URI, `mlflow.tensorflow.*` | `mllab.setup_mlflow()`; checkpoints and ONNX as above |
| scikit-learn, XGBoost, LightGBM, statsmodels models | keep; adapt only the data input |
| Optuna, Ray Tune | keep the tool and the search space; adapt the objective |

### Keras to PyTorch pitfalls (defaults differ; set them explicitly to keep behavior)

- Weight init: Keras uses glorot_uniform (LSTM: orthogonal recurrent weights, forget-gate bias 1);
  PyTorch defaults differ. Re-create the Keras initializers.
- BatchNormalization: Keras momentum 0.99, epsilon 1e-3 = PyTorch `momentum=0.01, eps=1e-3`.
- Adam: Keras epsilon 1e-7, PyTorch 1e-8.
- Outputs: Keras losses usually take probabilities (sigmoid/softmax in the model); in PyTorch
  return logits and use `BCEWithLogitsLoss` / `CrossEntropyLoss`.
- `validation_split` takes the LAST fraction of the data, before shuffling; reproduce that split
  exactly or ask.
- `EarlyStopping` keeps the last weights unless `restore_best_weights=True`.
- `ReduceLROnPlateau`: Keras `min_delta` is absolute, PyTorch `threshold` is relative by default
  (`threshold_mode="abs"` matches Keras).
- Keras sequence input (batch, steps, features) = `nn.LSTM(..., batch_first=True)`.
- `kernel_regularizer` is per layer in Keras; PyTorch `weight_decay` applies to all parameters.
  Translate it explicitly.

### Rules

- Keep the methodology: splits, preprocessing, features, metrics, epochs, search spaces, seed
  values. Problems you notice go into the report (see "Warn the user, do not fix silently");
  they are fixed only in stage 2.
- Results will not be identical after a framework change. Do not tune to match old numbers.
- No clear equivalent: ask instead of guessing.
- Work in reviewable steps: data loading, then models and training, then tuning and tracking.

### Finish

- Restart the kernel and run everything from the top without errors.
- No leftover imports of replaced libraries (search for tensorflow, keras, google.colab).
- Report: before/after table of the key metrics per model, differences larger than run-to-run
  noise, everything not migrated and why, and the list of warnings.