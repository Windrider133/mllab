# Instructions for coding agents

This is a local machine learning project built on the mllab template. Follow these rules when
reading or changing it. Explain proposed changes to the user; do not change behavior silently.

## Working with the user

- Git: only commands that change nothing (`status`, `diff`, `log`, `show`). Never `add`, `commit`,
  `reset`, `stash`, `restore` or `checkout`, and never write a file from git (`git show ... > file`).
  The user makes every commit: at the end of each step, say that it is ready and list the changed files.
- Before editing a notebook, ask the user to close its tab in VS Code; an open notebook is saved
  over your changes. The user reopens it from disk afterwards.
- Your own test runs use scratch copies and a separate MLflow store, never the project's
  `mlflow.db` / `mlartifacts`. Quick settings (fewer trials or epochs) stay in the scratch copy,
  never in `CONFIG`.
- Check a notebook by executing a scratch copy of it in a Jupyter kernel (`jupyter_client`, comes
  with ipykernel), never converted to a script: some libraries (e.g. Ray Tune) take another code
  path outside a notebook, so a script can pass where the notebook fails. How the output looks
  shows only in the editor: end every step with the user's Restart + Run All in VS Code and ask
  what they see.
- When rewriting a file, keep its encoding (UTF-8, no BOM) and its line endings.

## Environment

- The environment is managed by Pixi (`pixi.toml`, `pixi.lock`). Add packages with
  `pixi add <name>`; never use pip, never edit `.pixi/`.
- A package only on PyPI or GitHub: `pixi add --pypi "<name> @ git+<url>@<commit>"`. If its pins
  conflict with conda packages, see `dependency-overrides` in README_MLLAB.md.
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
  Never silence all warnings (`warnings.filterwarnings("ignore")`).
- A RuntimeWarning from a library (invalid value, divide by zero, no convergence) is a symptom:
  find its cause before silencing it, and silence it only around that call. Example: seaborn
  `regplot(lowess=True)` warns "invalid value encountered in divide" when one value covers at
  least 2/3 of the rows (LOWESS `frac`); its curve then shows a single row's value there.
- End every plotting cell with `plt.show()`, so no `<Axes: ...>` line is printed.
- Polars shortens printed tables. Where the whole table matters:
  `with pl.Config(tbl_rows=-1, tbl_cols=-1): display(df)`.

## Data

- Original data lives in `data/raw/` (git, LFS). Convert with `mllab.to_parquet()`; output goes
  to `data/processed/` (not in git). Inspect with `mllab.overview()`.
- Originals too large for git go to a subfolder of `data/raw/` that is listed in `.gitignore` before
  the first commit. LFS keeps every committed file in the history: a later push uploads it even if
  it was deleted. Keep the source URL, exact version and checksum in the notebook.
- Polars is the data library. Use pandas only where a library requires it, converting at the edge.
- Compute expensive steps once per run and reuse the result (in memory or `data/processed/`).

## Training (plain PyTorch)

- `mllab.to_tensor()` for features/targets, `mllab.place()` to decide GPU or RAM,
  `mllab.batches()` for mini-batches.
- Never use a row-by-row `Dataset`/`DataLoader` over tensors already in memory.
- Never read GPU values every step (`.item()`, `float(loss)`); accumulate on the GPU, read once per epoch.
- Optimizers, schedulers, early stopping and models are chosen per project; no Keras.

## Reproducibility

- `mllab.seed_globals(CONFIG["seed"])` before any GPU work; also pass the seed to every
  `random_state=` / `seed=` argument (scikit-learn, splits, Optuna samplers, Polars sampling).
- Multithreaded libraries (XGBoost, LightGBM, some scikit-learn models) can give slightly
  different results with another thread count. Where results must repeat, set `n_jobs` to a fixed
  number, also for nested parallelism (`n_jobs=-1` inside `cross_validate(n_jobs=-1)`).
- Defaults change between library versions (scikit-learn 1.9 changed `LinearRegression`'s `tol`;
  statsmodels 0.15 standardizes the columns in `variance_inflation_factor`, so without a constant
  column the same data gives much lower values than in 0.14). When a result depends on such a
  default, set the value explicitly.

## Progress, time and memory

- Progress bars: `from tqdm import tqdm` with `file=mllab.output_line()`. The line updates in
  place and the saved notebook keeps its last state; `tqdm.auto` widgets are saved at 0%.
- Training bar: `tqdm(total=CONFIG["epochs"], file=mllab.output_line(), ...)`, created before any
  other output so it stays at the top. Call `bar.update(1)` at the end of each epoch; do not loop
  over the bar (after `break` it falls back one step and ends incomplete). Metrics in
  `set_postfix(..., refresh=False)`. ETA as clock time:
  `bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, ETA {eta:%H:%M}]{postfix}"`
  (no space before `{postfix}`: tqdm adds ", "). On early stopping set `bar.total = bar.n`, then break.
- Batch bar: create `batch_line = mllab.output_line()` once before the epoch loop and pass
  `file=batch_line, leave=False` to each epoch's bar, so all epochs share one line.
- Tools with their own bar (e.g. Optuna `show_progress_bar=True`) use `tqdm.auto` widgets inside
  the tool, saved at 0%. Per project, keep that bar or switch it off and drive your own bar from
  the tool's callback; ask the user.
- Wrap every training run or trial in `mllab.timer("<name>")` so all models are timed the same way.
  Timers inside loops: `verbose=False` and `step=<index>`, so MLflow keeps a series.
- Call `mllab.cleanup()` between runs/trials. Common leaks: models/tensors kept in lists, dicts or
  attributes; losses summed without `.detach()`; a cell ending with a large object (kept in `Out`);
  a failed cell (its traceback keeps locals alive); figures not closed in loops.

## Tracking and models

- `mllab.setup_mlflow("<experiment>")` once; one MLflow run per model.
- Hyperparameter studies: one parent run. Nested runs (`mlflow.start_run(nested=True)`) only for
  discrete trials (Optuna trials, search candidates, Ray trials). Optimizers with many evaluations
  and no trials (differential evolution, other population methods): log the objective in the
  parent run with `step=<evaluation index>`, plus the best value per generation.
- Save weights with `mllab.log_checkpoint()` (Safetensors), never pickle-based files.
- Plots and ONNX export only for the final model: `mllab.export_onnx()` then `mllab.verify_onnx()`.

## Hyperparameter search and evaluation

- A random forest's number of trees and maximum depth level off: above some value the result
  hardly changes, only the time grows. Fix them high or give them a fixed upper limit; if the
  search may widen its own bounds, these keep growing without a gain.
- A search that trains every configuration with one seed picks its winner partly by luck, most of
  all for neural networks. Retrain the best configurations (e.g. 10) over several seeds and take
  the best mean. Keep three groups of seeds apart: search, selection, final evaluation.
- One train/test split can be easier or harder than average, for all models at once. To compare
  models on it, use a paired bootstrap of the test rows (the same resampled rows for every model,
  no retraining). For the error to expect on new data, use nested cross-validation: the whole
  procedure, search included, once per outer fold. It multiplies the run time, so ask the user.

## Ray Tune

- `ray.init(include_dashboard=False, log_to_driver=False, ...)`: no local web server, no worker
  output in the notebook. Keep Ray's token authentication on (never `RAY_AUTH_MODE=disabled`).
- `tune.run(..., trial_dirname_creator=lambda trial: trial.trial_id)`: short trial folder names
  (Windows paths are limited to 260 characters).
- In a notebook, `tune.run` picks a reporter that clears the cell output, including any bar in it.
  Pass `progress_reporter=CLIReporter()` (Tuner API: `tune.RunConfig(progress_reporter=...)`);
  at `verbose=0` it prints nothing. Create a new reporter for every `tune.run` call: a shared one
  fails in the second call (ValueError about `metric` and `mode`).
- `logging.getLogger("ray.tune.tune").setLevel(logging.WARNING)` hides Ray's INFO lines.
- Pass data with `tune.with_parameters`; seed each trial at its start
  (`mllab.seed_globals(..., verbose=False)`).
- `tune.run(..., reuse_actors=True)` (Tuner API: `tune.TuneConfig(reuse_actors=True)`) runs many
  trials in one worker process; by default every trial starts a new one (process start, imports,
  GPU warm-up). Use it when all trials request the same resources and each trial sets its own seeds,
  leaves no changed global state and frees its memory. Check on a few configurations that the
  results are the same with and without it.
- Ray leaves the GPU visible to a trial that requests none, so `mllab.place()` still uses it. For
  CPU trials set `RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=1` in `[activation.env]` (it must be set
  before `ray.init`); Ray then hides the GPU from trials that request 0 GPUs.
- Trials run in worker processes: MLflow calls and `mllab.timer` there do not reach the notebook's
  run. After the study, log one nested run per trial from the notebook (`trial.config`,
  `trial.last_result`, duration from `time_total_s`).
- Report trial statuses in one line (count per status) plus a warning listing unfinished trials,
  not one line per trial.

## Warn the user, do not fix silently

Point these out and let the user decide:

- Hyperparameters or models selected on the test set.
- Preprocessing (scaling, imputation, feature selection) fitted on the whole dataset before the split.
- Missing values filled using the target.
- Reconstructed or imputed values included in evaluation metrics.
- Models compared on different splits.
- Columns that carry the target indirectly (IDs, links, source, collection time).
- Duplicate rows that can land in both train and test (`mllab.overview()` counts them).
- Rows that belong together split between train and test (translations or parts of one document,
  measurements of one subject, near-identical texts).
- Labels that follow from the source of the data (site, author, device): the model can learn to
  recognize the source instead of the label.
- Columns where one value dominates (`mllab.overview()`: "dominant value"); smoothers such as
  LOWESS and some models handle them poorly.
- Neural network results compared from a single seed: one fit can vary with the seed by more than
  the difference between two models; mean and spread over several seeds are needed.
- Models ranked by small differences on one train/test split (see "Hyperparameter search and
  evaluation").

## Adopting mllab in an existing project

When the template was applied to an existing project, migrate it in two separate stages and
never mix them: stage 1 moves the project to this stack without changing its methodology;
stage 2 applies improvements the user asks for, only after stage 1 is approved.

### Before changing anything

1. Ask the user to commit the current state, so every change is reviewable as a diff.
2. Create `MIGRATION.md` in the project root and write an inventory there, section by section:
   what it does, which libraries it uses, its settings (seeds, splits, epochs, search spaces) and
   the results it currently shows.
3. Add a migration plan: what replaces what (table below), what stays, and what has no clear
   equivalent. Wait for the user's approval.
4. Keep a progress log in `MIGRATION.md` (changes and check results per step) and end it with the
   final report. The user commits it with each step and decides after stage 2 whether it stays.

### What replaces what

| Existing | Replacement |
|---|---|
| `!pip install` cells, requirements or conda env files | `pixi add <package>`; remove install cells |
| Colab code (drive mount, `files.upload`/`download`) | files in `data/raw/`; remove |
| Colab notebook metadata (`metadata.colab`, `metadata.widgets`, `accelerator`) | remove; saved widget states never match later runs |
| pandas `read_*` for loading data | `mllab.to_parquet()` + Polars (pandas only where a library needs it) |
| `head`/`info`/`describe` sanity checks | `mllab.overview()` |
| `warnings.filterwarnings("ignore")` | remove; silence specific, non-actionable warnings only |
| `tqdm.auto` / `tqdm.notebook` bars | `tqdm` with `file=mllab.output_line()` (see "Progress, time and memory") |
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
| Optuna, Ray Tune | keep the tool and the search space; adapt the objective (Ray: see "Ray Tune") |

### Keras to PyTorch pitfalls (defaults differ; set them explicitly to keep behavior)

- Weight init: Keras uses glorot_uniform (LSTM: orthogonal recurrent weights, forget-gate bias 1);
  PyTorch defaults differ. Re-create the Keras initializers.
- BatchNormalization: Keras momentum 0.99, epsilon 1e-3 = PyTorch `momentum=0.01, eps=1e-3`.
- Adam, Nadam, RMSprop: Keras epsilon 1e-7, PyTorch 1e-8. Nadam uses the same momentum schedule.
- RMSprop: Keras `rho` = PyTorch `alpha`. Keras adds epsilon inside the square root, PyTorch
  outside; there is no exact match (it matters only while the squared-gradient average is tiny).
- Outputs: Keras losses usually take probabilities (sigmoid/softmax in the model); in PyTorch
  return logits and use `BCEWithLogitsLoss` / `CrossEntropyLoss`.
- `validation_split` takes the LAST fraction of the data, before shuffling; reproduce that split
  exactly or ask.
- `EarlyStopping` keeps the last weights unless `restore_best_weights=True`. Keras 3 then restores
  the best weights at the end of training even without an early stop; tf.keras 2 only after
  stopping early.
- `ReduceLROnPlateau`: Keras `min_delta` is absolute, PyTorch `threshold` is relative by default
  (`threshold_mode="abs"` matches Keras).
- Keras sequence input (batch, steps, features) = `nn.LSTM(..., batch_first=True)`.
- `kernel_regularizer` is per layer in Keras; PyTorch `weight_decay` applies to all parameters.
  Add `l2 * sum(w**2)` of those weights to the loss (Keras counts it in both loss and val_loss).

### Rules

- Keep the methodology: splits, preprocessing, features, metrics, epochs, search spaces, seed
  values. Problems you notice go into the report (see "Warn the user, do not fix silently");
  they are fixed only in stage 2.
- Results will not be identical after a framework change. Do not tune to match old numbers.
- Library defaults that changed between the old and new versions: set the old value explicitly
  where it changes results, and note it in the progress log.
- No clear equivalent: ask instead of guessing.
- Work in reviewable steps: data loading, then models and training, then tuning and tracking.

### Finish

- The user runs Restart + Run All in VS Code without errors.
- No leftover imports of replaced libraries (search for tensorflow, keras, google.colab).
- Separate library effects from search effects: refit each model's saved best parameters on the
  identical split with the new stack; for neural networks, train several seeds of one config to
  measure the spread.
- Report in `MIGRATION.md`: before/after table of the key metrics per model, differences larger
  than run-to-run noise with likely causes, everything not migrated and why, and the list of warnings.
