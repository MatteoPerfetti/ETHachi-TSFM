# Fine-tuning the foundation models

You do not need this page to run the models: they work zero-shot, see the [README](../README.md).

Each trainer adds a small LoRA adapter to one foundation model, using Belgian wind generation. Training and evaluation
are separate steps.

> **Weather inputs for Chronos-2, Timestral and TimesFM-3:** on `main`, training with `--covariates config` reads the most recent weather forecast, while the
> backtest reads the forecasts that were available at 09:00. The two differ, so adapters trained with weather do not see
> the same inputs in training and evaluation. The branch `previous-runs-chronos` fixes this. Training on wind only is not
> affected.

## Moirai 1.1-R-Large

Moirai runs in its own Python 3.12 environment. The main project stays on Python 3.14. Run these commands from the
repository root in a POSIX shell. On Windows, use `.venv-moirai/Scripts/python.exe` and set `$env:MOIRAI_PYTHON`
in PowerShell. Use the same terminal for the dashboard and evaluation.

```bash
uv venv --python 3.12 .venv-moirai
export MOIRAI_PYTHON="$PWD/.venv-moirai/bin/python"
uv pip install --python "$MOIRAI_PYTHON" torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python "$MOIRAI_PYTHON" -r requirements-moirai.txt
"$MOIRAI_PYTHON" -c "from huggingface_hub import snapshot_download; import config; m=config.MODELS_REGISTRY['moirai']; snapshot_download(m['checkpoint'], revision=m['revision'])"
uv run python evaluate_tsfm.py --model moirai --covariates config --start 2025-06-01T00:00:00Z --end 2025-06-02T00:00:00Z
```

Select **Moirai 1.1-R-Large (zero-shot)** under Models to compare in Streamlit. The model uses patch size 32,
100 samples and CPU by default. It reads past and future weather through the same issue-time rules as the backtest.
The trainer uses the current wind data and 28 configured weather columns. The earlier 2024?2025 experiment used
seven DWD inputs and a different time split. Its adapters must be retrained for this data.

```bash
"$MOIRAI_PYTHON" -m tuning.train_moirai train --run-id moirai-example --context-days 3 --steps 2 --limit 1 --rank 16 --projections qkvo --extra-trainable var-bias --learning-rate 3e-4
uv run python evaluate_tsfm.py --model moirai --adapter-run-id moirai-example --covariates config --context-steps 288 --start 2025-06-01T00:00:00Z --end 2025-06-02T00:00:00Z
```

The example checks training and reloading on a single validation issue. For a full run, choose a new ID, omit
`--limit` and use `--steps 500 --context-days 30 --max-grad-norm 1`. The trainer masks held-out target values
on the first seven issue days of each month with complete history and selects the lowest 39-hour validation RMSE.
Use `--covariates none` for wind only or `--final-learning-rate 1e-5` for exponential decay. PCA is supported
for zero-shot through the shared evaluator. The Moirai trainer uses raw inputs.

## 1. Download the weights

The trainers only read weights that are already in the Hugging Face cache:

```bash
uv run python -c "from huggingface_hub import snapshot_download as get; [get(r) for r in ('amazon/chronos-2', 'mistralai/Timestral-209M', 'google/timesfm-3.0-pytorch')]"
```

## 2. Train

Choose a new `--run-id` for each run. Start with `--steps 3` to check that everything works.

```bash
uv run python -m tuning.train_chronos2 --backend peft --run-id chronos-example --steps 200
uv run python -m tuning.train_timestral --run-id timestral-example --steps 200
uv run python -m tuning.train_timesfm --run-id timesfm-example --steps 200
```

| Option | Meaning |
|---|---|
| `--context-days` | days of history in each training window |
| `--learning-rate`, `--batch-size`, `--rank`, `--seed` | usual LoRA settings |
| `--device` | `cpu`, `cuda` or `xpu` |
| `--covariates config` | also train on the weather variables of `config.TSFM_COVARIATES` (for Chronos-2, only with `--backend peft`) |
| `--pca 0.95` | reduce the weather variables with PCA |
| `--validation weeks` | validate on the first 7 days of each month instead of December onwards |

The `dwd` and `all` weather sets belong to an earlier data setup and do not work with the current settings.
Run a trainer with `--help` for every option.

The result is saved in `results/finetuning/<model>/<run-id>/`: the adapter, and `run.json` with settings, scores and
status. Only a run with status `completed` can be evaluated.

## 3. Evaluate

This compares the original model and the adapter on the same days:

```bash
uv run python evaluate_tsfm.py --model chronos2 --adapter-run-id chronos-example --start 2025-03-01T00:00:00Z --end 2026-03-01T00:00:00Z
```

- An adapter trained with weather must be evaluated with the same weather variables: add `--covariates config`.
- The end date is not included. `--context-steps` sets the history (96 steps per day) and can differ from training.
- Choose settings on the validation scores, and keep the test year for the final comparison.
- Saved adapters can also be selected in the dashboard, next to the other models.

## 4. Compare and track runs

- `compare_backtests.py` compares two or more saved runs on their common days, with bootstrap confidence intervals.
- Training and evaluation runs are logged with MLflow in `results/mlflow.db`. Open them with
  `uv run python -m mlflow ui --backend-store-uri sqlite:///results/mlflow.db --port 5000`.
- `results/` is not in Git: back it up or share it separately.

## Other notes

- The TimesFM-3 weights have a non-commercial licence.
- `tuning/train_moirai.py` is an empty placeholder.
- An output adapter (delta-Y) was tested and dropped: see [delta_y/README.md](delta_y/README.md).
- Cluster jobs: see [../euler/README.md](../euler/README.md).
