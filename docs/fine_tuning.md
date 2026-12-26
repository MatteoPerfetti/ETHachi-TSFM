# Fine-tuning the foundation models

You do not need this page to run the models: they work zero-shot, see the [README](../README.md).

Each trainer adds a small LoRA adapter to one foundation model, using Belgian wind generation. Training and evaluation
are separate steps.

> **Weather inputs:** on `main`, training with `--covariates config` reads the most recent weather forecast, while the
> backtest reads the forecasts that were available at 09:00. The two differ, so adapters trained with weather do not see
> the same inputs in training and evaluation. The branch `previous-runs-chronos` fixes this. Training on wind only is not
> affected.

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
