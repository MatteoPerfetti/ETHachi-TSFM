# ETHachi-TSFM

**Benchmark of Time Series Foundation Models (TSFMs) for day-ahead wind forecasting in Belgium.**
Built for the Hitachi Energy track of the Energy Now! 5.0 Challenge.

Every day at 09:00 UTC, each model forecasts Belgian wind generation (MW, every 15 minutes) for the rest of the day and
the whole next day: 156 steps, or 39 hours. The benchmark repeats this for a full year and scores every model on the
same days. The foundation models are used **zero-shot**: no training is needed to run them.

| I want to... | Go to |
|---|---|
| install the project and run the models | [Quick start](#quick-start) |
| use my own weather forecasts as model inputs | [Use your own weather forecasts](#use-your-own-weather-forecasts) |
| change dates, models or context length | [Settings](#settings) |
| fine-tune a model | [docs/fine_tuning.md](docs/fine_tuning.md) |

## Models

| Model | Key | Type | Licence of the weights |
|---|---|---|---|
| [Chronos-2](https://huggingface.co/amazon/chronos-2) (Amazon) | `chronos2` | foundation model | Apache 2.0 |
| [Timestral-209M](https://huggingface.co/mistralai/Timestral-209M) (Mistral) | `timestral_209m` | foundation model | Modified MIT |
| [Moirai 1.1-R-Large](https://huggingface.co/Salesforce/moirai-1.1-R-large) (Salesforce) | `moirai` | optional foundation model | **Non-commercial** |
| [TimesFM-3](https://huggingface.co/google/timesfm-3.0-pytorch) (Google) | `timesfm3` | foundation model | **Non-commercial** |
| XGBoost, LightGBM, CatBoost, NGBoost, TabNet | `xgboost`, `lightgbm`, ... | trained on past data | |
| Persistence | `persistence` | baseline: repeats the last 39 hours | |

Every model returns a median forecast (`q50`) and, except persistence, an 80% interval (`q10` to `q90`).

## Quick start

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git. uv installs the right Python version
(3.14) by itself.

```bash
git clone https://github.com/MatteoPerfetti/ETHachi-TSFM.git
cd ETHachi-TSFM
uv sync
```

**1. Quick check**: one model, three days, about a minute on a laptop once the weights are downloaded.

```bash
uv run python evaluate_tsfm.py --model chronos2 --covariates config --start 2025-06-01T00:00:00Z --end 2025-06-04T00:00:00Z
```

**2. Full benchmark**: persistence, XGBoost and the three foundation models over a year, about 11 minutes on a laptop CPU.

```bash
uv run python main.py            # run, print the scores, save forecasts and plot
uv run python main.py --reuse    # print the scores of the saved run again
```

**3. Dashboard**: compare models, inspect single forecasts and start new runs from the browser.

```bash
uv run python -m streamlit run app.py
```

The wind and weather data are in the repository. The first run downloads the model weights from Hugging Face and one
small Elia file. The foundation models use an NVIDIA GPU automatically when PyTorch detects one; on Windows, `uv sync`
installs the CPU version of PyTorch.

**Output**: forecasts go to `results/<run>.parquet` (one row per issue time, timestamp and model, with `q10`, `q50`,
`q90` and `actual`), run settings to `results/<run>.json`, and plots to `plots/`.

## Results

Default settings: 3 days of history, 28 weather inputs reduced with PCA, 364 forecasts issued from 1 March 2025 to
27 February 2026.

| Model | RMSE (MW) | Winkler score 80% (MW) | RMSE vs persistence |
|---|---:|---:|---:|
| XGBoost | **414.9** | **1,636.8** | -68% |
| Timestral-209M | 538.1 | 2,119.7 | -58% |
| Chronos-2 | 598.2 | 2,482.4 | -54% |
| TimesFM-3 | 636.0 | 2,478.5 | -51% |
| Persistence | 1,289.6 | | |

Lower is better. RMSE scores the median forecast; the Winkler score rewards intervals that are narrow and still contain
the actual value. XGBoost is trained on a year of Belgian data, while the foundation models have never been trained on it.
Three days is a short history for them: try a longer one with the [context sweep](#other-tools).

## Use your own weather forecasts

The foundation models accept any weather variables, with any column names. No code change and no training are
needed. Your data must be:

- a pandas table with **UTC timestamps every 15 minutes** (interpolate hourly forecasts first);
- one column per variable, for example the mean wind speed over the wind farms;
- without missing values over both the history and the 39 hours to forecast.

### Option A: one forecast

The shortest way, and it works for any target series, not only Belgian wind. Run it from the repository root.

```python
import pandas as pd
from src.forecast import STEP, ForecastRequest
from src.models_tsfm import load_tsfm

target = ...    # pd.Series: measured generation
weather = ...   # pd.DataFrame: your weather forecasts, one column per variable

issue_time = pd.Timestamp("2025-06-05 09:00", tz="UTC")
history = target.loc[:issue_time - STEP].iloc[-2880:]                # last 30 days
future = pd.date_range(issue_time, periods=156, freq=STEP)           # next 39 hours

model = load_tsfm("chronos2")                                        # or "timestral_209m", "timesfm3", "moirai"
request = ForecastRequest(issue_time, future, history,
                          past_covariates=weather.loc[history.index],
                          future_covariates=weather.loc[future])
forecast = model.predict([request])[0].quantiles                     # columns q10, q50, q90
```

`predict` takes a list, so you can pass many issue times at once. Leave out both covariate arguments to forecast from
the history alone.

### Option B: the full benchmark

Use this to score your weather forecasts over many days, against the other models. To avoid using information from the
future, the benchmark reads two versions of each variable:

| Column | Value it must contain for a timestamp | Used for |
|---|---|---|
| `<name>_previous_day1` | the forecast available at 09:00 UTC of the **same day** | the history and the first 15 hours |
| `<name>_previous_day2` | the forecast available at 09:00 UTC of the **day before** | the rest of the horizon |
| `<name>` | any complete version, for example a copy of `_previous_day1` | checks only |

Midnight (00:00) counts as the end of the previous day.

```python
import pandas as pd
from src.backtest import BacktestSettings, run_backtest, save_backtest
from src.dataset import Dataset, load_dataset
from src.metrics import print_summary

same_day = ...     # pd.DataFrame: your forecasts available at 09:00 of the same day
day_before = ...   # pd.DataFrame: same columns, available at 09:00 of the day before

target = load_dataset("wind").target                                 # Belgian wind, or your own pd.Series
weather = pd.concat([same_day, same_day.add_suffix("_previous_day1"),
                     day_before.add_suffix("_previous_day2")], axis=1)

settings = BacktestSettings(test_start="2025-06-01T00:00:00Z", test_end="2025-07-01T00:00:00Z",
                            context_steps=2880, covariates=list(same_day.columns), pca_components=None)
result = run_backtest(Dataset(target, weather), ["persistence", "chronos2", "timestral_209m", "timesfm3"], settings)
print_summary(result.predictions, settings.run_name)
save_backtest(result)
```

`pca_components=None` gives the models your variables as they are. To reduce many variables with PCA, or to add XGBoost
and the other trained models, your weather must also cover the training period (`TRAIN_START` to `TRAIN_END`). TimesFM-3
was trained with at most 31 extra inputs, so use PCA above that.

## How it works

```mermaid
flowchart LR
    E["Elia<br/>measured wind"] --> D["Dataset<br/>15 min, UTC"]
    W["Open-Meteo<br/>weather forecasts"] --> D
    D --> B["Rolling backtest<br/>one forecast per day"]
    B --> M["Models<br/>q10, q50, q90"]
    M --> R["Scores, plots,<br/>dashboard"]
```

1. **Data**: `src/dataset.py` puts measured generation and weather forecasts on one 15-minute UTC grid.
2. **Backtest**: for each day, `src/backtest.py` gives the models only what was known at 09:00: the past generation and
   weather forecasts already published. Days with missing data are skipped for all models.
3. **Models**: every model receives the same request and returns the same three quantiles.
4. **Scores**: RMSE and Winkler score are computed for each forecast, then averaged over the days.

## Settings

Everything is in [`config.py`](config.py). The ones you are most likely to change:

| Setting | Default | Meaning |
|---|---|---|
| `BACKTEST_MODELS` | persistence, XGBoost, 3 TSFMs | models run by `main.py` (keys in [Models](#models)) |
| `TEST_START`, `TEST_END` | 1 Mar 2025, 1 Mar 2026 | period to forecast |
| `TRAIN_START`, `TRAIN_END` | 1 Mar 2024, 28 Feb 2025 | training period of XGBoost and the other trained models, also used to fit the PCA |
| `BACKTEST_CONTEXT_DAYS` | 3 | days of history given to the models |
| `BACKTEST_ISSUE_EVERY_DAYS` | 1 | set to 7 or 30 for a faster, partial run |
| `TSFM_COVARIATES` | 28 wind variables | weather inputs, for all models |
| `PCA_N_COMPONENTS` | 0.95 | share of weather variance kept by the PCA; `None` turns it off |
| `TARGET_SOURCE` | `"wind"` | `"solar"` is also possible, but its weather data must be downloaded first, which exceeds Open-Meteo's daily limit and takes more than one day |

## Repository

```text
main.py               full benchmark
app.py                dashboard
evaluate_tsfm.py      test one foundation model, with or without fine-tuning
context_sweep.py      compare history lengths
compare_backtests.py  statistical comparison of saved runs
config.py             all settings
src/                  data, models, backtest, scores
tuning/               fine-tuning of the foundation models
euler/                jobs for the ETH Euler cluster
data/                 wind and weather data
tests/                automated tests (uv run pytest)
```

To add a model, implement the `Forecaster` interface in `src/forecast.py`, then register it in `MODELS_REGISTRY`
(`config.py`) and, for a foundation model, in `TSFM_ADAPTERS` (`src/models_tsfm.py`).

## Other tools

- **History length**: `uv run python context_sweep.py --days 3 7 14 30` compares the foundation models with different
  amounts of history. Add `--every 7` for a faster check.
- **RAFT**: `uv run python main.py --raft` adds forecasts based on similar past weather situations, alone and blended
  with each foundation model. The first run downloads an ECMWF weather archive, which can take several minutes.
- **Fine-tuning**: LoRA training of the foundation models, see [docs/fine_tuning.md](docs/fine_tuning.md).
- **Cluster**: running on ETH Euler, see [euler/README.md](euler/README.md).
- **Moirai 1.1-R-Large**: optional in Streamlit and the backtest. Follow the [separate Uni2TS setup](docs/fine_tuning.md#moirai-11-r-large) before selecting it.

## Good to know

- The target is all Belgian wind, onshore and offshore together.
- **Forecasts are not clipped at 0 MW.** The default foundation models sometimes return negative values, and a few are far
  below zero (down to -2,300 MW for the TimesFM-3 median in the run above). Before using them, apply
  `forecast.clip(lower=0)`.
- "Next day" scores (`BACKTEST_EVAL_WINDOW = "d+1"`) use UTC days, not Brussels local days.

## Data sources

- **Generation**: [Elia Open Data](https://opendata.elia.be), datasets `ods031` (wind) and `ods032` (solar).
- **Weather**: [Open-Meteo](https://open-meteo.com) Previous Runs API, sampled at Belgian wind farms and summarised as
  mean, standard deviation, minimum and maximum.
- **Wind farm locations**: Wikipedia lists of [power stations](https://en.wikipedia.org/wiki/List_of_power_stations_in_Belgium)
  and [offshore wind farms](https://en.wikipedia.org/wiki/List_of_offshore_wind_farms_in_Belgium) in Belgium, above 5 MW.
