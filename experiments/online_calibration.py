"""Test: Timestral + Chronos average with calibrated q10-q90 bands (removable: this file, its test and
results/online_calibration/).

    python -m experiments.online_calibration forecast-2024   # held-out 2024 weeks of both adapters (the factors)
    python -m experiments.online_calibration evaluate        # 2025 table, coverage, bootstrap vs Timestral alone

The average is the mean of the two adapters' q10, q50 and q90 (weight 0.5, fixed in advance). Its band is rescaled
around the median, separately below and above it and for two lead blocks (the issue day and D+1):
    lower = q50 - s_low * (q50 - q10),   upper = q50 + s_high * (q90 - q50)
A factor s is the 90% quantile of the normalized exceedances (q50 - y) / (q50 - q10) (or (y - q50) / (q90 - q50)),
so about 10% of the values fall outside each side (split conformal, asymmetric).
    A  fixed: factors from the held-out 2024 weeks (days 1-7 of February-December, out of sample for both adapters),
       never updated in 2025.
    C  adaptive (ACI-type), commented out below: start from A, after each closed forecast
       s *= exp(GAMMA * (share outside - 0.10)). A forecast issued on day d at 09:00 is complete on d+1 at 23:45,
       so it updates the factors from day d+2 on (CLOSED_AFTER_DAYS).
Result on 2025 (363 days, 30-day context), Winkler80 vs Timestral alone (1016.7): A 993.2 (-23.6, 95% CI
[-44.1, -5.1]), C 995.5 (-21.2); C is not better than A, and a rolling-window variant (60 closed forecasts, 997.9)
was removed. RMSE 284.0 -> 279.0 from the average alone.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.metrics import daily_scores, summary

OUTPUT = config.BACKTEST_RESULTS_DIR / "online_calibration"
TIMESTRAL = "timestral_209m LoRA (tm-w-c30-lr1e-4-s500)"
CHRONOS = "chronos2 LoRA (ch-w-c30-lr1e-4-s500)"
ADAPTERS = {"lora:timestral_209m:tm-w-c30-lr1e-4-s500": TIMESTRAL, "lora:chronos2:ch-w-c30-lr1e-4-s500": CHRONOS}
BACKTESTS_2025 = {  # saved 2025 backtests (2880-step context, 7 raw covariates, no PCA)
    TIMESTRAL: "wind_ctx2880_h156_lat0_cov7-43744b-20261126T094426Z-84419140",
    CHRONOS: "wind_ctx2880_h156_lat0_cov7-43744b-20261126T022908Z-8511de96",
}
CONTEXT_STEPS = 2880
WEIGHT = 0.5             # Timestral share of the average
TARGET_OUTSIDE = 0.10    # per side: q10-q90 is an 80% interval
GAMMA = 0.1              # variant C step
CLOSED_AFTER_DAYS = 2    # variant C: a forecast issued on day d updates the factors from day d + 2
BLOCKS = ("issue day", "D+1")
SIDES = ("low", "high")
EPS = 1e-6               # MW: half-widths below this are treated as this
NAME_A = "average + fixed 2024 factors (A)"
# NAME_C = "average + adaptive (C)"


# ---------------------------------------------------------------- forecasts
def forecast_heldout_2024() -> Path:
    """Both adapters on the held-out validation origins of 2024 (09:00, days 1-7 of February to December)."""
    from src.backtest import BacktestSettings, run_backtest
    from src.dataset import load_dataset

    dataset = load_dataset("wind")
    tables = []
    for month in range(2, 13):
        start = pd.Timestamp(f"2024-{month:02d}-01T00:00:00Z")
        settings = BacktestSettings(test_start=start.isoformat(), test_end=(start + pd.Timedelta(days=7)).isoformat(),
                                    context_steps=CONTEXT_STEPS, covariates=list(config.TSFM_COVARIATES["wind"]),
                                    target_source="wind", device="cpu", pca_components=None)
        result = run_backtest(dataset, list(ADAPTERS), settings)
        tables.append(result.predictions)
        print(f"{start:%Y-%m}: {result.predictions['issue_time'].nunique()} origins", flush=True)
    predictions = pd.concat(tables, ignore_index=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "heldout_2024.parquet"
    predictions.to_parquet(path)
    return path


def load_2025() -> pd.DataFrame:
    from src.backtest import load_backtest

    tables = []
    for model, run_name in BACKTESTS_2025.items():
        predictions, _ = load_backtest(run_name)
        tables.append(predictions[predictions["model"] == model])
    return pd.concat(tables, ignore_index=True)


# ---------------------------------------------------------------- average and calibration
def average(predictions: pd.DataFrame, weight: float = WEIGHT, name: str = "average") -> pd.DataFrame:
    """Weighted mean of the Timestral and Chronos quantiles at their common (issue_time, timestamp)."""
    key = ["issue_time", "timestamp"]
    timestral = predictions[predictions["model"] == TIMESTRAL].set_index(key)
    chronos = predictions[predictions["model"] == CHRONOS].set_index(key)
    common = timestral.index.intersection(chronos.index)
    timestral, chronos = timestral.loc[common], chronos.loc[common]
    out = timestral[["lead_step", "actual"]].copy()
    for q in ("q10", "q50", "q90"):
        out[q] = weight * timestral[q] + (1 - weight) * chronos[q]
    out["model"] = name
    return out.reset_index()[["issue_time", "timestamp", "lead_step", "model", "q10", "q50", "q90", "actual"]]


def with_scores(predictions: pd.DataFrame) -> pd.DataFrame:
    """Add the lead block, the issue day and the normalized exceedances of each row."""
    out = predictions.copy()
    out["block"] = np.where(out["timestamp"].dt.normalize() == out["issue_time"].dt.normalize(), BLOCKS[0], BLOCKS[1])
    out["day"] = out["issue_time"].dt.normalize()
    below, above = (out["q50"] - out["q10"]).clip(lower=EPS), (out["q90"] - out["q50"]).clip(lower=EPS)
    out["score_low"] = (out["q50"] - out["actual"]) / below
    out["score_high"] = (out["actual"] - out["q50"]) / above
    return out


def factor(scores: np.ndarray) -> float:
    scores = scores[np.isfinite(scores)]
    return float(np.quantile(scores, 1 - TARGET_OUTSIDE)) if len(scores) else 1.0


def fixed_factors(history: pd.DataFrame) -> dict[tuple[str, str], float]:
    return {(block, side): factor(history.loc[history["block"] == block, f"score_{side}"].to_numpy())
            for block in BLOCKS for side in SIDES}


def daily_factors(history: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Variant A: the 2024 factors on every test day (index day, columns (block, side))."""
    days = sorted(test["day"].unique())
    return pd.DataFrame([fixed_factors(history)] * len(days), index=days)


# Variant C (adaptive, ACI-type). Not better than A on 2025 (Winkler 995.5 vs 993.2, D+1 +6.4); kept for reference.
# To use it, uncomment this function, NAME_C and the variant C lines in evaluate() and tests/test_online_calibration.py.
#
# def adaptive_factors(history: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
#     """Start from the 2024 factors; after each closed forecast s *= exp(GAMMA * (share outside - TARGET_OUTSIDE)),
#     per lead block and side. A forecast issued on day d is used from day d + CLOSED_AFTER_DAYS on."""
#     current = fixed_factors(history)
#     days = sorted(test["day"].unique())
#     by_day = {day: frame for day, frame in test.groupby("day")}
#     applied, rows = set(), []
#     for day in days:
#         for closed in [d for d in days if d <= day - pd.Timedelta(days=CLOSED_AFTER_DAYS) and d not in applied]:
#             frame = by_day[closed]
#             for block in BLOCKS:
#                 part = frame[frame["block"] == block]
#                 for side in SIDES:
#                     scores = part[f"score_{side}"].to_numpy()
#                     scores = scores[np.isfinite(scores)]
#                     if len(scores):
#                         outside = float((scores > current[(block, side)]).mean())
#                         current[(block, side)] *= float(np.exp(GAMMA * (outside - TARGET_OUTSIDE)))
#             applied.add(closed)
#         rows.append(dict(current))
#     return pd.DataFrame(rows, index=days)


def calibrate(test: pd.DataFrame, factors: pd.DataFrame, name: str) -> pd.DataFrame:
    """Rescale the bands of `test` (with_scores rows) by the factors of their day and block."""
    out = test.copy()
    low = np.array([factors.at[day, (block, "low")] for day, block in zip(out["day"], out["block"])])
    high = np.array([factors.at[day, (block, "high")] for day, block in zip(out["day"], out["block"])])
    out["q10"] = out["q50"] - low * (out["q50"] - out["q10"])
    out["q90"] = out["q50"] + high * (out["q90"] - out["q50"])
    out["model"] = name
    return out[["issue_time", "timestamp", "lead_step", "model", "q10", "q50", "q90", "actual"]]


# ---------------------------------------------------------------- evaluation
def coverage(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = with_scores(predictions)
    rows = rows[rows["actual"].notna()]
    inside = (rows["actual"] >= rows["q10"]) & (rows["actual"] <= rows["q90"])
    return pd.DataFrame({"coverage": inside.groupby(rows["model"]).mean(),
                         "below_q10": (rows["actual"] < rows["q10"]).groupby(rows["model"]).mean(),
                         "above_q90": (rows["actual"] > rows["q90"]).groupby(rows["model"]).mean()})


def paired(predictions: pd.DataFrame, candidate: str, reference: str, samples: int = 10_000) -> list[dict]:
    from compare_backtests import block_bootstrap_means

    rng = np.random.default_rng(0)
    out = []
    for label, window in (("horizon", "all"), ("D+1", "d+1")):
        scores = daily_scores(predictions[predictions["model"].isin([candidate, reference])], window)
        for metric in ("RMSE", "Winkler80"):
            table = scores[metric].unstack(0).dropna()
            difference = (table[candidate] - table[reference]).to_numpy()
            means = block_bootstrap_means(difference, 7, samples, rng)
            low, high = np.percentile(means, [2.5, 97.5])
            out.append({"candidate": candidate, "reference": reference, "window": label, "metric": metric,
                        "difference": difference.mean(), "ci_low": low, "ci_high": high,
                        "p_better": float((means < 0).mean()), "days": len(table)})
    return out


def evaluate() -> pd.DataFrame:
    heldout = OUTPUT / "heldout_2024.parquet"
    if not heldout.exists():
        raise SystemExit(f"{heldout} is missing: run `python -m experiments.online_calibration forecast-2024` first")
    history = with_scores(average(pd.read_parquet(heldout)))
    base = load_2025()
    plain = average(base)
    test = with_scores(plain)
    variants = {NAME_A: daily_factors(history, test)}
    # variants[NAME_C] = adaptive_factors(history, test)
    predictions = pd.concat([base, plain] + [calibrate(test, f, name) for name, f in variants.items()],
                            ignore_index=True)

    table = pd.concat({"horizon": summary(predictions, "all")[["RMSE", "Winkler80"]],
                       "D+1": summary(predictions, "d+1")[["RMSE", "Winkler80"]]}, axis=1)
    cover = coverage(predictions)
    cover.columns = pd.MultiIndex.from_product([["coverage"], cover.columns])
    table = table.join(cover).sort_values(("horizon", "Winkler80"))
    inside = with_scores(predictions).assign(month=lambda f: f["issue_time"].dt.month,
                                             inside=lambda f: (f["actual"] >= f["q10"]) & (f["actual"] <= f["q90"]))
    by_month = inside.pivot_table(index="month", columns="model", values="inside", aggfunc="mean")
    by_block = inside.pivot_table(index="block", columns="model", values="inside", aggfunc="mean")
    tests = pd.DataFrame([row for candidate in ["average", *variants] for row in paired(predictions, candidate, TIMESTRAL)])
    # tests = pd.concat([tests, pd.DataFrame(paired(predictions, NAME_C, NAME_A))], ignore_index=True)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(OUTPUT / "predictions_2025.parquet")
    table.to_csv(OUTPUT / "summary_2025.csv")
    tests.to_csv(OUTPUT / "bootstrap_2025.csv", index=False)
    pd.concat(variants, axis=1).to_csv(OUTPUT / "factors_2025.csv")
    (OUTPUT / "settings.json").write_text(json.dumps(
        {"weight": WEIGHT, "target_outside": TARGET_OUTSIDE, "gamma": GAMMA, "closed_after_days": CLOSED_AFTER_DAYS,
         "backtests_2025": BACKTESTS_2025,
         "factors": {f"{b}/{s}": v for (b, s), v in fixed_factors(history).items()},
         "heldout_2024_origins": int(history["issue_time"].nunique())}, indent=2), encoding="utf-8")

    with pd.option_context("display.width", 200, "display.max_columns", None, "display.float_format", "{:.3f}".format):
        print(table.round(3).to_string())
        print("\nCoverage by lead block:\n" + by_block.round(3).to_string())
        print("\nCoverage by month:\n" + by_month.round(3).to_string())
        print("\nPaired differences (7-day block bootstrap; < 0 = candidate better):")
        print(tests.drop(columns="days").to_string(index=False))
    print(f"\nFactors (2024, {history['issue_time'].nunique()} origins): "
          f"{ {f'{b}/{s}': round(v, 3) for (b, s), v in fixed_factors(history).items()} }")
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("forecast-2024", "evaluate"))
    args = parser.parse_args()
    if args.step == "forecast-2024":
        print(f"Saved {forecast_heldout_2024()}")
    else:
        evaluate()
