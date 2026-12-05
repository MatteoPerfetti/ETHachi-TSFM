"""Paired comparison of saved backtests: daily RMSE and Winkler80 differences with a moving-block bootstrap.

Each forecast is named <run_name>::<model>, with run_name a saved backtest in results/ (file stem) and model a model
of that run, e.g.

    python compare_backtests.py \\
        --reference "wind_ctx2880_h156_lat0_cov7-43744b-20261126T094426Z-84419140::timestral_209m LoRA (tm-w-c30-lr1e-4-s500)" \\
        --candidate "<run>::timestral_209m LoRA (tm-w-c30-all-pca95)" --candidate "<run>::Timestral-209M"

Only the issue times every forecast has are compared (the same origins). A score is the mean of the daily scores
(as src.metrics.summary), so the difference of two scores is the mean of the paired daily differences. Its
uncertainty comes from resampling blocks of `--block-days` consecutive origins (circular moving-block bootstrap),
which keeps the day-to-day dependence of the weather. Negative differences mean the candidate is better.
"""
import argparse

import numpy as np
import pandas as pd

from src.backtest import load_backtest
from src.metrics import daily_scores


WINDOWS = {"D+1": "d+1", "horizon": "all"}
METRICS = ("RMSE", "Winkler80")


def daily(spec: str) -> pd.DataFrame:
    """Daily scores of one forecast: index issue_time, columns (window, metric)."""
    run_name, separator, model = spec.partition("::")
    if not separator or not model:
        raise ValueError(f"Expected <run_name>::<model>, got {spec!r}")
    predictions, _ = load_backtest(run_name)
    models = sorted(predictions["model"].unique())
    if model not in models:
        raise ValueError(f"{model!r} is not in {run_name}; models: {models}")
    rows = predictions[predictions["model"] == model]
    return pd.concat({label: daily_scores(rows, window).loc[model] for label, window in WINDOWS.items()}, axis=1)


def block_bootstrap_means(values: np.ndarray, block: int, samples: int, rng: np.random.Generator) -> np.ndarray:
    """Means of `samples` circular moving-block resamples of `values` (n,) -> (samples,)."""
    n = len(values)
    block = max(1, min(block, n))
    blocks = -(-n // block)
    starts = rng.integers(0, n, size=(samples, blocks))
    index = (starts[:, :, None] + np.arange(block)) % n
    return values[index.reshape(samples, -1)[:, :n]].mean(axis=1)


def compare(reference: str, candidates: list[str], block_days: int = 7, samples: int = 10_000,
            seed: int = 0) -> pd.DataFrame:
    scores = {spec: daily(spec) for spec in [reference, *candidates]}
    common = sorted(set.intersection(*(set(frame.index) for frame in scores.values())))
    if len(common) < 2:
        raise ValueError("The forecasts share fewer than two issue times")
    rng = np.random.default_rng(seed)
    base = scores[reference].loc[common]
    rows = []
    for spec in candidates:
        frame = scores[spec].loc[common]
        for window in WINDOWS:
            for metric in METRICS:
                difference = (frame[(window, metric)] - base[(window, metric)]).to_numpy(dtype=float)
                if not np.isfinite(difference).all():
                    continue   # e.g. a model without an interval
                means = block_bootstrap_means(difference, block_days, samples, rng)
                low, high = np.percentile(means, [2.5, 97.5])
                rows.append({"candidate": spec.partition("::")[2], "window": window, "metric": metric,
                             "reference": base[(window, metric)].mean(), "score": frame[(window, metric)].mean(),
                             "difference": difference.mean(), "ci_low": low, "ci_high": high,
                             "p_better": float((means < 0).mean()), "days": len(common)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, help="<run_name>::<model>")
    parser.add_argument("--candidate", action="append", required=True, help="<run_name>::<model>, repeatable")
    parser.add_argument("--block-days", type=int, default=7)
    parser.add_argument("--samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--csv", help="also save the table here")
    args = parser.parse_args()
    if args.block_days < 1 or args.samples < 100:
        parser.error("--block-days must be positive and --samples at least 100")
    table = compare(args.reference, args.candidate, args.block_days, args.samples, args.seed)
    print(f"Reference: {args.reference.partition('::')[2]} ({table['days'].iloc[0]} common issue times, "
          f"{args.block_days}-day blocks, {args.samples} resamples; difference < 0 = candidate better)")
    with pd.option_context("display.width", 200, "display.max_columns", None, "display.float_format", "{:.1f}".format):
        print(table.drop(columns="days").to_string(index=False, formatters={"p_better": "{:.3f}".format}))
    if args.csv:
        table.to_csv(args.csv, index=False)
