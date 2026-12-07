"""Compare RAFT's fixed weather distance with PCA on common validation issues."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.forecast import STEP
from src.raft import HORIZON_HOURS, WEATHER_WEIGHTS, WIND_PREVIOUS_RUN_COLUMNS, RaftRetriever, RaftSettings
from src.datasource import cache_path


def evaluate(archive: Path, pca_weather: Path | None, start: pd.Timestamp, end: pd.Timestamp,
             thresholds: list[float], nominal_power: float) -> None:
    """Fit weather representations before start and score complete, matched daily forecasts."""
    if not pd.Timestamp(config.TRAIN_START) < start < end:
        raise ValueError("Provide a validation period after the configured training start")
    regions = config.ELIA_SOURCES["wind"]["regions"]
    wind = cache_path("wind", config.DATA_START, config.DATA_END, config.RESOLUTIONCODE)
    regional = pd.read_parquet(wind, columns=regions)
    regional.index = pd.to_datetime(regional.index, utc=True)
    target = regional.sum(axis=1, min_count=1).sort_index().asfreq(STEP)
    target = target.loc[target.index < end]
    issue_hour = 9
    daily = pd.date_range(start.normalize(), end.normalize(), freq="D")
    issues = daily + pd.Timedelta(hours=issue_hour)
    horizon = pd.Timedelta(hours=HORIZON_HOURS)
    issues = issues[(issues >= start) & (issues + horizon <= end)]
    baseline = RaftSettings(str(archive), nominal_power, lambda_=0, neighbors=20, temperature=0.05)
    variants = {"fixed": baseline}
    feature_sets = {"5": tuple(WEATHER_WEIGHTS["wind"])}
    if pca_weather:
        variants["fixed Previous Runs"] = replace(baseline, weather_archive=str(pca_weather), previous_runs=True)
        feature_sets["17"] = WIND_PREVIOUS_RUN_COLUMNS
    else:
        feature_sets["7"] = tuple(config.TSFM_COVARIATES["wind"])
    for count, columns in feature_sets.items():
        for threshold in thresholds:
            variants[f"PCA {count} cov. {threshold:g}"] = replace(
                baseline, weather_archive=str(pca_weather or archive), weather_columns=columns,
                pca_components=threshold, previous_runs=pca_weather is not None,
            )

    frames = {}
    for name, settings in variants.items():
        retriever = RaftRetriever(settings, target, "wind", issue_hour, pd.Timestamp(config.TRAIN_START), start)
        if retriever.weather_pca is not None:
            fitted = retriever.weather_pca.pca
            print(f"{name}: {fitted.n_components_}/{len(retriever.weather_columns)} components, "
                  f"{fitted.explained_variance_ratio_.sum():.2%} variance explained")
            print("  Component weights:", np.round(retriever.beta, 4))
            for i, (variance, loadings) in enumerate(
                zip(fitted.explained_variance_ratio_, fitted.components_, strict=True), start=1
            ):
                strongest = np.argsort(-np.abs(loadings))[:3]
                names = ", ".join(f"{retriever.weather_columns[j]} ({loadings[j]:+.2f})" for j in strongest)
                print(f"  PC{i}: {variance:.2%} variance | {names}")
        scores = []
        for issue in issues.intersection(target.index):
            result = retriever.predict(issue)
            if result is None:
                continue
            point = result.quantiles["q50"]
            actual = target.reindex(point.index)
            if not np.isfinite(actual).all():
                continue
            squared = (point - actual) ** 2
            next_day = issue.normalize() + pd.Timedelta(days=1)
            d1 = squared[squared.index.normalize() == next_day]
            scores.append((issue, np.sqrt(d1.mean()), np.sqrt(squared.mean())))
        frames[name] = pd.DataFrame(scores, columns=["issue", "D+1", "39h"]).set_index("issue")
        print(f"{name}: {len(scores)} valid issues")
    paired = pd.concat(frames, axis=1, join="inner")
    if paired.empty:
        raise ValueError("No common validation issues")
    print(f"Mean daily RMSE (MW) on {len(paired)} common issues")
    print(paired.mean().unstack().round(2).to_string())
    d1 = paired.xs("D+1", axis=1, level=1)
    print("Monthly D+1 differences versus fixed (MW)")
    print(d1.sub(d1["fixed"], axis=0).groupby(d1.index.strftime("%Y-%m")).mean().round(2).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Issue-indexed ECMWF archive for the five-variable baseline")
    parser.add_argument("--previous-runs", type=Path, help="Wind statistics Parquet from the colleague's Previous Runs pipeline")
    parser.add_argument("--start", default="2024-06-01")
    parser.add_argument("--end", default="2025-01-01", help="Exclusive end of both evaluation issues and observed labels")
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.90, 0.95])
    parser.add_argument("--nominal-power", type=float, default=5439.18)
    args = parser.parse_args()
    if any(not 0 < threshold < 1 for threshold in args.thresholds):
        parser.error("Variance thresholds must be between zero and one")
    evaluate(args.archive, args.previous_runs, pd.to_datetime(args.start, utc=True),
             pd.to_datetime(args.end, utc=True), args.thresholds, args.nominal_power)
