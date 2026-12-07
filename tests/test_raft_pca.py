import numpy as np
import pandas as pd

from src.raft import RaftRetriever, RaftSettings


def test_previous_runs_pca_fits_only_training_weather(tmp_path):
    hourly = pd.date_range("2024-01-01", periods=14 * 24, freq="h", tz="UTC")
    grid = pd.date_range(hourly[0], periods=4 * len(hourly), freq="15min")
    target = pd.Series(np.arange(len(grid), dtype=float), index=grid)
    split = hourly[9 * 24]
    values = np.arange(len(hourly), dtype=float)
    archive = pd.DataFrame({
        "wind_speed_80m_mean_previous_day1": values,
        "wind_speed_80m_mean_previous_day2": values + 10,
        "wind_direction_120m_mean_previous_day1": values % 360,
        "wind_direction_120m_mean_previous_day2": (values + 45) % 360,
    }, index=hourly)
    path = tmp_path / "previous_runs.parquet"
    archive.to_parquet(path)
    settings = RaftSettings(
        str(path), 5439.18, lambda_=0,
        weather_columns=("wind_speed_80m_mean", "wind_sin_120m_mean", "wind_cos_120m_mean"),
        pca_components=0.95, previous_runs=True,
    )
    original = RaftRetriever(settings, target, "wind", 9, hourly[0], split)
    issue = split + pd.Timedelta(hours=9)
    selected = original.hourly_weather(issue, original.weather_columns)
    speed = selected["wind_speed_80m_mean"]
    assert speed.iloc[15] == archive.loc[speed.index[15], "wind_speed_80m_mean_previous_day1"]
    assert speed.iloc[16] == archive.loc[speed.index[16], "wind_speed_80m_mean_previous_day2"]
    assert original.predict(issue) is not None

    archive.loc[split:, :] += 1000
    archive.to_parquet(path)
    changed = RaftRetriever(settings, target, "wind", 9, hourly[0], split)
    np.testing.assert_allclose(original.weather_pca.scaler.mean_, changed.weather_pca.scaler.mean_)
    np.testing.assert_allclose(original.weather_pca.pca.components_, changed.weather_pca.pca.components_)
    np.testing.assert_allclose(original.beta, changed.beta)
    np.testing.assert_allclose(original.variable_scales, changed.variable_scales)
    values = original.weather_pca.pca.explained_variance_
    np.testing.assert_allclose(original.beta, values / values.sum())
