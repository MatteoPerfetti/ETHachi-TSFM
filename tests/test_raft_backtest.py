import sys

import numpy as np
import pandas as pd
import pytest
import requests

import config
import main
from scripts import build_raft_weather
from src import backtest
from src.backtest import BacktestSettings, run_backtest, save_backtest, load_backtest
from src.dataset import Dataset
from src.forecast import ForecastResult, STEP
from src.metrics import summary
from src.raft import RaftSettings, WEATHER_WEIGHTS
from src.raft_archive import prepare_raft_archive
from src.raft_calibration import HORIZON, RollingRaftCalibration


def test_main_selects_cli_raft_or_streamlit(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(main, "run", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(sys, "argv", ["main.py"])
    assert main.main() == 0
    assert calls[-1] == {"reuse": False, "raft": None}
    archive = tmp_path / "weather.parquet"
    archive.touch()
    monkeypatch.setattr(sys, "argv", ["main.py", "--raft", "--raft-archive", str(archive), "--reuse"])
    assert main.main() == 0
    assert calls[-1]["reuse"] and calls[-1]["raft"].weather_archive == str(archive)
    monkeypatch.setattr(main, "prepare_raft_archive", lambda path, **kwargs: archive if path is None else path)
    monkeypatch.setattr(sys, "argv", ["main.py", "--raft"])
    assert main.main() == 0
    assert calls[-1]["raft"].weather_archive == str(archive)
    monkeypatch.setattr(main.subprocess, "call", lambda command: calls.append(command) or 0)
    monkeypatch.setattr(sys, "argv", ["main.py", "--streamlit"])
    assert main.main() == 0
    assert calls[-1][:4] == [sys.executable, "-m", "streamlit", "run"]
    assert calls[-1][4].endswith("app.py")


def test_raft_automatic_archive_uses_provider_bounds_and_local_cache(tmp_path, monkeypatch):
    default = tmp_path / "weather.parquet"
    monkeypatch.setattr(config, "RAFT_WEATHER_ARCHIVE", default)
    downloads = []

    def build(start, end, path):
        downloads.append((start, end, path))
        path.touch()

    monkeypatch.setattr(build_raft_weather, "build_raft_weather_archive", build)
    options = dict(target="wind", train_start="2024-03-01T00:00Z", test_end="2025-01-03T21:00Z", issue_time="09:00")
    first = prepare_raft_archive(None, **options)
    assert prepare_raft_archive(None, **options) == first
    assert downloads == [("2024-03-14T09:00:00+00:00", "2025-01-03T15:00:00+00:00", first)]
    assert prepare_raft_archive(None, **(options | {"test_end": "2025-01-04T00:00Z"})) != first
    with pytest.raises(ValueError, match="does not exist"):
        prepare_raft_archive(default, **options)
    default.touch()
    assert prepare_raft_archive(default, **options) == default
    assert prepare_raft_archive(None, **options) == default
    assert len(downloads) == 2


def test_failed_raft_download_does_not_publish_partial_parquet(tmp_path, monkeypatch):
    def build_run(self, run, issues):
        if run.hour == 12:
            raise requests.Timeout("network error")
        return [pd.DataFrame({"issue_time": issues})]

    monkeypatch.setattr(build_raft_weather._RaftWeatherDownloader, "build", build_run)
    output = tmp_path / "weather.parquet"
    with pytest.raises(ValueError, match="Retry to resume"):
        build_raft_weather.build_raft_weather_archive("2025-01-01T09:00Z", "2025-01-01T21:00Z", output)
    assert not output.exists()


def test_calibration_waits_until_the_full_horizon_has_completed():
    issue = pd.Timestamp("2025-01-01 09:00Z")
    index = pd.date_range(issue, periods=4 * 156, freq=STEP)
    target = pd.Series(1000.0, index=index)
    target.loc[target.index < issue + HORIZON] = 95.0
    calibration = RollingRaftCalibration(target)

    def point(origin):
        dates = pd.date_range(origin, periods=156, freq=STEP)
        return ForecastResult("RAFT", origin, pd.DataFrame({"q10": np.nan, "q50": 100., "q90": np.nan}, index=dates))

    assert calibration.calibrate(point(issue)) is None
    assert calibration.calibrate(point(issue + HORIZON - STEP)) is None
    at_completion = calibration.calibrate(point(issue + HORIZON))
    np.testing.assert_array_equal(at_completion.quantiles.to_numpy(), np.tile([95., 100., 100.], (156, 1)))


def test_run_backtest_option_produces_paired_probabilistic_forecasts(tmp_path, monkeypatch):
    class FakeTSFM:
        name = "TSFM"
        min_context = 1
        max_context = None
        uses_covariates = False

        def fit(self, target, weather):
            pass

        def predict(self, requests):
            return [ForecastResult(self.name, request.issue_time, pd.DataFrame(
                {"q10": 450., "q50": 500., "q90": 550.}, index=request.forecast_index)) for request in requests]

    monkeypatch.setattr(backtest, "load_forecaster", lambda key, settings: FakeTSFM())
    grid = pd.date_range("2024-12-20", "2025-01-22", freq=STEP, tz="UTC")
    target = pd.Series(500 + np.arange(len(grid)) / 30, index=grid)
    dataset = Dataset(target, pd.DataFrame(index=grid))
    issue_times = pd.date_range("2024-12-24 03:00", "2025-01-20 21:00", freq="6h", tz="UTC")
    rows = []
    for position, issue in enumerate(issue_times):
        lead = np.arange(39)
        frame = pd.DataFrame({"issue_time": issue, "timestamp": pd.date_range(issue, periods=39, freq="h")})
        for column in WEATHER_WEIGHTS["wind"]:
            frame[column] = position + np.sin((lead + position) / 10)
        rows.append(frame)
    archive = tmp_path / "weather.parquet"
    pd.concat(rows).to_parquet(archive, index=False)
    options = dict(train_start="2024-12-20T00:00Z", train_end="2025-01-15T00:00Z",
                   test_start="2025-01-15T00:00Z", test_end="2025-01-19T00:00Z", covariates=[],
                   target_source="wind", context_steps=14 * 96, horizon_steps=156, latency_steps=0)
    off = run_backtest(dataset, ["chronos2"], BacktestSettings(**options))
    settings = BacktestSettings(**options, raft=RaftSettings(str(archive)))
    on = run_backtest(dataset, ["chronos2"], settings)
    assert set(off.predictions.model) == {"TSFM"}
    assert set(on.predictions.model) == {"TSFM", "RAFT", "TSFM + RAFT"}
    assert not on.skipped
    pd.testing.assert_frame_equal(off.predictions, on.predictions[on.predictions.model.eq("TSFM")].reset_index(drop=True))
    columns = ["q10", "q50", "q90"]
    raft = on.predictions[on.predictions.model.eq("RAFT")][columns].to_numpy()
    assert np.isfinite(raft).all() and (np.diff(raft, axis=1) >= 0).all()
    np.testing.assert_allclose(on.predictions[on.predictions.model.eq("TSFM + RAFT")][columns],
                               0.75 * off.predictions[columns].to_numpy() + 0.25 * raft)
    assert np.isfinite(summary(on.predictions, "all")["Winkler80"]).all()
    assert off.settings.run_name != settings.run_name
    save_backtest(on, tmp_path)
    frame, metadata = load_backtest(settings.run_name, tmp_path)
    pd.testing.assert_frame_equal(frame, on.predictions)
    assert metadata["settings"]["raft"]["gamma"] == 0.75
