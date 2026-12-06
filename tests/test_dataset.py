import pandas as pd

import config
from src.dataset import RollingHorizon, training_covariates

ISSUE = pd.Timestamp("2024-01-02T09:00:00Z")


def _weather() -> pd.DataFrame:
    index = pd.date_range("2024-01-01", "2024-01-04", freq="15min", tz="UTC")
    return pd.DataFrame({"a": 0.0, "a_previous_day1": 1.0, "a_previous_day2": 2.0}, index=index)


def test_horizon_covariates_read_day1_up_to_the_lead_limit_then_day2(monkeypatch):
    monkeypatch.setitem(config.OPENMETEO_SOURCES["previous_runs"], "day1_max_lead_hours", 15)
    covariates = RollingHorizon(ISSUE, steps=156, latency_steps=0).covariates(_weather(), ["a"])["a"]

    assert covariates.loc["2024-01-02T09:00:00Z"] == 1.0
    assert covariates.loc["2024-01-03T00:00:00Z"] == 1.0
    assert covariates.loc["2024-01-03T00:15:00Z"] == 2.0
    assert covariates.index[0] == ISSUE and len(covariates) == 156


def test_horizon_covariates_over_given_times_read_day1_before_the_issue_time(monkeypatch):
    monkeypatch.setitem(config.OPENMETEO_SOURCES["previous_runs"], "day1_max_lead_hours", 15)
    context = pd.date_range(ISSUE - pd.Timedelta(hours=1), periods=4, freq="15min")
    covariates = RollingHorizon(ISSUE, steps=156, latency_steps=0).covariates(_weather(), ["a"], context)

    assert covariates.index.equals(context)
    assert (covariates["a"] == 1.0).all()


def test_training_covariates_read_the_run_of_the_daily_issue_cycle(monkeypatch):
    monkeypatch.setitem(config.OPENMETEO_SOURCES["previous_runs"], "day1_max_lead_hours", 15)
    covariates = training_covariates(_weather(), ["a"], "09:00")["a"]

    assert covariates.loc["2024-01-02T08:45:00Z"] == 2.0
    assert covariates.loc["2024-01-02T09:00:00Z"] == 1.0
    assert covariates.loc["2024-01-03T00:00:00Z"] == 1.0
    assert covariates.loc["2024-01-03T00:15:00Z"] == 2.0
    assert covariates.index.equals(_weather().index)
