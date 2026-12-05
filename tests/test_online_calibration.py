"""Band calibration test script (experiments/online_calibration.py): averaging, rescaling, no look-ahead."""
import numpy as np
import pandas as pd
import pytest

from experiments import online_calibration as oc


def forecasts(days: pd.DatetimeIndex, models=(oc.TIMESTRAL, oc.CHRONOS), half_width=None, seed=0) -> pd.DataFrame:
    """Two models, one 09:00 origin per day, 156 steps; actual = 1000 + noise, bands q50 -/+ half_width."""
    rng = np.random.default_rng(seed)
    rows = []
    for day in days:
        issue = day + pd.Timedelta(hours=9)
        times = pd.date_range(issue, periods=156, freq="15min")
        actual = 1000 + rng.normal(0, 100, len(times))
        for i, model in enumerate(models):
            width = (half_width or {}).get(day, 100.0)
            q50 = np.full(len(times), 1000.0 + 10 * i)
            rows.append(pd.DataFrame({"issue_time": issue, "timestamp": times, "lead_step": np.arange(len(times)),
                                      "model": model, "q10": q50 - width, "q50": q50, "q90": q50 + width,
                                      "actual": actual}))
    return pd.concat(rows, ignore_index=True)


def scored(days, **kwargs) -> pd.DataFrame:
    return oc.with_scores(oc.average(forecasts(days, **kwargs)))


def test_average_is_the_mean_of_the_two_models_quantiles():
    data = forecasts(pd.date_range("2025-01-01", periods=2, freq="D", tz="UTC"))
    mean = oc.average(data)
    assert len(mean) == 2 * 156
    assert np.allclose(mean["q50"], 1005.0) and np.allclose(mean["q90"] - mean["q50"], 100.0)


def test_lead_blocks_split_the_issue_day_from_d_plus_1():
    rows = scored(pd.date_range("2025-01-01", periods=1, freq="D", tz="UTC"))
    assert (rows["block"] == "issue day").sum() == 60          # 09:00 to 23:45
    assert (rows["block"] == "D+1").sum() == 96


def test_fixed_factor_brings_each_side_to_ten_percent_outside():
    history = scored(pd.date_range("2024-02-01", periods=40, freq="D", tz="UTC"))
    test = scored(pd.date_range("2025-01-01", periods=40, freq="D", tz="UTC"), seed=1)
    calibrated = oc.calibrate(test, oc.daily_factors(history, test), oc.NAME_A)
    below = (calibrated["actual"] < calibrated["q10"]).mean()
    above = (calibrated["actual"] > calibrated["q90"]).mean()
    assert below == pytest.approx(0.10, abs=0.02) and above == pytest.approx(0.10, abs=0.02)
    assert np.allclose(calibrated["q50"], test["q50"])          # the median is never moved


def test_fixed_factors_ignore_the_test_period():
    history = scored(pd.date_range("2024-02-01", periods=20, freq="D", tz="UTC"))
    days = pd.date_range("2025-01-01", periods=12, freq="D", tz="UTC")
    first = oc.daily_factors(history, scored(days, seed=1))
    second = oc.daily_factors(history, scored(days, seed=2, half_width={d: 20.0 for d in days}))
    pd.testing.assert_frame_equal(first, second)


# Variant C (commented out in experiments/online_calibration.py): uncomment together with adaptive_factors.
#
# def test_adaptive_factors_use_only_forecasts_closed_before_the_issue_day():
#     """Changing the bands from day k on must leave the factors of days up to k + 1 unchanged."""
#     history = scored(pd.date_range("2024-02-01", periods=20, freq="D", tz="UTC"))
#     days = pd.date_range("2025-01-01", periods=12, freq="D", tz="UTC")
#     changed_from = days[6]
#     first = oc.adaptive_factors(history, scored(days, seed=1))
#     second = oc.adaptive_factors(history, scored(days, seed=1, half_width={d: 20.0 for d in days[6:]}))
#     safe = first.index <= changed_from + pd.Timedelta(days=oc.CLOSED_AFTER_DAYS - 1)
#     pd.testing.assert_frame_equal(first[safe], second[safe])
#     assert not np.allclose(first[~safe].to_numpy(), second[~safe].to_numpy())
#
#
# def test_adaptive_factor_grows_when_too_many_values_fall_outside():
#     history = scored(pd.date_range("2024-02-01", periods=20, freq="D", tz="UTC"))
#     days = pd.date_range("2025-01-01", periods=30, freq="D", tz="UTC")
#     factors = oc.adaptive_factors(history, scored(days, seed=1, half_width={d: 30.0 for d in days}))
#     assert (factors.iloc[-1] > factors.iloc[0]).all()
