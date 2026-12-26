"""Check the shared backtest boundary without requiring a second Python environment."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import config
from src.backtest import BacktestSettings, load_forecaster
from src.forecast import ForecastRequest
from src.tsfm_runs import available_adapters


def test_moirai_requires_separate_interpreter(monkeypatch):
    monkeypatch.delenv("MOIRAI_PYTHON", raising=False)
    with pytest.raises(ValueError, match="MOIRAI_PYTHON"):
        load_forecaster("moirai", BacktestSettings())


def test_moirai_adapter_uses_training_order_and_trims_latency(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "BACKTEST_RESULTS_DIR", tmp_path)
    monkeypatch.setenv("MOIRAI_PYTHON", sys.executable)
    run = tmp_path / "finetuning" / "moirai" / "trial"
    run.mkdir(parents=True)
    (run / "adapter.safetensors").write_bytes(b"test")
    model = config.MODELS_REGISTRY["moirai"]
    record = dict(base_checkpoint=model["checkpoint"], base_revision=model["revision"],
                  adapter_path="adapter.safetensors", target="wind_MW", patch_size=32,
                  reloaded_validation={"rmse": 1.0}, covariates=["a", "b"])
    path = run / "run.json"
    path.write_text(json.dumps(record))
    assert not available_adapters()
    record["weather_source"] = "previous_runs"
    path.write_text(json.dumps(record))
    adapter = load_forecaster("lora:moirai:trial", BacktestSettings(covariates=["b", "a"]))
    times = pd.date_range("2025-06-01", periods=6, freq="15min", tz="UTC")
    weather = pd.DataFrame({"b": np.arange(6), "a": np.arange(6) + 10}, index=times)
    request = ForecastRequest(times[4], times[4:], pd.Series([1., 2., 3.], index=times[:3]),
                              weather.iloc[:3], weather.iloc[3:])

    def worker(command, **kwargs):
        assert command[2] == "src.moirai_worker"
        assert command[-2:] == ["--adapter", str(run / "adapter.safetensors")]
        with np.load(command[3]) as inputs:
            np.testing.assert_array_equal(inputs["weather"][0], weather[["a", "b"]].to_numpy())
        np.savez(command[4], quantiles=np.arange(9).reshape(1, 3, 3), packages="{}")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("src.models_tsfm.subprocess.run", worker)
    result = adapter.predict([request])[0]
    assert result.quantiles["q50"].tolist() == [4, 5]
