"""Chronos-2 training inputs with covariates: schema, windows drawn by Chronos, and the backtest covariate check."""
import numpy as np
import pandas as pd
import pytest
import torch

import config
from src import backtest
from src.tuning_data import build_covariate_inputs

COVARIATES = [f"c{k}" for k in range(1, 8)]          # sorted order = row order inside a Chronos group
OFFSET = 100_000                                     # covariate k = time index + k * OFFSET


def synthetic(start="2024-01-01", end="2025-01-01"):
    """Target = time index (0, 1, 2, ...), covariate k = time index + k * OFFSET: values identify their timestamp."""
    index = pd.date_range(start, end, freq="15min", tz="UTC", inclusive="left")
    position = np.arange(len(index), dtype=np.float64)
    target = pd.Series(position, index=index, name="wind_MW")
    weather = pd.DataFrame({name: position + k * OFFSET for k, name in enumerate(COVARIATES, start=1)}, index=index)
    return target, weather


def test_inputs_have_chronos_schema_and_december_windows():
    target, weather = synthetic()
    training, validation, origins = build_covariate_inputs(target, weather, context=96, horizon=24,
                                                           covariates=COVARIATES)
    assert len(training) == 1
    first = training[0]
    assert set(first) == {"target", "past_covariates", "future_covariates"}
    assert first["future_covariates"] == {name: None for name in COVARIATES}
    # training series: TRAIN_START (inclusive) to 1 December 2024 (exclusive)
    assert len(first["target"]) == (pd.Timestamp("2024-12-01", tz="UTC") - pd.Timestamp(config.TRAIN_START)) / pd.Timedelta("15min")
    assert origins[0] == pd.Timestamp("2024-12-01 09:00", tz="UTC")
    assert all(origin.hour == 9 and origin.minute == 0 for origin in origins)
    for window, origin in zip(validation, origins):
        assert len(window["target"]) == 96 + 24
        start = target.index.get_loc(origin) - 96            # first context step
        np.testing.assert_array_equal(window["target"], np.arange(start, start + 120, dtype=np.float32))
        np.testing.assert_array_equal(window["past_covariates"]["c3"], window["target"] + 3 * OFFSET)


def test_held_out_weeks_validate_with_30_days_and_hide_their_forecasts_from_training():
    target, weather = synthetic(start="2024-01-01", end="2025-01-01")
    context, horizon, validation_context = 96, 156, 2880
    training, validation, origins = build_covariate_inputs(target, weather, context, horizon, COVARIATES,
                                                           validation="weeks", validation_context=validation_context)
    # January has no 30-day history in this data; days 1-7 of February to December do
    assert len(origins) == 11 * 7
    assert {(o.month, o.day, o.hour) for o in origins} == {(m, d, 9) for m in range(2, 13) for d in range(1, 8)}
    for window, origin in zip(validation, origins):
        start = target.index.get_loc(origin) - validation_context
        np.testing.assert_array_equal(window["target"], np.arange(start, start + validation_context + horizon,
                                                                  dtype=np.float32))
    # training covers all of 2024; the target is NaN exactly over the validation forecasts, covariates are kept
    series = training[0]["target"]
    assert len(series) == len(target)
    hidden = np.zeros(len(series), dtype=bool)
    for origin in origins:
        first = target.index.get_loc(origin)
        hidden[first:first + horizon] = True
    assert np.isnan(series[hidden]).all() and np.isfinite(series[~hidden]).all()
    np.testing.assert_array_equal(training[0]["past_covariates"]["c3"], target.to_numpy() + 3 * OFFSET)
    first_hidden = target.index.get_loc(pd.Timestamp("2024-03-01 09:00", tz="UTC"))
    last_hidden = target.index.get_loc(pd.Timestamp("2024-03-08 23:45", tz="UTC"))
    assert np.isnan(series[first_hidden:last_hidden + 1]).all()
    assert np.isfinite(series[[first_hidden - 1, last_hidden + 1]]).all()


def test_weeks_loss_keeps_the_real_target_and_marks_the_same_forecasts_in_a_loss_mask():
    target, weather = synthetic(start="2024-01-01", end="2025-01-01")
    args = (target, weather, 96, 156, COVARIATES)
    hidden_training, hidden_validation, hidden_origins = build_covariate_inputs(
        *args, validation="weeks", validation_context=2880)
    training, validation, origins = build_covariate_inputs(*args, validation="weeks-loss", validation_context=2880)
    assert origins == hidden_origins
    for window, hidden_window in zip(validation, hidden_validation):
        np.testing.assert_array_equal(window["target"], hidden_window["target"])
    series = training[0]
    np.testing.assert_array_equal(series["target"], target.to_numpy(dtype=np.float32))   # no gaps
    np.testing.assert_array_equal(series["loss_mask"], np.isnan(hidden_training[0]["target"]))


def test_timestral_weeks_loss_batches_have_real_contexts_and_no_held_out_labels():
    from tuning.train_timestral import covariate_windows, label_windows, training_batch

    values = np.arange(12, dtype=np.float32)
    mask = np.zeros(12, dtype=bool)
    mask[4:7] = True                                     # held-out steps 4, 5, 6
    inputs = {"target": values, "past_covariates": {"c1": values + OFFSET}, "loss_mask": mask}
    context, horizon = 3, 3
    windows, weather, eligible = covariate_windows(inputs, ["c1"], context, horizon)
    labels = label_windows(inputs, context, horizon)
    # window k: context k..k+2, labels k+3..k+5; only k=1 (labels 4, 5, 6) has no label left for the loss
    assert eligible.tolist() == [0, 2, 3, 4, 5, 6]
    batch = training_batch(windows, labels, eligible, context).numpy()
    np.testing.assert_array_equal(batch[:, :context], [values[k:k + 3] for k in (0, 2, 3, 4, 5, 6)])   # no gaps
    np.testing.assert_array_equal(batch[0, context:], [3, np.nan, np.nan])                        # 4, 5 hidden
    np.testing.assert_array_equal(batch[1, context:], [np.nan, np.nan, 7])                     # 5, 6 hidden
    np.testing.assert_array_equal(batch[3, :context], [4, 5, 6])     # held-out values usable as history
    np.testing.assert_array_equal(batch[3, context:], [7, 8, 9])
    np.testing.assert_array_equal(training_batch(windows, None, eligible, context).numpy(), windows[eligible].numpy())
    assert label_windows({"target": values}, context, horizon) is None


def test_missing_values_in_training_period_raise():
    target, weather = synthetic()
    weather.iloc[500, 2] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        build_covariate_inputs(target, weather, context=96, horizon=24, covariates=COVARIATES)


def test_unknown_covariate_raises():
    target, weather = synthetic()
    with pytest.raises(ValueError, match="not in the weather"):
        build_covariate_inputs(target, weather, context=96, horizon=24, covariates=["nope"])


def test_covariate_inputs_read_the_run_of_the_daily_issue_cycle(monkeypatch):
    from src import tuning_data
    from src.dataset import Dataset

    monkeypatch.setitem(config.OPENMETEO_SOURCES["previous_runs"], "day1_max_lead_hours", 15)
    index = pd.date_range("2024-03-01", "2024-03-04", freq="15min", tz="UTC")
    weather = pd.DataFrame({"a": 0.0, "a_previous_day1": 1.0, "a_previous_day2": 2.0}, index=index)
    dataset = Dataset(target=pd.Series(0.0, index=index, name="wind_MW"), weather=weather)
    monkeypatch.setattr("src.dataset.load_dataset", lambda source: dataset)
    monkeypatch.setattr(tuning_data, "check_covariates_complete", lambda *args: None)
    seen = {}
    monkeypatch.setattr(tuning_data, "build_covariate_inputs",
                        lambda target, frame, *args: seen.update(weather=frame) or ([], [], []))

    tuning_data.load_covariate_inputs(96, 156, ["a"])

    assert list(seen["weather"].columns) == ["a"]
    assert seen["weather"]["a"].loc["2024-03-02T08:45:00Z"] == 2.0
    assert seen["weather"]["a"].loc["2024-03-02T09:00:00Z"] == 1.0
    assert seen["weather"]["a"].loc["2024-03-03T00:15:00Z"] == 2.0


def test_timestral_training_sampler_keeps_covariates_aligned_and_skips_empty_windows():
    from tuning.train_timestral import covariate_windows

    values = np.arange(10, dtype=np.float32)
    target = values.copy()
    target[1:6] = np.nan
    windows, weather, eligible = covariate_windows(
        {"target": target, "past_covariates": {"c1": values + OFFSET}}, ["c1"], context=3, horizon=3,
    )
    assert eligible.tolist() == [4]
    np.testing.assert_array_equal(windows[eligible].numpy(), [target[4:10]])
    np.testing.assert_array_equal(weather[eligible, 0].numpy(), [values[4:10] + OFFSET])


def test_timestral_covariates_condition_target_loss_and_backpropagate_with_missing_targets():
    from peft import LoraConfig, get_peft_model
    from timestral import TimestralConfig, TimestralForecaster, TimestralModel

    from tuning.train_timestral import TARGET_MODULES, training_loss

    torch.manual_seed(0)
    model = TimestralModel(TimestralConfig(
        patch_size=8, d_model=32, num_heads=4, mlp_hidden_dim=64,
        block_schedule=("time", "time_variate"), quantile_knots=(0.1, 0.5, 0.9),
        block_size=4, context_length=64,
    ))
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.1)
    adapter = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, target_modules=list(TARGET_MODULES)))
    forecaster = TimestralForecaster(adapter.get_base_model())
    context, horizon = 17, 11  # Exercise padding at both ends of the input.
    batch = torch.randn(2, context + horizon)
    batch[0, 2:5] = torch.nan
    batch[:, context + 1:context + 5] = torch.nan
    weather = torch.randn(2, 2, context + horizon)
    changed = weather.clone()
    changed[:, :, context:] += 10

    loss = training_loss(forecaster, batch, context, weather)
    assert torch.isfinite(loss)
    assert abs((loss - training_loss(forecaster, batch, context, changed)).item()) > 1e-5
    separate = torch.stack([training_loss(forecaster, row[None], context, cov[None])
                            for row, cov in zip(batch, weather)]).mean()
    torch.testing.assert_close(loss, separate)
    loss.backward()
    grads = [p.grad for p in adapter.parameters() if p.requires_grad]
    assert all(grad is not None and torch.isfinite(grad).all() for grad in grads)
    assert any(torch.count_nonzero(grad) for grad in grads)


def test_random_training_windows_cut_target_and_covariates_at_the_same_timestamps():
    """30-day windows drawn by Chronos2Dataset (as in fit) keep target and covariates aligned."""
    from chronos.chronos2.dataset import Chronos2Dataset, DatasetMode

    context, horizon, windows = 2880, 156, 8
    target, weather = synthetic()
    training, _, _ = build_covariate_inputs(target, weather, context, horizon, COVARIATES)
    rows = 1 + len(COVARIATES)
    np.random.seed(0)
    dataset = Chronos2Dataset(inputs=training, context_length=context, prediction_length=horizon,
                              batch_size=windows * rows, output_patch_size=16, min_past=context,
                              mode=DatasetMode.TRAIN)
    batch = next(iter(dataset))

    assert batch["context"].shape == (windows * rows, context)
    assert torch.equal(batch["group_ids"], torch.arange(windows).repeat_interleave(rows))
    for w in range(windows):
        group = slice(w * rows, (w + 1) * rows)
        past, future_target, future_cov = (batch[k][group] for k in ("context", "future_target", "future_covariates"))
        cut = int(past[0, -1]) + 1                       # first forecast step of this window
        assert cut >= context
        np.testing.assert_array_equal(past[0].numpy(), np.arange(cut - context, cut))
        np.testing.assert_array_equal(future_target[0].numpy(), np.arange(cut, cut + horizon))
        assert torch.isnan(future_cov[0]).all()          # the target is not known in the future
        assert torch.isnan(future_target[1:]).all()      # no loss on the covariate rows
        for k in range(1, rows):
            np.testing.assert_array_equal(past[k].numpy(), np.arange(cut - context, cut) + k * OFFSET)
            np.testing.assert_array_equal(future_cov[k].numpy(), np.arange(cut, cut + horizon) + k * OFFSET)


@pytest.mark.parametrize("family, settings_covariates, pca, error", [
    ("chronos2", [], None, "trained with the covariates"),
    ("chronos2", COVARIATES[:3], None, "trained with the covariates"),
    ("chronos2", list(reversed(COVARIATES)), None, "Adapter files missing"),   # Chronos reads by name: any order
    ("timestral_209m", list(reversed(COVARIATES)), None, "Adapter files missing"),  # Timestral: picked by name
    ("timestral_209m", COVARIATES, None, "Adapter files missing"),            # training order: passes the checks
    ("timesfm3", list(reversed(COVARIATES)), None, "Adapter files missing"),        # TimesFM: picked by name
    ("timesfm3", COVARIATES[:3], None, "trained with the covariates"),
    ("timesfm3", COVARIATES, 0.95, "Adapter files missing"),
    ("chronos2", COVARIATES, 0.95, "Adapter files missing"),     # backtest PCA on: the adapter keeps its own setting
])
def test_adapter_trained_with_covariates_needs_the_same_covariates(monkeypatch, tmp_path, family, settings_covariates,
                                                                   pca, error):
    record = {"target": "wind_MW", "covariates": COVARIATES, "backend": "peft",
              "base_checkpoint": config.MODELS_REGISTRY[family]["checkpoint"], "base_revision": "r"}
    monkeypatch.setattr("src.tsfm_runs.available_adapters", lambda: {f"lora:{family}:cov": record})
    monkeypatch.setattr(config, "BACKTEST_RESULTS_DIR", tmp_path)
    settings = backtest.BacktestSettings(covariates=settings_covariates, target_source="wind", pca_components=pca)
    with pytest.raises(ValueError, match=error):
        backtest.load_forecaster(f"lora:{family}:cov", settings)


def test_timestral_adapter_picks_covariates_by_name_in_the_training_order():
    """A Timestral LoRA gets the same input tensor whatever the column order of the request covariates."""
    from src.forecast import ForecastRequest
    from src.models_tsfm import TimestralAdapter

    class Model:
        def forecast(self, context, prediction_length, **covariates):
            self.covariates = covariates
            quantiles = np.zeros((len(context), 1, prediction_length))
            return type("Forecast", (), {"quantile": lambda _, level: quantiles})()

    index = pd.date_range("2025-01-01", periods=8, freq="15min", tz="UTC")
    weather = pd.DataFrame({name: np.arange(8.0) + k * 100 for k, name in enumerate(COVARIATES[:3])}, index=index)

    def known(columns, order):
        adapter = object.__new__(TimestralAdapter)
        adapter.model, adapter.covariate_order = Model(), order
        request = ForecastRequest(issue_time=index[4], forecast_index=index[4:], context=pd.Series(1.0, index=index[:4]),
                                  past_covariates=weather[columns].iloc[:4], future_covariates=weather[columns].iloc[4:])
        adapter._predict_batch([request])
        return adapter.model.covariates["known_covariates"]

    trained = COVARIATES[:3]
    expected = known(trained, trained)
    np.testing.assert_array_equal(expected[0, :, 0], [0, 100, 200])                  # channel k = covariate k
    np.testing.assert_array_equal(known(trained[::-1], trained), expected)           # reversed request: same tensor
    np.testing.assert_array_equal(known(trained[::-1], None)[0, :, 0], [200, 100, 0])  # zero-shot: request order


def tiny_timesfm():
    """A small random TimesFM-3 forecaster: patches 8/16, 2 layers, 32 dims, quantiles 0.1/0.5/0.9."""
    from timesfm3 import ResidualBlockConfig, StackedTransformersConfig, TimesFM3Forecaster, TimesFM3Torch, TransformerConfig
    from timesfm3.torch.timesfm3_forecaster import _ModelConfig

    torch.manual_seed(0)
    model = TimesFM3Torch(
        input_patch_len=8, output_patch_len=16, quantiles=[0.1, 0.5, 0.9],
        residual_block_config=ResidualBlockConfig(hidden_dims=32, output_dims=32, use_bias=False, activation="relu"),
        transformer_config=StackedTransformersConfig(num_layers=2, transformer=TransformerConfig(
            model_dims=32, hidden_dims=32, num_heads=4, attention_norm="rms", feedforward_norm="rms", qk_norm="rms",
            use_bias=False, use_rope_seq=True, use_rope_var=False, ff_activation="relu", deterministic=True)),
    )
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.1)
    forecaster = object.__new__(TimesFM3Forecaster)
    forecaster.config = _ModelConfig(input_patch_length=8, output_patch_length=16, quantiles=[0.1, 0.5, 0.9],
                                     median_quantile_index=1, device="cpu")
    forecaster.device, forecaster.model = torch.device("cpu"), model.eval()
    return forecaster


@pytest.mark.parametrize("with_covariates", [False, True])
def test_timesfm_training_forecast_matches_predict_batch(with_covariates):
    """The differentiable training path builds the same decode() inputs as the public inference call."""
    from tuning.train_timesfm import forecast_quantiles

    forecaster = tiny_timesfm()
    context, horizon = 37, 21          # context not a multiple of the patch, horizon not of the output patch
    rng = np.random.default_rng(0)
    history = rng.normal(size=(3, context)) * 50 + 100
    history[1, :5] = np.nan            # leading gap: trimmed and padded as in predict_batch
    history[2, 10:13] = np.nan         # inner gap: interpolated
    weather = rng.normal(size=(3, 2, context + horizon)) if with_covariates else None
    with torch.no_grad():
        trained = forecast_quantiles(forecaster, history, horizon, weather).numpy()
    covariates = {} if weather is None else {"past_future_covariates": list(weather)}
    public = np.stack([output.quantiles for output in forecaster.predict_batch(
        list(history), horizon=horizon, return_quantiles=True, sort_quantiles=False, **covariates)])
    assert trained.shape == (3, horizon, 3)
    np.testing.assert_allclose(trained, public, rtol=1e-5, atol=1e-4)


def test_timesfm_covariates_condition_target_loss_and_backpropagate_with_missing_targets():
    from peft import LoraConfig, get_peft_model

    from tuning.train_timesfm import lora_targets, training_loss

    forecaster = tiny_timesfm()
    adapter = get_peft_model(forecaster.model, LoraConfig(r=2, lora_alpha=4, target_modules=lora_targets("all", True)))
    forecaster.model = adapter.get_base_model()
    adapter.train()
    context, horizon = 32, 20
    batch = torch.randn(2, context + horizon, dtype=torch.float64) * 30 + 200
    batch[0, 2:5] = torch.nan
    batch[:, context + 1:context + 5] = torch.nan            # missing labels: left out of the loss
    weather = torch.randn(2, 2, context + horizon)
    changed = weather.clone()
    changed[:, :, context:] += 10

    loss = training_loss(forecaster, batch, context, weather)
    assert torch.isfinite(loss)
    assert abs((loss - training_loss(forecaster, batch, context, changed)).item()) > 1e-5
    separate = torch.stack([training_loss(forecaster, row[None], context, cov[None])
                            for row, cov in zip(batch, weather)]).mean()
    torch.testing.assert_close(loss, separate)
    scaled = batch * 1000                                      # the loss does not depend on the units of the target
    torch.testing.assert_close(training_loss(forecaster, scaled, context, weather), loss, rtol=1e-3, atol=1e-5)
    loss.backward()
    grads = [p.grad for p in adapter.parameters() if p.requires_grad]
    assert grads and all(grad is not None and torch.isfinite(grad).all() for grad in grads)
    assert any(torch.count_nonzero(grad) for grad in grads)
    assert all(p.grad is None for name, p in adapter.named_parameters() if "lora_" not in name)


def test_timesfm_adapter_picks_covariates_by_name_in_the_training_order():
    """A TimesFM-3 LoRA gets the same covariate arrays whatever the column order of the request covariates."""
    from src.forecast import ForecastRequest
    from src.models_tsfm import TimesFMAdapter

    class Model:
        config = type("Config", (), {"quantiles": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]})()

        def predict_batch(self, contexts, horizon, return_quantiles, **covariates):
            self.covariates = covariates
            return [type("Output", (), {"quantiles": np.zeros((horizon, 9))})() for _ in contexts]

    index = pd.date_range("2025-01-01", periods=8, freq="15min", tz="UTC")
    weather = pd.DataFrame({name: np.arange(8.0) + k * 100 for k, name in enumerate(COVARIATES[:3])}, index=index)

    def known(columns, order):
        adapter = object.__new__(TimesFMAdapter)
        adapter.model, adapter.covariate_order = Model(), order
        request = ForecastRequest(issue_time=index[4], forecast_index=index[4:], context=pd.Series(1.0, index=index[:4]),
                                  past_covariates=weather[columns].iloc[:4], future_covariates=weather[columns].iloc[4:])
        adapter._predict_batch([request])
        return adapter.model.covariates["past_future_covariates"][0]

    trained = COVARIATES[:3]
    expected = known(trained, trained)
    np.testing.assert_array_equal(expected[:, 0], [0, 100, 200])                     # channel k = covariate k
    np.testing.assert_array_equal(known(trained[::-1], trained), expected)           # reversed request: same arrays
    np.testing.assert_array_equal(known(trained[::-1], None)[:, 0], [200, 100, 0])   # zero-shot: request order


def test_pca_training_inputs_use_the_components_the_backtest_fits():
    from src.pca import fit_covariate_pca

    target, weather = synthetic()
    rng = np.random.default_rng(0)
    weather = pd.DataFrame(rng.normal(size=weather.shape), index=weather.index, columns=weather.columns)
    summary = {}
    training, validation, _ = build_covariate_inputs(target, weather, 96, 156, COVARIATES, validation="weeks",
                                                     validation_context=2880, pca_components=3, pca_summary=summary)
    assert list(training[0]["past_covariates"]) == ["pc_1", "pc_2", "pc_3"]
    assert training[0]["future_covariates"] == {f"pc_{k}": None for k in (1, 2, 3)}
    assert summary["components"] == 3 and 0 < summary["explained_variance"] < 1
    # the backtest fits the PCA in Forecaster.fit on weather.loc[train_start:train_end - STEP, covariates]
    train = slice(pd.Timestamp(config.TRAIN_START), pd.Timestamp(config.TRAIN_END) - pd.Timedelta("15min"))
    expected = fit_covariate_pca(3, weather.loc[train, COVARIATES]).transform(weather[COVARIATES])
    np.testing.assert_allclose(training[0]["past_covariates"]["pc_2"], expected["pc_2"].to_numpy(), rtol=1e-5,
                               atol=1e-5)
    assert len(validation[0]["past_covariates"]) == 3


def test_parse_pca_components():
    from src.pca import parse_pca_components

    assert parse_pca_components("none") is None
    assert parse_pca_components("3") == 3 and isinstance(parse_pca_components("3"), int)
    assert parse_pca_components("0.95") == 0.95
    for bad in ("0", "1.5", "-2"):
        with pytest.raises(ValueError):
            parse_pca_components(bad)


@pytest.mark.parametrize("family", ["timestral_209m", "timesfm3"])
@pytest.mark.parametrize("recorded", [None, 0.95])
def test_adapter_uses_its_recorded_pca_setting_not_the_backtest_one(monkeypatch, tmp_path, recorded, family):
    """Adapters trained on raw covariates must never get principal components (and vice versa)."""
    record = {"target": "wind_MW", "covariates": COVARIATES, "backend": "peft", "pca_components": recorded,
              "base_checkpoint": config.MODELS_REGISTRY[family]["checkpoint"], "base_revision": "r"}
    run_dir = tmp_path / "finetuning" / family / "cov"
    (run_dir / "finetuned-ckpt").mkdir(parents=True)
    (run_dir / "finetuned-ckpt" / "adapter.safetensors").write_bytes(b"x")
    monkeypatch.setattr("src.tsfm_runs.available_adapters", lambda: {f"lora:{family}:cov": record})
    monkeypatch.setattr(config, "BACKTEST_RESULTS_DIR", tmp_path)
    trainer = {"timestral_209m": "tuning.train_timestral", "timesfm3": "tuning.train_timesfm"}[family]
    monkeypatch.setattr(f"{trainer}.load_lora_run", lambda run_dir, device: object())

    class Fake:
        def __init__(self, **options):
            self.options = options

    monkeypatch.setitem(__import__("src.models_tsfm", fromlist=["TSFM_ADAPTERS"]).TSFM_ADAPTERS, family, Fake)
    for setting in (None, 0.95, 2):
        settings = backtest.BacktestSettings(covariates=COVARIATES, target_source="wind", pca_components=setting,
                                             device="cpu")
        forecaster = backtest.load_forecaster(f"lora:{family}:cov", settings)
        assert forecaster.options["pca_components"] == recorded
        assert forecaster.covariate_order == COVARIATES


def test_covariate_sets_are_ordered_and_leave_out_the_previous_runs():
    from src.tuning_data import covariate_columns

    columns = ["wind_speed_80m_mean", "temperature_2m_std", "weather_wind_speed_80m_mean",
               "weather_wind_speed_80m_mean_previous_day1", "weather_wind_speed_80m_mean_previous_day2",
               "weather_pressure_msl_max", "wind_sin_120m_mean"]
    assert covariate_columns("none", columns) == []
    assert covariate_columns("config", columns) == list(config.TSFM_COVARIATES["wind"])
    dwd = ["temperature_2m_std", "wind_sin_120m_mean", "wind_speed_80m_mean"]
    assert covariate_columns("dwd", columns) == dwd
    assert covariate_columns("dwd", list(reversed(columns))) == dwd                    # order does not follow input
    assert covariate_columns("all", columns) == dwd + ["weather_pressure_msl_max", "weather_wind_speed_80m_mean"]
    with pytest.raises(ValueError):
        covariate_columns("everything", columns)


def test_covariate_gaps_raise():
    from src.tuning_data import check_covariates_complete

    _, weather = synthetic()
    check_covariates_complete(weather, COVARIATES, "2024-01-01T00:00:00Z", "2025-01-01T00:00:00Z")
    weather.iloc[100, 3] = np.nan
    with pytest.raises(ValueError, match=COVARIATES[3]):
        check_covariates_complete(weather, COVARIATES, "2024-01-01T00:00:00Z", "2025-01-01T00:00:00Z")


@pytest.mark.parametrize("family", ["timestral_209m", "timesfm3"])
def test_pca_adapter_gets_the_components_of_its_training_order(family):
    """With a PCA the model inputs are pc_1..pc_k, fitted on the raw covariates in the adapter's training order."""
    from src.forecast import ForecastRequest
    from src.models_tsfm import TimesFMAdapter, TimestralAdapter
    from src.pca import fit_covariate_pca

    class Model:
        config = type("Config", (), {"quantiles": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]})()

        def predict_batch(self, contexts, horizon, return_quantiles, **covariates):
            self.covariates = covariates
            return [type("Output", (), {"quantiles": np.zeros((horizon, 9))})() for _ in contexts]

        def forecast(self, context, prediction_length, **covariates):
            self.covariates = covariates
            quantiles = np.zeros((len(context), 1, prediction_length))
            return type("Forecast", (), {"quantile": lambda _, level: quantiles})()

    target, weather = synthetic()
    rng = np.random.default_rng(1)
    weather = pd.DataFrame(rng.normal(size=weather.shape), index=weather.index, columns=weather.columns)
    trained = COVARIATES[:4]
    adapter = object.__new__({"timestral_209m": TimestralAdapter, "timesfm3": TimesFMAdapter}[family])
    adapter.model, adapter.covariate_order, adapter.pca_components = Model(), trained, 2
    adapter.batch_size, adapter.inference_seconds = 8, 0.0
    adapter.fit(target, weather[trained[::-1]])                    # the backtest passes its own column order
    issue = weather.index[200]
    request = ForecastRequest(issue, weather.index[200:204], target.iloc[100:200],
                              past_covariates=weather[trained[::-1]].iloc[100:200],
                              future_covariates=weather[trained[::-1]].iloc[200:204])
    adapter.predict([request])

    components = fit_covariate_pca(2, weather[trained]).transform(weather[trained])
    if family == "timesfm3":
        sent = adapter.model.covariates["past_future_covariates"][0]
    else:
        sent = adapter.model.covariates["known_covariates"][0]
    np.testing.assert_allclose(sent, components.iloc[100:204].to_numpy().T, rtol=1e-5, atol=1e-5)
