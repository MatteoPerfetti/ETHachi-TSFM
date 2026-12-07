"""Retrieval forecasts from production and archived, issue-time weather forecasts."""
from dataclasses import dataclass
from functools import cached_property
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from src.features import encode_directions
from src.forecast import QUANTILE_COLUMNS, STEP, ForecastResult

CONTEXT_HOURS = 72
HORIZON_HOURS = 39
PREVIOUS_DAY1_MAX_LEAD_HOURS = 15
WIND_PREVIOUS_RUN_COLUMNS = (
    "temperature_2m_mean", "relative_humidity_2m_mean", "pressure_msl_mean", "surface_pressure_mean",
    "wind_speed_10m_mean", "wind_speed_80m_mean", "wind_speed_120m_mean", "wind_speed_180m_mean",
    "wind_sin_10m_mean", "wind_cos_10m_mean", "wind_sin_80m_mean", "wind_cos_80m_mean",
    "wind_sin_120m_mean", "wind_cos_120m_mean", "wind_sin_180m_mean", "wind_cos_180m_mean",
    "wind_gusts_10m_mean",
)
STRIDE_HOURS = 6
STEPS_PER_HOUR = int(pd.Timedelta(hours=1) / STEP)
RAFT_NAME = "RAFT"
WEATHER_WEIGHTS = {
    "solar": {
        "weather_direct_radiation": 0.52,
        "weather_diffuse_radiation": 0.26,
        "weather_direct_normal_irradiance": 0.22,
    },
    "wind": {
        "wind_speed_80m_mean": 0.32,
        "wind_speed_120m_mean": 0.26,
        "wind_speed_180m_mean": 0.19,
        "wind_speed_10m_mean": 0.13,
        "wind_gusts_10m_mean": 0.10,
    },
}


@dataclass(frozen=True)
class RaftSettings:
    weather_archive: str
    nominal_power_mw: float = 5439.18
    alpha: float = 0.5
    lambda_: float = 0.0
    gamma: float = 0.75
    neighbors: int = 20
    temperature: float = 0.05
    weather_pearson_weight: float = 0.25
    uniform_weather_weights: bool = False
    weather_columns: tuple[str, ...] | None = None
    pca_components: int | float | None = None
    previous_runs: bool = False
    calibration_archive: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "weather_archive", str(self.weather_archive))
        if self.calibration_archive is not None:
            object.__setattr__(self, "calibration_archive", str(self.calibration_archive))
        if self.pca_components is None and self.weather_columns is not None:
            raise ValueError("Custom weather columns require PCA")
        for value, name in ((self.alpha, "alpha"), (self.lambda_, "lambda"), (self.gamma, "gamma"),
                            (self.weather_pearson_weight, "weather Pearson weight")):
            if not 0 <= value <= 1:
                raise ValueError(f"RAFT {name} must be in [0, 1]")
        if self.neighbors not in (10, 15, 20):
            raise ValueError("RAFT neighbors must be 10, 15 or 20")
        for value, name in ((self.nominal_power_mw, "nominal power"), (self.temperature, "temperature")):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"RAFT {name} must be finite and positive")

    @cached_property
    def archive_digest(self) -> str:
        with Path(self.weather_archive).open("rb") as archive:
            return file_digest(archive, "sha256").hexdigest()

    @cached_property
    def calibration_digest(self) -> str | None:
        if self.calibration_archive is None:
            return None
        with Path(self.calibration_archive).open("rb") as archive:
            return file_digest(archive, "sha256").hexdigest()


def production_distance(query: np.ndarray, keys: np.ndarray, nominal_power: float, alpha: float) -> np.ndarray:
    """Pearson shape distance and capacity-normalized level distance on 15-minute MW."""
    shape, level = _production_components(query, keys, nominal_power)
    return alpha * shape + (1 - alpha) * level


def _production_components(query: np.ndarray, keys: np.ndarray, nominal_power: float) -> tuple[np.ndarray, np.ndarray]:
    centered_query = query - query.mean()
    centered_keys = keys - keys.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(centered_query) * np.linalg.norm(centered_keys, axis=1)
    # Undefined Pearson is neutral, except that identical constant profiles have distance zero.
    correlation = (keys == query).all(axis=1).astype(float)
    defined = (np.ptp(query) > 0) & (np.ptp(keys, axis=1) > 0) & (norm > 0)
    np.divide(centered_keys @ centered_query, norm, out=correlation, where=defined)
    shape = (1 - np.clip(correlation, -1, 1)) / 2
    level = np.abs(keys - query).mean(axis=1) / nominal_power
    return shape, level


def _positive_median(values: np.ndarray) -> float:
    positive = values[values > 1e-12]
    return float(np.median(positive)) if positive.size else 1.0


def weighted_forecast(distances: np.ndarray, values: np.ndarray, neighbors: int, temperature: float) -> np.ndarray:
    nearest = np.argsort(distances, kind="stable")[:neighbors]
    selected = distances[nearest]
    weights = np.exp(-(selected - selected[0]) / temperature)
    return (weights / weights.sum()) @ values[nearest]


class RaftRetriever:
    """Train distance scales once, then retrieve using only completed historical episodes."""

    def __init__(self, settings: RaftSettings, target: pd.Series, target_source: str, issue_hour: int,
                 train_start: pd.Timestamp, train_end: pd.Timestamp):
        self.settings = settings
        weights = WEATHER_WEIGHTS[target_source]
        self.weather_columns = list(settings.weather_columns or weights)
        self.beta = np.array(list(weights.values()))
        if settings.uniform_weather_weights:
            self.beta = np.full(len(self.beta), 1 / len(self.beta))

        if settings.previous_runs:
            raw = pd.read_parquet(settings.weather_archive)
            if not isinstance(raw.index, pd.DatetimeIndex):
                raise ValueError("Previous Runs must be indexed by timestamp")
            raw.index = pd.to_datetime(raw.index, utc=True)
            if raw.index.has_duplicates or raw.index.hasnans:
                raise ValueError("Previous Runs requires unique valid timestamps")
            raw = encode_directions(raw).sort_index()
            self.previous_weather = {}
            for day in (1, 2):
                columns = [f"{name}_previous_day{day}" for name in self.weather_columns]
                missing = set(columns) - set(raw)
                if missing:
                    raise ValueError(f"Previous Runs weather is missing columns: {sorted(missing)}")
                self.previous_weather[day] = raw[columns].set_axis(self.weather_columns, axis=1)
        else:
            self.archive = load_raft_weather_archive(settings.weather_archive, self.weather_columns)

        self.target = target.to_numpy(dtype=float, na_value=np.nan)
        self.grid = target.index
        self.context_steps = CONTEXT_HOURS * STEPS_PER_HOUR
        self.horizon_steps = HORIZON_HOURS * STEPS_PER_HOUR
        positions = np.flatnonzero(
            (self.grid == self.grid.floor("h"))
            & (self.grid.hour % STRIDE_HOURS == issue_hour % STRIDE_HOURS)
        )
        positions = positions[(positions >= self.context_steps) & (positions + self.horizon_steps <= len(target))]
        if not len(positions):
            raise ValueError("RAFT has no historical episode with enough target history")
        episodes = sliding_window_view(self.target, self.context_steps + self.horizon_steps)[
            positions - self.context_steps
        ]
        weather = np.stack([
            self.hourly_weather(self.grid[position], self.weather_columns).to_numpy(dtype=float, na_value=np.nan)
            for position in positions
        ])
        complete = np.isfinite(episodes).all(axis=1) & np.isfinite(weather).all(axis=(1, 2))
        self.origins = self.grid[positions[complete]]
        self.keys = episodes[complete, :self.context_steps]
        self.values = episodes[complete, self.context_steps:]
        self.weather = weather[complete]
        self.available = self.origins + HORIZON_HOURS * pd.Timedelta(hours=1)
        self.weather_pca = None
        if settings.pca_components is not None:
            from src.pca import fit_covariate_pca

            train = self._training_episodes(train_start, train_end)
            if len(train) == 0:
                raise ValueError("RAFT PCA needs complete training episodes")
            training_weather = pd.DataFrame(
                self.weather[train].reshape(-1, len(self.weather_columns)), columns=self.weather_columns
            )
            self.weather_pca = fit_covariate_pca(settings.pca_components, training_weather)
            eigenvalues = self.weather_pca.pca.explained_variance_
            if not np.isfinite(eigenvalues).all() or eigenvalues.sum() <= 0:
                raise ValueError("RAFT PCA requires nonzero training weather variance")
            # Component errors are normalized in _fit_scales before these weights are applied.
            self.beta = eigenvalues / eigenvalues.sum()
            self.weather = self._project_weather(self.weather)
        self.variable_scales, self.production_scale, self.weather_scale = self._fit_scales(train_start, train_end)

    def hourly_weather(self, issue: pd.Timestamp, columns: list[str]) -> pd.DataFrame:
        horizon = pd.date_range(issue, periods=HORIZON_HOURS, freq="h", name="timestamp")
        if self.settings.previous_runs:
            cutoff = issue + pd.Timedelta(hours=PREVIOUS_DAY1_MAX_LEAD_HOURS)
            return pd.concat([
                self.previous_weather[1].reindex(horizon[horizon <= cutoff], columns=columns),
                self.previous_weather[2].reindex(horizon[horizon > cutoff], columns=columns),
            ])
        try:
            rows = self.archive.xs(issue, level="issue_time")
        except KeyError:
            return pd.DataFrame(np.nan, index=horizon, columns=columns)
        return rows.reindex(index=horizon, columns=columns)

    def _project_weather(self, values: np.ndarray) -> np.ndarray:
        shape = values.shape
        frame = pd.DataFrame(values.reshape(-1, shape[-1]), columns=self.weather_columns)
        projected = self.weather_pca.transform(frame).to_numpy()
        return projected.reshape(*shape[:-1], projected.shape[-1])

    def _training_episodes(self, start: pd.Timestamp, end: pd.Timestamp) -> np.ndarray:
        return np.flatnonzero(
            (self.origins - pd.Timedelta(hours=CONTEXT_HOURS) >= start) & (self.available <= end)
        )

    def _fit_scales(self, start: pd.Timestamp, end: pd.Timestamp) -> tuple[np.ndarray, float, float]:
        train = self._training_episodes(start, end)
        rng = np.random.default_rng(0)
        shapes, levels, weather, pearson = [], [], [], []
        for query in rng.choice(train, size=min(len(train), 128), replace=False):
            earlier = train[self.available[train] <= self.origins[query]]
            if not len(earlier):
                continue
            candidates = rng.choice(earlier, size=min(len(earlier), 128), replace=False)
            shape, level = _production_components(
                self.keys[query], self.keys[candidates], self.settings.nominal_power_mw
            )
            shapes.append(shape)
            levels.append(level)
            weather.append(self._weather_errors(self.weather[query], candidates))
            if self.settings.weather_pearson_weight:
                pearson.append(self._weather_pearson(self.weather[query], candidates))
        if not shapes:
            raise ValueError("RAFT needs chronological pairs of complete episodes in the training period")
        errors = np.concatenate(weather)
        scales = np.array([_positive_median(column) for column in errors.T])
        weather_distances = (errors / scales) @ self.beta
        if pearson:
            errors = np.concatenate(pearson)
            self.pearson_variable_scales = np.array([_positive_median(column) for column in errors.T])
            self.pearson_scale = _positive_median((errors / self.pearson_variable_scales) @ self.beta)
        self.training_shape = np.concatenate(shapes)
        self.training_level = np.concatenate(levels)
        return scales, self.production_scale_for(self.settings.alpha), _positive_median(weather_distances)

    def production_scale_for(self, alpha: float) -> float:
        """Recombine the same training distance components for a different alpha."""
        return _positive_median(alpha * self.training_shape + (1 - alpha) * self.training_level)

    def _production_distance(self, query: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        return production_distance(query, self.keys[candidates], self.settings.nominal_power_mw, self.settings.alpha)

    def _weather_errors(self, query: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        return np.abs(self.weather[candidates] - query).mean(axis=1)

    def _weather_pearson(self, query: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        profiles = self.weather[candidates]
        centered_query = query - query.mean(axis=0)
        centered_profiles = profiles - profiles.mean(axis=1, keepdims=True)
        scale = np.linalg.norm(centered_profiles, axis=1) * np.linalg.norm(centered_query, axis=0)
        correlation = (profiles == query).all(axis=1).astype(float)
        defined = (np.ptp(query, axis=0) > 0) & (np.ptp(profiles, axis=1) > 0) & (scale > 0)
        np.divide((centered_profiles * centered_query).sum(axis=1), scale, out=correlation, where=defined)
        return (1 - np.clip(correlation, -1, 1)) / 2

    def _weather_distance(self, query: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        mae = ((self._weather_errors(query, candidates) / self.variable_scales) @ self.beta) / self.weather_scale
        mix = self.settings.weather_pearson_weight
        if not mix:
            return mae
        pearson = (self._weather_pearson(query, candidates) / self.pearson_variable_scales) @ self.beta
        return (1 - mix) * mae + mix * (pearson / self.pearson_scale)

    def _query(self, issue: pd.Timestamp) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if issue not in self.grid:
            return None
        position = self.grid.get_loc(issue)
        context = self.target[max(0, position - self.context_steps):position]
        weather = self.hourly_weather(issue, self.weather_columns).to_numpy(dtype=float, na_value=np.nan)
        count = self.available.searchsorted(issue, side="right")
        if (count < self.settings.neighbors or len(context) != self.context_steps
                or not np.isfinite(context).all() or not np.isfinite(weather).all()):
            return None

        if self.weather_pca is not None:
            weather = self._project_weather(weather)
        return context, weather, np.arange(count)

    def tuning_inputs(self, issue: pd.Timestamp) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return reusable distances and values for a valid validation issue."""
        query = self._query(issue)
        if query is None:
            raise ValueError(f"RAFT tuning issue has incomplete data: {issue}")
        context, weather, candidates = query
        shape, level = _production_components(context, self.keys[candidates], self.settings.nominal_power_mw)
        return shape, level, self._weather_distance(weather, candidates), self.values[:len(candidates)]

    def predict(self, issue: pd.Timestamp) -> ForecastResult | None:
        query = self._query(issue)
        if query is None:
            return None
        context, weather, candidates = query
        production = self._production_distance(context, candidates) / self.production_scale
        distances = self.settings.lambda_ * production + (1 - self.settings.lambda_) * self._weather_distance(
            weather, candidates
        )
        point = weighted_forecast(distances, self.values[:len(candidates)],
                                  self.settings.neighbors, self.settings.temperature)
        index = pd.date_range(issue, periods=self.horizon_steps, freq=STEP, name="timestamp")
        quantiles = pd.DataFrame(np.nan, index=index, columns=QUANTILE_COLUMNS.values())
        quantiles["q50"] = point
        return ForecastResult(RAFT_NAME, issue, quantiles)


def load_raft_weather_archive(path: str | Path, columns: list[str]) -> pd.DataFrame:
    """Load hourly forecast vintages indexed by issue time and valid time."""
    archive = pd.read_parquet(path)
    dates = ["issue_time", "timestamp"]
    missing = set(dates + columns) - set(archive.columns)
    if missing:
        raise ValueError(f"RAFT weather archive is missing columns: {sorted(missing)}")
    archive[dates] = archive[dates].apply(pd.to_datetime, utc=True)
    if archive[dates].isna().any().any() or archive.duplicated(dates).any():
        raise ValueError("RAFT weather archive requires unique, non-missing issue time and timestamp pairs")
    if "run_time" in archive:
        run_times = pd.to_datetime(archive["run_time"], utc=True)
        if run_times.isna().any() or (run_times > archive["issue_time"]).any():
            raise ValueError("RAFT archived weather runs must be available at their issue time")
    return archive.set_index(dates).sort_index()
