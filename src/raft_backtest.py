"""RAFT integration for the shared rolling backtest."""
from pathlib import Path
import time
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from src.dataset import RollingHorizon
from src.forecast import QUANTILE_COLUMNS, ForecastResult
from src.raft import RaftRetriever
from src.raft_calibration import CALIBRATION_ISSUES, HORIZON, LEAD_EDGES, RollingRaftCalibration

if TYPE_CHECKING:
    from src.backtest import BacktestSettings


class RaftBacktest:
    def __init__(self, target: pd.Series, settings: "BacktestSettings"):
        self.settings = settings.raft
        if self.settings is None:
            raise ValueError("RAFT settings are required")
        if settings.horizon_steps != LEAD_EDGES[-1] or settings.latency_steps != 0:
            raise ValueError("RAFT requires a 156-step horizon (39 h) and zero target latency")
        if not settings.issue_time.endswith(":00"):
            raise ValueError("RAFT requires a whole-hour issue time covered by the weather archive")
        train_start, train_end, test_start = map(pd.Timestamp, (settings.train_start, settings.train_end,
                                                               settings.test_start))
        if not train_start < train_end <= test_start:
            raise ValueError("RAFT requires a training period ending by the start of the test period")
        duration = pd.Timedelta(f"{settings.issue_time}:00")
        first_issue = test_start.normalize() + duration
        if first_issue < test_start:
            first_issue += pd.Timedelta(days=settings.issue_every_days)
        start = time.perf_counter()
        self.retriever = RaftRetriever(self.settings, target, settings.target_source,
                                       int(settings.issue_time.split(":")[0]), train_start, train_end)
        self.calibration = RollingRaftCalibration(target)
        if self.settings.calibration_archive is not None:
            self._add_archive_seeds(Path(self.settings.calibration_archive), first_issue, duration)
        else:
            # Retrospective forecasts with distance scales frozen on the training period.
            candidates = RollingHorizon.daily(train_start, first_issue, settings.issue_time, LEAD_EDGES[-1], 0)
            seeds = []
            for horizon in reversed(candidates):
                issue = horizon.issue_time
                if issue + HORIZON > first_issue:
                    continue
                result = self.retriever.predict(issue)
                if result is not None and np.isfinite(target.reindex(result.quantiles.index)).all():
                    seeds.append(result)
                    if len(seeds) == CALIBRATION_ISSUES:
                        break
            for result in reversed(seeds):
                self.calibration.add(result.issue_time, result.quantiles["q50"])
        self.fit_seconds = time.perf_counter() - start
        self.configuration = {"weather_archive_sha256": self.settings.archive_digest,
                              "calibration_archive_sha256": self.settings.calibration_digest,
                              "calibration": "rolling_fixed_q50", "calibration_window": CALIBRATION_ISSUES,
                              "calibration_lead_edges": LEAD_EDGES, "seed_issues": len(self.calibration.pending)}

    def _add_archive_seeds(self, path: Path, first_issue: pd.Timestamp, issue_offset: pd.Timedelta) -> None:
        rows = pd.read_parquet(path).rename(columns={"raft_q50": "q50"})
        if not {"issue_time", "timestamp", "q50"}.issubset(rows.columns) or not rows.columns.is_unique:
            raise ValueError("RAFT calibration archive requires issue_time, timestamp and q50 (or raft_q50)")
        for column in ("issue_time", "timestamp"):
            rows[column] = pd.to_datetime(rows[column], utc=True)
        origins = rows["issue_time"]
        rows = rows.loc[(origins + HORIZON <= first_issue) & (origins - origins.dt.normalize() == issue_offset)]
        for issue, frame in rows.sort_values(["issue_time", "timestamp"]).groupby("issue_time"):
            self.calibration.add(issue, frame.set_index("timestamp")["q50"])
        if not self.calibration.pending:
            raise ValueError("RAFT calibration archive has no completed forecasts at the selected issue time before the test")

    def predict(self, issue: pd.Timestamp) -> ForecastResult | None:
        point = self.retriever.predict(issue)
        return None if point is None else self.calibration.calibrate(point)


def blend_quantiles(tsfm: pd.DataFrame, raft: pd.DataFrame, gamma: float) -> pd.DataFrame:
    """Weighted average of corresponding TSFM and RAFT quantiles at each valid time."""
    keys = ["issue_time", "timestamp"]
    columns = list(QUANTILE_COLUMNS.values())
    combined = tsfm.merge(raft[[*keys, *columns]], on=keys, how="left", suffixes=("", "_raft"),
                          validate="one_to_one")
    retrieval = combined[[f"{column}_raft" for column in columns]].to_numpy()
    if not np.isfinite(retrieval).all():
        raise ValueError("Every TSFM forecast in a RAFT run needs aligned, finite RAFT quantiles")
    if gamma == 0:
        combined[columns] = retrieval
    elif gamma != 1:
        values = gamma * combined[columns].to_numpy() + (1 - gamma) * retrieval
        values[:, 0] = np.minimum(values[:, 0], values[:, 1])
        values[:, 2] = np.maximum(values[:, 2], values[:, 1])
        combined[columns] = values
    combined["model"] += " + RAFT"
    return combined[tsfm.columns]
