"""Lead-time calibration of archived point forecasts, in MW."""
from collections import deque
from dataclasses import replace

import numpy as np
import pandas as pd

from src.forecast import QUANTILE_COLUMNS, STEP, ForecastResult


# Fifteen-minute steps. D+1 starts at lead 60 for the 09:00 UTC issue.
LEAD_EDGES = (0, 24, 60, 84, 108, 132, 156)
CALIBRATION_ISSUES = 30
HORIZON = LEAD_EDGES[-1] * STEP


class RollingRaftCalibration:
    """Calibrate each RAFT forecast using up to 30 completed point forecasts."""

    def __init__(self, target: pd.Series):
        self.target = target
        self.pending: deque[tuple[pd.Timestamp, pd.Series]] = deque()
        self.residuals: deque[np.ndarray] = deque(maxlen=CALIBRATION_ISSUES)

    def add(self, issue: pd.Timestamp, point: pd.Series) -> None:
        expected = pd.date_range(issue, periods=LEAD_EDGES[-1], freq=STEP)
        if not point.index.equals(expected) or not np.isfinite(point.to_numpy(dtype=float)).all():
            raise ValueError(f"RAFT calibration requires complete 39-hour point forecasts: {issue}")
        if self.pending and issue <= self.pending[-1][0]:
            raise ValueError("RAFT calibration forecasts must be in strictly increasing issue order")
        self.pending.append((issue, point))

    def calibrate(self, result: ForecastResult) -> ForecastResult | None:
        while self.pending and self.pending[0][0] + HORIZON <= result.issue_time:
            _, point = self.pending.popleft()
            error = (self.target.reindex(point.index) - point).to_numpy(dtype=float)
            if np.isfinite(error).all():
                self.residuals.append(error)
        self.add(result.issue_time, result.quantiles["q50"])
        if not self.residuals:
            return None
        residuals = np.stack(self.residuals)
        offsets = np.empty((LEAD_EDGES[-1], len(QUANTILE_COLUMNS)))
        for start, stop in zip(LEAD_EDGES, LEAD_EDGES[1:]):
            low, high = np.quantile(residuals[:, start:stop], [0.1, 0.9], method="inverted_cdf")
            offsets[start:stop] = (min(low, 0), 0, max(high, 0))
        frame = result.quantiles["q50"].to_numpy()[:, None] + offsets
        return replace(result, quantiles=pd.DataFrame(frame, index=result.quantiles.index,
                                                      columns=list(QUANTILE_COLUMNS.values())))
