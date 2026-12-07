"""Resolve the local RAFT weather archive for a benchmark run."""
from pathlib import Path

import pandas as pd

import config


def prepare_raft_archive(archive: str | Path | None, *, target: str, train_start: str,
                         test_end: str, issue_time: str) -> Path:
    """Use a supplied Parquet or download the ECMWF runs for the configured period."""
    if archive is not None:
        path = Path(archive)
        if not path.is_file():
            raise ValueError(f"RAFT weather archive does not exist: {path}")
        return path

    default = config.RAFT_WEATHER_ARCHIVE
    if default.is_file():
        return default
    if target != "wind" or issue_time not in ("03:00", "09:00", "15:00", "21:00"):
        raise ValueError("Automatic RAFT weather download supports wind on the 03/09/15/21 UTC grid. "
                         "Provide an existing Parquet for other settings.")

    offset = pd.Timedelta(hours=3)
    start = (pd.to_datetime(train_start, utc=True) - offset).ceil("6h") + offset
    end = (pd.to_datetime(test_end, utc=True) - offset - pd.Timedelta(nanoseconds=1)).floor("6h") + offset
    # The first archived ECMWF IFS run is 14 March 2024 at 00 UTC, used from 09 UTC.
    start = max(start, pd.Timestamp("2024-03-14T09:00Z"))
    if end < start:
        raise ValueError("The forecast period falls outside the ECMWF Single Runs archive")

    path = default.with_stem(f"{default.stem}_{start:%Y%m%dT%H}_{end:%Y%m%dT%H}")
    if not path.is_file():
        from scripts.build_raft_weather import build_raft_weather_archive

        print(f"Preparing RAFT weather archive {path} for {start} to {end}", flush=True)
        build_raft_weather_archive(start.isoformat(), end.isoformat(), path)
    return path
