"""Benchmark entry point: run the shared rolling-window backtest.

Backtest defaults are configured in config.py.

    python main.py
    python main.py --reuse
    python main.py --raft --raft-archive data/cache/raft_weather.parquet
    python main.py --streamlit
"""
import argparse
from pathlib import Path
import subprocess
import sys

import config
from src.raft import RaftSettings


def run(reuse: bool = False, raft: RaftSettings | None = None) -> None:
    from logger import logger
    from src.backtest import BacktestSettings, load_backtest, run_backtest, save_backtest
    from src.dataset import load_dataset
    from src.metrics import print_summary
    from src.plotter import plot_backtest
    from src.validate_config import validate_config

    validate_config()
    settings = BacktestSettings(raft=raft)
    results_path = config.BACKTEST_RESULTS_DIR / f"{settings.run_name}.parquet"

    if reuse and results_path.exists():
        logger.info("Reusing saved backtest %s", results_path)
        predictions, _ = load_backtest(settings.run_name)
    else:
        if reuse:
            logger.info("No saved backtest %s, running it", results_path)
        result = run_backtest(load_dataset(), config.BACKTEST_MODELS, settings)
        save_backtest(result)
        predictions = result.predictions

    print()
    print_summary(predictions, settings.run_name)
    print()
    plot_backtest(predictions, settings.run_name)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="use saved results for the current settings instead of recomputing them",
    )
    parser.add_argument("--streamlit", action="store_true", help="open the dashboard to configure and run forecasts")
    parser.add_argument("--raft", action="store_true", help="add probabilistic RAFT and TSFM + RAFT forecasts")
    parser.add_argument("--raft-archive", type=Path, help="archived hourly RAFT weather Parquet")
    parser.add_argument("--raft-calibration-archive", type=Path, help="optional historical RAFT point forecasts")
    args = parser.parse_args()
    if args.streamlit:
        if args.reuse or args.raft or args.raft_archive or args.raft_calibration_archive:
            parser.error("Choose backtest settings in Streamlit when using --streamlit")
        dashboard = Path(__file__).with_name("app.py").resolve()
        return subprocess.call([sys.executable, "-m", "streamlit", "run", str(dashboard)])
    if not args.raft and (args.raft_archive or args.raft_calibration_archive):
        parser.error("--raft-archive and --raft-calibration-archive require --raft")
    raft = None
    if args.raft:
        weather = args.raft_archive or config.RAFT_WEATHER_ARCHIVE
        calibration = args.raft_calibration_archive
        for path in (weather, calibration):
            if path is not None and not path.is_file():
                parser.error(f"RAFT archive does not exist: {path}")
        raft = RaftSettings(str(weather), calibration_archive=str(calibration) if calibration else None)
    run(reuse=args.reuse, raft=raft)
    return 0


if __name__ == "__main__":
    sys.exit(main())
