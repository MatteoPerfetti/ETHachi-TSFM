"""Benchmark entry point: run the shared rolling-window backtest.

Backtest defaults are configured in config.py.

    python main.py
    python main.py --reuse
    python main.py --raft
    python main.py --streamlit
"""
import argparse
from pathlib import Path
import subprocess
import sys

import config
from src.raft import HORIZON_HOURS, STEPS_PER_HOUR, RaftSettings
from src.raft_archive import prepare_raft_archive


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
    parser.add_argument("--raft-archive", type=Path, help="use an existing RAFT weather Parquet instead of downloading")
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
        if config.BACKTEST_HORIZON_STEPS != HORIZON_HOURS * STEPS_PER_HOUR or config.BACKTEST_LATENCY_STEPS != 0:
            parser.error("RAFT requires a 156-step horizon (39 h) and zero latency")
        calibration = args.raft_calibration_archive
        if calibration is not None and not calibration.is_file():
            parser.error(f"RAFT calibration archive does not exist: {calibration}")
        try:
            weather = prepare_raft_archive(args.raft_archive, target=config.TARGET_SOURCE,
                                           train_start=config.TRAIN_START, test_end=config.TEST_END,
                                           issue_time=config.BACKTEST_ISSUE_TIME)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        raft = RaftSettings(str(weather), calibration_archive=str(calibration) if calibration else None)
    run(reuse=args.reuse, raft=raft)
    return 0


if __name__ == "__main__":
    sys.exit(main())
