"""Fail (exit 1) unless a training run completed with the requested settings; print its summary.

    python euler/check_run.py <model> <run-id> learning_rate=1e-4 covariates_set=all pca=0.95 context_days=30 steps=500

Run by the Euler training jobs after training, so a run with a wrong setting (e.g. a learning rate that was not
applied) fails its job and its evaluation jobs never start.
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from src.pca import parse_pca_components  # noqa: E402


def main(model: str, run_id: str, expected: list[str]) -> int:
    path = config.BACKTEST_RESULTS_DIR / "finetuning" / model / run_id / "run.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    parameters = record.get("parameters", {})
    problems = []
    if record.get("status") != "completed":
        problems.append(f"status is {record.get('status')!r}: {record.get('error', '')}")
    for item in expected:
        key, _, value = item.partition("=")
        if key == "learning_rate":
            for source, actual in (("run.json", record.get("learning_rate")), ("parameters", parameters.get("learning_rate"))):
                if actual is None or not math.isclose(float(actual), float(value), rel_tol=1e-9):
                    problems.append(f"learning_rate in {source} is {actual}, expected {value}")
        elif key == "covariates_set":
            if parameters.get("covariates", "none") != value:
                problems.append(f"covariate set is {parameters.get('covariates')!r}, expected {value!r}")
        elif key == "pca":
            if record.get("pca_components") != parse_pca_components(value):
                problems.append(f"pca_components is {record.get('pca_components')}, expected {value}")
        elif str(parameters.get(key)) != value:
            problems.append(f"{key} is {parameters.get(key)!r}, expected {value!r}")
    best = record.get("best") or {}
    print(f"{model}/{run_id}: status {record.get('status')}, lr {record.get('learning_rate')}, "
          f"{len(record.get('covariates') or [])} covariates as {len(record.get('model_inputs') or [])} inputs, "
          f"PCA {record.get('pca')}, best step {best.get('step')} (D+1 RMSE {best.get('RMSE_D1')}), "
          f"zero-shot D+1 RMSE {(record.get('zero_shot') or {}).get('RMSE_D1')}, "
          f"stopped {record.get('stopped_reason') or 'at the last step'}", flush=True)
    for problem in problems:
        print(f"CHECK FAILED: {problem}", flush=True)
    return 1 if problems else 0


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    raise SystemExit(main(sys.argv[1], sys.argv[2], sys.argv[3:]))
