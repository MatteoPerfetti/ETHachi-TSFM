#!/bin/bash
# Queue the covariate + PCA experiments: 4 LoRA trainings with the best settings so far (ch-w-c30 and tm-w-c30:
# 30-day context, lr 1e-4, weeks validation every 50 steps, patience 5, 0.4% minimum improvement, 500 steps, rank 8,
# batch 8), then a 2025 evaluation of each adapter (with its zero-shot model, same origins) at 30 and 60 days, which
# starts only if its training job succeeded (check_run.py: completed, learning rate 1e-4, requested covariates and PCA).
#
#   cd ~/ETHachi-TSFM && git pull && bash euler/queue_covariate_experiments.sh
#
# Runs (covariate sets: src/tuning_data.py):
#   Chronos-2  ch-w-c30-all-pca95   all (102 columns) + PCA 0.95  -> 21 components
#   Timestral  tm-w-c30-all-pca95   all (102 columns) + PCA 0.95  -> 21 components
#   TimesFM-3  tfm-w-c30            config (7 columns), raw
#              tfm-w-c30-all-pca95  all (102 columns) + PCA 0.95  -> 21 components
# References already evaluated: ch-w-c30 and tm-w-c30 (7 raw columns), tm-pca and ch-pca (7 columns + PCA).
# Walltimes are estimates: rows per window (target + inputs) scaled from ch-w-c30 (5.5 h) and tm-w-c30 (11.8 h) on
# Euler. TIME_LIMIT_HOURS (Timestral and TimesFM) stops training 3 h before the walltime and keeps the best adapter,
# so a slow job still completes; the Chronos trainer has no such limit, hence its larger margin. CPU timings
# (batch 8, 30-day context): Timestral 71 s per step with 7 inputs, 124 s with 12; TimesFM-3 22 s with 3, 52 s
# with 7; with 21 inputs both ran out of memory on a 31 GB machine, hence 8 CPUs x 8G for the PCA runs.
# DRY_RUN=1 prints the sbatch commands without submitting.

set -euo pipefail
cd "$(dirname "$0")/.."

STEPS=500
CONTEXT_DAYS=30
LEARNING_RATE=1e-4
COMMON="VALIDATION=weeks,VALIDATION_INTERVAL=50,PATIENCE=5,MIN_IMPROVEMENT=0.004,SCHEDULER=linear,EVAL=0"
TIMESFM_REVISION=43046b85ec22d584a13f8098c2ed39c889e129c2

# run id | trainer script | covariates | PCA | walltime (h) | memory per CPU | evaluation walltime (h)
RUNS=(
  "ch-w-c30-all-pca95|train_chronos2_cov|all|0.95|36|8G|4"
  "tm-w-c30-all-pca95|train_timestral_cov|all|0.95|40|8G|5"
  "tfm-w-c30|train_timesfm_cov|config|none|24|4G|3"
  "tfm-w-c30-all-pca95|train_timesfm_cov|all|0.95|60|8G|6"
)

family_of() {
  case "$1" in
    train_chronos2_cov) echo chronos2 ;;
    train_timestral_cov) echo timestral_209m ;;
    train_timesfm_cov) echo timesfm3 ;;
  esac
}

submit() {
  if [ "${DRY_RUN:-0}" = "1" ]; then echo "sbatch $*" >&2; echo "$RANDOM"; else sbatch --parsable "$@"; fi
}

# --- checks before anything is queued ---
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "The working tree has uncommitted changes; commit or stash them first." >&2; exit 1
fi
echo "Code: $(git rev-parse --abbrev-ref HEAD) at $(git rev-parse --short HEAD)"
grep -q -- "--time-limit-hours" tuning/train_timesfm.py || { echo "This checkout has no TimesFM trainer: git pull" >&2; exit 1; }
for name in "${RUNS[@]}"; do
  IFS="|" read -r run_id script _ <<< "$name"
  family=$(family_of "$script")
  if [ -e "results/finetuning/$family/$run_id" ]; then
    echo "results/finetuning/$family/$run_id already exists; remove it or change the run id." >&2; exit 1
  fi
done
# The TimesFM trainer pins this checkpoint revision and the jobs run offline: download it here (login node).
HF_HUB_OFFLINE=0 .venv/bin/python -c "from huggingface_hub import snapshot_download as get; get('google/timesfm-3.0-pytorch', revision='$TIMESFM_REVISION')" > /dev/null
# The covariate sets must load and be complete in 2024 and 2025 (fails here rather than in a queued job).
.venv/bin/python - <<'EOF'
from src.tuning_data import COVARIATES_COMPLETE_UNTIL, check_covariates_complete, covariate_columns
from src.dataset import load_dataset
import config
weather = load_dataset("wind").weather
for choice in ("config", "dwd", "all"):
    names = covariate_columns(choice, weather.columns)
    check_covariates_complete(weather, names, config.TRAIN_START, COVARIATES_COMPLETE_UNTIL)
    print(f"covariates {choice}: {len(names)} columns, complete in 2024-2025")
EOF
mkdir -p results/euler_logs

# --- queue ---
for name in "${RUNS[@]}"; do
  IFS="|" read -r run_id script covariates pca hours memory eval_hours <<< "$name"
  family=$(family_of "$script")
  limit=$(( hours - 3 ))
  train=$(submit --time="${hours}:00:00" --mem-per-cpu="$memory" --job-name="${run_id}" \
          --export="ALL,$COMMON,COVARIATES=$covariates,PCA=$pca,TIME_LIMIT_HOURS=$limit" \
          "euler/$script.sbatch" "$run_id" "$STEPS" "$CONTEXT_DAYS" "$LEARNING_RATE")
  echo "$run_id: training job $train (${hours} h, $covariates, PCA $pca)"
  for context in 2880 5760; do
    eval_time=$([ "$context" = "5760" ] && echo $(( 2 * eval_hours )) || echo "$eval_hours")
    job=$(submit --dependency="afterok:$train" --time="${eval_time}:00:00" --mem-per-cpu="$memory" \
          --job-name="eval-$run_id-$context" euler/evaluate_adapter.sbatch "$family" "$run_id" "$covariates" "$context")
    echo "  evaluation at $context steps: job $job (${eval_time} h, after $train)"
  done
done
echo "Queued. Monitor with: squeue -u \$USER ; logs in results/euler_logs/"
