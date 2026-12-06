#!/bin/bash
# Queue the missing LoRA baseline runs (Notion "TSFM baseline: runs done and to do").
# Baseline settings: 7 configured covariates (config), raw (no PCA), lr 1e-4, rank 8, batch 8, 500 steps, weeks
# validation (days 1-7 of Feb-Dec 2024, 30-day validation context, best D+1 RMSE, every 50 steps, patience 5,
# 0.4% minimum improvement). Each adapter is evaluated on 2025 with a rolling context equal to its training
# context (with its zero-shot model at the same origins), only if its training job passed check_run.py.
#
#   cd ~/ETHachi-TSFM && git fetch && git checkout Chronos-finetuning && git pull
#   DRY_RUN=1 bash euler/queue_baseline_lora.sh     # print the sbatch commands only
#   bash euler/queue_baseline_lora.sh
#   ONLY='^tfm-' bash euler/queue_baseline_lora.sh  # only the runs whose id matches this regex
#
# Trainings (7) + evaluation at the training context:
#   Chronos-2  ch-w-c7-lr1e-4-s500, ch-w-c14-lr1e-4-s500
#   Timestral  tm-w-c7-lr1e-4-s500, tm-w-c14-lr1e-4-s500
#   TimesFM-3  tfm-w-c3-lr1e-4-s500, tfm-w-c7-lr1e-4-s500, tfm-w-c14-lr1e-4-s500
# Evaluation only, 3-day context (288 steps), adapters trained on 3 days but so far evaluated with 30 days:
#   chronos2/local-w-c3-lr1e-4-s500 (trained on the PC: copy it to Euler first, see euler/README.md)
#   timestral_209m/tm-w-c3-lr1e-4-s500
# Not here: TimesFM-3 30 days (tfm-w-c30, queued by queue_covariate_experiments.sh) and Moirai (no trainer yet).
# Walltimes are estimates scaled from the 30-day runs (Chronos 5.5 h, Timestral 11.8 h, TimesFM ~52 s per step);
# TIME_LIMIT_HOURS stops Timestral/TimesFM training 3 h before the walltime and keeps the best adapter.

set -euo pipefail
cd "$(dirname "$0")/.."

STEPS=500
LEARNING_RATE=1e-4
COVARIATES=config
COMMON="VALIDATION=weeks,VALIDATION_INTERVAL=50,PATIENCE=5,MIN_IMPROVEMENT=0.004,SCHEDULER=linear,EVAL=0"
TIMESFM_REVISION=43046b85ec22d584a13f8098c2ed39c889e129c2

# run id | trainer script | context days | walltime (h) | evaluation walltime (h)
RUNS=(
  "ch-w-c7-lr1e-4-s500|train_chronos2_cov|7|12|3"
  "ch-w-c14-lr1e-4-s500|train_chronos2_cov|14|16|3"
  "tm-w-c7-lr1e-4-s500|train_timestral_cov|7|24|4"
  "tm-w-c14-lr1e-4-s500|train_timestral_cov|14|24|4"
  "tfm-w-c3-lr1e-4-s500|train_timesfm_cov|3|12|3"
  "tfm-w-c7-lr1e-4-s500|train_timesfm_cov|7|12|3"
  "tfm-w-c14-lr1e-4-s500|train_timesfm_cov|14|16|3"
)
# model | run id | context steps | evaluation walltime (h)
EVAL_ONLY=(
  "chronos2|local-w-c3-lr1e-4-s500|288|3"
  "timestral_209m|tm-w-c3-lr1e-4-s500|288|3"
)

family_of() {
  case "$1" in
    train_chronos2_cov) echo chronos2 ;;
    train_timestral_cov) echo timestral_209m ;;
    train_timesfm_cov) echo timesfm3 ;;
  esac
}

submit() {
  if [ "${DRY_RUN:-0}" = "1" ]; then echo "sbatch $*" >&2; echo "dry$RANDOM"; else sbatch --parsable "$@"; fi
}

# ONLY=<regex> keeps the runs (trainings and evaluation-only) whose id matches.
if [ -n "${ONLY:-}" ]; then
  keep=(); for name in "${RUNS[@]}"; do [[ "${name%%|*}" =~ $ONLY ]] && keep+=("$name"); done
  RUNS=(${keep[@]+"${keep[@]}"})
  keep=(); for name in "${EVAL_ONLY[@]}"; do IFS="|" read -r _ run_id _ <<< "$name"; [[ "$run_id" =~ $ONLY ]] && keep+=("$name"); done
  EVAL_ONLY=(${keep[@]+"${keep[@]}"})
  if [ ${#RUNS[@]} -eq 0 ] && [ ${#EVAL_ONLY[@]} -eq 0 ]; then echo "ONLY=$ONLY matches no run." >&2; exit 1; fi
fi

# --- checks before anything is queued ---
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "The working tree has uncommitted changes; commit or stash them first." >&2; exit 1
fi
echo "Code: $(git rev-parse --abbrev-ref HEAD) at $(git rev-parse --short HEAD)"
grep -q -- "--time-limit-hours" tuning/train_timesfm.py || { echo "This checkout has no TimesFM trainer: git pull" >&2; exit 1; }
for name in ${RUNS[@]+"${RUNS[@]}"}; do
  IFS="|" read -r run_id script _ <<< "$name"
  if [ -e "results/finetuning/$(family_of "$script")/$run_id" ]; then
    echo "results/finetuning/$(family_of "$script")/$run_id already exists; remove it or change the run id." >&2; exit 1
  fi
done
for name in ${EVAL_ONLY[@]+"${EVAL_ONLY[@]}"}; do
  IFS="|" read -r model run_id _ <<< "$name"
  if [ ! -f "results/finetuning/$model/$run_id/run.json" ]; then
    echo "results/finetuning/$model/$run_id is missing: copy the adapter to Euler first." >&2; exit 1
  fi
done
if [ "${DRY_RUN:-0}" != "1" ]; then
  # TimesFM pins this revision and the jobs run offline: make sure it is cached (login node).
  HF_HUB_OFFLINE=0 .venv/bin/python -c "from huggingface_hub import snapshot_download as get; get('google/timesfm-3.0-pytorch', revision='$TIMESFM_REVISION')" > /dev/null
fi
mkdir -p results/euler_logs

# --- queue ---
for name in ${RUNS[@]+"${RUNS[@]}"}; do
  IFS="|" read -r run_id script days hours eval_hours <<< "$name"
  family=$(family_of "$script")
  context=$(( days * 96 ))
  train=$(submit --time="${hours}:00:00" --mem-per-cpu=4G --job-name="$run_id" \
          --export="ALL,$COMMON,COVARIATES=$COVARIATES,PCA=none,TIME_LIMIT_HOURS=$(( hours - 3 ))" \
          "euler/$script.sbatch" "$run_id" "$STEPS" "$days" "$LEARNING_RATE")
  eval_job=$(submit --dependency="afterok:$train" --time="${eval_hours}:00:00" --mem-per-cpu=4G \
             --job-name="eval-$run_id-$context" euler/evaluate_adapter.sbatch "$family" "$run_id" "$COVARIATES" "$context")
  echo "$run_id: training job $train (${days} d, ${hours} h), evaluation at $context steps job $eval_job"
done
for name in ${EVAL_ONLY[@]+"${EVAL_ONLY[@]}"}; do
  IFS="|" read -r model run_id context eval_hours <<< "$name"
  job=$(submit --time="${eval_hours}:00:00" --mem-per-cpu=4G --job-name="eval-$run_id-$context" \
        euler/evaluate_adapter.sbatch "$model" "$run_id" "$COVARIATES" "$context")
  echo "$model/$run_id: evaluation at $context steps job $job"
done
echo "Queued. Monitor with: squeue -u \$USER ; logs in results/euler_logs/"
