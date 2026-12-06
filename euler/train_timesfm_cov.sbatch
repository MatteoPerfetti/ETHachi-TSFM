#!/bin/bash
# TimesFM-3 LoRA (tuning/train_timesfm.py). The TimesFM 3.0 weights have a non-commercial licence.
# Submit from the repository root after creating results/euler_logs.
# sbatch --time=03:00:00 euler/train_timesfm_cov.sbatch tfm-smoke 3 3 1e-4
# Covariates and PCA: COVARIATES=all PCA=0.95 sbatch ... (see src/tuning_data.py for the covariate sets).
# EVAL=0 skips the evaluation at the end (evaluate the adapter in a separate job with euler/evaluate_adapter.sbatch).
#SBATCH --job-name=timesfm-cov
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=24:00:00
#SBATCH --output=results/euler_logs/timesfm-cov_%j.out

set -euo pipefail

RUN_ID=${1:?usage: sbatch euler/train_timesfm_cov.sbatch <run-id> [steps] [context-days] [lr] [batch] [rank] [seed]}
STEPS=${2:-300}
CONTEXT_DAYS=${3:-7}
LEARNING_RATE=${4:-1e-4}
BATCH_SIZE=${5:-8}
RANK=${6:-8}
SEED=${7:-42}
VALIDATION=${VALIDATION:-weeks}
EVAL_CONTEXT_STEPS=${EVAL_CONTEXT_STEPS:-2880}
EVAL=${EVAL:-1}
# Weather covariates: config (the 7 configured columns), dwd (every DWD column) or all (DWD and the most recent
# Open-Meteo run); PCA=0.95 (or a number of components) trains on their principal components, fitted on 2024.
COVARIATES=${COVARIATES:-config}
PCA=${PCA:-none}
# Training stops (keeping the best adapter, then saving and verifying the run) after TIME_LIMIT_HOURS; keep it a few
# hours below --time so the final reload check fits. Default: no limit.
TIME_LIMIT_HOURS=${TIME_LIMIT_HOURS:-}
# Early stopping: validate every VALIDATION_INTERVAL steps and stop after PATIENCE validations in a row without a
# relative improvement of at least MIN_IMPROVEMENT in the selection metric (D+1 RMSE with weeks validation,
# pinball loss with December). Defaults: stop after 250 steps without a 0.4% gain; PATIENCE=0 = off.
# The best checkpoint is kept on any improvement.
VALIDATION_INTERVAL=${VALIDATION_INTERVAL:-50}
PATIENCE=${PATIENCE:-5}
MIN_IMPROVEMENT=${MIN_IMPROVEMENT:-0.004}
# Learning-rate schedule: linear (to 0, default) or quadratic (to FINAL_LR along (1 - t/T)^2).
SCHEDULER=${SCHEDULER:-linear}
FINAL_LR=${FINAL_LR:-1e-5}

cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export HF_HUB_OFFLINE=1

LIMIT=()
if [ -n "$TIME_LIMIT_HOURS" ]; then LIMIT=(--time-limit-hours "$TIME_LIMIT_HOURS"); fi

echo "Training $RUN_ID: $CONTEXT_DAYS days, $STEPS steps, lr $LEARNING_RATE ($SCHEDULER), validation $VALIDATION" \
     "every $VALIDATION_INTERVAL steps, patience $PATIENCE, min improvement $MIN_IMPROVEMENT," \
     "covariates $COVARIATES, PCA $PCA, time limit ${TIME_LIMIT_HOURS:-none} h on $(hostname), started $(date)"
.venv/bin/python -u -m tuning.train_timesfm --run-id "$RUN_ID" --covariates "$COVARIATES" --pca "$PCA" \
    --validation "$VALIDATION" --context-days "$CONTEXT_DAYS" --steps "$STEPS" \
    --batch-size "$BATCH_SIZE" --rank "$RANK" --learning-rate "$LEARNING_RATE" --seed "$SEED" \
    --scheduler "$SCHEDULER" --final-learning-rate "$FINAL_LR" "${LIMIT[@]}" \
    --validation-interval "$VALIDATION_INTERVAL" --patience "$PATIENCE" --min-improvement "$MIN_IMPROVEMENT" --device cpu

# The run must be completed with the requested settings (a wrong learning rate would fail the job here).
.venv/bin/python euler/check_run.py timesfm3 "$RUN_ID" learning_rate="$LEARNING_RATE" \
    covariates_set="$COVARIATES" pca="$PCA" context_days="$CONTEXT_DAYS" steps="$STEPS"

if [ "$EVAL" = "1" ]; then
    echo "Evaluating $RUN_ID on 2025 with a $EVAL_CONTEXT_STEPS-step context, started $(date)"
    .venv/bin/python -u evaluate_tsfm.py --model timesfm3 --adapter-run-id "$RUN_ID" --covariates "$COVARIATES" \
        --context-steps "$EVAL_CONTEXT_STEPS" --device cpu
fi
echo "Finished $(date)"
