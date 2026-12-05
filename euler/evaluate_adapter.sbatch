#!/bin/bash
# Rolling 2025 backtest of one trained adapter and its zero-shot model, at the same origins.
# sbatch euler/evaluate_adapter.sbatch <model> <run-id> <covariate set> <context steps>
# The zero-shot model gets the adapter's PCA setting (evaluate_tsfm.py --pca default); the adapter always gets its own.
#SBATCH --job-name=tsfm-eval
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=12:00:00
#SBATCH --output=results/euler_logs/tsfm-eval_%j.out

set -euo pipefail

MODEL=${1:?usage: sbatch euler/evaluate_adapter.sbatch <model> <run-id> <covariate set> <context steps>}
RUN_ID=${2:?run id}
COVARIATES=${3:?covariate set}
CONTEXT_STEPS=${4:?context steps}

cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export HF_HUB_OFFLINE=1

echo "Evaluating $MODEL/$RUN_ID on 2025: covariates $COVARIATES, $CONTEXT_STEPS-step context, on $(hostname), started $(date)"
.venv/bin/python -u evaluate_tsfm.py --model "$MODEL" --adapter-run-id "$RUN_ID" --covariates "$COVARIATES" \
    --context-steps "$CONTEXT_STEPS" --device cpu
echo "Finished $(date)"
