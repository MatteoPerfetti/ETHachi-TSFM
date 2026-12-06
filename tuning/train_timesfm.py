"""Train a TimesFM-3 LoRA adapter, optionally with known-future weather covariates.

The TimesFM 3.0 weights are released under a non-commercial licence.
"""

import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from timesfm3 import TimesFM3Forecaster, TimesFM3Torch
from timesfm3.torch import util as _timesfm_util
from timesfm3.torch.timesfm3_forecaster import _Query, linear_interpolation

import config
from src.forecast import STEP
from src.metrics import rmse, winkler
from src.pca import parse_pca_components
from src.tuning_data import COVARIATE_SETS, VALIDATION_START, load_covariate_inputs, load_covariate_names, load_windows
from src.tsfm_runs import finish_training, start_training, write_record
from tuning.train_timestral import covariate_windows, label_windows, training_batch


BASE_CHECKPOINT = config.MODELS_REGISTRY["timesfm3"]["checkpoint"]
BASE_REVISION = "43046b85ec22d584a13f8098c2ed39c889e129c2"
ATTENTION_MODULES = ("query_proj", "key_proj", "value_proj", "out_proj")
FEEDFORWARD_MODULES = ("ff0", "ff1")
RESBLOCK_MODULES = ("hidden_layer", "output_layer", "residual_layer")
LORA_TARGETS = {
    "attention": ATTENTION_MODULES,
    "attention-mlp": ATTENTION_MODULES + FEEDFORWARD_MODULES,
    "all": ATTENTION_MODULES + FEEDFORWARD_MODULES + RESBLOCK_MODULES,
}
HEAD_MODULE = "output_head"
# decode() is wrapped in @torch.no_grad(); its undecorated body is the same input preparation with gradients.
_decode = TimesFM3Torch.decode.__wrapped__


def _sqrt_with_finite_gradient(value: torch.Tensor) -> torch.Tensor:
    """torch.sqrt with the same values, but a zero gradient where value == 0 instead of inf (inf * 0 = NaN)."""
    positive = value > 0
    return torch.where(positive, torch.sqrt(torch.where(positive, value, torch.ones_like(value))), torch.zeros_like(value))


def _update_running_stats(n, mu, sigma, x, mask):
    """timesfm3.torch.util.update_running_stats with _sqrt_with_finite_gradient in place of torch.sqrt.

    A patch that is all padding (a context whose leading gaps were trimmed, padded to the batch's longest context) has
    zero variance; the library's sqrt then sends NaN gradients into every LoRA weight, although the forecast is fine.
    Same forward values, so validation and backtests are unchanged.
    """
    is_legit = ~mask
    inc_n = is_legit.float().sum(dim=-1)
    inc_sum = torch.where(is_legit, x, torch.zeros_like(x)).sum(dim=-1)
    inc_mu = torch.where(inc_n == 0, torch.zeros_like(inc_sum), inc_sum / inc_n)
    x_diff_sq = torch.where(is_legit, (x - inc_mu.unsqueeze(-1)) ** 2, torch.zeros_like(x))
    inc_var = torch.where(inc_n == 0, torch.zeros_like(inc_sum), x_diff_sq.sum(dim=-1) / inc_n)
    inc_sigma = _sqrt_with_finite_gradient(inc_var)
    new_n = n + inc_n
    new_mu = torch.where(new_n == 0, torch.zeros_like(mu), (n * mu + inc_mu * inc_n) / new_n)
    new_sigma = _sqrt_with_finite_gradient(torch.where(
        new_n == 0, torch.zeros_like(sigma),
        (n * sigma * sigma + inc_n * inc_sigma * inc_sigma + n * (mu - new_mu) * (mu - new_mu)
         + inc_n * (inc_mu - new_mu) * (inc_mu - new_mu)) / new_n,
    ))
    return new_n, new_mu, new_sigma


_timesfm_util.update_running_stats = _update_running_stats


def load_lora_run(run_dir: Path, device: str = "cpu") -> TimesFM3Forecaster:
    """Attach a saved PEFT adapter to the exact TimesFM-3 revision it used."""
    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    forecaster = TimesFM3Forecaster.from_pretrained(
        record["base_checkpoint"], revision=record["base_revision"], device=device, local_files_only=True,
    )
    adapter = PeftModel.from_pretrained(forecaster.model, run_dir / "finetuned-ckpt").eval()
    forecaster.model = adapter.get_base_model()
    return forecaster


def decode_inputs(forecaster: TimesFM3Forecaster, contexts: np.ndarray, horizon: int,
                  covariates: np.ndarray | None = None) -> dict:
    """The decode() arguments predict_batch builds for these windows, step by step as in predict_batch.

    contexts: (b, T) target history with NaN gaps; covariates: (b, C, T + horizon) known weather or None.
    """
    output_patch, input_patch = forecaster.config.output_patch_length, forecaster.config.input_patch_length
    global_horizon = math.ceil(horizon / output_patch) * output_patch
    queries = []
    for i, context in enumerate(contexts):
        target = np.atleast_2d(np.asarray(context, dtype=np.float32))
        known = None if covariates is None else np.atleast_2d(np.asarray(covariates[i], dtype=np.float32))
        missing = np.isnan(target).all(axis=0)
        first = target.shape[-1] if missing.all() else int(np.argmax(~missing))
        if 0 < first < target.shape[-1]:
            target = target[:, first:]
            known = None if known is None else known[:, first:]
        elif first == target.shape[-1] and target.shape[-1]:
            target = np.zeros_like(target)
        queries.append(_Query(horizon=global_horizon, targets=linear_interpolation(target),
                              past_future_covariates=None if known is None else linear_interpolation(known)))
    longest = max(query.context_length for query in queries)
    batch_context = max(min(math.ceil(longest / input_patch) * input_patch, forecaster.global_context), input_patch)
    _, targets, masks, _, known = zip(*(query.format(batch_context) for query in queries))
    device = forecaster.device
    return {
        "target": torch.from_numpy(np.stack(targets)).to(device, dtype=torch.float32),
        "horizon": global_horizon,
        "past_future_covariates": None if covariates is None
        else torch.from_numpy(np.stack(known)).to(device, dtype=torch.float32),
        "mask": torch.from_numpy(np.stack(masks)).to(device, dtype=torch.bool),
    }


def forecast_quantiles(forecaster: TimesFM3Forecaster, contexts: np.ndarray, horizon: int,
                       covariates: np.ndarray | None = None) -> torch.Tensor:
    """(b, horizon, quantiles) in the units of the target, unsorted, differentiable through the model."""
    logits = _decode(forecaster.model, **decode_inputs(forecaster, contexts, horizon, covariates))
    return logits[:, 0, :horizon]


def training_loss(forecaster: TimesFM3Forecaster, batch: torch.Tensor, context: int,
                  known_covariates: torch.Tensor | None = None) -> torch.Tensor:
    """Pinball loss over the model quantiles; each window's errors are divided by its context's spread.

    decode() returns forecasts in MW, so without the scaling the windows with the most production would dominate.
    NaN labels (gaps, held-out steps) are left out of the loss.
    """
    batch = batch.detach().cpu().double()
    history = batch[:, :context]
    target = batch[:, context:].to(forecaster.device)
    horizon = target.shape[-1]
    covariates = None if known_covariates is None else known_covariates.cpu().numpy()
    quantiles = forecast_quantiles(forecaster, history.numpy(), horizon, covariates)

    observed = torch.isfinite(history)
    count = observed.sum(dim=1).clamp_min(1)
    filled = torch.where(observed, history, 0.0)
    mean = filled.sum(dim=1) / count
    spread = (torch.where(observed, history - mean[:, None], 0.0) ** 2).sum(dim=1) / count
    floor = 0.01 * filled.abs().sum(dim=1) / count            # a flat context still gets a usable scale
    scale = torch.maximum(spread.sqrt(), floor).clamp_min(1e-6).to(forecaster.device, quantiles.dtype)

    valid = torch.isfinite(target)
    labels = torch.where(valid, target, 0.0).to(quantiles.dtype)
    error = (labels.unsqueeze(-1) - quantiles) / scale[:, None, None]
    levels = quantiles.new_tensor(forecaster.model.quantiles)
    pinball = torch.maximum(levels * error, (levels - 1) * error)
    # Masking with where + sum (not boolean indexing) also keeps XPU tensors safe.
    pinball = torch.where(valid.unsqueeze(-1), pinball, 0.0)
    return pinball.sum() / (valid.sum() * len(levels)).clamp_min(1)


@torch.inference_mode()
def evaluate(forecaster: TimesFM3Forecaster, windows: torch.Tensor, context: int, batch_size: int,
             weather: torch.Tensor | None = None, d1: slice | None = None) -> dict:
    """Validation through the public predict_batch, the call the backtest makes (TimesFMAdapter)."""
    forecaster.model.eval()
    levels = list(forecaster.model.quantiles)
    picks = [levels.index(level) for level in (0.1, 0.5, 0.9)]
    losses, errors, intervals, d1_errors = [], [], [], []
    for start in range(0, len(windows), batch_size):
        batch = windows[start:start + batch_size]
        known = None if weather is None else weather[start:start + batch_size]
        actual = batch[:, context:].numpy()
        covariates = {} if known is None else {"past_future_covariates": list(known.numpy())}
        outputs = forecaster.predict_batch(list(batch[:, :context].numpy()), horizon=actual.shape[1],
                                           return_quantiles=True, **covariates)
        q10, q50, q90 = np.stack([output.quantiles[:, picks] for output in outputs]).transpose(2, 0, 1)
        losses.extend([training_loss(forecaster, batch, context, known).item()] * len(batch))
        errors.extend(rmse(y, p) for y, p in zip(actual, q50))
        intervals.extend(winkler(y, lo, hi) for y, lo, hi in zip(actual, q10, q90))
        if d1 is not None:
            d1_errors.extend(rmse(y[d1], p[d1]) for y, p in zip(actual, q50))
    scores = {"loss": float(np.mean(losses)), "RMSE": float(np.mean(errors)),
              "Winkler80": float(np.mean(intervals))}
    if d1 is not None:
        scores["RMSE_D1"] = float(np.mean(d1_errors))
    if not all(map(math.isfinite, scores.values())):
        raise RuntimeError(f"Non-finite validation scores: {scores}")
    return scores


def lora_targets(choice: str, head: bool = False) -> list[str]:
    return list(LORA_TARGETS[choice]) + ([HEAD_MODULE] if head else [])


def train(args: argparse.Namespace) -> Path:
    run_dir = config.BACKTEST_RESULTS_DIR / "finetuning" / "timesfm3" / args.run_id
    covariates = load_covariate_names(getattr(args, "covariates", "none"))
    record = start_training(run_dir, "timesfm3", args, BASE_CHECKPOINT, BASE_REVISION, "finetuned-ckpt",
                            covariates=covariates, pca_components=getattr(args, "pca", None))
    try:
        return _train(args, run_dir, record)
    except BaseException as exc:
        finish_training(run_dir, record, "failed", f"{type(exc).__name__}: {exc}")
        raise


def _train(args: argparse.Namespace, run_dir: Path, run_record: dict) -> Path:
    start = time.perf_counter()
    device = args.device
    if device == "auto":
        from src.models_tsfm import default_device
        device = default_device()
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch environment")
    if device == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        raise ValueError("XPU is unavailable in this PyTorch environment (install the torch +xpu build)")
    if device == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    if config.BACKTEST_LATENCY_STEPS != 0:
        raise ValueError("This training split assumes zero forecast latency")
    context = int(pd.Timedelta(days=args.context_days) / STEP)
    horizon = config.BACKTEST_HORIZON_STEPS

    torch.manual_seed(args.seed)
    covariates = run_record["covariates"]
    validation_scheme = getattr(args, "validation", None) or ("weeks" if covariates else "december")
    weeks = validation_scheme in ("weeks", "weeks-loss")
    validation_context = int(pd.Timedelta(days=30) / STEP) if weeks else context
    train_weather = validation_weather = d1 = labels = None
    inputs, pca_summary = [], {}
    if covariates:
        series, held_out, origins = load_covariate_inputs(context, horizon, covariates,
                                                          validation=validation_scheme,
                                                          validation_context=validation_context,
                                                          pca_components=run_record.get("pca_components"),
                                                          pca_summary=pca_summary)
        inputs = list(series[0]["past_covariates"])   # the raw covariates, or their principal components
        windows, train_weather, eligible = covariate_windows(series[0], inputs, context, horizon)
        labels = label_windows(series[0], context, horizon)
        validation = torch.from_numpy(np.stack([window["target"] for window in held_out]))
        validation_weather = torch.from_numpy(np.stack([
            [window["past_covariates"][name] for name in inputs] for window in held_out
        ]))
    else:
        if weeks:
            raise ValueError("Weeks validation requires covariates")
        windows, validation, origins = load_windows(context, horizon)
        eligible = torch.arange(len(windows))
    if weeks:
        day = pd.Timedelta(days=1)
        next_day = int((day - pd.Timedelta(f"{config.BACKTEST_ISSUE_TIME}:00")) / STEP)
        if horizon < next_day + int(day / STEP):
            raise ValueError("Forecast horizon does not cover the whole of D+1")
        d1 = slice(next_day, next_day + int(day / STEP))
    selection_metric = "RMSE_D1" if weeks else "loss"
    validation_interval = args.validation_interval or (100 if weeks else 50)

    forecaster = TimesFM3Forecaster.from_pretrained(
        BASE_CHECKPOINT, revision=BASE_REVISION, device=device, local_files_only=True,
    )
    if max(context, validation_context) > forecaster.global_context:
        raise ValueError("Training or validation context exceeds the checkpoint limit")
    if 1 + len(inputs) > forecaster.model.transformer_config.transformer.max_variates:
        raise ValueError(f"{len(inputs)} covariate inputs: TimesFM-3 was trained with at most "
                         f"{forecaster.model.transformer_config.transformer.max_variates} variates (target included); "
                         f"condense them with --pca")

    validation_args = (validation, validation_context, args.batch_size, validation_weather, d1)
    baseline = evaluate(forecaster, *validation_args)
    targets = lora_targets(args.lora_targets, args.lora_head)
    adapter = get_peft_model(forecaster.model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, target_modules=targets, lora_dropout=args.lora_dropout,
    ))
    forecaster.model = adapter.get_base_model()
    adapter.peft_config["default"].base_model_name_or_path = BASE_CHECKPOINT
    adapter.peft_config["default"].revision = BASE_REVISION
    trainable = [param for param in adapter.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=args.weight_decay)
    def lr_factor(step):
        if args.scheduler == "linear":
            return max(0.0, 1 - step / args.steps)
        if args.scheduler == "quadratic":   # learning_rate -> final_learning_rate along (1 - t/T)^2
            remaining = max(0.0, 1 - step / args.steps)
            final = args.final_learning_rate
            return (final + (args.learning_rate - final) * remaining ** 2) / args.learning_rate
        if args.warmup_steps and step < args.warmup_steps:
            return (step + 1) / args.warmup_steps
        progress = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1, max(0, progress))))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    sampler = torch.Generator().manual_seed(args.seed)
    print(f"{len(eligible):,} training windows, {len(origins)} {validation_scheme} validation origins, "
          f"{context} training and {validation_context} validation context steps, "
          f"{horizon} forecast steps, {len(covariates)} covariates as {len(inputs)} inputs, {device}", flush=True)
    print(f"Zero-shot validation: {baseline}", flush=True)

    checkpoint = run_dir / "finetuned-ckpt"
    best, reference, history, bad_evaluations, stopped_at = None, None, [], 0, None
    time_limit, stopped_reason = getattr(args, "time_limit_hours", None), None
    for step in range(1, args.steps + 1):
        if time_limit and best is not None and time.perf_counter() - start > time_limit * 3600:
            stopped_at, stopped_reason = step - 1, f"time limit of {time_limit} h"
            print(f"Stopping before step {step}: {stopped_reason} reached", flush=True)
            break
        adapter.train()
        optimizer.zero_grad(set_to_none=True)
        batch_losses = []
        for _ in range(args.gradient_accumulation):
            indices = eligible[torch.randint(len(eligible), (args.batch_size,), generator=sampler)]
            known = None if train_weather is None else train_weather[indices]
            loss = training_loss(forecaster, training_batch(windows, labels, indices, context), context, known)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite TimesFM loss at step {step}")
            (loss / args.gradient_accumulation).backward()
            batch_losses.append(loss.item())
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step % validation_interval == 0 or step == args.steps:
            scores = {"step": step, "training_batch_loss": float(np.mean(batch_losses)),
                      **evaluate(forecaster, *validation_args)}
            history.append(scores)
            print(f"Step {step}/{args.steps}: {scores}", flush=True)
            # Any improvement saves the checkpoint; only a relative improvement of at least --min-improvement since
            # the last such improvement resets the patience counter.
            if best is None or scores[selection_metric] < best[selection_metric]:
                best = scores
                adapter.save_pretrained(checkpoint, save_embedding_layers=False)
            if reference is None or scores[selection_metric] < reference * (1 - args.min_improvement):
                reference = scores[selection_metric]
                bad_evaluations = 0
            else:
                bad_evaluations += 1
            if args.patience and bad_evaluations >= args.patience:
                stopped_at, stopped_reason = step, "patience"
                print(f"Early stopping at step {step}: {bad_evaluations} evaluations without a "
                      f"{args.min_improvement:.2%} improvement in {selection_metric}", flush=True)
                break

    record = {**run_record, **vars(args), "device": device, "base_checkpoint": BASE_CHECKPOINT, "base_revision": BASE_REVISION,
              "backend": "peft", "target": "wind_MW", "covariates": covariates, "context_steps": context,
              "horizon_steps": horizon, "issue_time_utc": config.BACKTEST_ISSUE_TIME,
              "train_start": config.TRAIN_START, "validation": validation_scheme,
              "validation_start": (origins[0].normalize() if weeks else VALIDATION_START).isoformat(),
              "validation_end_exclusive": config.TRAIN_END,
              "validation_origins": [origin.isoformat() for origin in origins],
              "alpha": 2 * args.rank, "target_modules": targets,
              "trainable_parameters": sum(param.numel() for param in trainable),
              "training_window_count": len(eligible), "latency_steps": 0, "optimizer": "AdamW",
              "loss": "pinball over the model quantiles, errors divided by the context standard deviation",
              "validation_context_steps": validation_context, "checkpoint_metric": selection_metric,
              "validation_interval_steps": validation_interval, "early_stopped_at_step": stopped_at,
              "stopped_reason": stopped_reason, "model_inputs": inputs, "pca": pca_summary or None,
              "weights_licence": "TimesFM 3.0 weights: non-commercial licence",
              "zero_shot": baseline, "best": best, "validation_history": history}
    manifest = run_dir / "run.json"
    run_record.update(record)
    write_record(manifest, run_record)
    reloaded = evaluate(load_lora_run(run_dir, device), *validation_args)
    np.testing.assert_allclose(list(reloaded.values()), [best[key] for key in reloaded], rtol=1e-5, atol=1e-5)
    record.update(reloaded_validation=reloaded, elapsed_seconds=time.perf_counter() - start)
    run_record.update(record)
    finish_training(run_dir, run_record, "completed")
    return run_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--context-days", type=int, default=3)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "xpu"), default="auto")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--covariates", choices=COVARIATE_SETS, default="none",
                        help="weather covariates over context and horizon: config = the 7 configured wind columns, "
                             "dwd = every DWD column, all = DWD and the most recent Open-Meteo run (see "
                             "src/tuning_data.py)")
    parser.add_argument("--pca", type=parse_pca_components, default=None,
                        help="condense the covariates by a PCA fitted on 2024, as the backtest does: none (default), a "
                             "number of components or a share of explained variance, e.g. 0.95")
    parser.add_argument("--time-limit-hours", type=float, default=None,
                        help="stop training (keeping the best adapter) once this many hours have passed, so a job "
                             "with a walltime still saves and verifies its run")
    parser.add_argument("--validation", choices=("december", "weeks", "weeks-loss"),
                        help="defaults to weeks with covariates and December for target-only training; weeks-loss "
                             "hides the validation forecasts from the loss only, keeping them in training contexts")
    parser.add_argument("--lora-targets", choices=tuple(LORA_TARGETS), default="attention-mlp",
                        help="attention: q/k/v/out projections; attention-mlp: plus ff0/ff1; "
                             "all: plus the residual blocks (hidden/output/residual layers)")
    parser.add_argument("--lora-head", action="store_true", help="also put LoRA on output_head (the quantile head)")
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--scheduler", choices=("linear", "cosine", "quadratic"), default="linear",
                        help="linear: to 0; cosine: with optional warmup; quadratic: to --final-learning-rate")
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=0, help="Stop after this many evaluations without improvement; 0 disables")
    parser.add_argument("--validation-interval", type=int, default=None,
                        help="training steps between validations (default 100 with weeks validation, 50 with December)")
    parser.add_argument("--min-improvement", type=float, default=0.0,
                        help="smallest relative decrease of the selection metric (0.004 = 0.4%%) that counts as an "
                             "improvement for --patience; the best checkpoint is still kept on any improvement")
    parser.add_argument("--final-learning-rate", type=float, default=1e-5,
                        help="end value of the learning rate with --scheduler quadratic")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_id):
        parser.error("--run-id must start with a letter or digit and contain only letters, digits, underscores or hyphens")
    if min(args.steps, args.batch_size, args.rank, args.context_days) < 1:
        parser.error("steps, batch size, rank and context days must all be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning rate must be positive and finite")
    if not 0 <= args.lora_dropout < 1:
        parser.error("--lora-dropout must be in [0, 1)")
    if args.validation_interval is not None and args.validation_interval < 1:
        parser.error("--validation-interval must be positive")
    if args.gradient_accumulation < 1 or args.warmup_steps < 0 or args.warmup_steps > args.steps or args.patience < 0 or not 0 <= args.min_improvement < 1 or not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("Invalid accumulation, warmup, patience, min improvement (must be in [0, 1)) or weight decay")
    if args.scheduler != "cosine" and args.warmup_steps:
        parser.error("warmup is available with --scheduler cosine")
    if args.scheduler == "quadratic" and not 0 < args.final_learning_rate <= args.learning_rate:
        parser.error("--final-learning-rate must be positive and at most --learning-rate")
    if args.pca is not None and args.covariates == "none":
        parser.error("--pca needs covariates")
    if args.time_limit_hours is not None and args.time_limit_hours <= 0:
        parser.error("--time-limit-hours must be positive")
    if args.validation in ("weeks", "weeks-loss") and args.covariates == "none":
        parser.error(f"--validation {args.validation} requires covariates")
    print(f"Saved and verified {train(args)}", flush=True)
