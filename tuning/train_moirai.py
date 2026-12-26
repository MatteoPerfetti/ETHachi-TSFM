"""Train or backtest Moirai in the dedicated Uni2TS environment."""

import argparse
import re
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file
from torch import nn
from uni2ts.loss.packed import PackedNLLLoss
from uni2ts.model.moirai import MoiraiForecast, MoiraiModule

import config
from src.metrics import rmse, winkler
from src.tsfm_runs import write_record

CHECKPOINT = config.MODELS_REGISTRY["moirai"]["checkpoint"]
REVISION = config.MODELS_REGISTRY["moirai"]["revision"]
PATCH = config.MODELS_REGISTRY["moirai"]["patch_size"]
PATCH_SIZES = (8, 16, 32, 64, 128)
HORIZON = config.BACKTEST_HORIZON_STEPS
STEP = pd.Timedelta(minutes=15)
LORA_TARGETS = {"qv": ("q_proj", "v_proj"), "qkvo": ("q_proj", "k_proj", "v_proj", "out_proj")}


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha=None, dropout=0.0):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        self.scale = (2 * rank if alpha is None else alpha) / rank
        self.dropout = nn.Dropout(dropout)
        nn.init.zeros_(self.up.weight)

    def forward(self, inputs):
        return self.base(inputs) + self.scale * self.up(self.down(self.dropout(inputs)))


def attach_lora(module, rank, projections="qv", *, alpha=None, dropout=0.0, extra_trainable="none"):
    module.requires_grad_(False)
    targets = set(LORA_TARGETS[projections])
    layers = [(name, layer) for name, layer in module.named_modules()
              if isinstance(layer, nn.Linear) and name.rsplit(".", 1)[-1] in targets]
    if {name.rsplit(".", 1)[-1] for name, _ in layers} != targets:
        raise RuntimeError("Missing Moirai attention projections")
    # Initialize shared Q/V adapters in the same order for both variants.
    layers.sort(key=lambda item: item[0].rsplit(".", 1)[-1] not in LORA_TARGETS["qv"])
    weights = {}
    for name, layer in layers:
        adapter = LoRALinear(layer, rank, alpha, dropout)
        parent, attribute = name.rsplit(".", 1)
        setattr(module.get_submodule(parent), attribute, adapter)
        weights[f"{name}.lora_A.weight"] = adapter.down.weight
        weights[f"{name}.lora_B.weight"] = adapter.up.weight
    if extra_trainable != "none":
        extra = {name: parameter for name, parameter in module.named_parameters()
                 if (extra_trainable == "var-bias" and "var_attn_bias" in name.split("."))
                 or (extra_trainable == "head" and name.startswith("param_proj."))}
        if not extra:
            raise RuntimeError(f"Missing parameters for {extra_trainable}")
        for parameter in extra.values():
            parameter.requires_grad_(True)
        weights.update(extra)
    return weights


def load_model(context, device, rank=None, artifact=None, covariate_count=0, *,
               horizon=HORIZON, patch_size=PATCH, revision=REVISION, past_covariate_count=0,
               projections="qv", alpha=None, dropout=0.0, extra_trainable="none"):
    snapshot = snapshot_download(CHECKPOINT, revision=revision, local_files_only=True)
    module = MoiraiModule.from_pretrained(snapshot, local_files_only=True)
    weights = attach_lora(module, rank, projections, alpha=alpha, dropout=dropout,
                          extra_trainable=extra_trainable) if rank is not None else {}
    if artifact is not None:
        saved = load_file(artifact)
        if saved.keys() != weights.keys():
            raise ValueError("Adapter does not match the Moirai attention projections")
        with torch.no_grad():
            for key, parameter in weights.items():
                parameter.copy_(saved[key])
    model = MoiraiForecast(
        module=module, prediction_length=horizon, context_length=context,
        patch_size=patch_size, num_samples=100, target_dim=1,
        feat_dynamic_real_dim=covariate_count, past_feat_dynamic_real_dim=past_covariate_count,
    )
    return model.to(device).eval(), weights


def adapter_options(settings):
    """Recover the adapter architecture, including legacy Q/V checkpoints."""
    return dict(projections=settings.get("projections", "qv"), alpha=settings.get("lora_alpha"),
                dropout=settings.get("lora_dropout", 0.0),
                extra_trainable=settings.get("extra_trainable", "none"))


def training_loss(model, batch, weather=None):
    context = model.hparams.context_length
    patch_size = model.hparams.patch_size
    observed = torch.isfinite(batch)
    batch = torch.where(observed, batch, 0)
    target, mask, sid, tid, vid, predict = model._convert(
        patch_size, past_target=batch[:, :context], future_target=batch[:, context:],
        past_observed_target=observed[:, :context], future_observed_target=observed[:, context:],
        past_is_pad=torch.zeros_like(observed[:, :context, 0]),
        feat_dynamic_real=weather,
        observed_feat_dynamic_real=None if weather is None else torch.ones_like(weather, dtype=torch.bool),
    )
    distribution = model.module(target, mask, sid, tid, vid, predict, torch.full_like(tid, patch_size))
    return PackedNLLLoss()(distribution, target, predict, mask, sid, vid)


@torch.inference_mode()
def predict_quantiles(model, context, features, device, *, past_features=None):
    past = torch.as_tensor(context, device=device).reshape(1, len(context), 1)
    covariates = None if features is None else torch.as_tensor(features, device=device).unsqueeze(0)
    past_covariates = None if past_features is None else torch.as_tensor(past_features, device=device).unsqueeze(0)
    samples = model(past, torch.ones_like(past, dtype=torch.bool),
                    torch.zeros((1, len(context)), dtype=torch.bool, device=device),
                    feat_dynamic_real=covariates,
                    observed_feat_dynamic_real=None if covariates is None else
                    torch.ones_like(covariates, dtype=torch.bool),
                    past_feat_dynamic_real=past_covariates,
                    past_observed_feat_dynamic_real=None if past_covariates is None else
                    torch.ones_like(past_covariates, dtype=torch.bool))
    return np.quantile(samples[0].cpu().numpy(), [0.1, 0.5, 0.9], axis=0)


def learning_rate_at_step(initial, final, step, steps):
    if final is None or step == 1:
        return initial
    if step == steps:
        return final
    return initial * (final / initial) ** ((step - 1) / (steps - 1))



def windows(dataset, columns, context, validation_context):
    """Read each issue's past and future weather through the same lead rules as the backtest."""
    from src.dataset import RollingHorizon

    start, end = pd.Timestamp(config.TRAIN_START), pd.Timestamp(config.TRAIN_END)
    issues = RollingHorizon.daily(start, end, config.BACKTEST_ISSUE_TIME, HORIZON, latency_steps=0)
    issues = [h for h in issues if h.last_valid_time < end]
    validation = [h for h in issues if h.issue_time.day <= 7
                  and h.context_start(validation_context) >= dataset.target.index[0]]
    train_target = dataset.target.loc[start:end].copy()
    for h in validation:
        train_target.loc[h.valid_times] = np.nan

    def window(h, target, length, masked):
        times = pd.date_range(h.context_start(length), periods=length + HORIZON, freq=STEP)
        values = target.reindex(times).to_numpy(np.float32)
        if not np.isfinite(values[length:]).all() or not np.isfinite(values[:length]).any():
            return None
        if not masked and not np.isfinite(values).all():
            return None
        weather = None
        if columns:
            weather = h.covariates(dataset.weather, columns, times).to_numpy(np.float32)
            if not np.isfinite(weather).all():
                return None
        return values, weather

    train = [window(h, train_target, context, True) for h in issues if h.context_start(context) >= start]
    valid = [(h, window(h, dataset.target, validation_context, False)) for h in validation]
    return [w for w in train if w is not None], [(h, w) for h, w in valid if w is not None]


def validate(model, valid, device, seed):
    torch.manual_seed(seed)
    scores, forecasts = [], []
    for _, (values, weather) in valid:
        prediction = predict_quantiles(model, values[:-HORIZON], weather, device)
        actual = values[-HORIZON:]
        scores.append((rmse(actual, prediction[1]), winkler(actual, prediction[0], prediction[2])))
        forecasts.append(prediction)
    if not np.isfinite(forecasts).all():
        raise ValueError("Non-finite validation forecast")
    return dict(zip(("rmse", "winkler80"), np.mean(scores, axis=0).tolist())), np.stack(forecasts)


def train(args, run_dir, dataset, columns):
    context = args.train_context_days * 96
    validation_context = args.context_days * 96
    training, valid = windows(dataset, columns, context, validation_context)
    if args.limit:
        valid = valid[:args.limit]
    if len(training) < args.batch_size or not valid:
        raise ValueError("Too few complete training or validation windows")
    model, weights = load_model(context, args.device, args.rank, covariate_count=len(columns),
                                patch_size=args.patch_size, **adapter_options(vars(args)))
    trainable_parameters = sum(p.numel() for p in weights.values())
    if trainable_parameters != sum(p.numel() for p in model.module.parameters() if p.requires_grad):
        raise RuntimeError("Trainable model parameters do not match saved adapter parameters")
    print(f"Training on {len(training)} eligible issues. Validation issues: {len(valid)}.", flush=True)
    optimizer = torch.optim.AdamW(weights.values(), lr=args.learning_rate, weight_decay=args.weight_decay)
    rng = np.random.default_rng(args.seed)
    best = float("inf")
    history = []
    for step in range(1, args.steps + 1):
        learning_rate = learning_rate_at_step(args.learning_rate, args.final_learning_rate, step, args.steps)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        model.train()
        indices = rng.choice(len(training), args.batch_size, replace=False)
        batch = torch.as_tensor(np.stack([training[i][0] for i in indices]), device=args.device).unsqueeze(-1)
        covariates = None
        if columns:
            covariates = torch.as_tensor(np.stack([training[i][1] for i in indices]), device=args.device)
        optimizer.zero_grad(set_to_none=True)
        loss = training_loss(model, batch, covariates)
        loss.backward()
        if not torch.isfinite(loss) or any(
            p.grad is None or not torch.isfinite(p.grad).all() for p in weights.values()
        ):
            raise RuntimeError(f"Non-finite loss or missing/non-finite LoRA gradients at step {step}")
        if args.max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(weights.values(), args.max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 10 == 0:
            print(f"Training step {step}/{args.steps}: loss={loss.item():.6f}, lr={learning_rate:.8g}", flush=True)
        if step % args.validate_every == 0 or step == args.steps:
            devices = [torch.cuda.current_device()] if args.device == "cuda" else []
            with torch.random.fork_rng(devices=devices), model.hparams_context(context_length=validation_context):
                validation_scores, predictions = validate(model.eval(), valid, args.device, args.seed)
            score = validation_scores["rmse"]
            history.append(dict(step=step, loss=loss.item(), learning_rate=learning_rate, validation=validation_scores))
            print(history[-1], flush=True)
            if score < best:
                if not any(p.detach().count_nonzero() for key, p in weights.items()
                           if key.endswith(".lora_B.weight")):
                    raise RuntimeError("LoRA projections did not change during training")
                best = score
                best_step = step
                best_q = predictions
                save_file({name: p.detach().cpu().contiguous() for name, p in weights.items()},
                          run_dir / "adapter.safetensors")
    del optimizer, model, weights
    reloaded, _ = load_model(validation_context, args.device, args.rank, run_dir / "adapter.safetensors", len(columns),
                             patch_size=args.patch_size, **adapter_options(vars(args)))
    reloaded_scores, repeated = validate(reloaded, valid, args.device, args.seed)
    np.testing.assert_array_equal(best_q, repeated)
    record = dict(vars(args), model="moirai", target="wind_MW", status="completed",
                  base_checkpoint=CHECKPOINT, base_revision=REVISION, backend="custom",
                  adapter_path="adapter.safetensors", covariates=columns, weather_source="previous_runs",
                  horizon_steps=HORIZON, best_step=best_step, context_steps=context,
                  train_start=config.TRAIN_START, train_end=config.TRAIN_END,
                  validation_origins=len(valid), validation_context=validation_context,
                  validation_issue_times=[h.issue_time.isoformat() for h, _ in valid],
                  training_origin_count=len(training), checkpoint_metric="rmse_all",
                  lora_target_modules=list(LORA_TARGETS[args.projections]),
                  trainable_parameters=trainable_parameters, reloaded_validation=reloaded_scores,
                  learning_rate_schedule="exponential" if args.final_learning_rate is not None else "constant",
                  history=history, versions={name: version(name) for name in ("torch", "uni2ts", "pandas", "numpy")})
    write_record(run_dir / "run.json", record)


def main():
    from src.dataset import load_dataset

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train"])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--context-days", type=int, choices=[3, 7, 14, 30], default=3)
    parser.add_argument("--train-context-days", type=int, choices=[3, 7, 14, 30],
                        help="Training context length; defaults to the validation/test context")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, help="Defaults to twice the adapter rank")
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--extra-trainable", choices=("none", "var-bias", "head"), default="none")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, help="Optional gradient clipping threshold")
    parser.add_argument("--patch-size", type=int, choices=PATCH_SIZES, default=PATCH)
    parser.add_argument("--projections", choices=LORA_TARGETS, default="qv")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--final-learning-rate", type=float,
                        help="Exponentially decay from the initial rate to this rate over the training steps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validate-every", type=int, default=50)
    parser.add_argument("--limit", type=int, default=0, help="Cap validation origins for a smoke run")
    parser.add_argument("--covariates", choices=["none", "config"], default="config")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_id):
        parser.error("Invalid run ID")
    if min(args.steps, args.batch_size, args.rank, args.validate_every) < 1 or args.limit < 0:
        parser.error("Invalid steps, batch size, rank, validation interval or limit")
    if args.train_context_days is None:
        args.train_context_days = args.context_days
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate must be finite and positive")
    if args.final_learning_rate is not None and (
        not np.isfinite(args.final_learning_rate) or not 0 < args.final_learning_rate <= args.learning_rate
        or args.steps < 2
    ):
        parser.error("Learning rate decay requires at least two steps and a positive final rate at most the initial rate")
    if args.lora_alpha is None:
        args.lora_alpha = 2 * args.rank
    if not np.isfinite(args.lora_alpha) or args.lora_alpha <= 0:
        parser.error("LoRA alpha must be finite and positive")
    if not 0 <= args.lora_dropout < 1 or not np.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("Invalid LoRA dropout or weight decay")
    if args.max_grad_norm is not None and (not np.isfinite(args.max_grad_norm) or args.max_grad_norm <= 0):
        parser.error("Gradient clipping threshold must be finite and positive")
    torch.manual_seed(args.seed)
    dataset = load_dataset("wind")
    columns = list(config.TSFM_COVARIATES["wind"]) if args.covariates == "config" else []
    run_dir = config.BACKTEST_RESULTS_DIR / "finetuning" / "moirai" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_record(run_dir / "run.json", dict(vars(args), model="moirai", status="running",
                                           context_steps=args.train_context_days * 96, horizon_steps=HORIZON))
    try:
        train(args, run_dir, dataset, columns)
    except BaseException as exc:
        write_record(run_dir / "run.json", dict(vars(args), model="moirai", status="failed", error=str(exc)))
        raise


if __name__ == "__main__":
    main()
