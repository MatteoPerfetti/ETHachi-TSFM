"""Run one batch in the isolated Uni2TS interpreter."""
import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from tuning.train_moirai import adapter_options, load_model, predict_quantiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--patch-size", type=int, required=True)
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    with np.load(args.inputs, allow_pickle=False) as arrays:
        contexts = arrays["contexts"]
        weather = arrays["weather"] if "weather" in arrays else None
    options = {}
    if args.adapter:
        record = json.loads((args.adapter.parent / "run.json").read_text(encoding="utf-8"))
        options = dict(rank=record["rank"], artifact=args.adapter, **adapter_options(record))
    model, _ = load_model(
        contexts.shape[1], args.device, horizon=args.horizon, patch_size=args.patch_size,
        covariate_count=0 if weather is None else weather.shape[-1], **options,
    )
    torch.manual_seed(42)
    outputs = [predict_quantiles(model, context, None if weather is None else weather[i], args.device)
               for i, context in enumerate(contexts)]
    packages = {name: version(name) for name in ("torch", "uni2ts", "numpy", "pandas")}
    np.savez(args.output, quantiles=np.stack(outputs), packages=json.dumps(packages))


if __name__ == "__main__":
    main()
