"""Sensitivity of channel-indexed Chronos-2 forecasts to the order of real channels.

A checkpoint with a channel-index embedding (the equation-head arms) can give
different forecasts when the same channels are supplied in another order. For
each 2019 dataset (Ibirapuera, Bahia), this script scores the supplied order and
``--permutations`` further orders drawn without replacement with ``--seed``,
always on the same origins. The summary per order is the geometric mean over
channels of MAE relative to the 24-hour seasonal naive; the report gives the
supplied-order value and the range over all evaluated orders.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsfmxai.evaluation.prior_outcome import seasonal_naive
from tsfmxai.evaluation.real_world import (
    forecast_chronos2,
    load_brazil_energy,
    load_ibirapuera,
    observed_metrics,
    select_windows,
)


def channel_orders(n_channels: int, count: int, seed: int) -> list[list[int]]:
    """The supplied order followed by ``count`` distinct other permutations."""
    identity = list(range(n_channels))
    others = [list(p) for p in itertools.permutations(identity) if list(p) != identity]
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(others), size=min(count, len(others)), replace=False)
    return [identity] + [others[i] for i in sorted(chosen.tolist())]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--air", type=Path, required=True)
    parser.add_argument("--energy", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True, metavar="LABEL=PATH")
    parser.add_argument("--permutations", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    models = dict(item.split("=", 1) for item in args.model)

    windows = {
        "ibirapuera": select_windows(load_ibirapuera(args.air), year=2019),
        "bahia": select_windows(load_brazil_energy(args.energy, state="BA", year=2019), year=2019),
    }
    orders = {name: channel_orders(len(item.channels), args.permutations, args.seed)
              for name, item in windows.items()}
    seasonal = {name: observed_metrics(seasonal_naive(item.context, item.target.shape[1]),
                                       item.target, item.channels)["per_channel"]
                for name, item in windows.items()}
    result = {"protocol": {"status": "exploratory_2019_channel_order", "context": 96, "horizon": 96,
                           "permutations": args.permutations, "seed": args.seed,
                           "device": args.device, "model_paths": models},
              "orders": orders, "results": {}, "summary": {}}

    from tsfmxai.models.chronos2_indexed import load_backbone

    for label, path in models.items():
        model = load_backbone(path).to(args.device).eval()
        result["results"][label], result["summary"][label] = {}, {}
        for name, item in windows.items():
            scores = []
            for order in orders[name]:
                prediction = forecast_chronos2(model, item, device=args.device,
                                               batch_size=args.batch_size, channel_order=order)
                metrics = observed_metrics(prediction, item.target, item.channels)["per_channel"]
                ratios = [metrics[c]["mae"] / seasonal[name][c]["mae"] for c in item.channels]
                scores.append({"order": order, "per_channel": metrics,
                               "relative_mae_geomean": math.exp(sum(map(math.log, ratios)) / len(ratios))})
            values = [s["relative_mae_geomean"] for s in scores]
            result["results"][label][name] = scores
            result["summary"][label][name] = {"supplied_order": values[0], "minimum": min(values),
                                              "maximum": max(values), "orders": len(values)}
        del model

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
