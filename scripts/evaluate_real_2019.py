"""Exploratory 2019 zero-shot scores of any Chronos-2 checkpoints.

Same origins and metrics as ``evaluate_lmc_checkpoints.py`` (Ibirapuera and
Bahia, 2019, daily origins, 96 h context and horizon), but the checkpoints are
given as repeated ``--model LABEL=PATH`` arguments. The year 2019 was inspected
during development, so these scores are exploratory, not confirmatory. Each
dataset is summarized on its own; datasets are never pooled.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--air", type=Path, required=True)
    parser.add_argument("--energy", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True, metavar="LABEL=PATH",
                        help="checkpoint folder; repeat for several models")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    models = dict(item.split("=", 1) for item in args.model)

    windows = {
        "ibirapuera": select_windows(load_ibirapuera(args.air), year=2019),
        "bahia": select_windows(load_brazil_energy(args.energy, state="BA", year=2019), year=2019),
    }
    result = {
        "protocol": {
            "status": "exploratory_2019",
            "context": 96,
            "horizon": 96,
            "origin_stride_hours": 24,
            "minimum_observed_fraction": 0.8,
            "seasonal_period_hours": 24,
            "device": args.device,
            "batch_size": args.batch_size,
            "model_paths": models,
        },
        "domains": {},
    }
    for name, item in windows.items():
        result["domains"][name] = {
            "eligible_origins": item.eligible_count,
            "used_origins": len(item.origins),
            "channels": item.channels,
            "seasonal": observed_metrics(
                seasonal_naive(item.context, item.target.shape[1]), item.target, item.channels
            )["per_channel"],
        }

    from tsfmxai.models.chronos2_indexed import load_backbone

    for label, path in models.items():
        model = load_backbone(path).to(args.device).eval()
        for name, item in windows.items():
            predictions = forecast_chronos2(model, item, device=args.device, batch_size=args.batch_size)
            result["domains"][name][label] = observed_metrics(
                predictions, item.target, item.channels
            )["per_channel"]
        del model

    summary = {}
    for name, item in result["domains"].items():
        summary[name] = {}
        for label in models:
            ratios = [item[label][c]["mae"] / item["seasonal"][c]["mae"] for c in item["channels"]]
            summary[name][label] = {
                "relative_mae_geomean": math.exp(sum(map(math.log, ratios)) / len(ratios)),
                "channels_better_than_seasonal": sum(r < 1 for r in ratios),
                "channels": len(ratios),
            }
    result["summary"] = summary
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
