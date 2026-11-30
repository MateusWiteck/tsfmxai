"""Cross-evaluate equation-head checkpoints on the fixed validation corpora of several runs.

Each run's ``validation.jsonl`` is measured on that run's own validation corpus, drawn from
its own generator configuration. When two runs use different generators (e.g. the Heaps-90%
/ noise x0.05 arm), their curves are not on the same data. This script evaluates the final
checkpoint (``latest.pt``) of every run on every listed corpus with the training code's
metrics: forecast quantile loss, skeleton MSE of unit vectors (cosine = 1 - 48 * MSE for the
96-dimensional teacher root), Smooth-L1 of log sigma and mean |sigma_hat / sigma - 1|.

Usage:
  python scripts/evaluate_head_validation.py OUT.json LABEL=TRAIN_DIR [LABEL=TRAIN_DIR ...]
Every TRAIN_DIR must contain latest.pt, model_final/ and validation_corpus/{independent,correlated}.
"""
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, "src")
from tsfmxai.models.chronos2_equation import (Chronos2EquationModel,  # noqa: E402
                                              equation_training_loss)
from tsfmxai.models.chronos2_indexed import load_backbone  # noqa: E402
from tsfmxai.pipelines.prior_baselines import SavedBatches, _inputs  # noqa: E402

MICROBATCH = 16
STAGES = ("independent", "correlated")
torch.set_num_threads(6)


def load(train):
    saved = torch.load(Path(train) / "latest.pt", map_location="cpu", weights_only=False, mmap=True)
    model = Chronos2EquationModel(load_backbone(Path(train) / "model_final"), skeleton_dimension=96)
    model.load_state_dict(saved["model"], strict=True)
    model.eval()
    return model


def measure(model, folder):
    count = len(list(Path(folder).glob("*.npz")))
    loader = DataLoader(SavedBatches(folder, count), batch_size=None, num_workers=0)
    sums = {"forecast": 0.0, "skeleton": 0.0, "log_sigma": 0.0}
    pieces, examples, errors = 0, 0, []
    with torch.no_grad():
        for batch in loader:
            for start in range(0, len(batch["context"]), MICROBATCH):
                inputs = _inputs(batch, model.chronos, "cpu", start, start + MICROBATCH)
                for key in ("teacher_embedding", "equation_target_mask", "noise_std", "noise_mask"):
                    inputs[key] = batch[key][start:start + MICROBATCH].reshape(
                        -1, *batch[key].shape[2:])
                output = model(inputs)
                _, terms = equation_training_loss(output, inputs)
                n = min(MICROBATCH, len(batch["context"]) - start)
                sums["forecast"] += terms["forecast"].item() * n
                examples += n
                sums["skeleton"] += terms["skeleton_embedding"].item()
                sums["log_sigma"] += terms["innovation_log_std"].item()
                pieces += 1
                mask = inputs["noise_mask"].bool()
                if mask.any():
                    ratio = output["predicted_log_noise_std"].exp()[mask] / inputs["noise_std"][mask]
                    errors.append((ratio - 1).abs())
    skeleton = sums["skeleton"] / pieces
    return {"forecast_loss": sums["forecast"] / examples, "skeleton_mse": skeleton,
            "skeleton_cosine": 1 - 48 * skeleton, "log_sigma_loss": sums["log_sigma"] / pieces,
            "sigma_relative_error": float(torch.cat(errors).mean()) if errors else None,
            "examples": examples}


def main():
    out, specs = sys.argv[1], [s.split("=", 1) for s in sys.argv[2:]]
    report = {"corpora": {label: str(Path(train) / "validation_corpus") for label, train in specs},
              "results": {}}
    for model_label, train in specs:
        model = load(train)
        report["results"][model_label] = {}
        for corpus_label, corpus_train in specs:
            for stage in STAGES:
                metrics = measure(model, Path(corpus_train) / "validation_corpus" / stage)
                report["results"][model_label][f"{corpus_label}/{stage}"] = metrics
                print(model_label, corpus_label, stage, json.dumps(metrics), flush=True)
        del model
    Path(out).write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
