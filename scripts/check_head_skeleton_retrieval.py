"""Does the equation head identify the skeleton of the equation that generated a channel?

Fresh systems from the forecasting generator (configuration of the equation-head runs, a
data split used by neither training nor validation). For every AST channel the head predicts a
root embedding from the series context; the gallery holds one teacher root per distinct canonical
skeleton in the sample (mean of the unit roots of its channels). Top-1 is correct when the most
cosine-similar gallery entry is the channel's true skeleton. Results are stratified by
r = innovation std / context std (the Chronos-2 instance scale), i.e. by how much of the
channel is unpredictable noise.

Reference rows: the teacher's own root (ceiling) and always answering the most frequent skeleton.

Usage: python scripts/check_head_skeleton_retrieval.py [--config CONFIG] OUT.json LABEL=TRAIN_DIR [...]
CONFIG defaults to configs/experiments/prior_baseline_frozen_head.json (the generator of the
first head arms); pass the config of another head arm to sample from its generator.
"""
import json
import sys
import time
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, "src")
from tsfmxai.models.chronos2_equation import Chronos2EquationModel  # noqa: E402
from tsfmxai.models.chronos2_indexed import load_backbone  # noqa: E402
from tsfmxai.pipelines.equation_targets import EquationTargetTeacher  # noqa: E402
from tsfmxai.pipelines.prior_baselines import (PriorProtocol, _batch_tensors,  # noqa: E402
                                               _dataset, _inputs)

BATCHES = 50          # per stage
SPLIT = 7             # training uses split 0, validation split 1
BINS = [(0.0, 0.5), (0.5, 0.8), (0.8, 0.95), (0.95, 10.0)]
torch.manual_seed(0)
torch.set_num_threads(6)

arguments = sys.argv[1:]
config = "configs/experiments/prior_baseline_frozen_head.json"
if arguments[0] == "--config":
    config, arguments = arguments[1], arguments[2:]
out_path, specs = arguments[0], [s.split("=", 1) for s in arguments[1:]]
protocol = PriorProtocol.read(config)
teacher = EquationTargetTeacher("outputs/teacher_release_six_series_mixed/models", "")

# 1. sample batches, teacher targets and skeleton keys
t0 = time.time()
batches, keys, stages = [], [], []
for stage in ("independent", "correlated"):
    source = _dataset(protocol, "own", stage, None, None, BATCHES, split=SPLIT)
    for index in range(BATCHES):
        raw = source[index]
        item = _batch_tensors(raw)
        item.update({k: torch.as_tensor(v) for k, v in teacher.targets(raw).items()})
        mask = item["equation_target_mask"].numpy()
        for example, metadata in enumerate(raw["metadata"]):
            for channel in range(mask.shape[1]):
                if mask[example, channel]:
                    enc = teacher.codec.encode(metadata["system"].equations[channel])
                    keys.append(json.dumps(enc["skeleton"]))
                    stages.append(stage)
        batches.append(item)
print(f"sampled {len(batches)} batches, {len(keys)} AST channels, {time.time() - t0:.0f}s", flush=True)

masks = [b["equation_target_mask"].numpy() for b in batches]
truth = np.concatenate([b["teacher_embedding"].numpy()[m] for b, m in zip(batches, masks)])
ratio = np.concatenate([b["noise_std"].numpy()[m] for b, m in zip(batches, masks)])
unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
truth = unit(truth)
names = sorted(set(keys))
index_of = {k: i for i, k in enumerate(names)}
label = np.array([index_of[k] for k in keys])
gallery = unit(np.stack([truth[label == i].mean(0) for i in range(len(names))]))
counts = Counter(keys)
majority = index_of[counts.most_common(1)[0][0]]


def score(vectors):
    sim = unit(vectors) @ gallery.T
    own = sim[np.arange(len(label)), label]
    rank = (sim > own[:, None]).sum(1)
    return rank, (unit(vectors) * truth).sum(1)


def summarize(rank, cosine, chosen=None):
    rows = {}
    for name, sel in [("all", np.ones_like(ratio, bool))] + [
            (f"r in [{a}, {b})", (ratio >= a) & (ratio < b)) for a, b in BINS]:
        if sel.sum() == 0:
            continue
        ranked = cosine is not None  # the frequency baseline has no ranking
        rows[name] = {"channels": int(sel.sum()), "top1": float((rank[sel] == 0).mean()),
                      "top5": float((rank[sel] < 5).mean()) if ranked else None,
                      "median_rank": float(np.median(rank[sel])) if ranked else None,
                      "cos_with_target": float(np.mean(cosine[sel])) if cosine is not None else None}
    return rows


results = {"teacher_root (ceiling)": summarize(*score(truth)),  # trivial: gallery built from these roots
           "most frequent skeleton": summarize(np.where(label == majority, 0, 1), None)}

# 2. each head
for name, train in specs:
    saved = torch.load(f"{train}/latest.pt", map_location="cpu", weights_only=False, mmap=True)
    model = Chronos2EquationModel(load_backbone(f"{train}/model_final"), skeleton_dimension=96)
    model.load_state_dict(saved["model"], strict=True)
    model.eval()
    del saved
    predicted = []
    with torch.no_grad():
        for b, m in zip(batches, masks):
            rows = []
            for o in range(0, len(b["context"]), 16):
                rows.append(model(_inputs(b, model.chronos, "cpu", o, o + 16))["skeleton_embedding"].numpy())
            # The head returns one row per (example, channel), examples major.
            predicted.append(np.concatenate(rows).reshape(m.shape[0], m.shape[1], -1)[m])
    results[name] = summarize(*score(np.concatenate(predicted)))
    print(name, json.dumps(results[name]["all"]), flush=True)

report = {"config": config, "batches_per_stage": BATCHES, "split": SPLIT, "ast_channels": len(keys),
          "distinct_skeletons": len(names), "chance_top1": 1 / len(names),
          "most_frequent_skeleton_share": counts.most_common(1)[0][1] / len(keys),
          "share_r_above_0_8": float((ratio > 0.8).mean()),
          "teacher": teacher.provenance, "results": results}
with open(out_path, "w", encoding="utf-8") as stream:
    json.dump(report, stream, indent=1, default=str)
print(json.dumps(report, indent=1, default=str))
