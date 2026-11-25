"""Does the frozen teacher's root embedding identify the skeleton of generator equations?

For distinct canonical skeletons sampled from the forecasting generator (configuration of the
equation-head runs), encode each equation twice: as generated, and with every coefficient
multiplied by an independent factor in [0.5, 1.5] (same structure, different values). Each
perturbed root searches, by cosine, the generated roots; top-1 is correct when it finds its twin.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, "src")
from tsfmxai.pipelines.prior_baselines import PriorProtocol, own_plan
from tsfmxai.datasets.online import OnlineBatchDataset
from tsfmxai.pipelines.equation_targets import EquationTargetTeacher

TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
torch.manual_seed(0); rng = np.random.default_rng(2026)
protocol = PriorProtocol.read("configs/experiments/prior_baseline_frozen_head.json")
teacher = EquationTargetTeacher("outputs/teacher_release_six_series_mixed/models", "")
print("teacher", teacher.provenance)

seen, rows, meta = set(), [], []
plan_batches = 400
t0 = time.time()
for split in range(50):
    data = OnlineBatchDataset(own_plan(protocol, "independent", plan_batches, split=split))
    for b in range(len(data)):
        item = data[b]
        for metadata in item["metadata"]:
            system = metadata["system"]
            for channel, family in enumerate(metadata.get("channel_families", ())):
                if family != "ast":
                    continue
                enc = teacher.codec.encode(system.equations[channel])
                if len(enc["prefix_ids"]) > teacher.encoder.max_nodes:
                    continue
                key = json.dumps(enc["skeleton"])
                if key in seen:
                    continue
                seen.add(key); rows.append(enc)
                meta.append({"method": system.treatments[channel].method, "ops": enc["operator_count"],
                             "params": enc["parameter_count"]})
                if len(rows) >= TARGET:
                    break
            if len(rows) >= TARGET: break
        if len(rows) >= TARGET: break
    print("split", split, "distinct", len(rows), "%.0fs" % (time.time() - t0), flush=True)
    if len(rows) >= TARGET: break

def roots(values_list):
    out = []
    for start in range(0, len(rows), 512):
        chunk = rows[start:start + 512]
        width = max(len(r["prefix_ids"]) for r in chunk)
        ids = torch.zeros((len(chunk), width), dtype=torch.long)
        vals = torch.zeros((len(chunk), width))
        lengths = torch.tensor([len(r["prefix_ids"]) for r in chunk])
        for i, r in enumerate(chunk):
            ids[i, :len(r["prefix_ids"])] = torch.tensor(r["prefix_ids"])
            vals[i, :len(r["prefix_ids"])] = torch.tensor(values_list[start + i])
        with torch.no_grad():
            _, _, root = teacher.encoder({"prefix_ids": ids, "prefix_values": vals, "lengths": lengths})
        out.append(root)
    return torch.cat(out).numpy()

original = [r["prefix_values"] for r in rows]
perturbed = [[v * rng.uniform(0.5, 1.5) if pid == 3 else v for v, pid in zip(r["prefix_values"], r["prefix_ids"])]
             for r in rows]
A, B = roots(original), roots(perturbed)

def evaluate(a, b, label):
    a = a / np.linalg.norm(a, axis=1, keepdims=True); b = b / np.linalg.norm(b, axis=1, keepdims=True)
    sim = b @ a.T
    top1 = (sim.argmax(axis=1) == np.arange(len(a))).mean()
    rank = (sim > np.diag(sim)[:, None]).sum(axis=1)
    off = sim[~np.eye(len(a), dtype=bool)]
    return {"version": label, "top1": float(top1), "top5": float((rank < 5).mean()),
            "median_rank": float(np.median(rank)), "cos_same_skeleton_median": float(np.median(np.diag(sim))),
            "cos_different_median": float(np.median(off)), "cos_different_p95": float(np.quantile(off, .95))}

mu = A.mean(axis=0)
res = [evaluate(A, B, "raw (training target)"), evaluate(A - mu, B - mu, "centered (information only)")]
by = {}
a = A / np.linalg.norm(A, axis=1, keepdims=True); b = B / np.linalg.norm(B, axis=1, keepdims=True)
hit = (b @ a.T).argmax(axis=1) == np.arange(len(a))
for key in ("method", "ops"):
    for value in sorted({m[key] for m in meta}):
        idx = [i for i, m in enumerate(meta) if m[key] == value]
        by[f"{key}={value}"] = (len(idx), round(float(hit[idx].mean()), 3))
print(json.dumps({"n_distinct_skeletons": len(rows), "results": res, "top1_raw_by_group": by}, indent=1))
