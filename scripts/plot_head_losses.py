"""Compare the validation losses of the equation-head runs (Studies A and B).

Figure 1 (curves): forecast quantile loss, skeleton cosine with the teacher root (= 1 - 48 * MSE)
and Smooth-L1 of log sigma along training, one row per study. The low-noise no-head
controls appear only in the forecasting panels. Dotted markers use each run's recorded
optimizer-stage boundary. Each run is measured on its
OWN fixed validation corpus; runs whose generator differs (dashed lines) are therefore not on
the same data as the others.
Figure 2 (cross-evaluation, optional): the final checkpoints on every run's validation corpus,
from scripts/evaluate_head_validation.py, which puts all runs on common data.

Usage:
  python scripts/plot_head_losses.py OUT_DIR [--cross CROSS.json]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path("outputs/prior_baseline")
# label -> (study, train dir, colour, own generator differs from the first head arms)
RUNS = {
    "weight 1": ("A", "studyA_own_head_seed2021_20261124", "#6b7280", False),
    "balanced": ("A", "studyA_own_head_balanced_seed2021_20261125", "#c2410c", False),
    "balanced, Heaps 90% + noise x0.05": (
        "A", "studyA_own_head_balanced_heaps90_noise005_seed2021_20261127", "#1d5fa8", True),
    "weight 1 ": ("B", "studyB_own_head_seed2021_20261125", "#6b7280", False),
    "balanced ": ("B", "studyB_own_head_balanced_seed2021_20261126", "#c2410c", False),
    "balanced, Heaps 90% + noise x0.05 ": (
        "B", "studyB_own_head_balanced_heaps90_noise005_seed2021_20261130", "#1d5fa8", True),
}
CONTROLS = {
    "A": "studyA_own_heaps90_noise005_nohead_seed2021_20261130",
    "B": "studyB_own_heaps90_noise005_nohead_seed2021_20261201",
}
PANELS = [("loss", "Forecast quantile loss", "loss", False),
          ("cosine", "Skeleton head: cosine with teacher root", "cosine (higher is better)", False),
          ("innovation_log_std_loss", "Innovation log σ loss (Smooth-L1)", "loss (log scale)", True)]


def curves(out):
    fig, axes = plt.subplots(2, 3, figsize=(17, 9), constrained_layout=True)
    for row, study in enumerate(("A", "B")):
        for label, (s, folder, colour, other) in RUNS.items():
            if s != study:
                continue
            v = pd.read_json(ROOT / folder / "train" / "validation.jsonl", lines=True)
            v["cosine"] = 1 - 48 * v["skeleton_embedding_loss"]
            result = json.loads((ROOT / folder / "train" / "result.json").read_text())
            boundary = result["stage_updates"]["independent"]
            for col, (key, title, ylabel, log) in enumerate(PANELS):
                ax = axes[row, col]
                ax.plot(v["update"], v[key], color=colour, lw=2, ls="--" if other else "-",
                        label=label.strip())
                ax.axvline(boundary, color=colour, ls=":", lw=0.8, alpha=0.35)
                ax.set_yscale("log" if log else "linear")
                ax.set_title(f"Study {study}: {title}", fontsize=11)
                ax.set_xlabel("update")
                ax.set_ylabel(ylabel)
                ax.grid(alpha=0.25)
                ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
        control = ROOT / CONTROLS[study] / "train"
        v = pd.read_json(control / "validation.jsonl", lines=True)
        boundary = json.loads((control / "result.json").read_text())["stage_updates"]["independent"]
        axes[row, 0].plot(v["update"], v["loss"], color="#9333ea", ls="--", lw=1.8,
                          label="no head, Heaps 90% + noise x0.05")
        axes[row, 0].axvline(boundary, color="#9333ea", ls=":", lw=0.8, alpha=0.35)
        axes[row, 0].legend(frameon=False, fontsize=7, loc="upper right")
        axes[row, 1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Validation on each run's own corpus (64 examples per point); no-head controls have forecast loss only.\n"
                 "Dashed: Heaps 90% and noise x0.05. Dotted: each run's optimizer-stage boundary. "
                 "Curves on different corpora are not paired comparisons.", fontsize=11)
    for suffix in (".png", ".pdf"):
        fig.savefig(out / f"head_losses_all_runs{suffix}", dpi=160)
    plt.close(fig)


def cross(out, path):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    models = list(report["results"])
    # Runs that share a corpus (the weight-1 and balanced heads) give identical rows; keep one.
    first = report["results"][models[0]]
    corpora, names = [], {}
    for c in report["corpora"]:
        twin = next((k for k in corpora if all(first[f"{k}/{st}"] == first[f"{c}/{st}"]
                                               for st in ("independent", "correlated"))), None)
        if twin is None:
            corpora.append(c)
            names[c] = [c.strip()]
        else:
            names[twin].append(c.strip())
    colours = {label: RUNS[label][2] for label in models}
    metrics = [("skeleton_cosine", "Skeleton cosine with teacher root (higher is better)"),
               ("forecast_loss", "Forecast quantile loss"),
               ("sigma_relative_error", "Mean |σ̂/σ − 1|")]
    fig, axes = plt.subplots(2, 3, figsize=(17, 8), constrained_layout=True)
    width = 0.8 / len(models)
    for row, stage in enumerate(("independent", "correlated")):
        for col, (key, title) in enumerate(metrics):
            ax = axes[row, col]
            for i, model in enumerate(models):
                values = [report["results"][model][f"{c}/{stage}"][key] for c in corpora]
                xs = [j + (i - (len(models) - 1) / 2) * width for j in range(len(corpora))]
                bars = ax.bar(xs, values, width * 0.92, color=colours[model], label=model.strip())
                ax.bar_label(bars, fmt="%.3g", fontsize=7, padding=2, color="#374151")
            ax.set_xticks(range(len(corpora)),
                          ["corpus of\n" + " / ".join(names[c]) for c in corpora], fontsize=8)
            ax.set_title(f"{stage}: {title}", fontsize=10)
            ax.grid(axis="y", alpha=0.25)
            ax.set_axisbelow(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(models), frameon=False,
               fontsize=9, title="checkpoint", title_fontsize=9)
    fig.suptitle("Final checkpoints of Study A head runs, each evaluated on every run's validation corpus "
                 "(64 synthetic examples per stage)", fontsize=12)
    for suffix in (".png", ".pdf"):
        fig.savefig(out / f"head_losses_cross_evaluation{suffix}", dpi=160)
    plt.close(fig)


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    curves(out)
    if "--cross" in sys.argv:
        cross(out, sys.argv[sys.argv.index("--cross") + 1])


if __name__ == "__main__":
    main()
