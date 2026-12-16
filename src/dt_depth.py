"""Compare depth caps on the same grouped training folds as the unpruned tree."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from .config import FIGURES_DIR, TABLES_DIR, UCI_IDS
from .dt_baseline import evaluate_tree
from .validation import load_training_cv


DEPTHS = (2, 3, 5, 7, 10, 15, 20, 30, None)


def sweep(name):
    X, y, cv = load_training_cv(name)
    rows, folds = [], []
    for depth in DEPTHS:
        summary, scores, _ = evaluate_tree(name, X, y, cv, max_depth=depth)
        cap = "unlimited" if depth is None else str(depth)
        summary.pop("fit_seconds")
        summary["actual_depth"] = summary.pop("depth")
        rows.append({
            "max_depth": cap, **summary,
            "fold_accuracy_sd": np.std([s["validation_accuracy"] for s in scores], ddof=1),
        })
        folds.extend({"max_depth": cap, **s} for s in scores)
    return rows, folds


def plot_depth(results, folds):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, name, title in zip(axes, UCI_IDS, ["Spambase", "Dry Bean"]):
        part = results.loc[results.dataset == name].reset_index(drop=True)
        x = np.arange(len(part))
        best = part.cv_errors.idxmin()
        by_fold = folds.loc[folds.dataset == name].groupby("max_depth").validation_accuracy
        ranges = by_fold.agg(["min", "max"]).loc[part.max_depth]
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e0e6ea", linewidth=0.8)
        ax.plot(x, part.train_accuracy, "o--", color="#2b5785", ms=4, label="Training")
        ax.plot(x, part.cv_accuracy, "o-", color="#08786f", lw=2, ms=5, label="Validation")
        ax.vlines(x, ranges["min"], ranges["max"], color="#93c7bc", lw=5,
                  alpha=0.8, zorder=1, label="Fold range")
        ax.scatter(best, part.cv_accuracy[best], s=95, facecolors="none", linewidth=2,
                   edgecolors="#bd591e", zorder=4, label="Best validation")
        ax.set_title(title, loc="left", weight="bold", fontsize=14, pad=12)
        ax.set_title(f"Depth {part.max_depth[best]}   /   {part.cv_accuracy[best]:.2%}",
                     loc="right", color="#9b4311", fontsize=11, pad=12)
        ax.set_xticks(x, part.max_depth.replace("unlimited", "None"))
        ax.set_xlabel("Maximum depth", labelpad=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0].set_ylabel("Accuracy")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "dt_depth.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    summaries, scores = [], []
    for name in UCI_IDS:
        rows, folds = sweep(name)
        summaries.extend(rows)
        scores.extend(folds)
    results, details = pd.DataFrame(summaries), pd.DataFrame(scores)
    for data, filename in [(results, "dt_depth.csv"), (details, "dt_depth_folds.csv")]:
        data.to_csv(TABLES_DIR / filename, index=False, float_format="%.10g", lineterminator="\n")
    plot_depth(results, details)
    print(results[["dataset", "max_depth", "train_accuracy", "cv_errors", "cv_accuracy",
                   "cv_macro_f1", "train_cv_gap_pp", "fold_accuracy_sd", "leaves"]].to_string(index=False))


if __name__ == "__main__":
    main()
