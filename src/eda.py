"""Audit the original rows and describe feature distributions on train only."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

from .config import FIGURES_DIR, TABLES_DIR, UCI_IDS
from .datasets import load_dataset
from .splits import feature_groups, load_split


def invalid_rows(name, X):
    if name == "spambase":
        freq = X.filter(regex=r"^(word|char)_freq_")
        return (
            ((freq < 0) | (freq > 100)).any(axis=1)
            | (X.capital_run_length_average < 0)
            | (X.capital_run_length_average > X.capital_run_length_longest)
            | (X.capital_run_length_longest > X.capital_run_length_total)
        )
    ratios = X[["Eccentricity", "Extent", "Solidity", "Roundness", "Compactness"]]
    return (
        (X <= 0).any(axis=1) | (ratios > 1).any(axis=1)
        | (X.Area > X.ConvexArea) | (X.MinorAxisLength > X.MajorAxisLength)
    )


def audit(name, X, y):
    groups = feature_groups(X)
    counts = groups.value_counts()
    conflicts = y.groupby(groups).nunique().gt(1)
    mixed = groups.map(conflicts)
    records = pd.DataFrame({
        "dataset": name, "group": groups[mixed], "label": y[mixed],
    }).reset_index().sort_values(["group", "row_id"])
    summary = {
        "dataset": name, "rows": len(X), "features": X.shape[1],
        "missing_cells": X.isna().sum().sum() + y.isna().sum(),
        "infinite_cells": np.isinf(X.to_numpy()).sum(),
        "invalid_domain_rows": invalid_rows(name, X).sum(),
        "constant_features": X.nunique().le(1).sum(),
        "unique_vectors": len(counts), "repeated_groups": counts.gt(1).sum(),
        "extra_feature_rows": X.duplicated().sum(),
        "extra_complete_rows": X.join(y).duplicated().sum(),
        "conflicting_groups": conflicts.sum(), "conflicting_rows": mixed.sum(),
    }
    return summary, records


def class_counts(name, train, test):
    counts = pd.DataFrame({"train": train.value_counts(), "test": test.value_counts()})
    counts.index.name = "label"
    counts["total"] = counts.train + counts.test
    for col in ["total", "train", "test"]:
        counts[col + "_pct"] = counts[col] * 100 / counts[col].sum()
    return counts.sort_values("total", ascending=False).reset_index().assign(dataset=name)


def train_statistics(name, X):
    stats = X.describe().T
    stats["dtype"] = X.dtypes.astype(str)
    stats["unique"] = X.nunique()
    stats["zero_pct"] = X.eq(0).mean() * 100
    stats["dataset"] = name
    return stats.rename_axis("feature").reset_index()


def save_plot(fig, filename):
    fig.savefig(FIGURES_DIR / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)


def class_plot(distribution):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
    for ax, name, title, color in zip(
        axes, UCI_IDS, ["Spambase", "Dry Bean"], ["#285a85", "#157869"]
    ):
        part = distribution.loc[distribution.dataset == name]
        labels = part.label.replace({0: "Non-spam", 1: "Spam"})
        bars = ax.barh(labels, part.total_pct, color=color, height=0.58)
        ax.invert_yaxis()
        ax.bar_label(bars, labels=[f"{n:,} ({pct:.1f}%)" for n, pct in
                                  zip(part.total, part.total_pct)], padding=4, fontsize=9)
        ax.set_title(f"{title}  /  {part.total.sum():,} samples", loc="left", weight="bold")
        ax.set_xlim(0, part.total_pct.max() * 1.54)
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    save_plot(fig, "class_distribution.png")


def feature_plots(training):
    X, y = training["spambase"]
    cols = ["word_freq_free", "char_freq_!", "word_freq_george", "word_freq_650"]
    rates = X[cols].gt(0).groupby(y).mean().T * 100
    rates.columns = ["Non-spam", "Spam"]
    fig, ax = plt.subplots(figsize=(8, 3.4), layout="constrained")
    rates.plot.barh(ax=ax, color=["#285a85", "#b95522"], width=0.72)
    ax.set_yticks(range(4), ["free", "!", "george", "650"])
    ax.invert_yaxis()
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=9)
    ax.set(xlim=(0, 100), xlabel="Share of emails containing the word or character")
    ax.set_title("Spambase  /  Training emails by class", loc="left", weight="bold")
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.legend(title=None, frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    save_plot(fig, "spambase_train_features.png")

    X, y = training["dry_bean"]
    order = X.Area.groupby(y).median().sort_values().index
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True, layout="constrained")
    for ax, col, label in zip(axes, ["Area", "AspectRatio"], ["Area in pixels", "Aspect ratio"]):
        ax.boxplot([X.loc[y == cls, col] for cls in order], tick_labels=order.tolist(),
                   orientation="horizontal", patch_artist=True, widths=0.6,
                   boxprops={"facecolor": "#a7d8cb"}, medianprops={"color": "#143a4f"},
                   flierprops={"markersize": 2, "alpha": 0.25})
        ax.set_title(label, loc="left", weight="bold")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes[0].tick_params(axis="x", labelsize=8)
    fig.suptitle("Dry Bean  /  Training measurements by variety", weight="bold")
    save_plot(fig, "dry_bean_train_features.png")


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    summaries, conflicts, classes, stats = [], [], [], []
    training = {}
    for name in UCI_IDS:
        X, y = load_dataset(name)
        summary, records = audit(name, X, y)
        X_train, X_test, y_train, y_test = load_split(name)
        summary.update(train=len(X_train), test=len(X_test))
        summaries.append(summary)
        conflicts.append(records)
        classes.append(class_counts(name, y_train, y_test))
        stats.append(train_statistics(name, X_train))
        training[name] = X_train, y_train

    tables = {
        "data_quality_summary": pd.DataFrame(summaries),
        "conflicting_labels": pd.concat(conflicts, ignore_index=True),
        "class_distribution": pd.concat(classes, ignore_index=True),
        "feature_statistics_train": pd.concat(stats, ignore_index=True),
    }
    for key, table in tables.items():
        table.to_csv(TABLES_DIR / f"{key}.csv", index=False, float_format="%.10g", lineterminator="\n")
    print(tables["data_quality_summary"].to_string(index=False))
    class_plot(tables["class_distribution"])
    feature_plots(training)


if __name__ == "__main__":
    main()
