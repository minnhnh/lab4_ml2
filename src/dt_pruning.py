"""Choose a compact decision tree using only the shared training folds."""

from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

from .config import FIGURES_DIR, TABLES_DIR, UCI_IDS
from .dt_baseline import evaluate_tree
from .dt_criterion import CRITERIA
from .dt_depth import DEPTHS
from .validation import load_training_cv


# Fixed values avoid using validation labels to derive candidate pruning paths.
ALPHAS = (0.0001, 0.0002, 0.0004, 0.0006, 0.0008, 0.0012, 0.0016, 0.0024, 0.0032, 0.0064)


def candidates():
    for criterion in CRITERIA:
        base = dict(criterion=criterion, max_depth=None, min_samples_split=2,
                    min_samples_leaf=1, ccp_alpha=0.0)
        yield "unpruned", base
        for depth in DEPTHS:
            if depth is not None:
                yield "pre", dict(base, max_depth=depth)
        for split in (5, 10, 20, 40):
            yield "pre", dict(base, min_samples_split=split)
        for leaf in (2, 5, 10, 20):
            for depth in (None, 7, 10, 15):
                yield "pre", dict(base, max_depth=depth, min_samples_leaf=leaf)
        for alpha in ALPHAS:
            yield "post", dict(base, ccp_alpha=alpha)


def select_tree(rows):
    """One standard error rule for a single dataset, using fold models only."""
    best = rows.sort_values(["mean_fold_accuracy", "mean_fold_leaves"],
                            ascending=[False, True], kind="stable").iloc[0]
    threshold = best.mean_fold_accuracy - best.fold_accuracy_se
    eligible = rows.loc[rows.mean_fold_accuracy >= threshold]
    chosen = eligible.sort_values(
        ["mean_fold_leaves", "mean_fold_accuracy", "cv_macro_f1"],
        ascending=[True, False, False], kind="stable",
    ).index[0]
    return rows.assign(accuracy_cutoff=threshold, eligible=rows.index.isin(eligible.index),
                       best_mean=rows.index == best.name, selected=rows.index == chosen)


def sweep(name):
    X, y, cv = load_training_cv(name)

    def score(candidate):
        method, params = candidate
        summary, scores, _ = evaluate_tree(name, X, y, cv, include_complexity=True, **params)
        summary.pop("fit_seconds")
        summary["actual_depth"] = summary.pop("depth")
        keys = {"method": method, **params, "max_depth": str(params["max_depth"] or "unlimited")}
        acc = pd.Series([s["validation_accuracy"] for s in scores])
        leaves = pd.Series([s["leaves"] for s in scores])
        row = dict(**keys, **summary, mean_fold_accuracy=acc.mean(),
                   fold_accuracy_se=acc.sem(), mean_fold_leaves=leaves.mean())
        return row, [{**keys, **s} for s in scores]

    with ThreadPoolExecutor(max_workers=4) as pool:
        summaries, folds = zip(*pool.map(score, candidates()))
    return select_tree(pd.DataFrame(summaries)), pd.DataFrame([s for group in folds for s in group])


def plot_pruning(results):
    """Compare the same criterion before and after cost-complexity pruning."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), sharey=True)
    for ax, name, title in zip(axes, UCI_IDS, ["Spambase", "Dry Bean"]):
        rows = results.loc[results.dataset == name]
        chosen = rows.loc[rows.selected].iloc[0]
        curve = rows.loc[(rows.criterion == chosen.criterion) & (rows.method != "pre")]
        x = [f"{a:.4f}" for a in curve.ccp_alpha]
        ax.plot(x, curve.train_accuracy, "o--", color="#2b5785", ms=4, label="Training")
        ax.plot(x, curve.cv_accuracy, "o-", color="#08786f", ms=4, lw=2, label="Validation")
        if chosen.method != "pre":
            pick = x.index(f"{chosen.ccp_alpha:.4f}")
            ax.axvline(pick, color="#b4511d", lw=1, ls=":")
            ax.scatter(pick, chosen.cv_accuracy, facecolors="white", edgecolors="#b4511d",
                       s=65, lw=2, zorder=3, label="Selected tree")
            ax.set_title(f"{chosen.leaves} leaves, {chosen.cv_accuracy:.2%} CV", loc="right",
                         color="#934214", fontsize=10, pad=12)
        ax.set_title(f"{title} / {chosen.criterion.capitalize()}", loc="left", weight="bold", pad=12)
        ax.set_xlabel("Pruning strength (ccp_alpha)", labelpad=8)
        ax.tick_params(axis="x", labelrotation=50, labelsize=9)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", color="#dfe6eb")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Accuracy")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=2)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "dt_pruning.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    results, details = [], []
    for name in UCI_IDS:
        rows, folds = sweep(name)
        results.append(rows)
        details.append(folds)
        print(rows.loc[rows.best_mean | rows.selected].to_string(index=False), flush=True)

    all_rows = pd.concat(results, ignore_index=True)
    for data, filename in [(all_rows, "dt_pruning.csv"),
                           (pd.concat(details), "dt_pruning_folds.csv"),
                           (all_rows.loc[all_rows.selected], "dt_selected.csv")]:
        data.to_csv(TABLES_DIR / filename, index=False, float_format="%.10g", lineterminator="\n")
    plot_pruning(all_rows)


if __name__ == "__main__":
    main()
