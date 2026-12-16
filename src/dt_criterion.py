"""Compare Gini and entropy at equal depth caps on the saved training folds."""

from statistics import median
from time import perf_counter

import matplotlib.pyplot as plt
import pandas as pd

from .config import FIGURES_DIR, TABLES_DIR, UCI_IDS
from .dt_baseline import baseline_tree, evaluate_tree
from .dt_depth import DEPTHS
from .validation import load_training_cv


CRITERIA = ("gini", "entropy")
REPEATS = 6


def time_fits(X, y, depth):
    """Alternate fit order to give both criteria the same number of first runs."""
    times = {criterion: [] for criterion in CRITERIA}
    for repeat in range(REPEATS):
        order = CRITERIA if repeat % 2 == 0 else CRITERIA[::-1]
        for criterion in order:
            tree = baseline_tree(max_depth=depth, criterion=criterion)
            start = perf_counter()
            tree.fit(X, y)
            times[criterion].append(perf_counter() - start)
    return times


def plot_comparison(results):
    """Show the paired accuracy difference at each cap in percentage points."""
    scores = results.pivot(index=["dataset", "max_depth"], columns="criterion", values="cv_accuracy")
    delta = 100 * (scores.entropy - scores.gini)
    limit = delta.abs().max() + 0.85
    caps = [str(d) if d is not None else "None" for d in DEPTHS]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), sharey=True)
    for ax, name, title in zip(axes, UCI_IDS, ["Spambase", "Dry Bean"]):
        values = delta.loc[name].rename(index={"unlimited": "None"}).loc[caps]
        colors = ["#265b88" if v < 0 else "#11776a" for v in values]
        bars = ax.barh(caps, values, color=colors, height=0.59)
        ax.bar_label(bars, labels=[f"{v:+.2f}" for v in values], padding=4, fontsize=9)
        ax.axvline(0, color="#54616a", lw=0.9)
        ax.set_xlim(-limit, limit)
        ax.grid(axis="x", color="#e0e6ea", lw=0.7)
        ax.set_axisbelow(True)
        ax.set_title(title, weight="bold", fontsize=13, pad=12)
        ax.set_xlabel("Entropy accuracy minus Gini accuracy (pp)", labelpad=8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, labelleft=True)
    axes[0].invert_yaxis()
    axes[0].set_ylabel("Maximum depth")
    fig.tight_layout(w_pad=2)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "dt_criterion.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    results, folds, timings = [], [], []
    for name in UCI_IDS:
        X, y, cv = load_training_cv(name)
        for depth in DEPTHS:
            cap = "unlimited" if depth is None else str(depth)
            # Each criterion has already fitted on all rows once before timing.
            pair = {}
            for criterion in CRITERIA:
                summary, scores, _ = evaluate_tree(name, X, y, cv, max_depth=depth,
                                                  criterion=criterion)
                summary.pop("fit_seconds")
                summary["actual_depth"] = summary.pop("depth")
                pair[criterion] = summary
                folds.extend({"criterion": criterion, "max_depth": cap, **s} for s in scores)
            for criterion, seconds in time_fits(X, y, depth).items():
                keys = {"criterion": criterion, "max_depth": cap}
                results.append({**keys, **pair[criterion], "median_fit_seconds": median(seconds)})
                timings.extend({"dataset": name, **keys, "repeat": i, "fit_seconds": t}
                               for i, t in enumerate(seconds, 1))
            print(name, cap, {c: pair[c]["cv_errors"] for c in CRITERIA}, flush=True)

    for rows, filename in [(results, "dt_criterion.csv"), (folds, "dt_criterion_folds.csv"),
                           (timings, "dt_criterion_timings.csv")]:
        pd.DataFrame(rows).to_csv(TABLES_DIR / filename, index=False,
                                  float_format="%.10g", lineterminator="\n")
    plot_comparison(pd.DataFrame(results))


if __name__ == "__main__":
    main()
