"""Report figures for the selected decision trees."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import PercentFormatter

from .config import FIGURES_DIR


TITLES = {"spambase": "Spambase", "dry_bean": "Dry Bean"}
INK, TEAL, BLUE = "#18364a", "#08786f", "#2b5785"


def save(fig, stem):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"dt_{stem}.png", dpi=180, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def plot_confusion(name, matrix):
    labels = ["Regular", "Spam"] if name == "spambase" else matrix.columns
    n = len(labels)
    fraction = matrix.div(matrix.sum(axis=1), axis=0).to_numpy()
    fig, ax = plt.subplots(figsize=(5, 4) if n == 2 else (8.3, 7.1), layout="constrained")
    ax.imshow(fraction, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(n), labels, rotation=0 if n == 2 else 32, ha="center" if n == 2 else "right")
    ax.set_yticks(range(n), labels)
    ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="both", length=0, pad=7)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Predicted class", labelpad=10)
    ax.set_ylabel("Actual class", labelpad=10)
    ax.set_title(f"{TITLES[name]} / Test predictions", weight="bold", color=INK, fontsize=14,
                 loc="left", pad=30)
    ax.text(0, 1.025, "Count and percentage of each actual class", transform=ax.transAxes,
            color="#476072", fontsize=10)
    for (i, j), rate in np.ndenumerate(fraction):
        count = matrix.iat[i, j]
        color = "white" if rate > 0.55 else ("#a34519" if count else "#8094a3")
        ax.text(j, i, f"{count}\n{rate:.1%}" if count else "0", ha="center", va="center",
                color=color, weight="bold" if count else "normal", fontsize=13 if n == 2 else 10)
    save(fig, f"{name}_confusion")


def plot_importance(features):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, (name, title), color in zip(axes, TITLES.items(), [BLUE, TEAL]):
        top = features.loc[features.dataset == name].head(8)
        bars = ax.barh(top.feature, top.importance, height=0.64, color=color)
        ax.invert_yaxis()
        ax.bar_label(bars, labels=[f"{v:.2%}" for v in top.importance], padding=4, fontsize=9)
        ax.set_xlim(0, 0.42)
        ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_title(title, color=INK, weight="bold", loc="left", pad=10)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dfe6eb")
        ax.tick_params(axis="both", length=0)
        ax.spines[:].set_visible(False)
    fig.supxlabel("Share of total weighted impurity decrease on the training set", fontsize=10)
    save(fig, "importance")


def plot_tree(name, nodes):
    """Show the first three levels. Node numbers match the full exported tree."""
    fig, ax = plt.subplots(figsize=(12, 5.6))
    ax.set(xlim=(0, 4), ylim=(-0.52, 2.63))
    ax.axis("off")
    ax.set_title(f"{TITLES[name]} / First three levels of the decision tree", loc="left",
                 weight="bold", fontsize=15, color=INK, pad=10)
    ax.text(0, 2.52, "Left branch = condition met     |     Right branch = condition failed"
            "     |     Counts refer to training samples", fontsize=10, color="#476072")
    by_id = nodes.set_index("node")

    def draw(node, x, y):
        row = by_id.loc[node]
        leaf = not row.feature
        if not leaf and row.depth < 2:
            for child, dx, direction in [(row.left, -1, "Yes"), (row.right, 1, "No")]:
                cx = x + dx / (2 ** row.depth)
                ax.plot([x, x, cx, cx], [y, y - 0.5, y - 0.5, y - 1], color="#89a7b8", zorder=0)
                ax.text((x + cx) / 2, y - 0.5, direction, fontsize=9, color=INK,
                        ha="center", va="center", bbox=dict(fc="white", ec="none", pad=1))
                draw(child, cx, y - 1)
        label = str(row.majority)
        if name == "spambase":
            label = {"0": "Regular", "1": "Spam"}[label]
        ax.add_patch(FancyBboxPatch((x - 0.46, y - 0.345), 0.92, 0.69,
                     boxstyle="round,pad=0.01,rounding_size=0.035", ec="#a9c5cf",
                     fc="#eff7fa" if not leaf else "#e2f3ee"))
        ax.text(x, y + 0.225, f"Node {node}  /  {row.train_count:,} samples", ha="center",
                va="center", fontsize=9, color="#476072")
        ax.text(x, y + 0.05, row.feature if not leaf else f"Predict {label}", color=INK,
                weight="bold", ha="center", va="center", fontsize=10)
        if not leaf:
            ax.text(x, y - 0.087, f"≤ {row.threshold:.6g}", ha="center", va="center", color=BLUE)
        ax.text(x, y - 0.24, f"{label}  {row.majority_count / row.train_count:.1%}",
                color=TEAL, ha="center", va="center", fontsize=9)

    draw(0, 2, 2)
    ax.text(0, -0.51, "Green text shows the largest class at each node. Splits below depth 2 are omitted.",
            fontsize=9, color="#476072")
    save(fig, f"{name}_tree")
