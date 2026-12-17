"""Audit the bootstrap samples used by the main 100-tree forests."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from .config import FIGURES_DIR, N_TREES, RANDOM_STATE, TABLES_DIR, UCI_IDS
from .rf_experiments import make_forest
from .splits import load_split


def audit_dataset(name):
    X_train, X_test, y_train, _ = load_split(name)
    selected_path = TABLES_DIR / "rf_selected.csv"
    if selected_path.exists():
        selected = pd.read_csv(selected_path)
        match = selected.loc[selected.dataset == name]
        if len(match) != 1:
            raise ValueError(f"{name}: expected one selected RF configuration.")
        model = make_forest(match.iloc[0].to_dict(), N_TREES)
    else:
        model = RandomForestClassifier(
            n_estimators=N_TREES,
            criterion="gini",
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features="sqrt",
            bootstrap=True,
            max_samples=None,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
    model.fit(X_train, y_train)
    samples = model.estimators_samples_
    if len(model.estimators_) != N_TREES or len(samples) != N_TREES:
        raise ValueError(f"{name}: expected {N_TREES} fitted trees and bootstrap samples.")

    train_ids = X_train.index.to_numpy()
    test_ids = set(X_test.index)
    tree_rows = []
    frequency = np.zeros(len(X_train), dtype=np.int16)
    for tree_id, (tree, draw) in enumerate(zip(model.estimators_, samples)):
        draw = np.asarray(draw, dtype=np.int64)
        if len(draw) != len(X_train):
            raise ValueError(f"{name}, tree {tree_id}: wrong bootstrap draw count.")
        if (draw < 0).any() or (draw >= len(X_train)).any():
            raise ValueError(f"{name}, tree {tree_id}: bootstrap index out of range.")

        selected = np.bincount(draw, minlength=len(X_train))
        unique_mask = selected > 0
        oob_mask = ~unique_mask
        if unique_mask.sum() + oob_mask.sum() != len(X_train):
            raise ValueError(f"{name}, tree {tree_id}: unique and OOB rows do not partition train.")
        sampled_ids = set(train_ids[draw])
        if sampled_ids.intersection(test_ids):
            raise ValueError(f"{name}, tree {tree_id}: test row leaked into bootstrap sample.")
        frequency += unique_mask.astype(np.int16)
        tree_rows.append({
            "dataset": name,
            "tree_id": tree_id,
            "n_bootstrap_draws": len(draw),
            "n_train_rows": len(X_train),
            "n_unique_rows": int(unique_mask.sum()),
            "unique_rate": float(unique_mask.mean()),
            "n_duplicate_draws": int(len(draw) - unique_mask.sum()),
            "n_oob_rows": int(oob_mask.sum()),
            "oob_rate": float(oob_mask.mean()),
            "depth": tree.get_depth(),
            "leaves": tree.get_n_leaves(),
            "nodes": tree.tree_.node_count,
            "max_features_at_split": tree.max_features_,
        })

    tree_frame = pd.DataFrame(tree_rows)
    summary = {
        "n_bootstrap_draws": int(tree_frame.n_bootstrap_draws.iloc[0]),
        "n_train_rows": int(tree_frame.n_train_rows.iloc[0]),
        "n_unique_rows": float(tree_frame.n_unique_rows.mean()),
        "unique_rate": float(tree_frame.unique_rate.mean()),
        "n_duplicate_draws": float(tree_frame.n_duplicate_draws.mean()),
        "n_oob_rows": float(tree_frame.n_oob_rows.mean()),
        "oob_rate": float(tree_frame.oob_rate.mean()),
        "depth": float(tree_frame.depth.median()),
        "leaves": float(tree_frame.leaves.median()),
        "nodes": float(tree_frame.nodes.median()),
        "max_features_at_split": int(tree_frame.max_features_at_split.iloc[0]),
    }
    summary["dataset"] = name
    summary["n_trees"] = len(model.estimators_)
    summary["expected_unique_rate"] = 1 - (1 - 1 / len(X_train)) ** len(X_train)
    summary["n_test_rows"] = len(X_test)
    summary["bootstrap_rows_from_test"] = 0

    row_frequency = pd.DataFrame({
        "dataset": name,
        "row_id": train_ids,
        "n_trees_included": frequency,
        "n_trees_oob": N_TREES - frequency,
    })
    if (row_frequency.n_trees_included + row_frequency.n_trees_oob != N_TREES).any():
        raise ValueError(f"{name}: per-row in-bag and OOB counts do not sum to {N_TREES}.")
    return pd.DataFrame(tree_rows), pd.DataFrame([summary]), row_frequency


def main():
    audited = [audit_dataset(name) for name in UCI_IDS]
    trees = pd.concat([item[0] for item in audited], ignore_index=True)
    summary = pd.concat([item[1] for item in audited], ignore_index=True)
    frequency = pd.concat([item[2] for item in audited], ignore_index=True)
    trees.to_csv(TABLES_DIR / "rf_tree_statistics.csv", index=False, float_format="%.10g")
    summary.to_csv(TABLES_DIR / "rf_bootstrap_summary.csv", index=False, float_format="%.10g")
    frequency.to_csv(TABLES_DIR / "rf_bootstrap_row_frequency.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    for ax, (name, part) in zip(axes, trees.groupby("dataset", sort=False)):
        ax.hist(part.unique_rate * 100, bins=12, color="#2878B5", edgecolor="white")
        ax.axvline(part.unique_rate.mean() * 100, color="#C44E52", linestyle="--",
                   label=f"mean {part.unique_rate.mean():.1%}")
        ax.set_title(name.replace("_", " ").title())
        ax.set_xlabel("Unique training rows in bootstrap (%)")
        ax.set_ylabel("Number of trees")
        ax.legend(frameon=False)
    fig.savefig(FIGURES_DIR / "rf_bootstrap_distribution.png", dpi=180)
    plt.close(fig)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
