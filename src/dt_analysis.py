"""Trace the frozen test predictions to the splits and leaves of the selected trees."""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from .config import TABLES_DIR
from .dt_final import selected_settings, selected_tree
from .splits import load_split


def checked_cases(name, model, X, y, saved):
    cases = saved.loc[saved.dataset == name].set_index("row_id")
    if not cases.index.equals(X.index) or not X.index.equals(y.index):
        raise ValueError(f"{name}: unexpected test row IDs or order")
    if not np.array_equal(cases.actual, y.astype(str)):
        raise ValueError(f"{name}: saved labels differ from the source")
    leaves = model.apply(X)
    votes = model.tree_.value[leaves, 0].argmax(axis=1)
    if not np.array_equal(cases.predicted, model.classes_[votes].astype(str)):
        raise ValueError(f"{name}: reached leaves disagree with saved predictions")
    return cases.assign(leaf=leaves)


def describe_nodes(name, model, cases):
    """Keep the complete tree, including branches below the figure cut-off."""
    tree = model.tree_
    rows = []

    def visit(node, depth, path):
        left, right = tree.children_left[node], tree.children_right[node]
        label = model.classes_[tree.value[node, 0].argmax()]
        leaf = left == -1
        row = {
            "dataset": name, "node": node, "depth": depth,
            "train_count": tree.n_node_samples[node], "majority": label,
            "majority_count": int(round(tree.value[node, 0].max() * tree.n_node_samples[node])),
            "path": path, "feature": "", "threshold": None, "left": None, "right": None,
        }
        rows.append(row)
        if leaf:
            part = cases.loc[cases.leaf == node]
            row.update(test_count=len(part), test_errors=int((part.actual != part.predicted).sum()))
            return
        feature = model.feature_names_in_[tree.feature[node]]
        threshold = tree.threshold[node]
        row.update(feature=feature, threshold=threshold, left=left, right=right)
        prefix = f"{path} and " if path else ""
        visit(left, depth + 1, f"{prefix}{feature} <= {threshold:.8g}")
        visit(right, depth + 1, f"{prefix}{feature} > {threshold:.8g}")

    visit(0, 0, "")
    return pd.DataFrame(rows).astype({k: "Int64" for k in ("left", "right", "test_count", "test_errors")})


def main():
    from .dt_plots import plot_confusion, plot_importance, plot_tree

    saved = pd.read_csv(TABLES_DIR / "dt_test_predictions.csv", dtype={"actual": str, "predicted": str})
    nodes, errors, features, matrices = [], [], [], []
    for row in selected_settings():
        name = row.dataset
        train, test, y_train, y_test = load_split(name)
        model = selected_tree(row).fit(train, y_train)
        cases = checked_cases(name, model, test, y_test, saved)
        labels = model.classes_.astype(str)
        counts = confusion_matrix(cases.actual, cases.predicted, labels=labels)
        matrix = pd.DataFrame(counts, index=labels, columns=labels)
        matrix.index.name = "actual"
        matrix.columns.name = "predicted"
        cells = matrix.stack().rename("count").reset_index()
        cells["row_fraction"] = cells["count"] / cells.groupby("actual")["count"].transform("sum")
        matrices.append(cells.assign(dataset=name))
        plot_confusion(name, matrix)
        tree = describe_nodes(name, model, cases)
        nodes.append(tree)
        plot_tree(name, tree)
        errors.append(cases.loc[cases.actual != cases.predicted].reset_index())
        features.append(pd.DataFrame({
            "dataset": name, "feature": train.columns, "importance": model.feature_importances_,
        }).sort_values("importance", ascending=False, kind="stable"))
        print(name, len(cases), "test rows,", len(errors[-1]), "errors,", len(tree), "nodes")

    plot_importance(pd.concat(features))
    for suffix, frames in [("confusion", matrices), ("nodes", nodes), ("errors", errors),
                           ("importance", features)]:
        pd.concat(frames).to_csv(TABLES_DIR / f"dt_{suffix}.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
