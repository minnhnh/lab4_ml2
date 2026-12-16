"""Refit the two selected trees and score the shared holdouts."""

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from .config import CV_PATH, METRICS_COLUMNS, METRICS_PATHS, TABLES_DIR, UCI_IDS
from .dt_baseline import baseline_tree
from .splits import load_split


def selected_settings():
    chosen = pd.read_csv(TABLES_DIR / "dt_selected.csv")
    sweep = pd.read_csv(TABLES_DIR / "dt_pruning.csv")
    expected = sweep.loc[sweep.selected].reset_index(drop=True)
    if chosen.dataset.tolist() != list(UCI_IDS) or not chosen.equals(expected):
        raise ValueError("Selection does not match the saved training-only search")
    return chosen.itertuples(index=False)


def selected_tree(row):
    return baseline_tree(
        criterion=row.criterion,
        max_depth=None if row.max_depth == "unlimited" else int(row.max_depth),
        min_samples_split=row.min_samples_split,
        min_samples_leaf=row.min_samples_leaf,
        ccp_alpha=row.ccp_alpha,
    )


def classification_scores(name, truth, predictions, labels):
    """Use equal class weights for each macro average, including missed classes."""
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predictions, labels=labels, average=None, zero_division=0
    )
    classes = pd.DataFrame({
        "dataset": name, "label": labels, "support": support,
        "precision": precision, "recall": recall, "f1": f1,
    })
    macro = {
        "dataset": name, "macro_precision": precision.mean(),
        "macro_recall": recall.mean(), "macro_f1": f1.mean(),
    }
    return macro, classes


def evaluate(row):
    name = row.dataset
    X_train, X_test, y_train, y_test = load_split(name)
    folds = pd.read_csv(CV_PATH)
    train_ids = folds.loc[folds.dataset == name, "row_id"]
    if len(X_train) != row.n_train or not X_train.index.equals(pd.Index(train_ids)):
        raise ValueError(f"{name}: training rows differ from the selection folds")

    tree = selected_tree(row)
    start = perf_counter()
    tree.fit(X_train, y_train)
    fit_seconds = perf_counter() - start

    train_errors = int(np.count_nonzero(tree.predict(X_train) != y_train.to_numpy()))
    if (train_errors, tree.get_depth(), tree.get_n_leaves(), tree.tree_.node_count) != (
        row.train_errors, row.actual_depth, row.leaves, row.nodes
    ):
        raise ValueError(f"{name}: refit differs from the selected training tree")

    start = perf_counter()
    pred = tree.predict(X_test)
    predict_seconds = perf_counter() - start

    truth = y_test.to_numpy()
    errors = int(np.count_nonzero(pred != truth))
    n = len(truth)
    metrics = {
        "dataset": name, "model": "DT", "n_train": len(X_train), "n_test": n,
        "n_correct": n - errors, "n_errors": errors,
        "train_accuracy": 1 - train_errors / len(X_train),
        "test_accuracy": (n - errors) / n, "test_error_rate": errors / n,
        "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
    }
    macro, classes = classification_scores(name, truth, pred, tree.classes_)
    macro["train_test_gap_pp"] = 100 * (metrics["train_accuracy"] - metrics["test_accuracy"])
    predictions = pd.DataFrame({
        "dataset": name, "row_id": X_test.index, "actual": truth, "predicted": pred,
    })
    return metrics, macro, classes, predictions


def main():
    metrics, macro, classes, predictions = zip(*(evaluate(row) for row in selected_settings()))
    summary = pd.DataFrame(metrics, columns=METRICS_COLUMNS)
    outputs = {
        METRICS_PATHS["DT"]: summary,
        TABLES_DIR / "dt_test_macro.csv": pd.DataFrame(macro),
        TABLES_DIR / "dt_test_classes.csv": pd.concat(classes),
        TABLES_DIR / "dt_test_predictions.csv": pd.concat(predictions),
    }
    for path, data in outputs.items():
        data.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")
    print(summary.merge(pd.DataFrame(macro), on="dataset").to_string(index=False))


if __name__ == "__main__":
    main()
