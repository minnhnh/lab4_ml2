"""Decision Tree reference scores on the training partition only."""

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.tree import DecisionTreeClassifier

from .config import RANDOM_STATE, TABLES_DIR, UCI_IDS
from .validation import load_training_cv


def baseline_tree(*, max_depth=None, criterion="gini", min_samples_split=2,
                  min_samples_leaf=1, ccp_alpha=0.0):
    return DecisionTreeClassifier(
        criterion=criterion, max_depth=max_depth, min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf, ccp_alpha=ccp_alpha, random_state=RANDOM_STATE,
    )


def evaluate(name):
    return evaluate_tree(name, *load_training_cv(name))


def evaluate_tree(name, X, y, cv, *, include_complexity=False, **params):
    """Score a tree configuration on the shared training folds and full train set."""
    truth = y.to_numpy()
    oof = np.empty_like(truth)
    fold_scores = []
    for fold, (fit, valid) in enumerate(cv, 1):
        model = baseline_tree(**params).fit(X.iloc[fit], y.iloc[fit])
        oof[valid] = model.predict(X.iloc[valid])
        errors = int(np.count_nonzero(oof[valid] != truth[valid]))
        fold_scores.append({
            "dataset": name, "fold": fold, "n_fit": len(fit), "n_validation": len(valid),
            "train_accuracy": model.score(X.iloc[fit], y.iloc[fit]),
            "validation_errors": errors, "validation_accuracy": 1 - errors / len(valid),
            "validation_macro_f1": f1_score(truth[valid], oof[valid], average="macro"),
        })
        if include_complexity:
            fold_scores[-1].update(leaves=model.get_n_leaves(), depth=model.get_depth())

    # Time only the fit on all training rows, separately from the five CV fits.
    tree = baseline_tree(**params)
    start = perf_counter()
    tree.fit(X, y)
    seconds = perf_counter() - start
    train_errors = int(np.count_nonzero(tree.predict(X) != truth))
    cv_errors = int(np.count_nonzero(oof != truth))
    summary = {
        "dataset": name, "n_train": len(X), "train_errors": train_errors,
        "train_accuracy": 1 - train_errors / len(X),
        "train_error_rate": train_errors / len(X),
        "cv_errors": cv_errors, "cv_accuracy": 1 - cv_errors / len(X),
        "cv_error_rate": cv_errors / len(X),
        "cv_macro_f1": f1_score(truth, oof, average="macro"),
        "train_cv_gap_pp": 100 * (cv_errors - train_errors) / len(X),
        "depth": tree.get_depth(), "nodes": tree.tree_.node_count,
        "leaves": tree.get_n_leaves(), "fit_seconds": seconds,
    }
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, oof, labels=tree.classes_, average=None, zero_division=0
    )
    classes = pd.DataFrame({
        "dataset": name, "label": tree.classes_, "support": support,
        "precision": precision, "recall": recall, "f1": f1,
    })
    return summary, fold_scores, classes


def main():
    results = [evaluate(name) for name in UCI_IDS]
    summary, folds, classes = zip(*results)
    tables = {
        "dt_baseline": pd.DataFrame(summary),
        "dt_baseline_folds": pd.DataFrame([row for dataset in folds for row in dataset]),
        "dt_baseline_classes": pd.concat(classes, ignore_index=True),
    }
    for filename, table in tables.items():
        table.to_csv(TABLES_DIR / f"{filename}.csv", index=False,
                     float_format="%.10g", lineterminator="\n")
    print(tables["dt_baseline"].to_string(index=False))


if __name__ == "__main__":
    main()
