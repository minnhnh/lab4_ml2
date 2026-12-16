"""Create and verify the shared training folds without scoring the test set."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from .config import CV_FOLDS, CV_PATH, RANDOM_STATE, TABLES_DIR, UCI_IDS
from .splits import feature_groups, load_split


def make_folds(X, y):
    groups = feature_groups(X)
    cv = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    folds = pd.Series(0, index=X.index, name="fold")
    for number, (_, valid) in enumerate(cv.split(X, y, groups), 1):
        folds.iloc[valid] = number
    return folds


def checked_indices(X, y, folds):
    """Convert original row IDs into positional indices for sklearn and iloc."""
    if not X.index.is_unique or not X.index.equals(y.index) or not X.index.equals(folds.index):
        raise ValueError("CV rows must match the training rows exactly and in order")
    if set(folds) != set(range(1, CV_FOLDS + 1)):
        raise ValueError("Missing or unexpected fold number")
    if folds.groupby(feature_groups(X)).nunique().gt(1).any():
        raise ValueError("Identical inputs assigned to different folds")
    if pd.crosstab(y, folds).eq(0).any().any():
        raise ValueError("A validation fold is missing a class")
    indices = []
    for number in range(1, CV_FOLDS + 1):
        holdout = folds.to_numpy() == number
        indices.append((np.flatnonzero(~holdout), np.flatnonzero(holdout)))
    return indices


def load_training_cv(name):
    """Return only training features, labels and reusable CV index pairs."""
    X, _, y, _ = load_split(name)
    saved = pd.read_csv(CV_PATH)
    folds = saved.loc[saved.dataset == name].set_index("row_id")["fold"]
    return X, y, checked_indices(X, y, folds)


def main():
    assignments = []
    audit = []
    for name in UCI_IDS:
        X, _, y, _ = load_split(name)
        folds = make_folds(X, y)
        assignments.append(folds.reset_index().assign(dataset=name))
        # A row-wise split serves only as an overlap diagnostic. No models use it.
        plain = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        groups = feature_groups(X)
        for method, pairs in [("stratified", plain.split(X, y)),
                              ("stratified_group", checked_indices(X, y, folds))]:
            for number, (train, valid) in enumerate(pairs, 1):
                repeated = groups.iloc[valid].isin(groups.iloc[train])
                audit.append({
                    "dataset": name, "method": method, "fold": number,
                    "n_fit": len(train), "n_validation": len(valid),
                    "overlapping_validation_rows": int(repeated.sum()),
                })
    table = pd.concat(assignments, ignore_index=True)[["dataset", "row_id", "fold"]]
    if CV_PATH.exists():
        if not table.equals(pd.read_csv(CV_PATH)):
            raise ValueError("Saved training folds differ. Refusing to overwrite them.")
    else:
        table.to_csv(CV_PATH, index=False, lineterminator="\n")
    report = pd.DataFrame(audit)
    report.to_csv(TABLES_DIR / "cv_overlap.csv", index=False, lineterminator="\n")
    print(report.groupby(["dataset", "method"]).overlapping_validation_rows.sum())


if __name__ == "__main__":
    main()
