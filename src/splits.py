"""Keep equal feature vectors together, including rows with different labels."""

from math import ceil

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import RANDOM_STATE, SPLIT_COLUMNS, SPLIT_PATH, TEST_SIZE, UCI_IDS
from .datasets import load_dataset


def feature_groups(X):
    """Use only the input columns, never the target or the source row ID."""
    return X.groupby(list(X.columns), sort=False, dropna=False).ngroup()


def validate_split(X, y, split):
    if not X.index.is_unique or not X.index.equals(y.index) or not split.index.equals(X.index):
        raise ValueError("Each source row must appear exactly once in source order")
    if not split.isin(["train", "test"]).all():
        raise ValueError("Unknown split assignment")
    if split.groupby(feature_groups(X)).nunique().gt(1).any():
        raise ValueError("Identical features occur in both train and test")
    if split.eq("test").sum() != ceil(TEST_SIZE * len(X)):
        raise ValueError("Unexpected test size")
    if (pd.crosstab(y, split) == 0).any().any():
        raise ValueError("A class is missing from train or test")


def make_split(X, y):
    """Select the first 1-in-5 fold with the requested rounded-up sample count."""
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    for _, test_idx in cv.split(X, y, groups=feature_groups(X)):
        if len(test_idx) == ceil(TEST_SIZE * len(X)):
            split = pd.Series("train", index=X.index, name="split")
            split.iloc[test_idx] = "test"
            validate_split(X, y, split)
            return split
    raise ValueError("No intact fold meets the target size. Check group sizes before splitting.")


def load_split(name):
    """Read the shared assignments and return X_train, X_test, y_train, y_test."""
    X, y = load_dataset(name)
    # Both tree models use the original numeric columns, without fitted transforms.
    if {"Class", "row_id", "dataset", "split", "group", "fold"}.intersection(X.columns):
        raise ValueError("Target or assignment metadata in the feature matrix")
    if not np.isfinite(X.to_numpy()).all() or y.isna().any():
        raise ValueError("Unexpected missing or non-finite data. Repeat the input audit.")
    table = pd.read_csv(SPLIT_PATH)
    split = table.loc[table.dataset == name].set_index("row_id")["split"]
    validate_split(X, y, split)
    train = split.eq("train")
    return X.loc[train], X.loc[~train], y.loc[train], y.loc[~train]


def main():
    frames = []
    for name in UCI_IDS:
        X, y = load_dataset(name)
        split = make_split(X, y)
        frames.append(split.reset_index().assign(dataset=name))
        print(name, split.value_counts().to_dict())
    table = pd.concat(frames, ignore_index=True)[list(SPLIT_COLUMNS)]
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if SPLIT_PATH.exists():
        if not table.equals(pd.read_csv(SPLIT_PATH)):
            raise ValueError("Saved split differs. Refusing to overwrite shared assignments.")
        return
    table.to_csv(SPLIT_PATH, index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
