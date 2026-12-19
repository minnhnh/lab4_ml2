"""Run training-only Random Forest sensitivity and regularization studies."""

from math import sqrt
from time import perf_counter
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from .config import FIGURES_DIR, N_TREES, RANDOM_STATE, TABLES_DIR, UCI_IDS
from .rf_voting import majority_vote
from .validation import load_training_cv


TREE_COUNTS = [1, 5, 10, 20, 30, 50, 75, 100]
DEPTHS = [7, 10, None]
LEAF_SIZES = [1, 5]
FEATURE_COUNTS = {"spambase": 57, "dry_bean": 16}


def parse_max_features(spec):
    if isinstance(spec, (int, float)):
        return spec
    value = str(spec)
    if value in {"sqrt", "log2"}:
        return value
    number = float(value)
    if number.is_integer() and number > 1:
        return int(number)
    return number


def make_forest(params, n_estimators=N_TREES):
    max_depth = params.get("max_depth")
    if max_depth is None or pd.isna(max_depth) or str(max_depth) == "unlimited":
        max_depth = None
    return RandomForestClassifier(
        n_estimators=n_estimators,
        criterion=params.get("criterion", "gini"),
        max_depth=max_depth,
        min_samples_split=params.get("min_samples_split", 2),
        min_samples_leaf=params.get("min_samples_leaf", 1),
        max_features=parse_max_features(params.get("max_features", "sqrt")),
        bootstrap=True,
        max_samples=None,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )


def feature_candidates(dataset):
    if dataset == "spambase":
        values = ["log2", "sqrt", "0.25", "0.5", "1.0"]
    else:
        # Distinct effective feature counts; log2, sqrt and 0.25 all yield 4.
        values = ["2", "4", "8", "16"]
    return [
        {"criterion": criterion, "max_features": value}
        for criterion in ("gini", "entropy")
        for value in values
    ]


def effective_feature_count(dataset, spec):
    value = parse_max_features(spec)
    n_features = FEATURE_COUNTS[dataset]
    if value == "sqrt":
        return max(1, int(sqrt(n_features)))
    if value == "log2":
        return max(1, int(np.log2(n_features)))
    if isinstance(value, float) and value <= 1:
        return max(1, int(value * n_features))
    return int(value)


def evaluate_fold(dataset, params, n_estimators, X, y, fit_idx, valid_idx):
    X_fit, X_valid = X.iloc[fit_idx], X.iloc[valid_idx]
    y_fit, y_valid = y.iloc[fit_idx], y.iloc[valid_idx]
    forest = make_forest(params, n_estimators=n_estimators)
    start = perf_counter()
    forest.fit(X_fit, y_fit)
    fit_seconds = perf_counter() - start

    start = perf_counter()
    validation_predictions, ties = majority_vote(forest, X_valid)
    predict_seconds = perf_counter() - start
    train_predictions, train_ties = majority_vote(forest, X_fit)

    classes = forest.classes_
    return {
        "dataset": dataset,
        "fold": None,
        "n_estimators": n_estimators,
        "n_fit": len(X_fit),
        "n_validation": len(X_valid),
        "train_accuracy": accuracy_score(y_fit, train_predictions),
        "validation_accuracy": accuracy_score(y_valid, validation_predictions),
        "validation_error_rate": 1 - accuracy_score(y_valid, validation_predictions),
        "validation_macro_f1": f1_score(
            y_valid, validation_predictions, labels=classes, average="macro", zero_division=0
        ),
        "train_validation_gap_pp": 100 * (
            accuracy_score(y_fit, train_predictions)
            - accuracy_score(y_valid, validation_predictions)
        ),
        "mean_tree_depth": np.mean([tree.get_depth() for tree in forest.estimators_]),
        "mean_tree_leaves": np.mean([tree.get_n_leaves() for tree in forest.estimators_]),
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "validation_vote_ties": ties,
        "train_vote_ties": train_ties,
    }


def run_cv_configuration(dataset, params, X, y, cv, label):
    rows = []
    for fold_number, (fit_idx, valid_idx) in enumerate(cv, start=1):
        row = evaluate_fold(dataset, params, N_TREES, X, y, fit_idx, valid_idx)
        row.update(params)
        row["configuration"] = label
        row["fold"] = fold_number
        rows.append(row)
    return rows


def aggregate_cv(folds, key_columns):
    rows = []
    for key, part in folds.groupby(key_columns, sort=False, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(key_columns, key))
        accuracies = part.validation_accuracy.to_numpy()
        row.update({
            "cv_accuracy": float(accuracies.mean()),
            "cv_accuracy_std": float(accuracies.std(ddof=1)),
            "cv_accuracy_se": float(accuracies.std(ddof=1) / sqrt(len(accuracies))),
            "cv_error_rate": float(part.validation_error_rate.mean()),
            "cv_macro_f1": float(part.validation_macro_f1.mean()),
            "train_accuracy": float(part.train_accuracy.mean()),
            "train_cv_gap_pp": float(part.train_validation_gap_pp.mean()),
            "mean_tree_depth": float(part.mean_tree_depth.mean()),
            "mean_tree_leaves": float(part.mean_tree_leaves.mean()),
            "fit_seconds_mean": float(part.fit_seconds.mean()),
            "predict_seconds_mean": float(part.predict_seconds.mean()),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def run_tree_count_sweep():
    fold_rows = []
    full_fit_rows = []
    for dataset in UCI_IDS:
        X, y, cv = load_training_cv(dataset)
        for fold_number, (fit_idx, valid_idx) in enumerate(cv, start=1):
            X_fit, X_valid = X.iloc[fit_idx], X.iloc[valid_idx]
            y_fit, y_valid = y.iloc[fit_idx], y.iloc[valid_idx]
            forest = make_forest({"criterion": "gini", "max_features": "sqrt"}, N_TREES)
            forest.fit(X_fit, y_fit)
            for count in TREE_COUNTS:
                prefix = SimpleNamespace(classes_=forest.classes_, estimators_=forest.estimators_[:count])
                start = perf_counter()
                pred, ties = majority_vote(prefix, X_valid)
                predict_seconds = perf_counter() - start
                train_pred, train_ties = majority_vote(prefix, X_fit)
                fold_rows.append({
                    "dataset": dataset,
                    "fold": fold_number,
                    "n_estimators": count,
                    "train_accuracy": accuracy_score(y_fit, train_pred),
                    "validation_accuracy": accuracy_score(y_valid, pred),
                    "validation_error_rate": 1 - accuracy_score(y_valid, pred),
                    "validation_macro_f1": f1_score(
                        y_valid, pred, labels=forest.classes_, average="macro", zero_division=0
                    ),
                    "validation_vote_ties": ties,
                    "train_vote_ties": train_ties,
                    "predict_seconds": predict_seconds,
                })
        for count in TREE_COUNTS:
            forest = make_forest({"criterion": "gini", "max_features": "sqrt"}, count)
            start = perf_counter()
            forest.fit(X, y)
            fit_seconds = perf_counter() - start
            full_fit_rows.append({
                "dataset": dataset,
                "n_estimators": count,
                "fit_seconds_full_train": fit_seconds,
                "mean_depth": np.mean([tree.get_depth() for tree in forest.estimators_]),
                "mean_leaves": np.mean([tree.get_n_leaves() for tree in forest.estimators_]),
            })

    folds = pd.DataFrame(fold_rows)
    means = folds.groupby(["dataset", "n_estimators"], sort=False).agg(
        cv_accuracy=("validation_accuracy", "mean"),
        cv_accuracy_std=("validation_accuracy", "std"),
        cv_error_rate=("validation_error_rate", "mean"),
        cv_macro_f1=("validation_macro_f1", "mean"),
        train_accuracy=("train_accuracy", "mean"),
        predict_seconds_cv_mean=("predict_seconds", "mean"),
    ).reset_index()
    means["cv_accuracy_se"] = means.cv_accuracy_std / sqrt(len(cv))
    means["train_cv_gap_pp"] = 100 * (means.train_accuracy - means.cv_accuracy)
    fits = pd.DataFrame(full_fit_rows)
    summary = means.merge(fits, on=["dataset", "n_estimators"], validate="one_to_one")
    folds.to_csv(TABLES_DIR / "rf_n_estimators_folds.csv", index=False, float_format="%.10g")
    summary.to_csv(TABLES_DIR / "rf_n_estimators.csv", index=False, float_format="%.10g")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for dataset, part in summary.groupby("dataset", sort=False):
        axes[0, 0].plot(part.n_estimators, part.cv_accuracy * 100, marker="o", label=dataset)
        axes[0, 1].plot(part.n_estimators, part.cv_error_rate * 100, marker="o", label=dataset)
        axes[1, 0].plot(part.n_estimators, part.fit_seconds_full_train, marker="o", label=dataset)
        axes[1, 1].plot(part.n_estimators, part.predict_seconds_cv_mean, marker="o", label=dataset)
    titles = ["Validation accuracy", "Validation error rate", "Fit time on full train (s)",
              "Mean prediction and voting time per validation fold (s)"]
    for ax, title in zip(axes.flat, titles):
        ax.set_title(title)
        ax.set_xlabel("Number of trees")
        ax.grid(alpha=.2)
        ax.legend(frameon=False)
    axes[0, 0].set_ylabel("Percent")
    axes[0, 1].set_ylabel("Percent")
    fig.savefig(FIGURES_DIR / "rf_n_estimators.png", dpi=180)
    plt.close(fig)
    return summary


def run_feature_sweep():
    rows = []
    for dataset in UCI_IDS:
        X, y, cv = load_training_cv(dataset)
        for params in feature_candidates(dataset):
            label = f"{params['criterion']}__{params['max_features']}"
            rows.extend(run_cv_configuration(dataset, params, X, y, cv, label))
    folds = pd.DataFrame(rows)
    summary = aggregate_cv(folds, ["dataset", "criterion", "max_features", "configuration"])
    folds.to_csv(TABLES_DIR / "rf_features_folds.csv", index=False, float_format="%.10g")
    summary.to_csv(TABLES_DIR / "rf_features.csv", index=False, float_format="%.10g")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    for ax, (dataset, part) in zip(axes, summary.groupby("dataset", sort=False)):
        for criterion, group in part.groupby("criterion", sort=False):
            # Plot the actual number of candidate features used for this dataset.
            group = group.copy()
            group["feature_count"] = group.max_features.map(
                lambda spec: effective_feature_count(dataset, spec)
            )
            group = group.sort_values("feature_count")
            ax.plot(group.feature_count, group.cv_accuracy * 100, marker="o", label=criterion)
        ax.set_title(dataset.replace("_", " ").title())
        ax.set_xlabel("Features considered per split")
        ax.set_ylabel("Mean CV accuracy (%)")
        ax.grid(alpha=.2)
        ax.legend(frameon=False)
    fig.savefig(FIGURES_DIR / "rf_features.png", dpi=180)
    plt.close(fig)
    return summary


def regularization_candidates(feature_summary, dataset):
    available = feature_summary.loc[feature_summary.dataset == dataset].sort_values(
        ["cv_accuracy", "cv_macro_f1"], ascending=False, kind="stable"
    )
    # Full-feature controls are useful for the sweep but ineligible for either final model.
    full_count = FEATURE_COUNTS[dataset]
    available = available.loc[
        available.max_features.map(lambda spec: effective_feature_count(dataset, spec) < full_count)
    ]
    pairs = []
    for row in available.itertuples(index=False):
        pair = (row.criterion, str(row.max_features))
        if pair not in pairs:
            pairs.append(pair)
        if len(pairs) == 2:
            break
    depths = DEPTHS
    if dataset == "dry_bean":
        # Full Dry Bean forests are materially slower to fit. The earlier
        # feature sweep already compares criterion and feature counts, so use
        # the best feature setting here and isolate depth/leaf regularization.
        pairs = pairs[:1]
        depths = [7, None]
    candidates = []
    for criterion, max_features in pairs:
        for depth in depths:
            for leaf in LEAF_SIZES:
                candidates.append({
                    "criterion": criterion,
                    "max_features": max_features,
                    "max_depth": depth,
                    "min_samples_split": 2,
                    "min_samples_leaf": leaf,
                })
    return candidates


def run_regularization_sweep(feature_summary):
    rows = []
    for dataset in UCI_IDS:
        X, y, cv = load_training_cv(dataset)
        candidates = regularization_candidates(feature_summary, dataset)
        for candidate_number, params in enumerate(candidates, start=1):
            depth_label = "unlimited" if params["max_depth"] is None else str(params["max_depth"])
            label = (f"{params['criterion']}__{params['max_features']}__d{depth_label}"
                     f"__leaf{params['min_samples_leaf']}")
            print(f"{dataset}: CV configuration {candidate_number}/{len(candidates)} - {label}",
                  flush=True)
            rows.extend(run_cv_configuration(dataset, params, X, y, cv, label))
    folds = pd.DataFrame(rows)
    group_keys = ["dataset", "criterion", "max_features", "max_depth",
                  "min_samples_split", "min_samples_leaf", "configuration"]
    summary = aggregate_cv(folds, group_keys)
    summary, selected = select_configurations(summary)
    summary.to_csv(TABLES_DIR / "rf_tuning.csv", index=False, float_format="%.10g")
    folds.to_csv(TABLES_DIR / "rf_tuning_folds.csv", index=False, float_format="%.10g")
    selected.to_csv(TABLES_DIR / "rf_selected.csv", index=False, float_format="%.10g")
    plot_regularization(summary)
    print(selected.to_string(index=False))
    return summary, selected


def select_configurations(summary):
    """Choose the smallest eligible forest for each dataset using training folds only."""
    selected_parts = []
    annotated = []
    for dataset, part in summary.groupby("dataset", sort=False):
        best_index = part.cv_accuracy.idxmax()
        best_mean = part.loc[best_index, "cv_accuracy"]
        best_se = part.loc[best_index, "cv_accuracy_se"]
        cutoff = best_mean - best_se
        eligible = part.cv_accuracy >= cutoff
        ranked = part.loc[eligible].sort_values(
            ["mean_tree_leaves", "cv_accuracy", "cv_macro_f1"],
            ascending=[True, False, False], kind="stable"
        )
        selected_id = ranked.index[0]
        part = part.copy()
        part["accuracy_cutoff"] = cutoff
        part["eligible_one_se"] = part.cv_accuracy >= cutoff
        part["selected"] = part.index == selected_id
        annotated.append(part)
        selected = part.loc[selected_id].to_dict()
        selected["n_estimators"] = N_TREES
        selected["max_depth"] = "unlimited" if pd.isna(selected["max_depth"]) else int(selected["max_depth"])
        selected_parts.append(selected)

    summary = pd.concat(annotated, ignore_index=True)
    selected = pd.DataFrame(selected_parts)[[
        "dataset", "n_estimators", "criterion", "max_depth", "min_samples_split",
        "min_samples_leaf", "max_features", "cv_accuracy", "cv_accuracy_se",
        "cv_macro_f1", "mean_tree_depth", "mean_tree_leaves",
    ]]
    return summary, selected


def selected_rf_settings():
    """Require a saved selection consistent with the training-only CV results."""
    for name in ("rf_selected.csv", "rf_tuning.csv"):
        if not (TABLES_DIR / name).is_file():
            raise FileNotFoundError(f"Missing {name}. Run python -m src.rf_experiments first.")
    selected = pd.read_csv(TABLES_DIR / "rf_selected.csv")
    tuning = pd.read_csv(TABLES_DIR / "rf_tuning.csv")
    checked, expected = select_configurations(tuning)
    if (selected.dataset.tolist() != list(UCI_IDS) or not selected.equals(expected)
            or not tuning.selected.equals(checked.selected)):
        raise ValueError("rf_selected.csv does not match the training-only search in rf_tuning.csv.")
    for row in selected.itertuples(index=False):
        count = effective_feature_count(row.dataset, row.max_features)
        if not 0 < count < FEATURE_COUNTS[row.dataset]:
            raise ValueError(f"{row.dataset}: final RF must randomize over a feature subset.")
    return {row.dataset: row for row in selected.itertuples(index=False)}


def plot_regularization(summary):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), constrained_layout=True)
    for ax, (dataset, part) in zip(axes, summary.groupby("dataset", sort=False)):
        ax.scatter(part.mean_tree_leaves, part.cv_accuracy * 100,
                   c=part.selected.map({True: "#C44E52", False: "#2878B5"}), alpha=.8)
        chosen = part.loc[part.selected].iloc[0]
        ax.axhline(chosen.accuracy_cutoff * 100, color="#777777", linestyle="--", linewidth=1)
        ax.set_title(dataset.replace("_", " ").title())
        ax.set_xlabel("Mean leaves per tree across CV folds")
        ax.set_ylabel("Mean CV accuracy (%)")
        ax.grid(alpha=.2)
    fig.savefig(FIGURES_DIR / "rf_overfitting.png", dpi=180)
    plt.close(fig)


def main():
    count_summary = run_tree_count_sweep()
    print("\nTree-count study:")
    print(count_summary.to_string(index=False))
    feature_summary = run_feature_sweep()
    print("\nFeature and split-criterion study:")
    print(feature_summary.to_string(index=False))
    run_regularization_sweep(feature_summary)


if __name__ == "__main__":
    main()
