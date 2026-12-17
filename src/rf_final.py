"""Fit the shared 100-tree Random Forest and compare it with the saved DT."""

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .config import (
    METRICS_COLUMNS,
    METRICS_PATHS,
    N_TREES,
    RANDOM_STATE,
    TABLES_DIR,
    UCI_IDS,
)
from .rf_experiments import make_forest
from .predictions import align_test_predictions
from .rf_voting import majority_vote, vote_matrix, vote_margins
from .splits import load_split


def class_scores(dataset, truth, predictions, labels):
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predictions, labels=labels, average=None, zero_division=0
    )
    per_class = pd.DataFrame({
        "dataset": dataset,
        "label": labels,
        "support": support,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    })
    macro = {
        "dataset": dataset,
        "macro_precision": precision.mean(),
        "macro_recall": recall.mean(),
        "macro_f1": f1.mean(),
    }
    return macro, per_class


def selected_settings():
    path = TABLES_DIR / "rf_selected.csv"
    if not path.is_file():
        raise FileNotFoundError("Run training-only RF tuning and save rf_selected.csv before test scoring.")
    selected = pd.read_csv(path)
    if selected.dataset.tolist() != list(UCI_IDS):
        raise ValueError("rf_selected.csv must contain one selected configuration per dataset.")
    for row in selected.itertuples(index=False):
        feature_spec = row.max_features
        n_features = 57 if row.dataset == "spambase" else 16
        if feature_spec == "sqrt":
            count = int(np.sqrt(n_features))
        elif feature_spec == "log2":
            count = int(np.log2(n_features))
        elif isinstance(feature_spec, str):
            value = float(feature_spec)
            count = int(value * n_features) if value <= 1 else int(value)
        else:
            count = int(feature_spec * n_features) if isinstance(feature_spec, float) and feature_spec <= 1 else int(feature_spec)
        if not 0 < count < n_features:
            raise ValueError(f"{row.dataset}: final RF must randomize over a feature subset.")
    return {row.dataset: row for row in selected.itertuples(index=False)}


def evaluate(dataset, settings):
    X_train, X_test, y_train, y_test = load_split(dataset)
    params = settings._asdict()
    forest = make_forest(params, N_TREES)

    start = perf_counter()
    forest.fit(X_train, y_train)
    fit_seconds = perf_counter() - start

    # Keep the prediction timer limited to all 100 tree predictions and the
    # majority-vote aggregation, as required for the RF cost comparison.
    start = perf_counter()
    test_predictions, test_ties = majority_vote(forest, X_test)
    predict_seconds = perf_counter() - start
    train_predictions, train_ties = majority_vote(forest, X_train)
    class_votes = vote_matrix(forest, X_test)
    winners, top_votes, second_votes, margins, tie_flags = vote_margins(forest, X_test)
    if not np.array_equal(winners, test_predictions) or int(tie_flags.sum()) != test_ties:
        raise ValueError(f"{dataset}: vote matrix and majority predictions are inconsistent.")
    if not (class_votes.sum(axis=1) == N_TREES).all():
        raise ValueError(f"{dataset}: every sample must receive one vote per tree.")

    truth = y_test.to_numpy()
    n_test = len(truth)
    n_errors = int(np.count_nonzero(test_predictions != truth))
    metrics = {
        "dataset": dataset,
        "model": "RF",
        "n_train": len(X_train),
        "n_test": n_test,
        "n_correct": n_test - n_errors,
        "n_errors": n_errors,
        "train_accuracy": float(np.mean(train_predictions == y_train.to_numpy())),
        "test_accuracy": (n_test - n_errors) / n_test,
        "test_error_rate": n_errors / n_test,
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
    }
    macro, per_class = class_scores(dataset, truth, test_predictions, forest.classes_)
    macro["train_test_gap_pp"] = 100 * (metrics["train_accuracy"] - metrics["test_accuracy"])

    predictions = pd.DataFrame({
        "dataset": dataset,
        "row_id": X_test.index,
        "actual": truth,
        "predicted": test_predictions,
    })
    votes = pd.DataFrame({
        "dataset": dataset,
        "row_id": X_test.index,
        "actual": truth,
        "predicted": test_predictions,
        "top_votes": top_votes,
        "second_votes": second_votes,
        "vote_margin": margins,
        "is_tie": tie_flags,
    })
    for class_index, label in enumerate(forest.classes_):
        votes[f"votes_{label}"] = class_votes[:, class_index]
    ties = {
        "dataset": dataset,
        "n_test_vote_ties": test_ties,
        "n_train_vote_ties": train_ties,
        "tie_rule": "first label in forest.classes_ order",
    }
    importance = pd.DataFrame({
        "dataset": dataset,
        "feature": X_train.columns,
        "importance": forest.feature_importances_,
    }).sort_values("importance", ascending=False, kind="stable")

    return metrics, macro, per_class, predictions, votes, ties, importance


def make_comparisons(rf_metrics, rf_predictions):
    dt_metrics = pd.read_csv(METRICS_PATHS["DT"])
    if dt_metrics.dataset.tolist() != list(UCI_IDS):
        raise ValueError("Saved DT metrics do not contain the expected datasets in order.")
    if rf_metrics.dataset.tolist() != list(UCI_IDS):
        raise ValueError("RF metrics do not contain the expected datasets in order.")

    comparison = dt_metrics.merge(
        rf_metrics, on="dataset", suffixes=("_DT", "_RF"), validate="one_to_one"
    )
    if not (comparison.n_test_DT == comparison.n_test_RF).all():
        raise ValueError("DT and RF metrics use different test-set sizes.")
    comparison = comparison[[
        "dataset", "n_test_DT",
        "n_correct_DT", "n_errors_DT", "test_accuracy_DT", "test_error_rate_DT",
        "train_accuracy_DT",
        "n_correct_RF", "n_errors_RF", "test_accuracy_RF", "test_error_rate_RF",
        "train_accuracy_RF",
    ]].rename(columns={"n_test_DT": "n_test"})
    comparison["errors_reduced_by_RF"] = comparison.n_errors_DT - comparison.n_errors_RF
    comparison["accuracy_change_pp_RF_minus_DT"] = 100 * (
        comparison.test_accuracy_RF - comparison.test_accuracy_DT
    )
    comparison["train_test_gap_pp_DT"] = 100 * (
        comparison.train_accuracy_DT - comparison.test_accuracy_DT
    )
    comparison["train_test_gap_pp_RF"] = 100 * (
        comparison.train_accuracy_RF - comparison.test_accuracy_RF
    )
    paired = align_test_predictions(rf_predictions)
    dt_wrong = paired.DT.ne(paired.actual)
    rf_wrong = paired.RF.ne(paired.actual)
    paired_rows = []
    for dataset, frame in paired.groupby("dataset", sort=False):
        index = frame.index
        dt_errors = dt_wrong.loc[index]
        rf_errors = rf_wrong.loc[index]
        paired_rows.append({
            "dataset": dataset,
            "both_correct": int((~dt_errors & ~rf_errors).sum()),
            "both_wrong": int((dt_errors & rf_errors).sum()),
            "DT_wrong_RF_correct": int((dt_errors & ~rf_errors).sum()),
            "DT_correct_RF_wrong": int((~dt_errors & rf_errors).sum()),
        })
    paired_summary = pd.DataFrame(paired_rows)
    paired_summary["n_test"] = (
        paired_summary.both_correct + paired_summary.both_wrong
        + paired_summary.DT_wrong_RF_correct + paired_summary.DT_correct_RF_wrong
    )
    for row in paired_summary.itertuples(index=False):
        metric_row = comparison.loc[comparison.dataset == row.dataset].iloc[0]
        if row.n_test != metric_row.n_test:
            raise ValueError(f"{row.dataset}: paired outcomes do not sum to the test size.")
        if row.both_wrong + row.DT_wrong_RF_correct != metric_row.n_errors_DT:
            raise ValueError(f"{row.dataset}: paired DT errors differ from saved DT metrics.")
        if row.both_wrong + row.DT_correct_RF_wrong != metric_row.n_errors_RF:
            raise ValueError(f"{row.dataset}: paired RF errors differ from RF metrics.")

    dt_predictions = pd.read_csv(TABLES_DIR / "dt_test_predictions.csv")
    all_predictions = pd.concat([
        dt_predictions.assign(model="DT"), rf_predictions.assign(model="RF")
    ], ignore_index=True)
    confusion_rows = []
    for dataset, frame in all_predictions.groupby("dataset", sort=False):
        labels = sorted(frame.actual.astype(str).unique())
        for model, model_frame in frame.groupby("model", sort=False):
            matrix = confusion_matrix(
                model_frame.actual.astype(str),
                model_frame.predicted.astype(str),
                labels=labels,
            )
            for i, actual in enumerate(labels):
                row_total = matrix[i].sum()
                for j, predicted in enumerate(labels):
                    confusion_rows.append({
                        "dataset": dataset,
                        "model": model,
                        "actual": actual,
                        "predicted": predicted,
                        "n": int(matrix[i, j]),
                        "row_share": matrix[i, j] / row_total if row_total else 0.0,
                    })

    return comparison, paired, paired_summary, pd.DataFrame(confusion_rows)


def main():
    settings = selected_settings()
    evaluated = [evaluate(dataset, settings[dataset]) for dataset in UCI_IDS]
    metrics, macro, classes, predictions, votes, ties, importances = zip(*evaluated)
    rf_metrics = pd.DataFrame(metrics, columns=METRICS_COLUMNS)
    rf_predictions = pd.concat(predictions, ignore_index=True)
    comparison, paired, paired_summary, confusion = make_comparisons(rf_metrics, rf_predictions)

    outputs = {
        METRICS_PATHS["RF"]: rf_metrics,
        TABLES_DIR / "rf_test_predictions.csv": rf_predictions,
        TABLES_DIR / "rf_test_votes.csv": pd.concat(votes, ignore_index=True),
        TABLES_DIR / "rf_test_macro.csv": pd.DataFrame(macro),
        TABLES_DIR / "rf_test_classes.csv": pd.concat(classes, ignore_index=True),
        TABLES_DIR / "rf_vote_ties.csv": pd.DataFrame(ties),
        TABLES_DIR / "rf_importance.csv": pd.concat(importances, ignore_index=True),
        TABLES_DIR / "rf_final_configuration.csv": pd.DataFrame([
            {**settings[name]._asdict(), "n_estimators": N_TREES,
             "bootstrap": True, "max_samples": "full training size", "random_state": RANDOM_STATE}
            for name in UCI_IDS
        ]),
        TABLES_DIR / "dt_rf_comparison.csv": comparison,
        TABLES_DIR / "dt_rf_paired_predictions.csv": paired,
        TABLES_DIR / "dt_rf_error_comparison.csv": paired_summary,
        TABLES_DIR / "dt_rf_test_confusion.csv": confusion,
    }
    for path, data in outputs.items():
        data.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")

    print("RF results:")
    print(rf_metrics.to_string(index=False))
    print("\nDT / RF comparison:")
    print(comparison.to_string(index=False))
    print("\nPaired error outcomes:")
    print(paired_summary.to_string(index=False))
    print("\nVote ties:")
    print(pd.DataFrame(ties).to_string(index=False))


if __name__ == "__main__":
    main()
