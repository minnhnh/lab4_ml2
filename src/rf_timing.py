"""Repeat paired DT/RF timing on the exact same machine and data split."""

from time import perf_counter

import numpy as np
import pandas as pd

from .config import TABLES_DIR, UCI_IDS
from .dt_final import selected_settings, selected_tree
from .rf_experiments import make_forest, selected_rf_settings
from .rf_voting import majority_vote
from .splits import load_split


REPEATS = 6


def timed_fit_predict(model, model_name, X_train, y_train, X_test):
    start = perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = perf_counter() - start
    start = perf_counter()
    if model_name == "RF":
        predictions, ties = majority_vote(model, X_test)
    else:
        predictions = model.predict(X_test)
        ties = 0
    predict_seconds = perf_counter() - start
    return fit_seconds, predict_seconds, int(ties), predictions


def main():
    dt_settings = {row.dataset: row for row in selected_settings()}
    rf_settings = selected_rf_settings()
    paired = pd.read_csv(TABLES_DIR / "dt_rf_paired_predictions.csv")
    raw_rows = []
    for dataset in UCI_IDS:
        X_train, X_test, y_train, _ = load_split(dataset)
        expected = paired.loc[paired.dataset == dataset].set_index("row_id").loc[X_test.index]
        dt_params = dt_settings[dataset]
        rf_params = rf_settings[dataset]

        # One unrecorded warm-up of each estimator before the six timing rounds.
        for model_name in ("DT", "RF"):
            model = (
                selected_tree(dt_params) if model_name == "DT"
                else make_forest(rf_params._asdict())
            )
            timed_fit_predict(model, model_name, X_train, y_train, X_test)

        for repeat in range(1, REPEATS + 1):
            order = ("DT", "RF") if repeat % 2 else ("RF", "DT")
            for position, model_name in enumerate(order, start=1):
                model = (
                    selected_tree(dt_params) if model_name == "DT"
                    else make_forest(rf_params._asdict())
                )
                fit_seconds, predict_seconds, ties, predictions = timed_fit_predict(
                    model, model_name, X_train, y_train, X_test
                )
                # Check the measured run after stopping the timer.
                if not np.array_equal(predictions.astype(str), expected[model_name].astype(str)):
                    raise ValueError(f"{dataset}: timed {model_name} predictions differ from saved results.")
                raw_rows.append({
                    "dataset": dataset,
                    "model": model_name,
                    "repeat": repeat,
                    "position": position,
                    "fit_seconds": fit_seconds,
                    "predict_seconds": predict_seconds,
                    "prediction_vote_ties": ties,
                })

    raw = pd.DataFrame(raw_rows)
    summary_rows = []
    for dataset, part in raw.groupby("dataset", sort=False):
        medians = part.groupby("model")[["fit_seconds", "predict_seconds"]].median()
        for model in ("DT", "RF"):
            times = medians.loc[model]
            summary_rows.append({
                "dataset": dataset,
                "model": model,
                "fit_median_seconds": times.fit_seconds,
                "predict_median_seconds": times.predict_seconds,
                "fit_min_seconds": part.loc[part.model == model, "fit_seconds"].min(),
                "fit_max_seconds": part.loc[part.model == model, "fit_seconds"].max(),
                "predict_min_seconds": part.loc[part.model == model, "predict_seconds"].min(),
                "predict_max_seconds": part.loc[part.model == model, "predict_seconds"].max(),
                "n_repeats": REPEATS,
            })
    summary = pd.DataFrame(summary_rows)
    ratios = summary.pivot(index="dataset", columns="model", values=[
        "fit_median_seconds", "predict_median_seconds"
    ])
    ratio_rows = []
    for dataset in UCI_IDS:
        ratio_rows.append({
            "dataset": dataset,
            "fit_median_RF_over_DT": ratios.loc[dataset, ("fit_median_seconds", "RF")]
            / ratios.loc[dataset, ("fit_median_seconds", "DT")],
            "predict_median_RF_over_DT": ratios.loc[dataset, ("predict_median_seconds", "RF")]
            / ratios.loc[dataset, ("predict_median_seconds", "DT")],
        })
    raw.to_csv(TABLES_DIR / "model_timing_repeats.csv", index=False, float_format="%.10g")
    summary.to_csv(TABLES_DIR / "model_timing_summary.csv", index=False, float_format="%.10g")
    pd.DataFrame(ratio_rows).to_csv(
        TABLES_DIR / "model_timing_ratios.csv", index=False, float_format="%.10g"
    )
    print(summary.to_string(index=False))
    print(pd.DataFrame(ratio_rows).to_string(index=False))


if __name__ == "__main__":
    main()
