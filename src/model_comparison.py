"""Build the final DT/RF comparison tables and report figures."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import CV_FOLDS, FIGURES_DIR, METRICS_PATHS, N_TREES, TABLES_DIR, UCI_IDS
from .rf_experiments import effective_feature_count, selected_rf_settings


def model_settings(dt_selected, rf_selected, rf_tree):
    """Use final refits for tree size and equal-weight fold means for both CV scores."""
    keys = ["dataset", "method", "criterion", "max_depth", "min_samples_split",
            "min_samples_leaf", "ccp_alpha"]
    folds = pd.read_csv(TABLES_DIR / "dt_pruning_folds.csv")
    chosen = folds.merge(dt_selected[keys], on=keys, validate="many_to_one")
    settings = []
    for row in dt_selected.itertuples(index=False):
        part = chosen.loc[chosen.dataset == row.dataset]
        if sorted(part.fold) != list(range(1, CV_FOLDS + 1)):
            raise ValueError(f"{row.dataset}: missing or repeated DT validation fold.")
        settings.append({
            "dataset": row.dataset, "model": "DT", "criterion": row.criterion,
            "max_depth": row.max_depth, "mean_tree_depth": row.actual_depth,
            "leaves": row.leaves, "mean_tree_leaves": row.leaves,
            "cv_accuracy": part.validation_accuracy.mean(),
            "cv_macro_f1": part.validation_macro_f1.mean(),
        })
    for row in rf_selected.itertuples(index=False):
        part = rf_tree.loc[rf_tree.dataset == row.dataset]
        count = effective_feature_count(row.dataset, row.max_features)
        if (sorted(part.tree_id) != list(range(N_TREES))
                or not part.max_features_at_split.eq(count).all()):
            raise ValueError(f"{row.dataset}: rerun src.rf_bootstrap for the selected forest.")
        settings.append({
            "dataset": row.dataset, "model": "RF", "criterion": row.criterion,
            "max_depth": row.max_depth, "mean_tree_depth": part.depth.mean(),
            "leaves": np.nan, "mean_tree_leaves": part.leaves.mean(),
            "cv_accuracy": row.cv_accuracy, "cv_macro_f1": row.cv_macro_f1,
        })
    return pd.DataFrame(settings)


def main():
    dt = pd.read_csv(METRICS_PATHS["DT"])
    rf = pd.read_csv(METRICS_PATHS["RF"])
    macros = pd.concat([
        pd.read_csv(TABLES_DIR / "dt_test_macro.csv").assign(model="DT"),
        pd.read_csv(TABLES_DIR / "rf_test_macro.csv").assign(model="RF"),
    ], ignore_index=True)
    metrics = pd.concat([dt, rf], ignore_index=True).merge(
        macros, on=["dataset", "model"], validate="one_to_one"
    )
    timing = pd.read_csv(TABLES_DIR / "model_timing_summary.csv")
    metrics = metrics.drop(columns=["fit_seconds", "predict_seconds"]).merge(
        timing, on=["dataset", "model"], validate="one_to_one"
    )
    metrics["train_test_gap_pp"] = 100 * (metrics.train_accuracy - metrics.test_accuracy)
    dt_selected = pd.read_csv(TABLES_DIR / "dt_selected.csv")
    rf_selected = pd.DataFrame([row._asdict() for row in selected_rf_settings().values()])
    rf_tree = pd.read_csv(TABLES_DIR / "rf_tree_statistics.csv")
    settings = model_settings(dt_selected, rf_selected, rf_tree)
    metrics = metrics.merge(settings, on=["dataset", "model"], validate="one_to_one")
    metrics.to_csv(TABLES_DIR / "model_comparison.csv", index=False, float_format="%.10g")

    wide = metrics.pivot(index="dataset", columns="model")
    deltas = []
    for dataset in UCI_IDS:
        errors_dt = int(wide.loc[dataset, ("n_errors", "DT")])
        errors_rf = int(wide.loc[dataset, ("n_errors", "RF")])
        deltas.append({
            "dataset": dataset,
            "accuracy_change_pp_RF_minus_DT": 100 * (
                wide.loc[dataset, ("test_accuracy", "RF")]
                - wide.loc[dataset, ("test_accuracy", "DT")]
            ),
            "macro_f1_change_RF_minus_DT": (
                wide.loc[dataset, ("macro_f1", "RF")]
                - wide.loc[dataset, ("macro_f1", "DT")]
            ),
            "errors_reduced_by_RF": errors_dt - errors_rf,
            "relative_error_reduction_percent": 100 * (errors_dt - errors_rf) / errors_dt,
        })
    delta_table = pd.DataFrame(deltas)
    delta_table.to_csv(TABLES_DIR / "dt_rf_metric_deltas.csv", index=False, float_format="%.10g")

    paired = pd.read_csv(TABLES_DIR / "dt_rf_error_comparison.csv")
    paired["errors_reduced_by_RF"] = paired.DT_wrong_RF_correct - paired.DT_correct_RF_wrong
    paired.to_csv(TABLES_DIR / "model_error_comparison.csv", index=False)

    complexity = rf_tree.groupby("dataset", sort=False).agg(
        rf_depth_mean=("depth", "mean"),
        rf_depth_min=("depth", "min"), rf_depth_q1=("depth", lambda x: x.quantile(.25)),
        rf_depth_median=("depth", "median"), rf_depth_q3=("depth", lambda x: x.quantile(.75)),
        rf_depth_max=("depth", "max"), rf_leaves_median=("leaves", "median"),
        rf_leaves_mean=("leaves", "mean"), rf_nodes_median=("nodes", "median"),
    ).reset_index()
    complexity = complexity.merge(
        dt_selected[["dataset", "actual_depth", "leaves", "nodes"]].rename(columns={
            "actual_depth": "dt_depth", "leaves": "dt_leaves", "nodes": "dt_nodes"
        }), on="dataset", validate="one_to_one"
    )
    complexity = complexity.merge(
        rf_selected[["dataset", "criterion", "max_features", "max_depth"]].rename(columns={
            "criterion": "rf_criterion", "max_features": "rf_max_features",
            "max_depth": "rf_max_depth"
        }), on="dataset", validate="one_to_one"
    )
    complexity.to_csv(TABLES_DIR / "model_complexity_comparison.csv", index=False,
                      float_format="%.10g")

    dt_importance = pd.read_csv(TABLES_DIR / "dt_importance.csv").rename(
        columns={"importance": "dt_importance"}
    )
    rf_importance = pd.read_csv(TABLES_DIR / "rf_importance.csv").rename(
        columns={"importance": "rf_importance"}
    )
    for frame, column in ((dt_importance, "dt_importance"), (rf_importance, "rf_importance")):
        frame["rank"] = frame.groupby("dataset")[column].rank(method="min", ascending=False)
    importance = dt_importance.merge(
        rf_importance, on=["dataset", "feature"], how="outer", validate="one_to_one"
    ).rename(columns={"rank_x": "dt_rank", "rank_y": "rf_rank"})
    importance["rank_change_RF_minus_DT"] = importance.rf_rank - importance.dt_rank
    importance.to_csv(TABLES_DIR / "dt_rf_feature_importance.csv", index=False,
                      float_format="%.10g")

    # Held-out accuracy and macro-F1 comparison.
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), constrained_layout=True)
    for ax, metric, title in zip(axes, ("test_accuracy", "macro_f1"),
                                 ("Test accuracy", "Test Macro F1")):
        pivot = metrics.pivot(index="dataset", columns="model", values=metric).loc[list(UCI_IDS)]
        pivot.plot(kind="bar", ax=ax, color={"DT": "#4C72B0", "RF": "#55A868"})
        ax.set_title(title)
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="x", rotation=0)
        ax.legend(title="Model", frameon=False)
        ax.grid(axis="y", alpha=.2)
    fig.savefig(FIGURES_DIR / "model_accuracy_comparison.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), constrained_layout=True)
    for ax, dataset in zip(axes, UCI_IDS):
        part = metrics.loc[metrics.dataset == dataset].set_index("model").loc[["DT", "RF"]]
        part[["train_accuracy", "test_accuracy"]].plot(
            kind="bar", ax=ax, color={"train_accuracy": "#8172B2", "test_accuracy": "#64B5CD"}
        )
        ax.set_title(dataset.replace("_", " ").title())
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="x", rotation=0)
        ax.legend(["Train", "Test"], frameon=False)
        ax.grid(axis="y", alpha=.2)
    fig.savefig(FIGURES_DIR / "model_overfitting_comparison.png", dpi=180)
    plt.close(fig)

    timing_ratios = pd.read_csv(TABLES_DIR / "model_timing_ratios.csv")
    timing.to_csv(TABLES_DIR / "model_timing_comparison.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), constrained_layout=True)
    for ax, metric, title in zip(axes, ("fit_median_seconds", "predict_median_seconds"),
                                 ("Median fit time (s)", "Median prediction + voting time (s)")):
        pivot = timing.pivot(index="dataset", columns="model", values=metric).loc[list(UCI_IDS)]
        pivot.plot(kind="bar", ax=ax, color={"DT": "#4C72B0", "RF": "#55A868"})
        ax.set_title(title)
        ax.set_ylabel("Seconds (log scale)")
        ax.set_yscale("log")
        ax.tick_params(axis="x", rotation=0)
        ax.legend(title="Model", frameon=False)
        ax.grid(axis="y", alpha=.2, which="both")
    fig.savefig(FIGURES_DIR / "model_timing_comparison.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), constrained_layout=True)
    error_columns = ["both_correct", "both_wrong", "DT_wrong_RF_correct", "DT_correct_RF_wrong"]
    for ax, dataset in zip(axes, UCI_IDS):
        part = paired.loc[paired.dataset == dataset, error_columns].iloc[0]
        part.plot(kind="bar", ax=ax, color=["#55A868", "#C44E52", "#8172B2", "#CCB974"])
        ax.set_title(dataset.replace("_", " ").title())
        ax.set_ylabel("Number of test rows")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=.2)
    fig.savefig(FIGURES_DIR / "model_error_comparison.png", dpi=180)
    plt.close(fig)

    print(metrics[["dataset", "model", "n_errors", "test_accuracy", "macro_f1",
                   "train_test_gap_pp", "mean_tree_depth", "mean_tree_leaves"]].to_string(index=False))
    print(delta_table.to_string(index=False))
    print(complexity.to_string(index=False))
    print(timing_ratios.to_string(index=False))


if __name__ == "__main__":
    main()
