"""Create RF diagnostics: confusion matrices, importance, margins and paths."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.tree import plot_tree

from .config import FIGURES_DIR, N_TREES, TABLES_DIR, UCI_IDS
from .dt_final import selected_settings, selected_tree
from .rf_experiments import make_forest
from .rf_voting import majority_vote, vote_matrix, vote_margins
from .splits import load_split


def select_representative_tree(forest):
    depths = np.asarray([tree.get_depth() for tree in forest.estimators_])
    median = float(np.median(depths))
    tree_id = int(np.flatnonzero(np.abs(depths - median) == np.min(np.abs(depths - median)))[0])
    return tree_id, median


def tree_path(estimator, features, row):
    structure = estimator.tree_
    feature_names = list(features)
    node_id = 0
    steps = []
    while structure.children_left[node_id] != structure.children_right[node_id]:
        feature_id = int(structure.feature[node_id])
        value = float(row.iloc[feature_id])
        threshold = float(structure.threshold[node_id])
        went_left = value <= threshold
        next_node = int(
            structure.children_left[node_id] if went_left else structure.children_right[node_id]
        )
        steps.append({
            "node": node_id,
            "feature": feature_names[feature_id],
            "threshold": threshold,
            "sample_value": value,
            "branch": "left (<=)" if went_left else "right (>)",
            "next_node": next_node,
        })
        node_id = next_node
    value_counts = structure.value[node_id][0]
    predicted_index = int(np.argmax(value_counts))
    predicted_class = estimator.classes_[predicted_index]
    steps.append({
        "node": node_id,
        "feature": "LEAF",
        "threshold": np.nan,
        "sample_value": np.nan,
        "branch": f"predict {predicted_class}; node samples={int(structure.n_node_samples[node_id])}",
        "next_node": np.nan,
    })
    return steps, predicted_class, node_id


def plot_confusion(dataset, labels, actual, predicted):
    matrix = confusion_matrix(actual, predicted, labels=labels)
    shares = matrix / matrix.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.6, 4.8) if len(labels) == 2 else (8.5, 7.2),
                           constrained_layout=True)
    image = ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(labels)), labels=labels, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(labels)), labels=labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_title(f"{dataset.replace('_', ' ').title()} — Random Forest")
    for i in range(len(labels)):
        for j in range(len(labels)):
            color = "white" if shares[i, j] > .55 else "#222222"
            ax.text(j, i, f"{matrix[i, j]}\n{shares[i, j]:.1%}",
                    ha="center", va="center", color=color, fontsize=9)
    fig.colorbar(image, ax=ax, label="Share within actual class")
    fig.savefig(FIGURES_DIR / f"rf_{dataset}_confusion.png", dpi=180)
    plt.close(fig)
    return matrix


def main():
    predictions = pd.read_csv(TABLES_DIR / "rf_test_predictions.csv")
    dt_predictions = pd.read_csv(TABLES_DIR / "dt_test_predictions.csv")
    paired = pd.read_csv(TABLES_DIR / "dt_rf_paired_predictions.csv")
    vote_summaries = pd.read_csv(TABLES_DIR / "rf_test_votes.csv")
    importance_table = pd.read_csv(TABLES_DIR / "rf_importance.csv")
    dt_settings = {row.dataset: row for row in selected_settings()}
    rf_settings = pd.read_csv(TABLES_DIR / "rf_selected.csv")
    if rf_settings.dataset.tolist() != list(UCI_IDS):
        raise ValueError("Run training-only CV tuning before RF error analysis.")
    rf_settings = {row.dataset: row for row in rf_settings.itertuples(index=False)}

    confusion_rows = []
    margin_rows = []
    case_rows = []
    path_rows = []
    tree_stats = []
    per_class_vote_rows = []

    for dataset in UCI_IDS:
        X_train, X_test, y_train, y_test = load_split(dataset)
        rf_params = rf_settings[dataset]._asdict()
        forest = make_forest(rf_params, N_TREES)
        forest.fit(X_train, y_train)
        rf_pred, _ = majority_vote(forest, X_test)
        dt_pred_frame = dt_predictions.loc[dt_predictions.dataset == dataset].set_index("row_id")
        dt_pred = dt_pred_frame.loc[X_test.index, "predicted"].to_numpy()
        actual = y_test.to_numpy()
        labels = list(forest.classes_)

        matrix = plot_confusion(dataset, labels, actual, rf_pred)
        for i, true_label in enumerate(labels):
            for j, predicted_label in enumerate(labels):
                confusion_rows.append({
                    "dataset": dataset,
                    "actual": true_label,
                    "predicted": predicted_label,
                    "n": int(matrix[i, j]),
                    "row_share": matrix[i, j] / matrix[i].sum(),
                })

        winners, top, runner, margins, ties = vote_margins(forest, X_test)
        correct = winners == actual
        for index, row_id in enumerate(X_test.index):
            vote_row = {
                "dataset": dataset,
                "row_id": int(row_id),
                "actual": actual[index],
                "predicted": winners[index],
                "is_correct": bool(correct[index]),
                "top_votes": int(top[index]),
                "second_votes": int(runner[index]),
                "vote_margin": int(margins[index]),
                "is_tie": bool(ties[index]),
            }
            margin_rows.append(vote_row)
        margins_frame = pd.DataFrame([row for row in margin_rows if row["dataset"] == dataset])
        for correct_value, part in margins_frame.groupby("is_correct", sort=False):
            margin_rows_summary = {
                "dataset": dataset,
                "prediction_status": "correct" if correct_value else "incorrect",
                "n": len(part),
                "mean_vote_margin": part.vote_margin.mean(),
                "median_vote_margin": part.vote_margin.median(),
                "min_vote_margin": part.vote_margin.min(),
                "max_vote_margin": part.vote_margin.max(),
                "tie_count": int(part.is_tie.sum()),
            }
            per_class_vote_rows.append(margin_rows_summary)

        # Match the ordered labels in the two confusion-matrix visualizations.
        for i, label in enumerate(labels):
            confusion_rows.append({
                "dataset": dataset,
                "actual": label,
                "predicted": "__ROW_TOTAL__",
                "n": int(matrix[i].sum()),
                "row_share": 1.0,
            })

        tree_id, median_depth = select_representative_tree(forest)
        tree = forest.estimators_[tree_id]
        tree_stats.append({
            "dataset": dataset,
            "tree_id": tree_id,
            "depth": tree.get_depth(),
            "forest_median_depth": median_depth,
            "leaves": tree.get_n_leaves(),
            "nodes": tree.tree_.node_count,
            "shown_plot_depth": 3,
        })
        fig, ax = plt.subplots(figsize=(20, 9), constrained_layout=True)
        plot_tree(tree, feature_names=list(X_train.columns), class_names=[str(x) for x in labels],
                  filled=True, rounded=True, max_depth=3, fontsize=7, ax=ax)
        ax.set_title(f"{dataset.replace('_', ' ').title()} RF tree {tree_id} of {N_TREES} "
                     f"(displayed through depth 3)")
        fig.savefig(FIGURES_DIR / f"rf_{dataset}_representative_tree.png", dpi=150)
        plt.close(fig)

        # Prefer an example where RF corrects DT. This lets the paired-model
        # discussion trace one concrete observation through both models.
        frame = paired.loc[paired.dataset == dataset].copy()
        frame["dt_wrong_rf_correct"] = frame.DT.ne(frame.actual) & frame.RF.eq(frame.actual)
        frame["both_correct"] = frame.DT.eq(frame.actual) & frame.RF.eq(frame.actual)
        candidates = frame.loc[frame.dt_wrong_rf_correct]
        if candidates.empty:
            candidates = frame.loc[frame.both_correct]
        if candidates.empty:
            candidates = frame
        case = candidates.sort_values("row_id", kind="stable").iloc[0]
        row_id = int(case.row_id)
        position = X_test.index.get_loc(row_id)
        sample = X_test.loc[row_id]
        representative_prediction = labels[int(tree.predict(sample.to_numpy().reshape(1, -1))[0])]
        per_tree = [
            labels[int(estimator.predict(sample.to_numpy().reshape(1, -1))[0])]
            for estimator in forest.estimators_
        ]
        vote_counts = {str(label): int(per_tree.count(label)) for label in labels}
        dt_row = selected_tree(dt_settings[dataset])
        dt_row.fit(X_train, y_train)
        dt_steps, dt_leaf_prediction, dt_leaf_id = tree_path(dt_row, X_train.columns, sample)
        rf_steps, rep_tree_prediction, rep_leaf_id = tree_path(tree, X_train.columns, sample)
        saved_vote = vote_summaries.loc[
            (vote_summaries.dataset == dataset) & (vote_summaries.row_id == row_id)
        ].iloc[0]
        case_rows.append({
            "dataset": dataset,
            "row_id": row_id,
            "actual": case.actual,
            "dt_prediction": case.DT,
            "rf_prediction": case.RF,
            "rf_tree_id": tree_id,
            "representative_tree_prediction": representative_prediction,
            "representative_tree_leaf_prediction": rep_tree_prediction,
            "representative_tree_leaf": rep_leaf_id,
            "dt_leaf_prediction": dt_leaf_prediction,
            "dt_leaf": dt_leaf_id,
            "top_votes": int(saved_vote.top_votes),
            "second_votes": int(saved_vote.second_votes),
            "vote_margin": int(saved_vote.vote_margin),
            "class_vote_counts": str(vote_counts),
        })
        for model_name, steps in (("DT", dt_steps), (f"RF_tree_{tree_id}", rf_steps)):
            for step_number, item in enumerate(steps):
                path_rows.append({
                    "dataset": dataset,
                    "row_id": row_id,
                    "model_or_tree": model_name,
                    "step": step_number,
                    **item,
                })

    # Eight most important features per dataset; values are impurity-based and
    # are interpreted as predictive split contribution, not causal effects.
    top_importance = (
        importance_table.sort_values(["dataset", "importance"], ascending=[True, False])
        .groupby("dataset", sort=False).head(8)
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    for ax, (dataset, part) in zip(axes, top_importance.groupby("dataset", sort=False)):
        part = part.sort_values("importance", ascending=True)
        ax.barh(part.feature, part.importance, color="#2878B5")
        ax.set_title(dataset.replace("_", " ").title())
        ax.set_xlabel("Mean decrease in impurity")
    fig.savefig(FIGURES_DIR / "rf_importance.png", dpi=180)
    plt.close(fig)

    vote_frame = pd.DataFrame(margin_rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for ax, (dataset, part) in zip(axes, vote_frame.groupby("dataset", sort=False)):
        for is_correct, label, color in ((True, "Correct", "#4C9F70"),
                                         (False, "Incorrect", "#C44E52")):
            values = part.loc[part.is_correct == is_correct, "vote_margin"]
            if len(values):
                ax.hist(values, bins=np.arange(-.5, N_TREES + 1.5, 2), alpha=.6,
                        label=label, color=color, density=True)
        ax.set_title(dataset.replace("_", " ").title())
        ax.set_xlabel("Top-vote margin (votes)")
        ax.set_ylabel("Density")
        ax.legend(frameon=False)
    fig.savefig(FIGURES_DIR / "rf_voting_margin.png", dpi=180)
    plt.close(fig)

    pd.DataFrame(confusion_rows).to_csv(TABLES_DIR / "rf_confusion.csv", index=False,
                                       float_format="%.10g")
    vote_frame.to_csv(TABLES_DIR / "rf_vote_margins.csv", index=False)
    pd.DataFrame(per_class_vote_rows).to_csv(TABLES_DIR / "rf_vote_margin_summary.csv",
                                            index=False, float_format="%.10g")
    pd.DataFrame(case_rows).to_csv(TABLES_DIR / "rf_representative_cases.csv", index=False)
    pd.DataFrame(path_rows).to_csv(TABLES_DIR / "rf_representative_paths.csv", index=False,
                                  float_format="%.10g")
    pd.DataFrame(tree_stats).to_csv(TABLES_DIR / "rf_representative_tree_stats.csv", index=False)
    print(pd.DataFrame(case_rows).to_string(index=False))
    print(pd.DataFrame(per_class_vote_rows).to_string(index=False))


if __name__ == "__main__":
    main()
