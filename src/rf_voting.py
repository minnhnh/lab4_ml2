"""Direct, reproducible majority voting over Random Forest child trees."""

import numpy as np


def vote_matrix(forest, X):
    """Return per-row class-vote counts in ``forest.classes_`` order."""
    classes = np.asarray(forest.classes_)
    trees = getattr(forest, "estimators_", ())
    if len(classes) == 0 or len(trees) == 0:
        raise ValueError("The fitted forest must contain classes and estimators.")

    values = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)
    # The low-level sklearn tree engine consumes C-contiguous float32 arrays.
    # Reusing that representation avoids repeating sklearn input validation
    # once for every tree, which matters during 5-fold voting on train rows.
    values = np.asarray(values, dtype=np.float32, order="C")
    votes = np.zeros((len(values), len(classes)), dtype=np.uint16)
    rows = np.arange(len(values))

    class_to_index = {label: index for index, label in enumerate(classes.tolist())}
    for tree in trees:
        if hasattr(tree, "tree_"):
            leaves = tree.tree_.apply(values)
            predictions = np.asarray(tree.tree_.value[leaves, 0, :].argmax(axis=1))
        else:
            predictions = np.asarray(tree.predict(values))
        if len(predictions) != len(values):
            raise ValueError("A child tree returned the wrong number of predictions.")

        indices = np.empty(len(predictions), dtype=np.int64)
        for row, prediction in enumerate(predictions.tolist()):
            # RandomForestClassifier fits child trees on integer-encoded class
            # IDs. Supporting original labels too keeps this helper reusable.
            if isinstance(prediction, (int, float, np.integer, np.floating)):
                integer = int(prediction)
                if prediction == integer and 0 <= integer < len(classes):
                    indices[row] = integer
                    continue
            try:
                indices[row] = class_to_index[prediction]
            except KeyError as exc:
                raise ValueError(f"Unknown child-tree prediction {prediction!r}.") from exc
        votes[rows, indices] += 1
    return votes


def majority_vote(forest, X):
    """Return direct-vote predictions and the number of tied samples.

    Ties are resolved by the first class in the fixed ``forest.classes_`` order.
    """
    classes = np.asarray(forest.classes_)
    votes = vote_matrix(forest, X)
    top_votes = votes.max(axis=1)
    tied = (votes == top_votes[:, None]).sum(axis=1) > 1
    predictions = classes[votes.argmax(axis=1)]
    return predictions, int(tied.sum())


def vote_margins(forest, X):
    """Return winner, top two vote counts, margin, and tie flag per sample."""
    votes = vote_matrix(forest, X)
    ranked = np.sort(votes, axis=1)
    top = ranked[:, -1]
    runner_up = ranked[:, -2] if votes.shape[1] > 1 else np.zeros(len(votes), dtype=votes.dtype)
    winners = np.asarray(forest.classes_)[votes.argmax(axis=1)]
    tied = (votes == top[:, None]).sum(axis=1) > 1
    return winners, top, runner_up, top - runner_up, tied
