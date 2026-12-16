from unittest import TestCase

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from src.config import TABLES_DIR
from src.dt_analysis import checked_cases, describe_nodes


def read(suffix):
    return pd.read_csv(TABLES_DIR / f"dt_{suffix}.csv")


class TreeAnalysisTest(TestCase):
    def test_trace_rejects_changed_predictions_and_row_order(self):
        X = pd.DataFrame({"value": [1, 2, 3, 4]}, index=[4, 8, 10, 12])
        y = pd.Series([0, 0, 1, 1], index=X.index)
        model = DecisionTreeClassifier(max_depth=1).fit(X, y)
        saved = pd.DataFrame({"dataset": "toy", "row_id": X.index, "actual": y.astype(str),
                              "predicted": y.astype(str)})
        cases = checked_cases("toy", model, X, y, saved)
        nodes = describe_nodes("toy", model, cases)
        self.assertEqual(nodes.majority_count.tolist(), [2, 2, 2])
        self.assertEqual(nodes.test_count.sum(), 4)
        with self.assertRaisesRegex(ValueError, "order"):
            checked_cases("toy", model, X, y, saved.iloc[::-1])
        with self.assertRaisesRegex(ValueError, "predictions"):
            checked_cases("toy", model, X, y, saved.assign(predicted="0"))

    def test_confusion_and_error_rows_match_saved_predictions(self):
        predictions = read("test_predictions")
        errors = read("errors")
        expected = predictions.loc[predictions.actual != predictions.predicted]
        pd.testing.assert_frame_equal(errors[predictions.columns], expected.reset_index(drop=True))
        matrix = read("confusion")
        for name, group in predictions.groupby("dataset"):
            cells = matrix.loc[matrix.dataset == name]
            counts = cells.pivot(index="actual", columns="predicted", values="count")
            pd.testing.assert_frame_equal(counts, pd.crosstab(group.actual, group.predicted))
            totals = cells.groupby("actual")["count"].transform("sum")
            np.testing.assert_allclose(cells.row_fraction, cells["count"] / totals)

    def test_tree_and_feature_totals(self):
        nodes, errors, importance = read("nodes"), read("errors"), read("importance")
        for row in read("metrics").itertuples():
            tree = nodes.loc[nodes.dataset == row.dataset].set_index("node")
            leaves = tree.loc[tree.feature.isna()]
            self.assertEqual(tree.at[0, "train_count"], row.n_train)
            self.assertEqual(leaves.train_count.sum(), row.n_train)
            self.assertEqual(leaves.test_count.sum(), row.n_test)
            self.assertEqual(leaves.test_errors.sum(), row.n_errors)
            for split in tree.dropna(subset=["feature"]).itertuples():
                children = tree.loc[[split.left, split.right]]
                self.assertEqual(children.train_count.sum(), split.train_count)
                self.assertTrue(children.depth.eq(split.depth + 1).all())
            failures = errors.loc[errors.dataset == row.dataset]
            self.assertTrue(np.array_equal(leaves.loc[failures.leaf, "majority"], failures.predicted))
            counts = failures.groupby("leaf").size().reindex(leaves.index, fill_value=0)
            np.testing.assert_array_equal(counts, leaves.test_errors)
            scores = importance.loc[importance.dataset == row.dataset]
            self.assertAlmostEqual(scores.importance.sum(), 1)
            self.assertTrue(scores.importance.ge(0).all())
            self.assertTrue(scores.feature.is_unique)
