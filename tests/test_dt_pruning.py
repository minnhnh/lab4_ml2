from unittest import TestCase

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier

from src.config import RANDOM_STATE
from src.dt_baseline import evaluate_tree
from src.dt_pruning import candidates, select_tree


class PruningTest(TestCase):
    def test_one_se_uses_best_se_and_fold_sizes_only(self):
        scores = pd.DataFrame({
            "mean_fold_accuracy": [0.91, 0.904, 0.899, 0.903],
            "fold_accuracy_se": [0.01, 0.001, 0.02, 0.008],
            "mean_fold_leaves": [200, 50, 10, 50],
            "leaves": [10, 80, 1, 20],
            "cv_macro_f1": [0.92, 0.90, 0.89, 0.91],
        }, index=[11, 12, 13, 14])
        result = select_tree(scores)
        self.assertEqual(result.index[result.eligible].tolist(), [11, 12, 14])
        self.assertEqual(result.index[result.selected].tolist(), [12])
        self.assertEqual(result.index[result.best_mean].tolist(), [11])

    def test_separate_pre_and_post_pruning(self):
        seen = set()
        for method, params in candidates():
            key = tuple(sorted(params.items()))
            self.assertNotIn(key, seen)
            seen.add(key)
            self.assertEqual(method == "post", params["ccp_alpha"] > 0)
            limits = (params["max_depth"], params["min_samples_split"], params["min_samples_leaf"])
            self.assertEqual(method == "pre", limits != (None, 2, 1))

    def test_pooled_predictions_match_sklearn(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame(rng.normal(size=(150, 4)))
        y = pd.Series(np.tile(["a", "b", "c"], 50))
        cv = list(StratifiedKFold(5).split(X, y))
        for params in [dict(criterion="entropy", ccp_alpha=0.04),
                       dict(min_samples_leaf=4, min_samples_split=12, max_depth=5)]:
            with self.subTest(**params):
                model = DecisionTreeClassifier(random_state=RANDOM_STATE, **params)
                pred = cross_val_predict(model, X, y, cv=cv)
                summary, folds, _ = evaluate_tree("toy", X, y, cv, include_complexity=True, **params)
                self.assertEqual(summary["cv_errors"], (y != pred).sum())
                self.assertAlmostEqual(summary["cv_macro_f1"], f1_score(y, pred, average="macro"))
                for row, (fit, valid) in zip(folds, cv):
                    model.fit(X.iloc[fit], y.iloc[fit])
                    self.assertEqual(row["leaves"], model.get_n_leaves())
                    self.assertEqual(row["validation_errors"], (y.iloc[valid] != pred[valid]).sum())
