from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.config import METRICS_COLUMNS, METRICS_PATHS, SPLIT_PATH, TABLES_DIR, UCI_IDS
from src.dt_final import classification_scores, selected_settings, selected_tree


class FinalTreeTest(TestCase):
    def test_selection_must_match_saved_search(self):
        rows = pd.read_csv(TABLES_DIR / "dt_selected.csv")
        changed = rows.assign(ccp_alpha=0.0)
        with patch("src.dt_final.pd.read_csv", side_effect=[changed, rows]):
            with self.assertRaisesRegex(ValueError, "Selection"):
                selected_settings()
        for row in selected_settings():
            model = selected_tree(row)
            self.assertEqual(model.ccp_alpha, row.ccp_alpha)
            self.assertEqual(model.criterion, row.criterion)
            self.assertIsNone(model.max_depth)

    def test_missed_class_counts_towards_macro_f1(self):
        macro, classes = classification_scores("toy", [0, 0, 1], [0, 0, 0], [0, 1])
        self.assertEqual(classes.support.tolist(), [2, 1])
        self.assertAlmostEqual(macro["macro_precision"], 1 / 3)
        self.assertAlmostEqual(macro["macro_recall"], 0.5)
        self.assertAlmostEqual(macro["macro_f1"], 0.4)

    def test_saved_scores_from_test_predictions_only(self):
        split = pd.read_csv(SPLIT_PATH)
        pred = pd.read_csv(TABLES_DIR / "dt_test_predictions.csv")
        expected = split.loc[split.split == "test", ["dataset", "row_id"]]
        pd.testing.assert_frame_equal(pred[["dataset", "row_id"]], expected.reset_index(drop=True))
        self.assertFalse(pred.duplicated(["dataset", "row_id"]).any())
        metrics = pd.read_csv(METRICS_PATHS["DT"])
        self.assertEqual(tuple(metrics.columns), METRICS_COLUMNS)
        self.assertEqual(metrics.dataset.tolist(), list(UCI_IDS))
        macro = pd.read_csv(TABLES_DIR / "dt_test_macro.csv").set_index("dataset")
        classes = pd.read_csv(TABLES_DIR / "dt_test_classes.csv")
        for row in metrics.itertuples():
            name = row.dataset
            part = pred.loc[pred.dataset == name]
            correct = int((part.actual == part.predicted).sum())
            self.assertEqual(row.model, "DT")
            self.assertEqual(row.n_train, ((split.dataset == name) & (split.split == "train")).sum())
            self.assertEqual(row.n_test, len(part))
            self.assertEqual(row.n_correct, correct)
            self.assertEqual(row.n_errors, len(part) - correct)
            self.assertAlmostEqual(row.test_accuracy, correct / len(part))
            self.assertAlmostEqual(row.test_error_rate, 1 - correct / len(part))
            self.assertAlmostEqual(macro.loc[name, "train_test_gap_pp"],
                                   100 * (row.train_accuracy - row.test_accuracy))
            self.assertGreater(min(row.fit_seconds, row.predict_seconds), 0)
            scores = classes.loc[classes.dataset == name]
            self.assertEqual(set(scores.label), set(part.actual))
            self.assertTrue(set(part.predicted) <= set(part.actual))
            averages, per_class = classification_scores(name, part.actual, part.predicted, scores.label)
            pd.testing.assert_frame_equal(per_class.reset_index(drop=True), scores.reset_index(drop=True))
            for metric in ("macro_precision", "macro_recall", "macro_f1"):
                np.testing.assert_allclose(macro.loc[name, metric], averages[metric])
