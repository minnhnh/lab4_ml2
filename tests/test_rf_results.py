"""Cross-check the exported forest predictions, class labels and error analysis."""

from unittest import TestCase

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.config import METRICS_COLUMNS, N_TREES, TABLES_DIR, UCI_IDS
from src.predictions import align_test_predictions


def table(name):
    return pd.read_csv(TABLES_DIR / f"{name}.csv")


class ForestResultsTest(TestCase):
    def test_votes_labels_and_test_scores(self):
        votes = table("rf_test_votes")
        predictions = table("rf_test_predictions")
        pd.testing.assert_frame_equal(votes[predictions.columns], predictions)
        pd.testing.assert_frame_equal(
            align_test_predictions(predictions), table("dt_rf_paired_predictions")
        )
        scores = table("rf_metrics")
        self.assertEqual(tuple(scores.columns), METRICS_COLUMNS)
        macro = table("rf_test_macro").set_index("dataset")
        for name in UCI_IDS:
            data = votes.loc[votes.dataset == name]
            counts = data.filter(regex="^votes_").dropna(axis=1, how="all")
            self.assertTrue(counts.sum(axis=1).eq(N_TREES).all())
            labels = counts.idxmax(axis=1).str.removeprefix("votes_")
            self.assertTrue(labels.eq(data.predicted.astype(str)).all())
            ranked = np.sort(counts.to_numpy(), axis=1)
            np.testing.assert_array_equal(data.is_tie, ranked[:, -1] == ranked[:, -2])
            result = scores.loc[scores.dataset == name].iloc[0]
            errors = int((data.actual != data.predicted).sum())
            self.assertEqual(result.n_errors, errors)
            self.assertEqual(result.n_correct, len(data) - errors)
            self.assertAlmostEqual(result.test_accuracy, 1 - errors / len(data))
            self.assertAlmostEqual(result.test_error_rate, errors / len(data))
            self.assertAlmostEqual(macro.loc[name, "macro_f1"],
                                   f1_score(data.actual, data.predicted, average="macro"))

    def test_representative_paths_end_in_original_labels(self):
        paths = table("rf_representative_paths")
        cases = table("rf_representative_cases")
        self.assertCountEqual(cases.dataset, UCI_IDS)
        for case in cases.itertuples():
            self.assertEqual(case.representative_tree_leaf_prediction,
                             case.representative_tree_prediction)
            self.assertEqual(case.dt_prediction, case.dt_leaf_prediction)
            for model, label in (("DT", case.dt_prediction),
                                 (f"RF_tree_{case.rf_tree_id}", case.representative_tree_prediction)):
                path = paths.loc[(paths.dataset == case.dataset) & (paths.row_id == case.row_id)
                                 & (paths.model_or_tree == model)]
                self.assertEqual(path.iloc[0].node, 0)
                np.testing.assert_array_equal(path.next_node.iloc[:-1], path.node.iloc[1:])
                self.assertEqual(path.iloc[-1].feature, "LEAF")
                self.assertTrue(path.iloc[-1].branch.startswith(f"predict {label};"))

    def test_paired_error_totals(self):
        paired = table("dt_rf_paired_predictions")
        summary = table("model_error_comparison").set_index("dataset")
        for name, part in paired.groupby("dataset"):
            dt = part.DT.eq(part.actual)
            rf = part.RF.eq(part.actual)
            row = summary.loc[name]
            self.assertEqual(row.both_correct, (dt & rf).sum())
            self.assertEqual(row.both_wrong, (~dt & ~rf).sum())
            self.assertEqual(row.DT_wrong_RF_correct, (~dt & rf).sum())
            self.assertEqual(row.DT_correct_RF_wrong, (dt & ~rf).sum())
            self.assertEqual(row.errors_reduced_by_RF, rf.sum() - dt.sum())
