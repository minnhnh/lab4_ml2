from unittest import TestCase

import numpy as np
import pandas as pd

from src.config import TABLES_DIR, UCI_IDS
from src.model_comparison import model_settings
from src.rf_timing import REPEATS


def table(name):
    return pd.read_csv(TABLES_DIR / f"{name}.csv")


class ComparisonTest(TestCase):
    def test_final_tree_sizes_and_fold_means(self):
        dt = table("dt_selected")
        rf = table("rf_selected")
        trees = table("rf_tree_statistics")
        result = table("model_comparison").set_index(["dataset", "model"])
        detail = table("model_complexity_comparison").set_index("dataset")
        self.assertEqual(len(result), 2 * len(UCI_IDS))
        for name in UCI_IDS:
            forest = result.loc[(name, "RF")]
            single = result.loc[(name, "DT")]
            chosen = dt.loc[dt.dataset == name].iloc[0]
            part = trees.loc[trees.dataset == name]
            self.assertAlmostEqual(forest.mean_tree_depth, part.depth.mean())
            self.assertAlmostEqual(forest.mean_tree_leaves, part.leaves.mean())
            self.assertAlmostEqual(detail.loc[name, "rf_depth_mean"], forest.mean_tree_depth)
            self.assertAlmostEqual(detail.loc[name, "rf_leaves_mean"], forest.mean_tree_leaves)
            self.assertEqual(single.mean_tree_depth, chosen.actual_depth)
            self.assertEqual(single.mean_tree_leaves, chosen.leaves)
            self.assertEqual(single.max_depth, chosen.max_depth)
            self.assertAlmostEqual(single.cv_accuracy, chosen.mean_fold_accuracy)
        with self.assertRaisesRegex(ValueError, "rf_bootstrap"):
            model_settings(dt, rf, trees.iloc[1:])

    def test_timing_medians_and_ratios(self):
        raw = table("model_timing_repeats")
        summary = table("model_timing_summary")
        pd.testing.assert_frame_equal(summary, table("model_timing_comparison"))
        ratios = table("model_timing_ratios").set_index("dataset")
        comparison = table("model_comparison").set_index(["dataset", "model"])
        for name in UCI_IDS:
            runs = raw.loc[raw.dataset == name]
            for model in ("DT", "RF"):
                part = runs.loc[runs.model == model].sort_values("repeat")
                self.assertEqual(part.repeat.tolist(), list(range(1, REPEATS + 1)))
                self.assertEqual(part.position.tolist(), ([1, 2] if model == "DT" else [2, 1]) * 3)
            for stage in ("fit", "predict"):
                medians = runs.groupby("model")[f"{stage}_seconds"].median()
                for model, value in medians.items():
                    self.assertGreater(value, 0)
                    self.assertAlmostEqual(
                        comparison.loc[(name, model), f"{stage}_median_seconds"], value
                    )
                self.assertTrue(np.isclose(ratios.loc[name, f"{stage}_median_RF_over_DT"],
                                           medians.RF / medians.DT))

    def test_tree_sweep_reports_mean_validation_time(self):
        keys = ["dataset", "n_estimators"]
        means = table("rf_n_estimators_folds").groupby(keys).predict_seconds.mean()
        saved = table("rf_n_estimators").set_index(keys).predict_seconds_cv_mean
        np.testing.assert_allclose(saved, means.reindex(saved.index))
