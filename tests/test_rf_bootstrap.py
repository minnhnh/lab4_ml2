from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import rf_bootstrap
from src.config import N_TREES, SPLIT_PATH, TABLES_DIR, UCI_IDS
from src.rf_experiments import effective_feature_count, selected_rf_settings


class BootstrapTest(TestCase):
    def test_missing_selection_stops_before_training(self):
        with patch("src.rf_experiments.TABLES_DIR", TABLES_DIR / "missing"), \
                patch("src.rf_bootstrap.load_split") as load:
            with self.assertRaisesRegex(FileNotFoundError, "src.rf_experiments"):
                rf_bootstrap.main()
            load.assert_not_called()

    def test_selection_must_match_training_search(self):
        selected = pd.read_csv(TABLES_DIR / "rf_selected.csv")
        tuning = pd.read_csv(TABLES_DIR / "rf_tuning.csv")
        selected.loc[0, "min_samples_leaf"] += 1
        with patch("src.rf_experiments.pd.read_csv", side_effect=[selected, tuning]):
            with self.assertRaisesRegex(ValueError, "training-only search"):
                selected_rf_settings()

    def test_all_bootstrap_draws_and_row_frequencies(self):
        settings = selected_rf_settings()
        split = pd.read_csv(SPLIT_PATH)
        trees = pd.read_csv(TABLES_DIR / "rf_tree_statistics.csv")
        frequency = pd.read_csv(TABLES_DIR / "rf_bootstrap_row_frequency.csv")
        for name in UCI_IDS:
            train = split.loc[(split.dataset == name) & (split.split == "train"), "row_id"]
            part = trees.loc[trees.dataset == name]
            rows = frequency.loc[frequency.dataset == name]
            self.assertCountEqual(part.tree_id, range(N_TREES))
            self.assertCountEqual(rows.row_id, train)
            self.assertTrue((part.n_bootstrap_draws == len(train)).all())
            self.assertTrue((part.n_unique_rows + part.n_oob_rows == len(train)).all())
            self.assertTrue((rows.n_trees_included + rows.n_trees_oob == N_TREES).all())
            self.assertEqual(rows.n_trees_included.sum(), part.n_unique_rows.sum())
            expected = effective_feature_count(name, settings[name].max_features)
            self.assertTrue((part.max_features_at_split == expected).all())
            np.testing.assert_allclose(part.unique_rate, part.n_unique_rows / len(train))
