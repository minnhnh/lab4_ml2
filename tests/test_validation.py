from unittest import TestCase

import numpy as np
import pandas as pd

from src.config import CV_PATH, SPLIT_PATH
from src.validation import checked_indices, make_folds


class ValidationTest(TestCase):
    def setUp(self):
        # Nonconsecutive row IDs, with two identical inputs carrying opposite labels.
        ids = pd.Index(range(10, 210, 2), name="row_id")
        self.X = pd.DataFrame({"feature": [i // 2 for i in range(100)]}, index=ids)
        self.y = pd.Series([0] * 49 + [1] * 51, index=ids, name="Class")
        self.folds = make_folds(self.X, self.y)

    def test_saved_folds_cover_only_training_rows_once(self):
        split = pd.read_csv(SPLIT_PATH)
        expected = split.loc[split.split == "train", ["dataset", "row_id"]]
        saved = pd.read_csv(CV_PATH)
        pd.testing.assert_frame_equal(saved[["dataset", "row_id"]], expected.reset_index(drop=True))
        self.assertFalse(saved.duplicated(["dataset", "row_id"]).any())

    def test_every_row_is_held_out_once_and_never_matches_fit_inputs(self):
        seen = []
        for fit, valid in checked_indices(self.X, self.y, self.folds):
            self.assertTrue(self.X.iloc[fit].merge(self.X.iloc[valid]).empty)
            np.testing.assert_array_equal(np.sort(np.r_[fit, valid]), np.arange(len(self.X)))
            seen.extend(valid)
        self.assertCountEqual(seen, range(len(self.X)))

    def test_conflicting_labels_do_not_justify_splitting_a_group(self):
        self.folds.iloc[48] = self.folds.iloc[49] % 5 + 1
        with self.assertRaisesRegex(ValueError, "Identical inputs"):
            checked_indices(self.X, self.y, self.folds)

    def test_rejects_replacement_with_nontraining_id(self):
        modified = self.folds.rename(index={10: 999})
        with self.assertRaisesRegex(ValueError, "training rows"):
            checked_indices(self.X, self.y, modified)
