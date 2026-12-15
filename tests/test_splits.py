from unittest import TestCase

import pandas as pd

from src.splits import make_split, validate_split


class SplitTest(TestCase):
    def setUp(self):
        # Every vector appears twice. One pair carries conflicting labels.
        ids = pd.Index(range(10, 210, 2), name="row_id")
        self.X = pd.DataFrame({"value": [i // 2 for i in range(100)]}, index=ids)
        self.y = pd.Series([0] * 49 + [1] * 51, index=ids, name="Class")

    def test_repeated_inputs_stay_together_with_original_row_ids(self):
        split = make_split(self.X, self.y)
        self.assertTrue(split.index.equals(self.X.index))
        self.assertEqual(split.eq("test").sum(), 20)
        train = self.X.loc[split == "train"]
        test = self.X.loc[split == "test"]
        self.assertTrue(train.merge(test).empty)
        self.assertEqual(split.iloc[48], split.iloc[49])

    def test_reject_crossing_pair_even_if_test_count_is_right(self):
        split = pd.Series("train", index=self.X.index)
        split.iloc[39:59] = "test"
        with self.assertRaisesRegex(ValueError, "Identical features"):
            validate_split(self.X, self.y, split)

    def test_reject_incomplete_assignments(self):
        split = pd.Series("train", index=self.X.index[:-1])
        with self.assertRaisesRegex(ValueError, "source row"):
            validate_split(self.X, self.y, split)
