from unittest import TestCase

import pandas as pd

from src.config import TABLES_DIR
from src.predictions import align_test_predictions


class PredictionAlignmentTest(TestCase):
    def setUp(self):
        # Use the saved DT rows as a fixture. No forest scores are needed here.
        self.rows = pd.read_csv(TABLES_DIR / "dt_test_predictions.csv")

    def test_order_independent_with_reused_row_ids(self):
        rows = self.rows.copy()
        shared = rows.loc[rows.row_id.duplicated(), "row_id"].iloc[0]
        spam = (rows.dataset == "spambase") & (rows.row_id == shared)
        rows.loc[spam, "predicted"] = rows.loc[spam, "predicted"].map({"0": "1", "1": "0"})
        paired = align_test_predictions(rows.iloc[::-1])
        self.assertEqual(len(paired), len(rows))
        self.assertEqual(paired.loc[paired.row_id == shared, "dataset"].nunique(), 2)
        self.assertEqual(paired.loc[paired.DT != paired.RF, "dataset"].tolist(), ["spambase"])
        self.assertEqual(paired.loc[paired.DT != paired.RF, "row_id"].tolist(), [shared])

    def test_reject_incomplete_duplicate_or_replaced_rows(self):
        for rows in [self.rows.iloc[:-1], pd.concat([self.rows, self.rows.iloc[:1]]),
                     self.rows.assign(row_id=self.rows.row_id + 1)]:
            with self.assertRaises(ValueError):
                align_test_predictions(rows)

    def test_reject_misaligned_labels_and_unmapped_class_numbers(self):
        with self.assertRaisesRegex(ValueError, "labels differ"):
            align_test_predictions(self.rows.assign(actual=self.rows.actual.shift(1, fill_value="0")))
        rows = self.rows.copy()
        rows.loc[rows.dataset == "dry_bean", "predicted"] = "0"
        with self.assertRaisesRegex(ValueError, "unknown predicted label"):
            align_test_predictions(rows)
