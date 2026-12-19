"""Check the plotted margins against the votes of all trees on the test sets."""

from unittest import TestCase

import numpy as np
import pandas as pd

from src.config import N_TREES, TABLES_DIR, UCI_IDS
from src.rf_analysis import plot_vote_margins
import matplotlib.pyplot as plt


class VoteMarginPlotTest(TestCase):
    def test_all_test_rows_are_plotted_in_their_group(self):
        margins = pd.read_csv(TABLES_DIR / "rf_vote_margins.csv")
        votes = pd.read_csv(TABLES_DIR / "rf_test_votes.csv")
        split = pd.read_csv(TABLES_DIR / "data_split_indices.csv")
        test_rows = split.loc[split.split == "test", ["dataset", "row_id"]]
        for table in (margins, votes):
            self.assertCountEqual(
                zip(table.dataset, table.row_id), zip(test_rows.dataset, test_rows.row_id)
            )

        fig = plot_vote_margins(margins)
        self.addCleanup(plt.close, fig)
        self.assertEqual(len(fig.axes), len(UCI_IDS))
        for dataset, ax in zip(UCI_IDS, fig.axes):
            data = votes.loc[votes.dataset == dataset]
            self.assertEqual(len(ax.containers), 2)
            for correct, bars in zip((True, False), ax.containers):
                with self.subTest(dataset=dataset, correct=correct):
                    group = data.loc[data.predicted.eq(data.actual) == correct]
                    counts = group.filter(regex="^votes_").fillna(0).to_numpy(dtype=int)
                    np.testing.assert_array_equal(counts.sum(axis=1), N_TREES)
                    ranked = np.sort(counts, axis=1)
                    gap = ranked[:, -1] - ranked[:, -2]
                    expected = np.bincount(gap // 10, minlength=N_TREES // 10 + 1)
                    plotted = np.array([bar.get_height() for bar in bars])
                    np.testing.assert_allclose(plotted * len(group) / 100, expected)
                    self.assertAlmostEqual(plotted.sum(), 100)
                    self.assertAlmostEqual(plotted[-1], 100 * np.mean(gap == N_TREES))
