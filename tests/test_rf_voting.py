import unittest

import numpy as np

from src.rf_voting import majority_vote, vote_margins, vote_matrix


class FixedTree:
    def __init__(self, predictions):
        self._predictions = np.asarray(predictions)

    def predict(self, X):
        return self._predictions[:len(X)]


class FixedForest:
    def __init__(self, classes, *tree_predictions):
        self.classes_ = np.asarray(classes)
        self.estimators_ = [FixedTree(pred) for pred in tree_predictions]


class RandomForestVotingTests(unittest.TestCase):
    def test_binary_direct_majority(self):
        forest = FixedForest([0, 1], [0, 0], [0, 1], [1, 0])
        predictions, ties = majority_vote(forest, np.zeros((2, 1)))

        np.testing.assert_array_equal(predictions, [0, 0])
        self.assertEqual(ties, 0)
        np.testing.assert_array_equal(vote_matrix(forest, np.zeros((2, 1))).sum(axis=1), [3, 3])

    def test_multiclass_indices_map_to_original_labels(self):
        forest = FixedForest(
            ["BARBUNYA", "CALI", "SIRA"],
            [2], [2], [1], [0], [2],
        )
        predictions, ties = majority_vote(forest, np.zeros((1, 1)))

        np.testing.assert_array_equal(predictions, ["SIRA"])
        self.assertEqual(ties, 0)

    def test_tie_uses_first_fixed_class(self):
        forest = FixedForest(["first", "second", "third"], [0], [1], [2])
        predictions, ties = majority_vote(forest, np.zeros((1, 1)))

        np.testing.assert_array_equal(predictions, ["first"])
        self.assertEqual(ties, 1)

    def test_direct_counts_can_differ_from_probability_averaging(self):
        forest = FixedForest(
            [0, 1],
            [0], [0], [0], [1], [1],
        )
        votes = vote_matrix(forest, np.zeros((1, 1)))
        # Three trees vote for class 0, but imagine the two class-1 trees each
        # assign probability .99 while the class-0 trees assign .51 to class 0.
        mean_probabilities = np.array([[3 * .51 / 5 + 2 * .01 / 5,
                                        3 * .49 / 5 + 2 * .99 / 5]])
        np.testing.assert_array_equal(votes, [[3, 2]])
        np.testing.assert_array_equal(mean_probabilities.argmax(axis=1), [1])
        np.testing.assert_array_equal(majority_vote(forest, np.zeros((1, 1)))[0], [0])

    def test_vote_margin_returns_winner_and_top_two(self):
        forest = FixedForest(["ham", "spam"], [1], [1], [0], [1])
        winner, top, runner_up, margin, ties = vote_margins(forest, np.zeros((1, 1)))

        np.testing.assert_array_equal(winner, ["spam"])
        np.testing.assert_array_equal(top, [3])
        np.testing.assert_array_equal(runner_up, [1])
        np.testing.assert_array_equal(margin, [2])
        np.testing.assert_array_equal(ties, [False])


if __name__ == "__main__":
    unittest.main()
