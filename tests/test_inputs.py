import unittest

from sklearn_fluent import fluent_it


class RegressionInputs(unittest.TestCase):
    def test_invalid_features(self):
        for x in ([[1], [2, 3]], [[], []], [1, float("nan")], [1, float("inf")]):
            with self.subTest(x=x):
                self.assertTrue(fluent_it(x, [2, 3]).startswith("Error:"))

    def test_single_sample_is_not_scored(self):
        for x in ([1], [[1]], [[1, 2]]):
            with self.subTest(x=x):
                self.assertEqual(fluent_it(x, [2]), "Error: Not enough data points to fit a model.")

    def test_mismatched_rows(self):
        self.assertEqual(fluent_it([1, 2], [3, 4, 5]), "Error: x and y must have the same number of samples.")

    def test_multiple_targets_cannot_share_one_equation(self):
        for x in ([1, 2], [[1, 2], [3, 4]]):
            with self.subTest(x=x):
                self.assertEqual(fluent_it(x, [[1, 2], [3, 4]]), "Error: Expected one target per sample.")

    def test_column_target_matches_flat_target(self):
        for x in ([1, 2, 3], [[1, 0], [0, 1], [1, 1]]):
            with self.subTest(x=x):
                result = fluent_it(x, [2, 4, 6])
                self.assertIn("accuracy: 100.0%", result)
                self.assertEqual(fluent_it(x, [[2], [4], [6]]), result)
