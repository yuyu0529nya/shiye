"""Synthetic inputs verify order independence and missing-data handling."""

import unittest

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "Feature tests need NumPy")
class InterestTest(unittest.TestCase):
    def setUp(self):
        from interest import InterestFeatures

        rng = np.random.default_rng(17)
        self.features = InterestFeatures(
            rng.normal(size=(7, 8)), rng.normal(size=(7, 8)),
            np.array([1, 0, 1, 1, 0, 1, 0]), rng.integers(0, 3, (6, 14)),
        )
        self.page = np.array([[0, 1, 2, 6], [3, 4, 5, 6]])
        self.history = np.full((2, 20), 6)
        self.history[0, :4] = [3, 5, 2, 4]

    def test_padding_and_repeated_candidates(self):
        x = self.features.matrix(self.page, self.history)
        self.assertEqual(x.shape, (2, 4, 124))
        self.assertTrue(np.isfinite(x).all())
        self.history[0, 2] = 6
        np.testing.assert_array_equal(x, self.features.matrix(self.page, self.history))

    def test_reordering_only_moves_rows(self):
        order = [2, 0, 1, 3]
        x = self.features.matrix(self.page, self.history)
        actual = self.features.matrix(self.page[:, order], self.history)
        np.testing.assert_allclose(actual, x[:, order], atol=1e-6)

    def test_invalid_note_does_not_index_from_end(self):
        self.page[0, 1] = -1
        with self.assertRaises(ValueError):
            self.features.matrix(self.page, self.history)


if __name__ == "__main__":
    unittest.main()
