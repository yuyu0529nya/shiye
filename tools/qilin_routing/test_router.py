"""Policy checks using synthetic scores, independent of the evaluation data."""

import unittest
from dataclasses import replace
from unittest.mock import Mock

from router import Candidate, rerank


class RoutingTest(unittest.TestCase):
    def setUp(self):
        self.a = Candidate(5, 0.0, 0.03, 0, 0)
        self.b = Candidate(9, 0.01, 0, 0.04, 0.04)
        self.c = Candidate(2, -1, 0, 0, 0)
        self.page = [self.a, self.b, self.c]

    def test_majority_and_history(self):
        for votes in (0, 16, 17, 32, None):
            review = Mock(return_value=votes)
            result = rerank(self.page, [9, 3, 5, 7, 6], 20, review)
            review.assert_called_once_with(9, 5, (3, 7))
            self.assertTrue(result.called)
            self.assertEqual(result.ranking, (9, 5, 2) if votes in (17, 32) else (5, 9, 2))

    def test_skip_without_inference(self):
        review = Mock()
        for rows, history, size, reason in [
            ([], [], 0, "page"),
            ([self.a], [7], 1, "page"),
            (self.page, [7], 21, "page"),
            (self.page, [5, 9, 2, 9, 8], 10, "history"),
            ([self.a, self.c], [7], 10, "no_reversal"),
            ([self.a, replace(self.b, click=0.4)], [7], 10, "margin"),
            ([replace(self.a, recent=0.1), replace(self.b, click=0.2)], [7], 10, "margin"),
            ([self.a, replace(self.b, sequence=0)], [7], 10, "sequence"),
        ]:
            self.assertEqual(rerank(rows, history, size, review, guard=True).reason, reason)
        review.assert_not_called()

    def test_ties_keep_input_order(self):
        c = replace(self.a, note=1)
        self.assertEqual(rerank([self.a, c], [4], 2, Mock()).ranking, (5, 1))

    def test_invalid_inputs(self):
        for page in [[self.a, self.a], [replace(self.b, sequence=float("nan"))]]:
            with self.assertRaises(ValueError):
                rerank(page, [7], 2, Mock())
        for votes in [-1, 33, True]:
            with self.assertRaises(ValueError):
                rerank(self.page, [7], 3, Mock(return_value=votes))


if __name__ == "__main__":
    unittest.main()
