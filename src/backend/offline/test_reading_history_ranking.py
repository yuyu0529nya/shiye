import unittest

from backend.reading_history_ranking import admit_recent_tail, fuse_reading_rankings, interleave_history


class ReadingHistoryRankingTest(unittest.TestCase):
    def test_interleaves_without_repeating_the_shared_anchor(self):
        self.assertEqual(interleave_history([2, 3, 5], [1, 2, 4]), [1, 2, 3, 4, 5])

    def test_interleaving_continues_when_one_history_ends(self):
        self.assertEqual(interleave_history([], [4, 3]), [4, 3])
        self.assertEqual(interleave_history([3, 4], []), [3, 4])

    def test_protected_prefix_and_alternating_unseen_notes(self):
        self.assertEqual(fuse_reading_rankings([0, 1, 2, 3, 4], [1, 8, 3, 9, 7], limit=5, protected=2),
                         [0, 1, 8, 2, 3])

    def test_full_overlap_and_empty_stream(self):
        for recent in ([], list(range(100))):
            self.assertEqual(fuse_reading_rankings(range(100), recent), list(range(100)))
            self.assertEqual(admit_recent_tail(range(100), recent), list(range(100)))

    def test_bounded_only_spends_slots_on_distinct_new_notes(self):
        old = [1, 2, 3, 4, 5]
        fresh = [5, 8, 8, 9, 10]
        self.assertEqual(admit_recent_tail(old, fresh, limit=5, slots=2, window=3), [1, 2, 3, 4, 8])
        self.assertEqual(admit_recent_tail(old, fresh, limit=5, slots=2, window=5), [1, 2, 3, 8, 9])
        self.assertEqual(old, [1, 2, 3, 4, 5])

    def test_limits_are_respected_with_short_inputs_and_duplicates(self):
        self.assertEqual(fuse_reading_rankings([0, 0], [3, 3, 4], limit=3, protected=1), [0, 3, 4])
        self.assertEqual(admit_recent_tail([0], [0, 4, 3], limit=3, slots=2), [0, 4, 3])
        self.assertEqual(fuse_reading_rankings([], [], limit=0, protected=0), [])
        with self.assertRaises(ValueError):
            fuse_reading_rankings([1], [3], limit=1, protected=2)


if __name__ == "__main__":
    unittest.main()
