"""Synthetic contract tests. No trained models, GPU or real user data needed."""
import sqlite3
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

from backend.online.recommendation_experiment import HISTORY_EXPERIMENT, SEQUENCE_EXPERIMENT
from backend.online.sequence_experiment import SequenceExperiment, mild


class Contract(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "secret").write_bytes(b"0" * 32)
        a = np.arange(100).reshape(1, -1)
        self.release = self.root / "sample.npz"
        self.data = dict(users=[1], old=a, new=a[:, ::-1], positions=a[:, ::-1]+1, topic=a % 43+1,
                         subtopic=a+1, utility=(a[:, ::-1]*.01).astype("f"), version=SEQUENCE_EXPERIMENT)
        np.savez(self.release, **self.data)
        self.exp = SequenceExperiment(self.root, self.release)
        self.cookie = self.exp.sign(["visitor", "mine"])
        self.params = dict(page=1, page_size=20, refresh_key="s", exclude_note_ids=[])

    def order(self, **changes):
        return self.exp.order("mine", "treatment", 0, {**self.params, **changes})

    def test_guard(self):
        for key, val in [("old", np.zeros((1, 100), int)), ("version", "other"),
                         ("utility", np.full((1, 100), np.nan)), ("topic", np.full((1, 100), 44))]:
            np.savez(self.release, **{**self.data, key: val})
            with self.assertRaises(ValueError):
                SequenceExperiment(self.root, self.release)

    def test_protection_and_theme(self):
        ids = [4, 3, 2, 1]
        topics = np.array([1, 1, 1, 2])
        self.assertEqual(mild(ids, np.ones(4), topics, topics, {4: 12}, {3}), [4, 3, 1, 2])
        self.assertEqual(self.order(exclude_note_ids=list(range(100)))[0], [])

    def test_history_and_paging(self):
        first = self.order()[0]
        note = first[2]
        token = self.exp.sign([self.exp.name, "mine", time.time()+60, 1, note, 3,
                               "treatment", "treatment", "applied"])
        self.exp.record(self.cookie, [(token, "impression"), (token, "click"), (token, "click")])
        self.assertEqual(self.exp.history("mine", [note]), ({note: 1}, {note}))
        self.assertEqual(self.exp.history("other", [note]), ({note: 1}, set()))
        self.assertEqual(self.order(page=2)[0], first)
        self.assertNotEqual(self.order(refresh_key="other")[0][2], note)
        with patch("backend.online.sequence_experiment.time.time", return_value=time.time()+86402):
            self.assertEqual(self.exp.history("mine", [note]), ({}, set()))

    def test_fallback(self):
        with patch.object(self.exp, "history", side_effect=sqlite3.OperationalError), self.assertLogs(level="ERROR"):
            self.assertEqual(self.order(), (list(range(100)), "control", "sequence_fallback"))
        self.exp.pause.touch()
        self.assertEqual(self.order()[1:], ("control", "sequence_paused"))
        self.exp.pause.unlink()
        self.assertEqual(self.order()[1:], ("treatment", "applied"))

    def test_delayed_events(self):
        token = self.exp.sign([HISTORY_EXPERIMENT, "mine", time.time()+60, 12, 10, 1,
                               "treatment", "treatment", "applied"])
        self.exp.record(self.cookie, [(token, "click")])
        self.assertEqual(self.exp.history("mine", [10]), ({}, set()))
        with closing(self.exp.connect()) as db:
            self.assertEqual(db.execute("SELECT experiment FROM impressions").fetchone(), (HISTORY_EXPERIMENT,))


if __name__ == "__main__":
    unittest.main()
