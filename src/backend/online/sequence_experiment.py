"""Shared, versioned sequence candidates with browser-level A/B ranking."""
from collections import OrderedDict
from contextlib import closing
from functools import lru_cache
import logging
import sqlite3
import threading
import time

from backend.online.recommendation_experiment import RecommendationExperiment, SEQUENCE_EXPERIMENT

LOG = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def penalties():
    import numpy as np
    return (.08 * (.45 * np.minimum(np.arange(11, dtype="f"), 3)[:, None]
                   + .90 * np.minimum(np.arange(11, dtype="f"), 2)))


def mild(ids, scores, topic, subtopic, counts, seen):
    """Protect the first two, then greedily choose eight. Keep the tail stable."""
    import numpy as np
    exposure = np.array([counts.get(note, 0) for note in ids], dtype="f")
    repeated = np.array([note in seen for note in ids], dtype="f")
    discount = np.where(exposure > 0, .65 + .35 * np.log1p(exposure), 0)
    base = scores.astype("f") - .05 * discount - .325 * repeated
    nt, ns = np.zeros(44, int), np.zeros(312, int)
    chosen = []
    for i in range(min(len(ids), 10)):
        j = i if i < 2 else int(np.argmax(base - penalties()[nt[topic], ns[subtopic]]))
        chosen.append(ids[j])
        nt[topic[j]] += 1
        ns[subtopic[j]] += 1
        base[j] = -np.inf
    chosen.extend(note for note, score in zip(ids, base) if score != -np.inf)
    return chosen


class SequenceExperiment(RecommendationExperiment):
    history_arm = "treatment"

    def __init__(self, directory, release):
        import numpy as np
        with np.load(release, allow_pickle=False) as pack:
            users = pack["users"]
            if (pack["version"].item() != SEQUENCE_EXPERIMENT or users.ndim != 1
                    or users.dtype.kind not in "iu" or not len(users) or np.min(users) < 0
                    or len(np.unique(users)) != len(users)):
                raise ValueError("Invalid sequence release")
            self.rows = {int(u): i for i, u in enumerate(users)}
            self.old, self.new, self.topic, self.sub, self.positions = arrays = [
                pack[k] for k in ("old", "new", "topic", "subtopic", "positions")]
            self.scores = pack["utility"]
            shape = (len(users), 100)
            if (any(a.shape != shape or a.dtype.kind not in "iu" for a in arrays)
                    or self.scores.shape != shape or self.scores.dtype.kind != "f"
                    or not np.isfinite(self.scores).all() or (np.diff(self.scores) > 0).any()
                    or not np.array_equal(np.sort(self.old), np.sort(self.new))
                    or np.min(self.new) < 0 or (np.diff(np.sort(self.new)) == 0).any()
                    or any(a.min() < 1 or a.max() > limit for a, limit in
                           ((self.topic, 43), (self.sub, 311), (self.positions, 3000)))):
                raise ValueError("Invalid ranking or candidate membership")
        super().__init__(directory, scorer_port=0)
        self.name = SEQUENCE_EXPERIMENT
        self.pause = directory / "pause-sequence"
        self.pages = OrderedDict()
        self.lock = threading.Lock()
        with closing(self.connect()) as db, db:
            db.execute("""CREATE INDEX IF NOT EXISTS sequence_exposures
                          ON impressions(experiment, served, note_idx, exposed_at)""")

    def history(self, visitor, ids):
        # Only actual B views affect B. A refresh must never use offline test labels.
        counts, seen = {}, set()
        if ids:
            params = [visitor, self.name, self.history_arm, int(time.time()) - 86400, *ids]
            with closing(self.connect()) as db:
                for note, n, mine in db.execute("""
                    SELECT note_idx, COUNT(*), MAX(visitor = ?) FROM impressions
                    WHERE experiment = ? AND served = ? AND exposed_at >= ?
                    AND note_idx IN (""" + ",".join("?" for _ in ids) + ") GROUP BY note_idx", params):
                    counts[note] = n
                    if mine:
                        seen.add(note)
        return counts, seen

    def order(self, visitor, assigned, row, params):
        excluded = frozenset(params["exclude_note_ids"])
        key = (visitor, row, params["refresh_key"][:256], excluded, params["page_size"])
        now = time.monotonic()
        paused = self.pause.exists()
        with self.lock:
            cached = self.pages.get(key)
            if (cached and now < cached[0] and cached[1] == paused
                    and (params["page"] > 1 or params["refresh_key"])):
                return cached[2]
        status = "control"
        served = "control"
        ids = [v for v in self.old[row].tolist() if v not in excluded]
        if assigned == "treatment":
            status = "sequence_paused"
            if not paused:
                cols = [i for i, v in enumerate(self.new[row].tolist()) if v not in excluded]
                candidates = self.new[row, cols].tolist()
                try:
                    counts, seen = self.history(visitor, candidates)
                    ids = mild(candidates, self.scores[row, cols], self.topic[row, cols],
                               self.sub[row, cols], counts, seen)
                    served, status = "treatment", "applied"
                except sqlite3.Error:
                    LOG.exception("Sequence exposure history unavailable, using control")
                    status = "sequence_fallback"
        result = (ids, served, status)
        with self.lock:
            self.pages[key] = (now + 1800, paused, result)
            self.pages.move_to_end(key)
            if len(self.pages) > 4096:
                self.pages.popitem(last=False)
        return result

    def serve(self, request, response, pipeline, **params):
        visitor, assigned = self.identify(request, response)
        row = self.rows.get(params["user_idx"])
        served, status = "baseline", "no_history"
        if row is not None:
            ids, served, status = self.order(visitor, assigned, row, params)
            strategy = "sequence_joint_mild" if served == "treatment" else "sequence_lambdarank"
            ranks = dict(zip(self.new[row].tolist(), self.positions[row].tolist()))
            params["sequence_slate"] = (strategy, ids, ranks)
        feed = pipeline.build_feed(**params)
        if feed["page"] == 1:
            self.stamp(feed, visitor, assigned, served, status)
        return feed
