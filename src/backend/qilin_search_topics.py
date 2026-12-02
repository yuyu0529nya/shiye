"""Deterministic lookup of full and partial search queries in Qilin topics."""

from contextlib import closing
from math import ceil
import sqlite3

import numpy as np

from backend.qilin_rank_features import normalize


MAX_POSTINGS = 5000
MIN_TOPIC_COVERAGE = .70
TOPIC_LIMIT = 3
SCHEMA_VERSION = 1


def query_keys(query):
    text = normalize(query)
    if not 2 <= len(text) <= 56:
        return "", ()
    minimum = max(3, ceil(len(text) * MIN_TOPIC_COVERAGE))
    alternatives = tuple(dict.fromkeys(text[start:start + width]
                                      for width in range(len(text) - 1, minimum - 1, -1)
                                      for start in range(len(text) - width + 1)))
    return text, alternatives


def choose_topic_keys(key, partial, counts):
    available = [candidate for candidate in partial if candidate in counts]
    preferred = [key] if key in counts else []
    ranked = sorted(available, key=lambda term: (-len(term), counts[term], term))
    return preferred + ranked[:TOPIC_LIMIT - len(preferred)]


class SearchTopicIndex:
    def __init__(self, path, catalog_sha256, topics):
        self.uri = path.resolve(strict=True).as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(self.uri, uri=True)) as db:
            info = dict(db.execute("SELECT name, value FROM metadata"))
        expected = {"version": str(SCHEMA_VERSION), "catalog_sha256": catalog_sha256, "topics": str(topics),
                    "max_postings": str(MAX_POSTINGS), "min_coverage": str(MIN_TOPIC_COVERAGE),
                    "topic_limit": str(TOPIC_LIMIT)}
        if any(info.get(key) != value for key, value in expected.items()):
            raise ValueError("Search topic index metadata differs from the configured catalog and rules")
        self.topics = topics

    def candidate_ids(self, query):
        key, partial = query_keys(query)
        if not key:
            return np.empty(0, dtype=np.int64)
        allowed = (key, *partial)
        placeholders = ",".join("?" for _ in allowed)
        with closing(sqlite3.connect(self.uri, uri=True)) as db:
            counts = dict(db.execute(f"SELECT topic, notes FROM postings WHERE topic IN ({placeholders})", allowed))
            chosen = choose_topic_keys(key, partial, counts)
            if not chosen:
                return np.empty(0, dtype=np.int64)
            placeholders = ",".join("?" for _ in chosen)
            rows = db.execute(f"SELECT notes, ids FROM postings WHERE topic IN ({placeholders})", chosen).fetchall()
        lists = []
        for count, data in rows:
            if not 1 <= count <= MAX_POSTINGS or len(data) != count * 8:
                raise ValueError("Search topic index returned invalid note IDs")
            lists.append(np.frombuffer(data, dtype="<i8"))
        return np.unique(np.concatenate(lists))


def rank_topic_notes(candidates, catalog_ids, vectors, query_vector, depth):
    if not len(candidates):
        return []
    offsets = np.searchsorted(catalog_ids, candidates)
    if (offsets >= len(catalog_ids)).any() or not np.array_equal(catalog_ids[offsets], candidates):
        raise ValueError("Search topic index returned notes outside the vector catalog")
    values = vectors[offsets].astype(np.float32)
    norm = np.maximum(np.linalg.norm(values, axis=1), 1e-12)
    scores = (values / norm[:, None]) @ query_vector
    if not np.isfinite(scores).all():
        raise ValueError("Search topic retrieval produced non-finite scores")
    return candidates[np.argsort(-scores, kind="stable")[:depth]].tolist()
