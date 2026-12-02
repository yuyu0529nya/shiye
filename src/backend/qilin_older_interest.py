"""Retrieve notes related to earlier clicks that agree with a recent interest."""

import numpy as np

from backend.qilin_rec_features import INTERESTS
from backend.qilin_retrieval import rank_interests


ANCHORS = 4
NEIGHBORS = 200
ROUTE_DEPTH = 100
MIN_SIMILARITY = 0.40
MAX_SIMILARITY = 0.90


def older_interest_anchors(ids, vectors, history):
    positions = [pos for note, pos in zip(history, np.searchsorted(ids, history), strict=True)
                 if pos < len(ids) and ids[pos] == note]
    recent = vectors[positions[:INTERESTS]].astype(np.float32)
    older = vectors[positions[INTERESTS:]].astype(np.float32)
    if not len(older):
        return older, older, []
    recent /= np.linalg.norm(recent, axis=1, keepdims=True)
    older /= np.linalg.norm(older, axis=1, keepdims=True)
    scores = older @ recent.T
    best = scores.argmax(axis=1)
    similarities = scores[np.arange(len(older)), best]
    keep = np.flatnonzero((similarities >= MIN_SIMILARITY) & (similarities <= MAX_SIMILARITY))[:ANCHORS]
    control = older[keep]
    paired = control + recent[best[keep]]
    paired /= np.linalg.norm(paired, axis=1, keepdims=True)
    return control, paired, ids[np.asarray(positions[INTERESTS:])[keep]].tolist()


def older_interest_route(index, ids, vectors, history, exclude, params):
    anchors, _, _ = older_interest_anchors(ids, vectors, history)
    if not len(anchors):
        return []
    _, neighbors = index.search(anchors, NEIGHBORS, params=params)
    seen = set(history) | exclude
    orders = [(age, [int(ids[pos]) for pos in row if pos >= 0 and ids[pos] not in seen])
              for age, row in enumerate(neighbors)]
    return [note for note, _ in rank_interests(orders, ROUTE_DEPTH)]
