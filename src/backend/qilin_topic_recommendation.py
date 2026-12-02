"""Topic retrieval and admission features shared by evaluation and serving."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from backend.qilin_rec_features import REC_FEATURES, recommendation_features
from backend.qilin_retrieval import reciprocal_rank_fusion


MAX_TOPIC_NOTES = 5000
MAX_INTERESTS = 8
MAX_TOPICS = 12
SEMANTIC_DEPTH = 300
ROUTE_DEPTH = 100
EXTRA_DEPTH = 20
PROTECTED_PREFIX = 90
SEMANTIC_COLUMNS = (*range(1, 7), *range(8, 8 + MAX_INTERESTS))
FEATURES = (*(REC_FEATURES[i] for i in SEMANTIC_COLUMNS), "topic_total", "topic_max", "topic_overlap", "topic_count")


@dataclass
class TopicIndex:
    by_note: csr_matrix
    postings: np.ndarray
    boundaries: np.ndarray
    weights: np.ndarray

    def save(self, stream):
        np.savez(stream, topics=self.by_note.indices, note_boundaries=self.by_note.indptr,
                 postings=self.postings, boundaries=self.boundaries, weights=self.weights)

    @classmethod
    def load(cls, path, notes, topic_count):
        with np.load(path, allow_pickle=False) as data:
            topics, note_bounds = data["topics"], data["note_boundaries"]
            postings, boundaries, weights = data["postings"], data["boundaries"], data["weights"]
        if (topics.dtype.kind != "i" or postings.dtype.kind != "i" or topics.ndim != 1
                or postings.shape != topics.shape or topics.size == 0
                or note_bounds.shape != (notes + 1,) or boundaries.shape != (topic_count + 1,)
                or weights.shape != (topic_count,) or not np.isfinite(weights).all() or (weights <= 0).any()
                or topic_count <= 0 or topics.min() < 0 or topics.max() >= topic_count
                or postings.min() < 0 or postings.max() >= notes):
            raise ValueError("Invalid topic index arrays")
        for bounds in (note_bounds, boundaries):
            if (bounds.dtype.kind != "i" or bounds[0] != 0 or bounds[-1] != len(topics)
                    or (np.diff(bounds) < 0).any()):
                raise ValueError("Invalid topic index boundaries")
        by_note = csr_matrix((np.ones(len(topics), dtype=bool), topics, note_bounds), shape=(notes, topic_count))
        return cls(by_note, postings, boundaries, weights)

    def profile_topics(self, anchors):
        topic_scores = {}
        for age, position in anchors:
            start, end = self.by_note.indptr[position:position + 2]
            for topic in self.by_note.indices[start:end]:
                topic_scores[topic] = topic_scores.get(topic, 0) + self.weights[topic] / np.sqrt(age + 1)
        return topic_scores

    def candidates(self, anchors, history):
        topic_scores = self.profile_topics(anchors)
        if not topic_scores:
            return np.empty(0, dtype=np.int64)
        tags = sorted(topic_scores, key=lambda tag: (-topic_scores[tag], tag))[:MAX_TOPICS]
        lists = [self.postings[self.boundaries[tag]:self.boundaries[tag + 1]] for tag in tags]
        positions, inverse = np.unique(np.concatenate(lists), return_inverse=True)
        weights = np.repeat([topic_scores[tag] for tag in tags], [len(items) for items in lists])
        scores = np.bincount(inverse, weights=weights)
        scores[np.isin(positions, history)] = -np.inf
        chosen = np.argsort(-scores, kind="stable")[:SEMANTIC_DEPTH]
        return positions[chosen[scores[chosen] > 0]]


def features(index, ids, vectors, history, candidates):
    semantic = recommendation_features(ids, vectors, history, candidates)[:, SEMANTIC_COLUMNS]
    history_offsets = np.searchsorted(ids, history)
    anchors = [(age, position) for age, position in enumerate(history_offsets)
               if position < len(ids) and ids[position] == history[age]][:MAX_INTERESTS]
    affinity = index.profile_topics(anchors)
    topical = np.zeros((len(candidates), 4), dtype=np.float32)
    for i, offset in enumerate(np.searchsorted(ids, candidates)):
        start, end = index.by_note.indptr[offset:offset + 2]
        matched = [affinity[tag] for tag in index.by_note.indices[start:end] if tag in affinity]
        topical[i] = sum(matched), max(matched, default=0), len(matched), end - start
    return np.column_stack((semantic, topical))


def topic_route(index, ids, vectors, profile):
    offsets = np.searchsorted(ids, profile)
    positions = [(age, p) for age, p in enumerate(offsets) if p < len(ids) and ids[p] == profile[age]]
    anchors = positions[:MAX_INTERESTS]
    selected = index.candidates(anchors, [p for _, p in positions])
    if not len(selected):
        return [], []
    topical = ids[selected].tolist()
    ages, offsets = zip(*anchors)
    similarity = vectors[list(offsets)].astype(np.float32) @ vectors[selected].astype(np.float32).T
    fit = (similarity - 0.012 * np.asarray(ages)[:, None]).max(axis=0)
    semantic = [topical[p] for p in np.argsort(-fit, kind="stable")]
    hybrid = [note for note, _ in reciprocal_rank_fusion(topical, semantic, 0.5, ROUTE_DEPTH)]
    return topical[:ROUTE_DEPTH], hybrid


def scored_swaps(tail, novel, raw_scores, prefix):
    if not np.isfinite(raw_scores).all():
        raise ValueError("The admission scorer produced non-finite scores")
    scores = np.exp(raw_scores)
    old = np.argsort(scores[:len(tail)], kind="stable")
    new = np.argsort(-scores[len(tail):], kind="stable")
    return tuple((prefix + i, novel[j], scores[len(tail) + j], scores[i]) for i, j in zip(old, new))


def accepted_swaps(swaps, budget, margin):
    for position, note, incoming, incumbent in swaps[:budget]:
        if incoming <= incumbent * margin:
            break
        yield position, note, incoming
