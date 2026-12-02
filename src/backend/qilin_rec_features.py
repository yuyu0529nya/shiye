"""Request-local features for ranking the actual multi-interest retrieval pool."""

from __future__ import annotations

import numpy as np

from backend.qilin_rank_features import standardize


INTERESTS = 8
WIDE_INTEREST_DEPTH = 500
REC_FEATURES = (
    "recall_position", "history_size", "interest_count", "strongest_similarity",
    "mean_similarity", "weighted_similarity", "best_interest_age", "best_interest_rank",
    *(f"interest_similarity_{i}" for i in range(1, INTERESTS + 1)),
    *(f"interest_candidate_rank_{i}" for i in range(1, INTERESTS + 1)),
)
ENGAGEMENT_FEATURES = tuple(
    f"{scene}_{name}"
    for scene in ("search", "recommendation")
    for name in ("log_exposures", "log_clicks", "smoothed_ctr", "log_recent_clicks")
)


def recommendation_features(ids, vectors, history, candidates, engagement=None):
    count = len(candidates)
    columns = len(REC_FEATURES) + (len(ENGAGEMENT_FEATURES) if engagement is not None else 0)
    result = np.zeros((count, columns), dtype=np.float32)
    result[:, 0] = np.arange(1, count + 1)
    result[:, 1] = len(history)
    offsets = np.searchsorted(ids, history)
    matched = [(age, pos) for age, pos in enumerate(offsets)
               if pos < len(ids) and ids[pos] == history[age]][:INTERESTS]
    if not matched or not count:
        return result
    candidate_offsets = np.searchsorted(ids, candidates)
    if (candidate_offsets >= len(ids)).any() or not np.array_equal(ids[candidate_offsets], candidates):
        raise ValueError("A recommendation candidate is missing from the embedding catalog")
    scores = vectors[candidate_offsets].astype(np.float32) @ vectors[[pos for _, pos in matched]].astype(np.float32).T
    ages = np.array([age + 1 for age, _ in matched], dtype=np.float32)
    weights = 1 / np.sqrt(ages)
    order = np.argsort(-scores, axis=0, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(1, count + 1).reshape(count, 1), axis=0)
    result[:, 2] = len(matched)
    result[:, 3] = np.max(scores, axis=1)
    result[:, 4] = np.mean(scores, axis=1)
    result[:, 5] = scores @ (weights / weights.sum())
    result[:, 6] = ages[scores.argmax(axis=1)]
    result[:, 7] = ranks.min(axis=1)
    result[:, 8:8 + len(matched)] = scores
    result[:, 8 + INTERESTS:8 + INTERESTS + len(matched)] = ranks
    if engagement is not None:
        result[:, len(REC_FEATURES):] = engagement[candidate_offsets]
    return result


def blend_recommendation_scores(learned, weight):
    baseline = -np.log1p(np.arange(1, len(learned) + 1))
    return (1 - weight) * standardize(baseline) + weight * standardize(learned)


def blend_engagement_scores(reference, learned, weight):
    return (1 - weight) * standardize(reference) + weight * standardize(learned)
