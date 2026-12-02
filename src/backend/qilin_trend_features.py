"""Shared recommendation trend ranking used by replay and online serving."""

from __future__ import annotations

import numpy as np

from backend.qilin_rec_features import INTERESTS, recommendation_features
from backend.qilin_retrieval import reciprocal_rank_fusion


ROUTE_DEPTH = 300
PREVIOUS_BUCKETS = 3
PROTECTED_HEAD = 10
PROMOTION_PROTECTED_HEAD = 5
TREND_FEATURES = ("recent_user_count_log", "popularity_position", "user_count_change_log",
                  "previously_in_popularity_pool")


def trend_route_order(candidate_ids, similarity, ages, exclude):
    semantic = (similarity - .012 * np.asarray(ages)[:, None]).max(axis=0)
    eligible = ~np.isin(candidate_ids, list(exclude))
    popular = candidate_ids[eligible].tolist()
    semantic_order = np.argsort(-semantic[eligible], kind="stable")[:ROUTE_DEPTH]
    personalized = [popular[p] for p in semantic_order]
    return [note for note, _ in reciprocal_rank_fusion(personalized, popular[:ROUTE_DEPTH], .35, ROUTE_DEPTH)]


def online_trend_route(ids, vectors, history, current, excluded):
    offsets = np.searchsorted(ids, history[:INTERESTS])
    anchors = [(age, p) for age, p in enumerate(offsets) if p < len(ids) and ids[p] == history[age]]
    leaders = list(current)
    positions = np.searchsorted(ids, leaders)
    candidates = [p for note, p in zip(leaders, positions) if p < len(ids) and ids[p] == note]
    if not anchors or not candidates:
        return []
    ages, positions = zip(*anchors)
    similarity = vectors[list(positions)].astype(np.float32) @ vectors[candidates].astype(np.float32).T
    return trend_route_order(ids[candidates], similarity, ages, set(history) | excluded)


def trend_feature_matrix(ids, vectors, history, route, current, previous, positions):
    counts = np.asarray([current[note] for note in route], dtype=np.float32)
    prior = np.asarray([previous.get(note, 0) for note in route], dtype=np.float32)
    trend = np.column_stack((np.log1p(counts), [positions[note] for note in route],
                             np.log1p(counts) - np.log1p(prior), prior > 0)).astype(np.float32)
    semantic = recommendation_features(ids, vectors, history, np.asarray(route))
    return np.column_stack((semantic, trend))


def protected_fusion_tail(baseline, route, weight, limit, protected):
    prefix = set(baseline[:protected])
    fused = reciprocal_rank_fusion(baseline, route, weight, limit + protected)
    return [(note, score) for note, score in fused if note not in prefix][:limit - protected]


def trend_promotion_candidate(baseline, shortlist, route):
    additions = set(shortlist[PROTECTED_HEAD:]).difference(baseline)
    return next(((rank, note) for rank, note in enumerate(route, 1) if note in additions), None)


def move_trend_candidate(rows, index, position):
    left = position - 1
    return rows[:left] + [rows[index]] + rows[left:index] + rows[index + 1:]
