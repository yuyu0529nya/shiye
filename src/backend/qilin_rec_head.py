"""First-page recommendation calibration shared by the replay and feed service."""

import numpy as np


PRIOR = np.asarray([.5, 0., 0., 0., 0.])
FEATURES = ("original_rank", "hourly_click_users", "latest_similarity", "best_similarity", "weighted_similarity")


def head_features(ids, vectors, notes, profile, counts):
    p = np.searchsorted(ids, profile[:8])
    p = p[(p < len(ids)) & (ids[p.clip(max=len(ids) - 1)] == profile[:8])]
    positions = np.searchsorted(ids, notes)
    if not len(p) or (positions >= len(ids)).any() or not np.array_equal(ids[positions], notes):
        raise ValueError("Expected a usable warm history and catalog ranking")
    affinities = vectors[positions].astype(np.float32) @ vectors[p].astype(np.float32).T
    recency = np.arange(1, len(p) + 1) ** -.5
    recency /= recency.sum()
    x = np.column_stack((-np.log(np.arange(1, len(notes) + 1)), np.log1p([counts.get(n, 0) for n in notes]),
                         affinities[:, 0], affinities.max(axis=1), affinities @ recency))
    return x, affinities, recency


def cover_order(score, affinities, recency):
    # A history interest contributes less after a selected note has already covered it.
    span = affinities.max(axis=0) - affinities.min(axis=0)
    coverage = np.divide(affinities - affinities.min(axis=0), span, out=np.zeros_like(affinities), where=span > .0001)
    remaining = recency.copy()
    base = score.copy()
    order = []
    for _ in range(len(score)):
        best = int(np.argmax(base + .5 * (coverage @ remaining)))
        order.append(best)
        base[best] = -np.inf
        remaining *= 1. - coverage[best]
    return order


def head_order(name, x, affinity, recency, weights):
    if name == "released":
        return range(len(x))
    base = x @ PRIOR
    learned = x @ weights
    if name == "interest_coverage":
        return cover_order(base, affinity, recency)
    if name == "calibrated_coverage":
        return cover_order(learned, affinity, recency)
    if name == "calibrated_half":
        learned = .5 * (base + learned)
    elif name != "calibrated":
        raise ValueError("Unknown recommendation head policy")
    return np.argsort(-learned, kind="stable")
