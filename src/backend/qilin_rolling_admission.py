"""Apply the evaluated recommendation admission policy to scored candidates."""

import numpy as np


def rank_rolling_candidates(
    incumbent, candidates, incumbent_reciprocal_rank, model_scores, *,
    protected=10, model_weight=0.60, offer_limit=20,
):
    """Reorder the unprotected positions within the incumbent's candidate budget.

    Candidate IDs are unique and ascending. Incumbent reciprocal ranks are
    1/(60 + rank) and are zero for new candidates. The model scores index the
    same candidate IDs. Tied scores follow candidate ID order.
    """
    baseline = np.asarray(incumbent)
    pool = np.asarray(candidates)
    base_rank = np.asarray(incumbent_reciprocal_rank, dtype=np.float32)
    scores = np.asarray(model_scores)
    if (protected < 0 or offer_limit < 0 or not 0 <= model_weight <= 1
            or baseline.ndim != 1 or pool.ndim != 1
            or base_rank.shape != pool.shape or scores.shape != pool.shape):
        raise ValueError("Invalid rolling admission inputs or budget")
    if not pool.size:
        return baseline.copy()
    if (np.any(pool[1:] <= pool[:-1]) or np.unique(baseline).size != baseline.size
            or not np.all(np.isfinite(base_rank)) or not np.all(np.isfinite(scores))):
        raise ValueError("Rolling admission requires unique IDs and finite scores")
    offsets = np.searchsorted(pool, baseline)
    if np.any(offsets == pool.size) or not np.array_equal(pool[offsets], baseline):
        raise ValueError("The candidate pool must contain the incumbent")
    if protected >= baseline.size:
        return baseline.copy()

    model_order = np.argsort(-scores, kind="stable")
    model_rank = np.empty(pool.size, dtype=np.float32)
    model_rank[model_order] = 1.0 / (60.0 + np.arange(1, pool.size + 1, dtype=np.float32))
    combined = (1.0 - model_weight) * base_rank + model_weight * model_rank
    proposals = np.argsort(-combined, kind="stable")
    existing = np.zeros(pool.size, dtype=bool)
    existing[offsets] = True
    eligible = np.sort(np.r_[offsets[protected:], proposals[~existing[proposals]][:offer_limit]])
    tail_size = baseline.size - protected
    tail = eligible[np.argsort(-combined[eligible], kind="stable")[:tail_size]]
    return np.r_[baseline[:protected], pool[tail]]
