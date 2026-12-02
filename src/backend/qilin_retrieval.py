"""Shared rank fusion for Qilin catalog replay and serving."""

from collections import defaultdict


def reciprocal_rank_fusion(lexical, dense, dense_weight, limit=100):
    if not dense or dense_weight == 0:
        return [(note, 1 / (60 + rank)) for rank, note in enumerate(lexical[:limit], 1)]
    if not lexical or dense_weight == 1:
        return [(note, 1 / (60 + rank)) for rank, note in enumerate(dense[:limit], 1)]
    scores = defaultdict(float)
    for route, weight in ((lexical, 1 - dense_weight), (dense, dense_weight)):
        for rank, note in enumerate(route, 1):
            scores[note] += weight / (60 + rank)
    return sorted(scores.items(), key=lambda row: (-row[1], row[0]))[:limit]


def rank_interests(neighbors, limit=100):
    scores = defaultdict(float)
    for interest_rank, notes in neighbors:
        decay = (interest_rank + 1) ** .5
        for rank, note in enumerate(notes, 1):
            scores[note] += 1 / (decay * (60 + rank))
    return sorted(scores.items(), key=lambda row: (-row[1], row[0]))[:limit]
