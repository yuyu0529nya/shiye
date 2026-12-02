"""Bounded text input and score fusion for the Qilin search cross-encoder."""

from __future__ import annotations

import json
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import numpy as np

from backend.qilin_rank_features import standardize


def cross_encoder_text(title, body):
    return f"{title[:64]}\n{body[:152]}".strip() or " "


def cross_encoder_scores(endpoint, query, documents, timeout=8.0, *, query_chars=96):
    url = urlparse(endpoint)
    if url.scheme != "http" or url.hostname not in ("127.0.0.1", "::1", "localhost") or url.username:
        raise ValueError("The Qilin cross-encoder must use a local HTTP endpoint")
    payload = json.dumps({"query": query[:query_chars], "documents": documents}, ensure_ascii=False).encode()
    request = Request(endpoint, data=payload, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        rows = json.load(response)["results"]
    rows.sort(key=lambda row: row["index"])
    if [row["index"] for row in rows] != list(range(len(documents))):
        raise ValueError("Cross-encoder scores do not match the candidate list")
    scores = np.asarray([row["relevance_score"] for row in rows], dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("Cross-encoder returned non-finite scores")
    return scores


def cross_encoder_blend(scores, weight):
    rank_prior = -np.log1p(np.arange(1, len(scores) + 1))
    return (1 - weight) * standardize(rank_prior) + weight * standardize(np.asarray(scores))


def cross_encoder_order(scores, weight):
    return np.argsort(-cross_encoder_blend(scores, weight), kind="stable")
