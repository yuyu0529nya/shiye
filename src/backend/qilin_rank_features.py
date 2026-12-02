"""Feature extraction shared by Qilin training and online candidate ranking."""

from __future__ import annotations

import bisect
import math
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from rank_bm25 import BM25Okapi


WORD = re.compile(r"[^\w]+", re.UNICODE)
TEXT_LIMIT = 1536
MAX_HISTORY = 20
SEARCH_PREFIX = "为这个句子生成表示以用于检索相关文章："
HISTORY_FEATURES = ("seen_before", "history_title_best", "history_title_top3")
FEATURE_NAMES = (
    "bm25", "bm25_z", "title_length", "body_length", "query_length",
    "query_in_title", "title_in_query", "query_in_body", "title_prefix",
    *(f"{field}_{n}gram_{overlap}" for field in ("title", "body") for n in (1, 2, 3)
      for overlap in ("query_coverage", "field_coverage", "cosine")),
)


class Request(NamedTuple):
    query: str
    candidates: list[int]
    positives: list[int]
    user: int | None = None
    start: float | None = None
    end: float | None = None


def normalize(text):
    return WORD.sub("", unicodedata.normalize("NFKC", text).casefold())


def grams(text):
    return set(text), *({text[i:i + n] for i in range(len(text) - n + 1)} for n in (2, 3))


def overlap(lhs, rhs):
    common = len(lhs & rhs)
    return (common / max(1, len(lhs)), common / max(1, len(rhs)),
            common / math.sqrt(max(1, len(lhs) * len(rhs))))


def standardize(scores):
    return (scores - scores.mean()) / max(1e-8, scores.std())


def prepare_ranking_document(title, body):
    raw = title + " " + body
    clean_title = normalize(title)
    clean_body = normalize(body[:TEXT_LIMIT])
    return (len(raw), Counter(raw)), clean_title, clean_body, grams(clean_title), grams(clean_body)


class CandidateBM25(BM25Okapi):
    def _initialize(self, corpus):
        """Supply document counts to rank-bm25 while keeping IDF local to this candidate pool."""
        document_frequency = Counter()
        for length, counts in corpus:
            self.doc_len.append(length)
            self.doc_freqs.append(counts)
            document_frequency.update(counts.keys())
        self.corpus_size = len(self.doc_len)
        self.avgdl = sum(self.doc_len) / self.corpus_size
        return document_frequency


class TextFeatures:
    def __init__(self, documents, cache_size=70000, prepare=prepare_ranking_document):
        self.documents = documents
        self.prepare = prepare
        self.document = lru_cache(maxsize=cache_size)(self._document)
        self.history_grams = lru_cache(maxsize=min(15000, cache_size))(self._history_grams)

    def _document(self, note):
        title, body = self.documents.get(note, ("", ""))
        return self.prepare(title, body)

    def _history_grams(self, note):
        title, _ = self.documents.get(note, ("", ""))
        value = normalize(title)
        return {value[i:i + 2] for i in range(len(value) - 1)}

    def score(self, request, earlier_clicks=None):
        docs = [self.document(note) for note in request.candidates]
        bm25 = CandidateBM25([doc[0] for doc in docs]).get_scores(request.query)
        bm25_z = standardize(bm25)
        query = normalize(request.query)
        qgrams = grams(query)
        profile = []
        if earlier_clicks is not None:
            click_log = earlier_clicks.get(request.user, [])
            stop = bisect.bisect_left(click_log, (request.start, -1))
            profile = [note for _, note in click_log[max(0, stop - MAX_HISTORY):stop]]
        rows = []
        for note, (_, title, body, title_grams, body_grams), raw, z in zip(
            request.candidates, docs, bm25, bm25_z
        ):
            feat = [
                raw, z, math.log1p(len(title)), math.log1p(len(body)), math.log1p(len(query)),
                bool(query and query in title), bool(title and title in query),
                bool(query and query in body), bool(query and title.startswith(query)),
            ]
            for field in (title_grams, body_grams):
                for qterms, terms in zip(qgrams, field):
                    feat.extend(overlap(qterms, terms))
            if earlier_clicks is not None:
                comparisons = sorted((overlap(title_grams[1], self.history_grams(n))[2] for n in profile),
                                     reverse=True)
                top = comparisons[:3]
                feat.extend((float(note in profile), top[0] if top else 0, sum(top) / max(1, len(top))))
            rows.append(feat)
        return rows, bm25


prepare_serving_document = lru_cache(maxsize=4096)(prepare_ranking_document)


def score_serving_text(documents, notes, query):
    features, baseline = TextFeatures(documents, cache_size=0, prepare=prepare_serving_document).score(
        Request(query, notes, []),
    )
    return np.asarray(features, dtype=np.float32), baseline
