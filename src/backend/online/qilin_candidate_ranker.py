"""Apply the evaluated Qilin candidate ranker to a bounded live candidate list."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import sqlite3
from _thread import LockType
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field, replace
from functools import lru_cache
from io import BytesIO
from multiprocessing import get_context
from pathlib import Path
from threading import Lock
from urllib.parse import urlparse
from urllib.request import Request as HttpRequest, urlopen

import lightgbm
import numpy as np
from tokenizers import Tokenizer

from backend.qilin_cross_encoder import cross_encoder_blend, cross_encoder_scores, cross_encoder_text
from backend.qilin_rec_head import FEATURES as HEAD_FEATURES, head_features, head_order
from backend.qilin_older_interest import older_interest_route
from backend.qilin_rank_features import FEATURE_NAMES, SEARCH_PREFIX, score_serving_text, standardize
from backend.qilin_rec_features import (
    ENGAGEMENT_FEATURES, INTERESTS, REC_FEATURES, WIDE_INTEREST_DEPTH, blend_engagement_scores,
    blend_recommendation_scores, recommendation_features,
)
from backend.qilin_retrieval import rank_interests, reciprocal_rank_fusion
from backend.qilin_search_admission import (
    ADMISSION_LIMIT, ADMISSION_ROUTE_DEPTH, ADMISSION_TAIL, CONTEXT_HEAD, admission_group, admit,
    apply_to_result_list, combined_admission_group, competitive_candidates, novel_candidates, remote_cover_neighbors,
    remote_neighbors, title_context,
)
from backend.qilin_search_feedback import DEPTH as SEARCH_FEEDBACK_DEPTH, SearchQueryFeedback
from backend.qilin_search_topics import SearchTopicIndex, rank_topic_notes
from backend.qilin_sequence_recommendation import sequence_candidates, sequence_endpoint
from backend.qilin_topic_recommendation import (
    EXTRA_DEPTH, FEATURES as TOPIC_FEATURES, PROTECTED_PREFIX as TOPIC_PREFIX, TopicIndex,
    accepted_swaps, features as topic_features, scored_swaps, topic_route,
)
from backend.qilin_trend_features import (
    PREVIOUS_BUCKETS, PROMOTION_PROTECTED_HEAD, PROTECTED_HEAD, ROUTE_DEPTH, TREND_FEATURES, move_trend_candidate,
    online_trend_route, protected_fusion_tail, trend_feature_matrix, trend_promotion_candidate,
)
from backend.qilin_trends import BUCKET_SECONDS, cold_fallback_order, recommendation_trend_snapshot
from backend.qilin_rec_tail import apply_tail_swaps, request_tail_features, select_swaps, tail_model, tail_scores


FULL_SEARCH_FEATURES = (*FEATURE_NAMES, "dense_cosine", "retrieval_rrf", "retrieval_rank")
SEARCH_SOURCE_FEATURES = ("bm25_source_rank", "bm25_source_score", "title_source_rank", "title_source_score")
LOGGER = logging.getLogger(__name__)


def cache_model_calls(calculate, capacity):
    """Share the first successful result for identical concurrent model inputs."""
    cached = lru_cache(maxsize=capacity)(calculate)
    locks = tuple(Lock() for _ in range(32))

    def lookup(*key):
        with locks[hash(key) % len(locks)]:
            return cached(*key)

    return lookup


@dataclass(frozen=True)
class SceneModel:
    model: lightgbm.Booster
    text_weight: float
    dense_weight: float


@dataclass(frozen=True)
class EngagementModel:
    model: lightgbm.Booster
    features: np.ndarray
    weight: float


@dataclass(frozen=True)
class TrendModel:
    model: lightgbm.Booster
    weight: float
    promotion: tuple[int, int] | None = None


@dataclass(frozen=True)
class TopicModel:
    index: TopicIndex
    model: lightgbm.Booster
    budget: int
    margin: float
    protected_prefix: int = TOPIC_PREFIX
    predict_lock: LockType = field(default_factory=Lock, repr=False, compare=False)


@dataclass(frozen=True)
class SequenceRecommendation:
    endpoint: str
    manifest_sha256: str
    notes: int
    settings: TopicModel

    @property
    def health(self):
        return {"notes": self.notes, "manifest_sha256": self.manifest_sha256,
                "budget": self.settings.budget, "margin": self.settings.margin}


@dataclass(frozen=True)
class SearchCrossEncoder:
    endpoint: str
    depth: int
    weight: float
    fallback_endpoint: str | None = None

    def scores(self, query, texts):
        try:
            return cross_encoder_scores(self.endpoint, query, texts, timeout=1.0 if self.fallback_endpoint else 2.0)
        except (OSError, KeyError, TypeError, ValueError) as error:
            if self.fallback_endpoint is None:
                raise
            LOGGER.warning("Search cross-encoder used its configured fallback: %s", error)
        return cross_encoder_scores(self.fallback_endpoint, query, texts, timeout=1.0)


@dataclass(frozen=True)
class SearchAdmission:
    index: object
    endpoint: str
    margin: float
    index_sha256: str
    ids: np.ndarray
    retrieval_endpoint: str | None = None
    topic: SearchTopicIndex | None = None


@dataclass(frozen=True)
class SearchContextAdmission:
    weight: float
    margin: float
    evaluation_sha256: str
    joint_scoring: bool = False


@dataclass(frozen=True)
class SearchCoverFusion:
    endpoint: str
    manifest_sha256: str
    notes: int
    weight: float


def document_rows(db, notes):
    placeholders = ",".join("?" for _ in notes)
    return {note: (title, body) for note, title, body in db.execute(
        f"SELECT note_idx, title, body FROM notes WHERE note_idx IN ({placeholders})", notes
    )}


def history_query(db, notes):
    if not notes:
        return ""
    rows = document_rows(db, notes)
    return " ".join(rows[note][0] for note in notes if note in rows and rows[note][0])


def blend_search_scores(retrieval_order, learned, weight):
    if weight == 0:
        return retrieval_order
    return (1 - weight) * standardize(retrieval_order) + weight * standardize(learned)


@dataclass(frozen=True)
class SearchQueryProjection:
    method: str
    strength: float
    matrix: np.ndarray

    def transform(self, query):
        adjusted = query + self.strength * (query @ self.matrix)
        length = np.linalg.norm(adjusted)
        return adjusted / length if np.isfinite(length) and length > 0 else query


class QilinCandidateRanker:
    def __init__(self, path: Path):
        config = json.loads(path.read_text())
        self.top_n = int(config.get("top_n", 100))
        if not 1 <= self.top_n <= 500:
            raise ValueError("Ranking candidate limit must be between 1 and 500")
        self.models = {}
        self.predict_lock = Lock()
        self.text_feature_workers = config.get("text_feature_workers", 0)
        if type(self.text_feature_workers) is not int or self.text_feature_workers < 0:
            raise ValueError("Text feature workers must be a nonnegative integer")
        self.text_feature_pool = None
        if self.text_feature_workers:
            self.text_feature_pool = ProcessPoolExecutor(max_workers=self.text_feature_workers,
                                                         mp_context=get_context("spawn"))
        for name, info in config["scenes"].items():
            if name not in ("search", "rec"):
                raise ValueError(f"Unknown ranking scene {name}")
            model = lightgbm.Booster(model_file=str(path.parent / info["model"]))
            text = float(info["text_weight"])
            dense = float(info["dense_weight"])
            if model.feature_name() != list(FEATURE_NAMES) or not (0 <= text <= 1 and 0 <= dense <= 1):
                raise ValueError(f"Ranking model or weights do not match the evaluated features for {name}")
            self.models[name] = SceneModel(model, text, dense)
        if not self.models:
            raise ValueError("No configured ranking scenes")
        self.search_index = None
        self.search_query_projection = None
        self.search_candidate_budget = 100
        self.full_search_model = None
        self.full_search_source_model = None
        self.search_cross_encoder = None
        self.search_admission = None
        self.search_context_admission = None
        self.search_cover_fusion = None
        self.search_query_feedback = None
        self.search_cache_size = 0
        self.search_embedding_cache = None
        self.search_admission_score_cache = None
        self.full_recommendation = config.get("full_recommendation", False)
        self.history_route_cache_size = config.get("recommendation_candidate_cache_size", 0)
        if type(self.history_route_cache_size) is not int or not 0 <= self.history_route_cache_size <= 512:
            raise ValueError("Recommendation history-route cache size must be an integer between 0 and 512")
        self.history_route = (cache_model_calls(self.rank_history_route, self.history_route_cache_size)
                              if self.history_route_cache_size else self.rank_history_route)
        self.recommendation_cold_fallback = config.get("recommendation_cold_fallback", False)
        if (type(self.recommendation_cold_fallback) is not bool
                or self.recommendation_cold_fallback and not self.full_recommendation):
            raise ValueError("Cold recommendation fallback requires full recommendation")
        self.wide_recommendation_model = None
        self.recommendation_engagement = None
        self.recommendation_trend = None
        self.recommendation_topic = None
        self.recommendation_older_interest = None
        self.older_interest_retrieval = None
        self.recommendation_sequence = None
        self.sequence_retrieval = None
        self.recommendation_retrieval_threads = 1
        self.recommendation_search_params = None
        self.interest_count = 4
        self.interest_histories = {}
        if self.full_recommendation and (not config.get("full_search") or "rec" not in self.models):
            raise ValueError("Full recommendation requires the catalog ANN index and rec ranking configuration")
        if config.get("recommendation_history"):
            if not self.full_recommendation:
                raise ValueError("Recommendation history requires full recommendation")
            self.load_interest_histories(path.parent / config["recommendation_history"])
        if any(scene.dense_weight for scene in self.models.values()) or config.get("full_search"):
            self.load_dense(config, path.parent)
        if config.get("full_search"):
            self.load_search_index(config["full_search"], path.parent, path.parent / config["corpus"])
        if config.get("wide_recommendation"):
            self.load_wide_recommendation(config["wide_recommendation"], path.parent)
        if "recommendation_trend" in config:
            self.load_recommendation_trend(config["recommendation_trend"], path.parent)
        if "recommendation_topic" in config:
            self.load_recommendation_topic(config["recommendation_topic"], path.parent)
        if "recommendation_older_interest" in config:
            self.load_recommendation_older_interest(config["recommendation_older_interest"], path.parent)
        if "recommendation_sequence" in config:
            self.load_recommendation_sequence(config["recommendation_sequence"], path.parent)
        self.recommendation_head = None
        if "recommendation_head" in config:
            info = config["recommendation_head"]
            raw = (path.parent / info["validation"]).read_bytes()
            report = json.loads(raw)
            weights = np.asarray(report["fit"]["weights"], dtype=np.float64)
            if (not self.recommendation_sequence or info["catalog_sha256"] != self.catalog_sha256
                    or hashlib.sha256(raw).hexdigest() != info["validation_sha256"] or report["depth"] != 10
                    or report["split"] != "validation" or report["fit"]["features"] != list(HEAD_FEATURES)
                    or report["selected"] not in ("calibrated", "calibrated_half", "calibrated_coverage", "interest_coverage")
                    or weights.shape != (len(HEAD_FEATURES),) or not np.isfinite(weights).all()):
                raise ValueError("First-page recommendation configuration differs from its validated model")
            self.recommendation_head = report["selected"], weights
        self.request_context_endpoint = None
        if "recommendation_request_context" in config:
            info = config["recommendation_request_context"]
            raw = (path.parent / info["validation"]).read_bytes()
            report = json.loads(raw)
            if (not self.recommendation_sequence or not self.recommendation_cold_fallback
                    or hashlib.sha256(raw).hexdigest() != info["validation_sha256"] or report["split"] != "validation"
                    or report["selected"] != "own_60" or self.catalog_sha256 != info["catalog_sha256"]):
                raise ValueError("Request-context recall requires its validated model and cold fallback")
            sequence_endpoint(info["endpoint"])
            self.request_context_endpoint = info["endpoint"]
        self.recommendation_tail = None
        if "recommendation_tail" in config:
            info = config["recommendation_tail"]
            if (not self.recommendation_sequence or self.catalog_sha256 != info["catalog_sha256"]
                    or self.recommendation_sequence.manifest_sha256 != info["sequence_sha256"]):
                raise ValueError("The tail competition needs its frozen catalog and sequence encoder")
            self.recommendation_tail = tail_model(info, path.parent)
            self.tail_feature_cache = cache_model_calls(self.validated_tail_features, 512)

    def validated_tail_features(self, history, incumbents, excluded):
        new, similarities = request_tail_features(self.recommendation_tail[0], self.recommendation_sequence.manifest_sha256,
                                                   history, incumbents, excluded)
        pos = np.searchsorted(self.ids, new)
        if (pos >= len(self.ids)).any() or not np.array_equal(self.ids[pos], new):
            raise ValueError("Tail service returned an unavailable note")
        return new, similarities

    def apply_recommendation_tail(self, db, candidates, profile, excluded, reference_ms):
        if len(candidates) < 100 or not self.recommendation_tail:
            return candidates, {}
        offsets = np.searchsorted(self.ids, profile)
        history = [n for n,p in zip(profile, offsets, strict=True) if p < len(self.ids) and self.ids[p] == n]
        if not history:
            return candidates, {}
        incumbents = [n for n,_,_ in candidates[:100]]
        _, weights, budget, margin = self.recommendation_tail
        new, similarities = self.tail_feature_cache(tuple(history), tuple(incumbents), tuple(sorted(excluded)))
        _, counts = recommendation_trend_snapshot(db, reference_ms)
        scores = tail_scores(incumbents, new, similarities, counts, weights)
        return apply_tail_swaps(candidates, new, scores, select_swaps(scores, budget, margin))

    def apply_request_context(self, candidates, profile, context, excluded):
        if not self.request_context_endpoint or not context or len(candidates) < 100:
            return candidates, False
        if any(p < len(self.ids) and self.ids[p] == n for p, n in zip(np.searchsorted(self.ids, profile), profile, strict=True)):
            return candidates, False
        offsets = np.searchsorted(self.ids, context)
        usable = [n for p, n in zip(offsets, context, strict=True) if p < len(self.ids) and self.ids[p] == n]
        if not usable:
            return candidates, False
        blocked = sorted(set(profile) | excluded | set(usable) | {n for n, _, _ in candidates[:100]})
        new = sequence_candidates(self.request_context_endpoint, self.recommendation_sequence.manifest_sha256,
                                  usable, blocked, self.ids, limit=60)
        if len(new) != 60:
            raise ValueError("Context retrieval did not return the evaluated 60 eligible notes")
        recent = [(n, 1. / rank, "来自本次提供的阅读历史") for rank, n in enumerate(new, 1)]
        used = set(new)
        # Displaced entries remain available after rank 100; deduplicate against deeper pages.
        return (candidates[:40] + recent + [row for row in candidates[40:] if row[0] not in used])[:len(candidates)], True

    def apply_recommendation_head(self, db, candidates, history, reference_ms):
        if not self.recommendation_head or len(candidates) < 2:
            return candidates
        head = candidates[:10]
        mode, weights = self.recommendation_head
        _, counts = recommendation_trend_snapshot(db, reference_ms)
        x, affinity, recency = head_features(self.ids, self.vectors, [row[0] for row in head], history, counts)
        indices = head_order(mode, x, affinity, recency, weights)
        return [head[i] for i in indices] + candidates[len(head):]

    def load_wide_recommendation(self, info, root):
        import faiss

        if (not self.full_recommendation or self.interest_count != INTERESTS
                or self.top_n != 100):
            raise ValueError("Wide ranking requires eight interests and 100 result slots")
        model = lightgbm.Booster(model_file=str(root / info["model"]))
        weight = float(info["model_weight"])
        threads = info.get("prediction_threads", 1)
        retrieval_threads = info.get("retrieval_threads", 1)
        nprobe = info.get("nprobe", self.search_index.nprobe)
        if model.feature_name() != list(REC_FEATURES) or not 0 < weight <= 1:
            raise ValueError("Wide recommendation model or weight differs from the evaluated configuration")
        if type(threads) is not int or threads < 1:
            raise ValueError("Wide recommendation prediction threads must be a positive integer")
        if type(retrieval_threads) is not int or retrieval_threads < 1:
            raise ValueError("Wide recommendation retrieval threads must be a positive integer")
        if type(nprobe) is not int or not 1 <= nprobe <= self.search_index.nlist:
            raise ValueError("Wide recommendation nprobe must fit the catalog index")
        self.wide_recommendation_model = model
        self.wide_recommendation_weight = weight
        self.wide_recommendation_threads = threads
        self.recommendation_retrieval_threads = retrieval_threads
        self.recommendation_search_params = faiss.SearchParametersIVF(nprobe=nprobe)
        if "engagement" in info:
            self.load_recommendation_engagement(info["engagement"], root)

    def load_recommendation_engagement(self, info, root):
        model = lightgbm.Booster(model_file=str(root / info["model"]))
        features = np.load(root / info["features"], mmap_mode="r", allow_pickle=False)
        weight = float(info["weight"])
        if (info["corpus_sha256"] != self.catalog_sha256 or not 0 < weight <= 1
                or model.feature_name() != list(REC_FEATURES + ENGAGEMENT_FEATURES)
                or features.shape != (len(self.ids), len(ENGAGEMENT_FEATURES))
                or features.dtype != np.float32 or not np.isfinite(features).all()):
            raise ValueError("Recommendation engagement artifacts do not match the configured catalog and model")
        self.recommendation_engagement = EngagementModel(model, features, weight)

    def load_recommendation_trend(self, info, root):
        if self.recommendation_engagement is None or info["corpus_sha256"] != self.catalog_sha256:
            raise ValueError("Trend ranking requires the evaluated wide recommendation pipeline")
        path = root / info["model"]
        model_bytes = path.read_bytes()
        if hashlib.sha256(model_bytes).hexdigest() != info["model_sha256"]:
            raise ValueError("Trend ranker fingerprint differs from its configuration")
        model = lightgbm.Booster(model_str=model_bytes.decode("utf-8"))
        weight = float(info["weight"])
        if model.feature_name() != list(REC_FEATURES + TREND_FEATURES) or not 0 < weight <= 1:
            raise ValueError("Trend ranking model features or fusion weight are invalid")
        promotion = None
        if "promotion" in info:
            position, max_rank = info["promotion"]["position"], info["promotion"]["max_route_rank"]
            if (type(position) is not int or not PROMOTION_PROTECTED_HEAD < position <= PROTECTED_HEAD
                    or type(max_rank) is not int or not 1 <= max_rank <= ROUTE_DEPTH):
                raise ValueError("Invalid trend promotion position or route rank")
            promotion = position, max_rank
        self.recommendation_trend = TrendModel(model, weight, promotion)

    def load_recommendation_topic(self, info, root):
        budget, margin = info["budget"], float(info["margin"])
        if (self.recommendation_trend is None or info["corpus_sha256"] != self.catalog_sha256
                or type(budget) is not int or not 1 <= budget <= 5 or not np.isfinite(margin) or margin < 1
                or type(info["topics"]) is not int or info["topics"] < 1):
            raise ValueError("Topic admission requires the evaluated recommendation pipeline and topic budget")
        model = self.load_recommendation_admission_model(info, root)
        path = root / info["index"]
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024**2), b""):
                digest.update(block)
        if digest.hexdigest() != info["index_sha256"]:
            raise ValueError("Topic admission index fingerprint differs from its configuration")
        index = TopicIndex.load(path, len(self.ids), info["topics"])
        self.recommendation_topic = TopicModel(index, model, budget, margin)

    def load_recommendation_older_interest(self, info, root):
        budget, margin = info["budget"], float(info["margin"])
        if (self.recommendation_topic is None or info["corpus_sha256"] != self.catalog_sha256
                or type(budget) is not int or not 1 <= budget <= 5 or not np.isfinite(margin) or margin < 1):
            raise ValueError("Earlier-interest admission requires the evaluated topic pipeline and a bounded budget")
        model = self.load_recommendation_admission_model(info, root)
        self.recommendation_older_interest = TopicModel(self.recommendation_topic.index, model, budget, margin)
        self.older_interest_retrieval = cache_model_calls(self.fetch_older_interest_route, 512)

    def load_recommendation_sequence(self, info, root):
        sequence_endpoint(info["endpoint"])
        raw = (root / info["manifest"]).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        manifest = json.loads(raw)
        if (self.recommendation_older_interest is None or digest != info["manifest_sha256"]
                or manifest["schema_version"] != 1 or manifest["notes"] != len(self.ids)
                or manifest["catalog"]["sha256"] != self.catalog_sha256 or manifest["score_depth"] != EXTRA_DEPTH
                or (manifest["budget"], manifest["margin"]) != (1, 1.5)):
            raise ValueError("Sequence recommendation requires the evaluated earlier-interest ranking and catalog")
        settings = replace(self.recommendation_older_interest, budget=manifest["budget"], margin=manifest["margin"])
        self.recommendation_sequence = SequenceRecommendation(info["endpoint"], digest, len(self.ids), settings)
        self.sequence_retrieval = cache_model_calls(self.fetch_sequence_route, 512)

    @staticmethod
    def load_recommendation_admission_model(info, root):
        model_bytes = (root / info["model"]).read_bytes()
        if hashlib.sha256(model_bytes).hexdigest() != info["model_sha256"]:
            raise ValueError("Recommendation admission model fingerprint differs from its configuration")
        model = lightgbm.Booster(model_str=model_bytes.decode("utf-8"))
        if model.feature_name() != list(TOPIC_FEATURES):
            raise ValueError("Recommendation admission model features do not match the evaluated scorer")
        return model

    def load_interest_histories(self, path):
        saved = json.loads(path.read_text())
        count = saved["interest_count"]
        if type(count) is not int or not 1 <= count <= 20:
            raise ValueError("The interest count must be between one and twenty")
        histories = {}
        for user, history in saved["profiles"].items():
            if (not isinstance(history, list) or not 1 <= len(history) <= 20
                    or any(type(note) is not int or note < 0 for note in history)
                    or len(set(history)) != len(history)):
                raise ValueError("Expected up to twenty unique note IDs per interest history")
            histories[int(user)] = history
        self.interest_count = count
        self.interest_histories = histories

    def load_dense(self, config, root):
        self.endpoint = config["embedding_url"]
        url = urlparse(self.endpoint)
        if url.scheme != "http" or url.hostname not in ("127.0.0.1", "::1", "localhost") or url.username:
            raise ValueError("The query embedding service must be local")
        with np.load(root / config["corpus"], allow_pickle=False) as source:
            self.ids = source["ids"]
            self.vectors = source["vectors"]
        if (
            self.ids.ndim != 1
            or np.any(self.ids[1:] <= self.ids[:-1])
            or self.vectors.shape != (len(self.ids), 512)
        ):
            raise ValueError("Invalid corpus embedding catalog")
        self.tokenizers = {}
        for name, length in (("search", 64), ("rec", 256)):
            tokenizer = Tokenizer.from_file(str(root / config["tokenizer"]))
            tokenizer.no_padding()
            tokenizer.enable_truncation(max_length=length)
            self.tokenizers[name] = tokenizer

    def load_search_index(self, config, root, corpus_file):
        import faiss

        source = root / config["index"]
        digest = hashlib.sha256()
        with corpus_file.open("rb") as stream:
            for block in iter(lambda: stream.read(4 * 1024**2), b""):
                digest.update(block)
        self.catalog_sha256 = digest.hexdigest()
        if source.name != f"ivf-flat-{self.catalog_sha256}.faiss":
            raise ValueError("The catalog fingerprint does not match the ANN index")
        index = faiss.read_index(str(source))
        weight = float(config["dense_weight"])
        nprobe = int(config["nprobe"])
        query_nprobe = int(config.get("query_nprobe", nprobe))
        self.search_candidate_budget = config.get("candidate_budget", 100)
        if type(self.search_candidate_budget) is not int or not 100 <= self.search_candidate_budget <= 300:
            raise ValueError("Search candidate budget must be between 100 and 300")
        self.search_cache_size = config.get("inference_cache_size", 0)
        if type(self.search_cache_size) is not int or self.search_cache_size < 0:
            raise ValueError("Search inference cache size must be a nonnegative integer")
        if self.search_cache_size:
            self.search_embedding_cache = cache_model_calls(self.request_embedding, self.search_cache_size)
        self.title_backfill_limit = int(config.get("title_backfill", 0))
        if not 0 <= self.title_backfill_limit <= 100:
            raise ValueError("Title backfill must fit the 100-candidate search budget")
        self.title_postings = None
        if config.get("title_postings"):
            from backend.qilin_title_postings import TitlePostings

            self.title_postings = TitlePostings(root / config["title_postings"], len(self.ids))
        if (index.ntotal != len(self.ids) or index.d != 512 or index.metric_type != faiss.METRIC_INNER_PRODUCT
                or not 0 < weight <= 1 or not 1 <= nprobe <= index.nlist or not 1 <= query_nprobe <= index.nlist):
            raise ValueError("The full-search index and parameters do not match the evaluated catalog")
        self.search_index = index
        self.search_index.nprobe = nprobe
        self.search_params = faiss.SearchParametersIVF(nprobe=query_nprobe)
        self.search_dense_weight = weight
        if "query_projection" in config:
            info = config["query_projection"]
            strength, method = info["strength"], info["method"]
            if (type(strength) not in (int, float) or not 0 < strength <= 1
                    or method not in ("clicks", "hard_negatives") or info["catalog_sha256"] != self.catalog_sha256):
                raise ValueError("The query projection does not match the search catalog or validated policy")
            raw = (root / info["model"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != info["model_sha256"]:
                raise ValueError("Search query projection fingerprint differs from the configured artifact")
            with np.load(BytesIO(raw), allow_pickle=False) as data:
                matrix = data[method]
            if matrix.shape != (index.d, index.d) or matrix.dtype != np.float32 or not np.isfinite(matrix).all():
                raise ValueError("Search query projection is not a finite float32 matrix of the index dimension")
            matrix.flags.writeable = False
            self.search_query_projection = SearchQueryProjection(method, strength, matrix)
        if "rank_model" in config:
            model = lightgbm.Booster(model_file=str(root / config["rank_model"]))
            model_weight = float(config["model_weight"])
            if model.feature_name() != list(FULL_SEARCH_FEATURES) or not 0 <= model_weight <= 1:
                raise ValueError("The full-search model or weight does not match the evaluated features")
            self.full_search_model = model
            self.full_search_model_weight = model_weight
        if "source_refinement" in config:
            settings = config["source_refinement"]
            model = lightgbm.Booster(model_file=str(root / settings["model"]))
            weight = float(settings["weight"])
            if (self.full_search_model is None or not self.full_search_model_weight or not 0 < weight <= 1
                    or model.feature_name() != list(FULL_SEARCH_FEATURES + SEARCH_SOURCE_FEATURES)):
                raise ValueError("Search source refinement requires a compatible full search ranker")
            self.full_search_source_model = model
            self.full_search_source_weight = weight
        if "cross_encoder" in config:
            settings = config["cross_encoder"]
            endpoint, depth, weight = settings["endpoint"], settings["depth"], float(settings["weight"])
            fallback = settings.get("fallback_endpoint")
            if (self.full_search_model is None or fallback == endpoint
                    or type(depth) is not int or not 2 <= depth <= self.full_search_rerank_limit
                    or not 0 < weight <= 1):
                raise ValueError("Invalid full-search cross-encoder configuration")
            for address in (endpoint,) if fallback is None else (endpoint, fallback):
                url = urlparse(address)
                if url.scheme != "http" or url.hostname not in ("127.0.0.1", "::1", "localhost") or url.username:
                    raise ValueError("The search cross-encoder endpoints must use local HTTP")
            self.search_cross_encoder = SearchCrossEncoder(endpoint, depth, weight, fallback)
        if "admission" in config:
            self.load_search_admission(config["admission"], root)
        if "cover_fusion" in config:
            self.load_search_cover_fusion(config["cover_fusion"], root)
        if "context_admission" in config:
            model_sha256 = config.get("admission", {}).get("model_sha256")
            self.load_search_context_admission(config["context_admission"], root, model_sha256)
        if "query_feedback" in config:
            if self.search_cross_encoder is None or self.search_cross_encoder.depth != SEARCH_FEEDBACK_DEPTH:
                raise ValueError("Search query feedback requires the evaluated cross-encoder depth")
            self.search_query_feedback = SearchQueryFeedback.load(config["query_feedback"], root, len(self.ids))

    def load_search_context_admission(self, config, root, model_sha256):
        if (self.search_cover_fusion is None or self.search_cross_encoder.depth != CONTEXT_HEAD
                or self.search_candidate_budget != 300):
            raise ValueError("Title context requires the evaluated cover fusion and the 30-note search head")
        weight, margin = float(config["weight"]), float(config["margin"])
        joint_scoring = config.get("joint_scoring", False)
        if type(joint_scoring) is not bool:
            raise ValueError("Joint search admission scoring must be a boolean")
        raw = (root / config["validation"]).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        report = json.loads(raw)
        source = report["inputs"]
        scored = source["scored_admission"]
        validated_weights = {f"scored_title_expansion_{margin:g}": "title_expansion_030",
                             f"scored_stronger_context_{margin:g}": "title_expansion_045"}
        route = validated_weights.get(report["selected"])
        if (digest != config["validation_sha256"] or report["split"] != "validation"
                or route is None or weight != source["weights"].get(route)
                or source["catalog_sha256"] != self.catalog_sha256 or source["anchor_depth"] != CONTEXT_HEAD
                or source["ann_depth"] != self.search_candidate_budget or scored["tail"] != ADMISSION_TAIL
                or scored["nominees"] != ADMISSION_LIMIT or margin not in scored["margins"]
                or scored["model"]["sha256"] != model_sha256
                or not np.isfinite(margin) or margin < 0):
            raise ValueError("Title-context admission differs from the validated search policy")
        self.search_context_admission = SearchContextAdmission(weight, margin, digest, joint_scoring)

    def load_search_cover_fusion(self, config, root):
        endpoint = config["endpoint"]
        url = urlparse(endpoint)
        if (self.search_admission is None or self.search_query_projection is None or url.scheme != "http"
                or url.hostname != "127.0.0.1" or url.username or url.path != "/search" or url.query or url.fragment):
            raise ValueError("Cover fusion requires the projected text search and a loopback search endpoint")
        raw = (root / config["manifest"]).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        manifest = json.loads(raw)
        if (digest != config["manifest_sha256"] or manifest["catalog_sha256"] != self.catalog_sha256
                or type(manifest["notes"]) is not int or not 0 < manifest["notes"] <= len(self.ids)
                or manifest["notes"] != config["notes"] or manifest["weight"] != config["weight"] or manifest["weight"] != .25):
            raise ValueError("Cover fusion differs from the evaluated manifest")
        self.search_cover_fusion = SearchCoverFusion(endpoint, digest, manifest["notes"], manifest["weight"])

        def retrieve(query, encoded):
            vector = np.frombuffer(encoded, dtype="<f4")
            return remote_cover_neighbors(endpoint, query, vector, digest, manifest["notes"], self.ids)

        self.search_cover_neighbors = cache_model_calls(retrieve, self.search_cache_size) if self.search_cache_size else retrieve

    def load_search_admission(self, config, root):
        import faiss

        endpoint, count = config["endpoint"], config["notes"]
        margin = float(config["margin"])
        url = urlparse(endpoint)
        if (self.search_cross_encoder is None or self.top_n != 100 or config["catalog_sha256"] != self.catalog_sha256
                or type(count) is not int or not 0 < count <= len(self.ids) or not np.isfinite(margin) or margin < 0
                or url.scheme != "http" or url.hostname not in ("127.0.0.1", "::1", "localhost") or url.username):
            raise ValueError("Invalid search admission configuration")
        path = root / config["index"]
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024**2), b""):
                digest.update(block)
        if digest.hexdigest() != config["index_sha256"]:
            raise ValueError("Search admission index fingerprint differs from its configuration")
        index = faiss.read_index(str(path))
        if (not isinstance(index, faiss.IndexIDMap) or not isinstance(faiss.downcast_index(index.index), faiss.IndexFlatIP)
                or index.ntotal != count or index.d != self.vectors.shape[1]):
            raise ValueError("The search admission index must contain the evaluated exact text vectors")
        ids = faiss.vector_to_array(index.id_map)
        if np.any(ids[1:] <= ids[:-1]) or not np.isin(ids, self.ids, assume_unique=True).all():
            raise ValueError("Search admission note IDs differ from the serving catalog")
        retrieval_endpoint = config.get("retrieval_endpoint")
        if retrieval_endpoint is not None:
            retrieval_url = urlparse(retrieval_endpoint)
            if (retrieval_url.scheme != "http" or retrieval_url.hostname not in ("127.0.0.1", "::1", "localhost")
                    or retrieval_url.username or retrieval_url.path != "/search" or retrieval_url.query or retrieval_url.fragment):
                raise ValueError("Search admission retrieval must use a local search endpoint")
        topic = None
        if "topic" in config:
            info = config["topic"]
            path = root / info["index"]
            if (info["catalog_sha256"] != self.catalog_sha256 or type(info["topics"]) is not int or info["topics"] < 1
                    or margin != 1.0):
                raise ValueError("Search topic admission requires the evaluated catalog and admission margin")
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(8 * 1024**2), b""):
                    digest.update(block)
            if digest.hexdigest() != info["index_sha256"]:
                raise ValueError("Search topic index fingerprint differs from its configuration")
            topic = SearchTopicIndex(path, self.catalog_sha256, info["topics"])
        self.search_admission = SearchAdmission(index, endpoint, margin, config["index_sha256"], ids, retrieval_endpoint, topic)
        if self.search_cache_size:
            self.search_admission_score_cache = cache_model_calls(
                lambda query, texts: tuple(cross_encoder_scores(endpoint, query, texts, timeout=2.0)),
                self.search_cache_size,
            )

    def augment_search(self, candidates, query, exclude, query_vector=None, search_params=None,
                       candidate_budget=None):
        if self.search_index is None:
            return candidates, None, False
        import faiss

        faiss.omp_set_num_threads(1)
        vector = self.embedding(query, "search") if query_vector is None else query_vector
        limit = self.search_candidate_budget if candidate_budget is None else candidate_budget
        params = self.search_params if search_params is None else search_params
        projection = self.search_query_projection
        retrieval_vector = projection.transform(vector) if projection is not None else vector
        _, neighbors = self.search_index.search(retrieval_vector.reshape(1, 512), limit + len(exclude), params=params)
        dense = [int(self.ids[index]) for index in neighbors[0] if index >= 0 and self.ids[index] not in exclude][:limit]
        lexical = [note for note, _, _ in candidates[:100]]
        fused = reciprocal_rank_fusion(lexical, dense, self.search_dense_weight, limit)
        if not dense:
            return candidates, vector, False
        chosen = {note for note, _ in fused}
        head = [(note, float(score), "") for note, score in fused]
        return head + [row for row in candidates if row[0] not in chosen], vector, True

    def augment_recommendation(self, candidates, history, exclude):
        ranked, fused, _ = self.recommendation_candidates(candidates, history, exclude)
        return ranked, fused

    def recommendation_candidates(self, candidates, history, exclude, *, topic_pools=None):
        if not self.full_recommendation or not history:
            return candidates, False, None
        import faiss

        faiss.omp_set_num_threads(self.recommendation_retrieval_threads)
        fused, semantic = self.history_route(tuple(history), frozenset(exclude))
        if not fused:
            return candidates, False, None
        chosen = {note for note, _ in fused}
        head = [(note, score, "来自近期兴趣") for note, score in fused]
        tail = [row for row in candidates if row[0] not in chosen]
        recall_ranks = None
        if semantic is not None:
            recall_ranks = {note: rank for rank, note in enumerate(semantic, 1)}
            if topic_pools is not None:
                topic_pools["semantic"] = set(semantic)
            appended = (note for note, _, _ in tail if note not in recall_ranks)
            recall_ranks.update((note, rank) for rank, note in enumerate(appended, len(recall_ranks) + 1))
        return head + tail, True, recall_ranks

    def rank_history_route(self, history, exclude):
        """Rank the immutable catalog from a complete history and exclusion set."""
        offsets = np.searchsorted(self.ids, history)
        interests = [(rank, pos) for rank, pos in enumerate(offsets)
                     if pos < len(self.ids) and self.ids[pos] == history[rank]][:self.interest_count]
        if not interests:
            return (), None
        vectors = self.vectors[[pos for _, pos in interests]].astype(np.float32)
        limit = 100
        seen = set(history) | exclude
        depth = WIDE_INTEREST_DEPTH if self.wide_recommendation_model is not None else limit
        _, offsets = self.search_index.search(vectors, depth + len(seen), params=self.recommendation_search_params)
        neighbors = [
            (rank, [int(self.ids[pos]) for pos in row if pos >= 0 and self.ids[pos] not in seen][:depth])
            for (rank, _), row in zip(interests, offsets)
        ]
        fused = rank_interests(neighbors, depth * len(interests) if depth > limit else limit)
        if not fused:
            return (), None
        semantic = None
        if self.wide_recommendation_model is not None:
            notes = np.array([note for note, _ in fused], dtype=self.ids.dtype)
            engagement = self.recommendation_engagement
            matrix = recommendation_features(self.ids, self.vectors, history, notes,
                                             engagement.features if engagement else None)
            with self.predict_lock:
                learned = self.wide_recommendation_model.predict(
                    matrix[:, :len(REC_FEATURES)], num_threads=self.wide_recommendation_threads,
                )
                if engagement:
                    adjusted = engagement.model.predict(matrix, num_threads=self.wide_recommendation_threads)
            scores = blend_recommendation_scores(learned, self.wide_recommendation_weight)
            if engagement:
                scores = blend_engagement_scores(scores, adjusted, engagement.weight)
            if not np.isfinite(scores).all():
                raise ValueError("Wide recommendation ranking produced a non-finite score")
            selected = np.argsort(-scores, kind="stable")[:limit]
            semantic = tuple(notes.tolist())
            fused = [(int(notes[i]), float(scores[i])) for i in selected]
        return tuple(fused), semantic

    def apply_recommendation_cold_fallback(self, db, candidates, history, exclude, reference_ms):
        if not self.recommendation_cold_fallback or not candidates:
            return candidates, False
        offsets = np.searchsorted(self.ids, history)
        if any(pos < len(self.ids) and self.ids[pos] == note for note, pos in zip(history, offsets, strict=True)):
            return candidates, False
        _, votes = recommendation_trend_snapshot(db, reference_ms)
        if not votes:
            return candidates, False
        notes = list(votes)
        positions = np.searchsorted(self.ids, notes)
        recent = (note for note, pos in zip(notes, positions, strict=True)
                  if pos < len(self.ids) and self.ids[pos] == note)
        original = [note for note, _, _ in candidates]
        ordered = cold_fallback_order(original, recent, exclude.union(history))
        if ordered == original:
            return candidates, False
        by_note = {row[0]: row for row in candidates}
        return [by_note[note] if note in by_note else (note, float(votes[note]), "近一小时热门笔记")
                for note in ordered], True

    def apply_recommendation_trend(self, db, candidates, history, exclude, recall_ranks, reference_ms, *, topic_pools=None):
        trend = self.recommendation_trend
        if trend is None or recall_ranks is None or len(candidates) < self.top_n:
            return candidates, False

        # Both snapshots must read the same set of committed clicks.
        if not db.in_transaction:
            db.execute("BEGIN")
        cutoff, current = recommendation_trend_snapshot(db, reference_ms)
        route = online_trend_route(self.ids, self.vectors, history, current, exclude)
        if not route:
            if topic_pools is not None:
                topic_pools["trend"] = set()
            return candidates, False
        _, previous = recommendation_trend_snapshot(db, cutoff - PREVIOUS_BUCKETS * BUCKET_SECONDS * 1000)
        positions = {note: i for i, note in enumerate(current, 1)}
        matrix = trend_feature_matrix(self.ids, self.vectors, history, route, current, previous, positions)
        with self.predict_lock:
            scores = trend.model.predict(matrix, num_threads=self.wide_recommendation_threads)
        if not np.isfinite(scores).all():
            raise ValueError("Trend ranking produced a non-finite score")
        ordered = [route[i] for i in np.argsort(-scores, kind="stable")]
        if topic_pools is not None:
            topic_pools["trend"] = set(ordered)
        base = [row[0] for row in candidates[:self.top_n]]
        fused = protected_fusion_tail(base, ordered, trend.weight, self.top_n, PROTECTED_HEAD)
        if [note for note, _ in fused] == base[PROTECTED_HEAD:]:
            return candidates, False
        prior_reasons = {note: reason for note, _, reason in candidates[:self.top_n]}
        head = candidates[:PROTECTED_HEAD] + [
            (note, float(score), prior_reasons.get(note, "近期热门且符合兴趣")) for note, score in fused
        ]
        if trend.promotion is not None:
            position, max_rank = trend.promotion
            head_notes = [note for note, _, _ in head]
            addition = trend_promotion_candidate(base, head_notes, ordered)
            if addition is not None and addition[0] <= max_rank:
                head = move_trend_candidate(head, head_notes.index(addition[1], PROTECTED_HEAD), position)
        chosen = {note for note, _, _ in head}
        unseen = [note for note in route if note in chosen and note not in recall_ranks]
        if unseen:
            recall_ranks.update((note, rank) for rank, note in enumerate(unseen, max(recall_ranks.values()) + 1))
        return head + [row for row in candidates if row[0] not in chosen], True

    def apply_recommendation_topic(self, db, candidates, history, exclude, pools):
        settings = self.recommendation_topic
        return self.apply_recommendation_admission(
            db, candidates, history, exclude, pools, settings,
            lambda: topic_route(settings.index, self.ids, self.vectors, history)[1],
            "来自近期兴趣的话题",
        )

    def apply_recommendation_older_interest(self, db, candidates, history, exclude, pools):
        return self.apply_recommendation_admission(
            db, candidates, history, exclude, pools, self.recommendation_older_interest,
            lambda: self.older_interest_retrieval(tuple(history), tuple(sorted(exclude))),
            "来自较早的兴趣", pool_name="older" if self.recommendation_sequence is not None else None,
        )

    def fetch_sequence_route(self, history, excluded):
        stage = self.recommendation_sequence
        return sequence_candidates(stage.endpoint, stage.manifest_sha256, history, excluded, self.ids)

    def apply_recommendation_sequence(self, db, candidates, history, exclude, pools):
        stage = self.recommendation_sequence
        if stage is None or not history or "older" not in pools:
            return candidates, {}
        blocked = set(history) | set(exclude) | pools["older"] | pools["semantic"] | pools["trend"]
        blocked.update(note for note, _, _ in candidates[:self.top_n])
        return self.apply_recommendation_admission(
            db, candidates, history, exclude, pools, stage.settings,
            lambda: self.sequence_retrieval(tuple(history), tuple(sorted(blocked))),
            "来自你的多个兴趣",
        )

    def fetch_older_interest_route(self, history, exclude):
        return tuple(older_interest_route(self.search_index, self.ids, self.vectors, history, set(exclude),
                                          self.recommendation_search_params))

    def apply_recommendation_admission(self, db, candidates, history, exclude, pools, settings, find_route, reason,
                                       *, pool_name=None):
        if settings is None or not {"semantic", "trend"} <= pools.keys():
            return candidates, {}
        order = [note for note, _, _ in candidates[:self.top_n]]
        tail = order[settings.protected_prefix:]
        if not tail:
            return candidates, {}
        seen = set(order) | exclude | pools["semantic"] | pools["trend"]
        try:
            route = find_route()
            novel = [note for note in route if note not in seen]
            if pool_name is not None:
                pools[pool_name] = set(novel)
            novel = novel[:EXTRA_DEPTH]
            if not novel:
                return candidates, {}
            inputs = topic_features(settings.index, self.ids, self.vectors, history, tail + novel)
            with settings.predict_lock:
                raw = settings.model.predict(inputs, raw_score=True, num_threads=1)
            pairs = scored_swaps(tail, novel, raw, settings.protected_prefix)
            updated = order.copy()
            scores = {}
            for position, note, score in accepted_swaps(pairs, settings.budget, settings.margin):
                updated[position] = note
                scores[note] = float(score)
            if not scores:
                return candidates, {}
            if len(document_rows(db, list(scores))) != len(scores):
                raise ValueError("Some recommendation candidates are missing from the site catalog")
            ranked = apply_to_result_list(candidates, order, updated, scores)
            ranked = [(note, scores[note], reason) if note in scores else (note, score, existing_reason)
                      for note, score, existing_reason in ranked]
        except (OSError, RuntimeError, ValueError, sqlite3.Error) as error:
            LOGGER.warning("Recommendation admission used the previous ranking (%s): %s", reason, error)
            return candidates, {}
        ranks = {note: len(candidates) + rank for rank, note in enumerate(route, 1) if note in scores}
        return ranked, ranks

    def embedding(self, query, scene):
        tokens = tuple(self.tokenizers[scene].encode((SEARCH_PREFIX if scene == "search" else "") + query).ids)
        if scene == "search" and self.search_embedding_cache is not None:
            return self.search_embedding_cache(tokens)
        return self.request_embedding(tokens)

    def request_embedding(self, tokens):
        payload = json.dumps({"input": [tokens], "encoding_format": "base64"}).encode()
        request = HttpRequest(self.endpoint, data=payload, headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=2.0) as result:
            response = json.load(result)
        if response["usage"]["prompt_tokens"] != len(tokens):
            raise ValueError("Embedding service used different query tokens")
        value = response["data"][0]["embedding"]
        vector = (np.frombuffer(base64.b64decode(value), dtype="<f4") if isinstance(value, str)
                  else np.asarray(value, dtype=np.float32))
        if vector.shape != (512,) or not np.isfinite(vector).all() or abs(np.linalg.norm(vector) - 1) > 0.002:
            raise ValueError("Invalid query embedding")
        vector.setflags(write=False)
        return vector

    def text_features(self, db, notes, query):
        docs = document_rows(db, notes)
        if len(docs) != len(notes):
            raise ValueError("A candidate note is missing from the serving catalog")
        pool = self.text_feature_pool
        if pool is not None:
            try:
                return pool.submit(score_serving_text, docs, notes, query).result()
            except BrokenProcessPool:
                LOGGER.warning("Text feature worker pool failed; using the API process")
                self.text_feature_pool = None
        return score_serving_text(docs, notes, query)

    def dense_similarity(self, notes, vector):
        offsets = np.searchsorted(self.ids, notes)
        if (offsets >= len(self.ids)).any() or not np.array_equal(self.ids[offsets], notes):
            raise ValueError("A candidate note is missing its vector")
        return self.vectors[offsets].astype(np.float32) @ vector

    def full_search_features(self, db, candidates, query, vector, sources=None):
        notes, retrieval_scores, _ = zip(*candidates)
        text, _ = self.text_features(db, list(notes), query)
        cosine = self.dense_similarity(notes, vector)
        matrix = np.column_stack((text, cosine, np.asarray(retrieval_scores, dtype=np.float32),
                                  np.arange(1, len(notes) + 1, dtype=np.float32)))
        if sources is None:
            return matrix
        values = []
        for source in sources:
            by_note = {note: (rank, score) for rank, (note, score, _) in enumerate(source[:100], 1)}
            values.append(np.asarray([by_note.get(note, (0, 0)) for note in notes], dtype=np.float32))
        return np.column_stack((matrix, *values))

    @property
    def full_search_rerank_limit(self):
        return self.search_candidate_budget if self.search_candidate_budget > 100 else self.top_n

    def rerank_cross_encoder(self, db, candidates, query, result_start=0, *, user_idx=None):
        settings = self.search_cross_encoder
        if settings is None or len(candidates) < 2 or result_start >= min(settings.depth, len(candidates)):
            return candidates
        head = candidates[:settings.depth]
        notes = [note for note, _, _ in head]
        try:
            documents = document_rows(db, notes)
            texts = [cross_encoder_text(*documents[note]) for note in notes]
            scores = settings.scores(query, texts)
            combined = cross_encoder_blend(scores, settings.weight)
        except (OSError, KeyError, TypeError, ValueError) as error:
            LOGGER.warning("Search cross-encoder fell back to the text ranker: %s", error)
            return candidates
        order = np.argsort(-combined, kind="stable")
        reranked = [(head[i][0], float(combined[i]), head[i][2]) for i in order]
        if self.search_query_feedback is not None:
            reranked = self.search_query_feedback.rerank(reranked, query, user_idx)
        return reranked + candidates[len(head):]

    def apply_search_admission(self, db, candidates, query, vector, exclude, result_end):
        settings = self.search_admission
        order = [note for note, _, _ in candidates[:self.top_n]]
        if settings is None or vector is None or len(order) <= PROTECTED_HEAD:
            return candidates, {}
        if result_end <= max(PROTECTED_HEAD, len(order) - ADMISSION_TAIL):
            return candidates, {}
        ranked, ranks = self.apply_text_admission(db, candidates, order, query, vector, exclude)
        if self.search_cover_fusion is None:
            return ranked, ranks
        if self.search_context_admission is not None and self.search_context_admission.joint_scoring:
            return self.apply_joint_search_admission(db, ranked, query, vector, exclude, ranks)
        ranked, ranks = self.apply_cover_fusion(db, ranked, query, vector, exclude, ranks)
        if self.search_context_admission is None:
            return ranked, ranks
        return self.apply_context_admission(db, ranked, query, vector, exclude, ranks)

    def search_admission_scores(self, query, texts):
        if self.search_admission_score_cache is None:
            return cross_encoder_scores(self.search_admission.endpoint, query, texts, timeout=2.0)
        return self.search_admission_score_cache(query[:96], tuple(texts))

    def apply_text_admission(self, db, candidates, order, query, vector, exclude):
        settings = self.search_admission
        try:
            route = [note for note in self.search_admission_neighbors(vector) if note not in exclude]
            proposed = novel_candidates(order, route)
            topic = self.search_topic_candidate(query, vector, set(order) | set(proposed) | exclude)
            if topic is not None:
                proposed.append(topic)
            if not proposed:
                return candidates, {}
            group = admission_group(order, proposed, PROTECTED_HEAD)
            documents = document_rows(db, group)
            if topic is not None and topic not in documents:
                proposed.remove(topic)
                group.remove(topic)
                topic = None
                if not proposed:
                    return candidates, {}
            texts = [cross_encoder_text(*documents[note]) for note in group]
            values = self.search_admission_scores(query, texts)
            scores = dict(zip(group, values, strict=True))
            if topic is not None:
                proposed = competitive_candidates(proposed, scores)
            changed = admit(order, proposed, scores, settings.margin, PROTECTED_HEAD)
            ranked = apply_to_result_list(candidates, order, changed, scores)
        except (OSError, RuntimeError, KeyError, TypeError, ValueError, sqlite3.Error) as error:
            LOGGER.warning("Search admission used the base search ranking: %s", error)
            return candidates, {}
        admitted = set(changed).difference(order)
        ranks = {note: len(candidates) + rank for rank, note in enumerate(route, 1) if note in admitted}
        if topic in admitted:
            ranks[topic] = len(candidates) + len(route) + 1
            ranked = [(note, score, "话题标签匹配" if note == topic else reason) for note, score, reason in ranked]
        return ranked, ranks

    def apply_cover_fusion(self, db, candidates, query, vector, exclude, ranks):
        try:
            projected = self.search_query_projection.transform(vector)
            route = self.cover_admission_route(query, projected, exclude)
            return self.apply_scored_search_route(db, candidates, query, route, self.search_admission.margin,
                                                  "图文召回", ranks)
        except (OSError, RuntimeError, KeyError, TypeError, ValueError, OverflowError, sqlite3.Error) as error:
            LOGGER.warning("Search cover fusion used the text result: %s", error)
            return candidates, ranks

    def cover_admission_route(self, query, projected, exclude):
        encoded = projected.astype("<f4", copy=False).tobytes()
        return [note for note in self.search_cover_neighbors(query, encoded) if note not in exclude]

    def title_admission_route(self, db, order, query, projected, exclude):
        if len(order) != self.top_n:
            return []
        head = document_rows(db, order[:CONTEXT_HEAD])
        titles = {note: title for note, (title, _) in head.items()}
        centroid = title_context(self.ids, self.vectors, order, titles, query, projected, stable_head=True)
        if centroid is None:
            return []
        weight = self.search_context_admission.weight
        expanded = (1. - weight) * projected + weight * centroid
        length = np.linalg.norm(expanded)
        if not np.isfinite(length) or not length:
            raise ValueError("The title-context query has an invalid norm")
        weights = np.ascontiguousarray(expanded.reshape(1, -1) / length, dtype=np.float32)
        _, positions = self.search_index.search(weights, self.search_candidate_budget, params=self.search_params)
        return [int(self.ids[i]) for i in positions[0] if i >= 0 and self.ids[i] not in exclude]

    def score_search_admission_group(self, db, query, group):
        rows = document_rows(db, group)
        texts = [cross_encoder_text(rows[note][0] or "", rows[note][1] or "") for note in group]
        return dict(zip(group, self.search_admission_scores(query, texts), strict=True))

    def apply_context_admission(self, db, candidates, query, vector, exclude, ranks):
        order = [note for note, _, _ in candidates[:self.top_n]]
        try:
            projected = self.search_query_projection.transform(vector)
            route = self.title_admission_route(db, order, query, projected, exclude)
            return self.apply_scored_search_route(db, candidates, query, route, self.search_context_admission.margin,
                                                  "标题语义召回", ranks)
        except (OSError, RuntimeError, KeyError, TypeError, ValueError, sqlite3.Error) as error:
            LOGGER.warning("Title-context search used the covered result: %s", error)
            return candidates, ranks

    def apply_joint_search_admission(self, db, candidates, query, vector, exclude, ranks):
        order = [note for note, _, _ in candidates[:self.top_n]]
        try:
            projected = self.search_query_projection.transform(vector)
            cover = self.cover_admission_route(query, projected, exclude)
            title = self.title_admission_route(db, order, query, projected, exclude)
            proposed = novel_candidates(order, cover)
            if not proposed and not novel_candidates(order, title):
                return candidates, ranks
            group = combined_admission_group(order, proposed, title, PROTECTED_HEAD)
            scores = self.score_search_admission_group(db, query, group)
            covered, positions = self.apply_scored_search_route(db, candidates, query, cover, self.search_admission.margin,
                                                               "图文召回", ranks, scores=scores)
            return self.apply_scored_search_route(db, covered, query, title, self.search_context_admission.margin,
                                                  "标题语义召回", positions, scores=scores)
        except (OSError, RuntimeError, KeyError, TypeError, ValueError, OverflowError, sqlite3.Error) as error:
            LOGGER.warning("Joint search admission is using separate scoring: %s", error)
            covered, positions = self.apply_cover_fusion(db, candidates, query, vector, exclude, ranks)
            return self.apply_context_admission(db, covered, query, vector, exclude, positions)

    def apply_scored_search_route(self, db, candidates, query, route, margin, reason, ranks, *, scores=None):
        order = [note for note, _, _ in candidates[:self.top_n]]
        proposed = novel_candidates(order, route)
        if not proposed:
            return candidates, ranks
        if scores is None:
            group = admission_group(order, proposed, PROTECTED_HEAD)
            scores = self.score_search_admission_group(db, query, group)
        changed = admit(order, proposed, scores, margin, PROTECTED_HEAD)
        ranked = apply_to_result_list(candidates, order, changed, scores)
        added = set(changed).difference(order)
        if not added:
            return ranked, ranks
        retained = set(changed)
        positions = {note: rank for note, rank in ranks.items() if note in retained}
        positions.update({note: len(candidates) + rank for rank, note in enumerate(route, 1) if note in added})
        return [(note, score, reason if note in added else original) for note, score, original in ranked], positions

    def search_topic_candidate(self, query, vector, excluded):
        topic = self.search_admission.topic
        if topic is None:
            return None
        try:
            pool = topic.candidate_ids(query)
            ordered = rank_topic_notes(pool, self.ids, self.vectors, vector, ADMISSION_ROUTE_DEPTH)
        except (OSError, RuntimeError, ValueError, sqlite3.Error) as error:
            LOGGER.warning("Search topic lookup used the base text admission: %s", error)
            return None
        return next((note for note in ordered if note not in excluded), None)

    def search_admission_neighbors(self, vector):
        settings = self.search_admission
        if settings.retrieval_endpoint is not None:
            try:
                return remote_neighbors(settings.retrieval_endpoint, vector, settings.index_sha256, settings.ids)
            except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
                LOGGER.warning("Search admission retrieval used the CPU index: %s", error)
        _, found = settings.index.search(vector.reshape(1, -1), ADMISSION_ROUTE_DEPTH)
        return [int(note) for note in found[0] if note >= 0]

    def rerank(self, db: sqlite3.Connection, candidates, query, scene, query_vector=None, full_context=False,
               search_sources=None, candidate_budget=None, *, result_start=0, user_idx=None):
        full_search = scene == "search" and full_context and self.full_search_model is not None
        limit = self.top_n
        if full_search:
            limit = self.full_search_rerank_limit if candidate_budget is None else candidate_budget
        head = candidates[:limit]
        if len(head) < 2 or scene not in self.models or not query.strip():
            return candidates, False
        if scene == "rec" and full_context:
            return candidates, False
        if full_search:
            if self.full_search_model_weight == 0:
                return candidates, False
            source_model = self.full_search_source_model
            if source_model is not None and search_sources is None:
                raise ValueError("Search source refinement requires lexical candidate lists")
            matrix = self.full_search_features(db, head, query, query_vector,
                                               search_sources if source_model is not None else None)
            original = matrix[:, :len(FULL_SEARCH_FEATURES)]
            with self.predict_lock:
                learned = self.full_search_model.predict(original, num_threads=1)
                if source_model is not None:
                    refined = source_model.predict(matrix, num_threads=1)
            scores = blend_search_scores(-original[:, -1], learned, self.full_search_model_weight)
            if source_model is not None:
                scores = blend_search_scores(scores, refined, self.full_search_source_weight)
            ranked = self.order_candidates(candidates, head, scores)
            return self.rerank_cross_encoder(db, ranked, query, result_start=result_start, user_idx=user_idx), True
        notes = [note for note, _, _ in head]
        matrix, baseline = self.text_features(db, notes, query)
        spec = self.models[scene]
        if spec.text_weight:
            with self.predict_lock:
                prediction = spec.model.predict(matrix, num_threads=1)
            text = (prediction if spec.text_weight == 1 else
                    (1 - spec.text_weight) * matrix[:, 1] + spec.text_weight * standardize(prediction))
        else:
            text = baseline
        scores = text
        if spec.dense_weight:
            vector = self.embedding(query, scene) if query_vector is None else query_vector
            dense = self.dense_similarity(notes, vector)
            scores = (dense if spec.dense_weight == 1 else
                      (1 - spec.dense_weight) * standardize(text) + spec.dense_weight * standardize(dense))
        return self.order_candidates(candidates, head, scores), True

    def order_candidates(self, candidates, head, scores):
        if not np.isfinite(scores).all():
            raise ValueError("Ranking produced a non-finite score")
        order = np.argsort(scores)[::-1]
        ranked = [(head[i][0], float(scores[i]), head[i][2]) for i in order]
        return ranked + candidates[len(head):]
