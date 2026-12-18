"""Live BM25 search and next-click recommendations for the text-only serving mode."""

from __future__ import annotations

import logging
import re
import sqlite3
import time
import unicodedata
import uuid
from collections import Counter, OrderedDict
from contextlib import closing, contextmanager
from pathlib import Path
from threading import Lock

from backend.online.note_media import NoteMedia
from backend.online.realtime_cache import calc_interaction_score
from backend.qilin_trends import initialize_click_timing, recommendation_trend_snapshot, record_click_time


TOKEN_RE = re.compile(r"[a-z0-9]+|[\u3400-\u9fff]")
LOGGER = logging.getLogger(__name__)
SPARSE_TITLE_LIMIT = 8
FTS_SEARCH = """
    SELECT rowid, -bm25(note_fts, 8, 1) AS score
    FROM note_fts WHERE note_fts MATCH ? ORDER BY score DESC, rowid LIMIT ?
"""


def text_tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(unicodedata.normalize("NFKC", text).casefold())


def display_text(value):
    text = (value or "").strip()
    return "" if text.casefold() in {"nan", "none", "null"} else text


def note_title(row):
    return display_text(row["title"]) or display_text(row["body"])[:36] or "无标题笔记"


def search_candidates(db, query, limit=500):
    terms = text_tokens(query)[:32]
    if not terms:
        return []
    rows = db.execute(FTS_SEARCH, ('"' + " ".join(terms) + '"', limit)).fetchall()
    if not rows and len(terms) > 1:
        literal = " AND ".join(f'"{word}"' for word in dict.fromkeys(terms))
        rows = db.execute(FTS_SEARCH, (literal, limit)).fetchall()
    return [(int(note), float(score), "") for note, score in rows]


def sparse_title_candidate_phrases(query, strict_count):
    terms = text_tokens(query)[:24]
    if strict_count >= SPARSE_TITLE_LIMIT or len(terms) < 4:
        return ()
    return tuple(dict.fromkeys(f'"{left} {right}"' for left, right in zip(terms, terms[1:])))


def title_candidate_backfill(db, phrases, strict, limit):
    if not phrases or not limit:
        return []
    seen = {note for note, _, _ in strict}
    literal = "title : (" + " OR ".join(phrases) + ")"
    rows = db.execute(FTS_SEARCH, (literal, limit + len(seen))).fetchall()
    return [(int(note), float(score), "") for note, score in rows if note not in seen][:limit]


def configured_title_backfill(db, ranker, query, strict, excluded):
    if ranker.search_index is None or not ranker.title_backfill_limit:
        return []
    phrases = sparse_title_candidate_phrases(query, len(strict))
    limit = ranker.title_backfill_limit + len(excluded)
    if ranker.title_postings:
        try:
            found = ranker.title_postings.backfill(phrases, strict, limit)
        except sqlite3.Error as error:
            LOGGER.warning("Title postings temporarily unavailable: %s", error)
            return []
    else:
        found = title_candidate_backfill(db, phrases, strict, limit)
    return [row for row in found if row[0] not in excluded][:ranker.title_backfill_limit]


class TextBaselineRuntime:
    def __init__(self, path: Path, tag: str, image_root: Path, ranking_config: Path | None = None):
        self.path = path.resolve(strict=True)
        self.media = NoteMedia(self.path.with_name("note-media.sqlite3"), image_root)
        self.default_tag = tag
        self._states = {tag: self}
        with self.connect() as db:
            db.execute("PRAGMA journal_mode = WAL")
            initialize_click_timing(db)
            self.index_info = dict(db.execute("SELECT * FROM index_info").fetchone())
            self.profiles = {row["user_idx"]: dict(row) for row in db.execute("SELECT * FROM profiles")}
            self.popular = tuple((note, weight, "热门笔记") for note, weight in db.execute(
                "SELECT note_idx, weight FROM popular ORDER BY weight DESC, note_idx",
            ))
        self.scenes = {name: TextBaselineScene(self, name) for name in ("search", "rec")}
        self.ranked_requests = OrderedDict()
        self.ranked_requests_lock = Lock()
        self.ranker = None
        if ranking_config is not None:
            from backend.online.qilin_candidate_ranker import QilinCandidateRanker

            self.ranker = QilinCandidateRanker(ranking_config)

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path, timeout=8)) as db, db:
            db.row_factory = sqlite3.Row
            yield db

    def get_runtime(self, _tag):
        return self

    def get_pipeline(self, scene):
        return self.scenes[scene]

    def mark_ranked_request(self, scene, user_idx, request_id, items, *, ranking_enabled=True):
        ranks_by_note = {item["note_idx"]: dict(item["stage_ranks"]) for item in items}
        with self.ranked_requests_lock:
            self.ranked_requests[(scene, user_idx, request_id)] = ranking_enabled, ranks_by_note
            if len(self.ranked_requests) > 1024:
                self.ranked_requests.popitem(last=False)

    def request_ranks(self, scene, user_idx, request_id, note_idx):
        with self.ranked_requests_lock:
            entry = self.ranked_requests.get((scene, user_idx, request_id))
            return (False, {}) if entry is None else (entry[0], dict(entry[1].get(note_idx, {})))


class TextBaselineScene:
    bundle_active = False

    def __init__(self, runtime: TextBaselineRuntime, scene: str):
        self.runtime = runtime
        self.scene = scene
        self.state = self
        self._training_feed_cache = OrderedDict()
        self._training_feed_lock = Lock()

    def readiness(self):
        ranker = self.runtime.ranker
        mode = "text_baseline"
        result = {"ready": True, **self.runtime.index_info}
        if self.scene == "rec":
            with self.runtime.connect() as db:
                cutoff, counts = recommendation_trend_snapshot(db, time.time_ns() // 1_000_000)
            result["recommendation_trend_snapshot"] = {"cutoff_ms": cutoff, "notes": len(counts)}
        if ranker is not None:
            mode = "qilin_ranked"
            if self.scene == "rec" and ranker.full_recommendation:
                if ranker.recommendation_cold_fallback:
                    result["recommendation_cold_fallback"] = "recent_clicks_60m"
                if ranker.recommendation_head:
                    result["recommendation_head"] = {"depth": 10, "policy": ranker.recommendation_head[0]}
                if ranker.recommendation_tail:
                    result["recommendation_tail"] = {"protected": 80, "scored": 40, "max_swaps": ranker.recommendation_tail[2]}
                if ranker.history_route_cache_size:
                    result["recommendation_candidate_cache_size"] = ranker.history_route_cache_size
                if ranker.request_context_endpoint:
                    result["recommendation_request_context"] = {"limit": 60, "protected": 40}
                result["interest_limit"] = ranker.interest_count
                if ranker.wide_recommendation_model is None:
                    mode = "qilin_hybrid"
                else:
                    result["recommendation_ranker"] = "lambdamart"
                    result["recommendation_prediction_threads"] = ranker.wide_recommendation_threads
                    result["recommendation_retrieval_threads"] = ranker.recommendation_retrieval_threads
                    result["recommendation_nprobe"] = ranker.recommendation_search_params.nprobe
                    if ranker.recommendation_engagement is not None:
                        result["recommendation_engagement_weight"] = ranker.recommendation_engagement.weight
                    if ranker.recommendation_trend is not None:
                        result["recommendation_trend_weight"] = ranker.recommendation_trend.weight
                        if ranker.recommendation_trend.promotion is not None:
                            position, max_rank = ranker.recommendation_trend.promotion
                            result["recommendation_trend_promotion"] = {"position": position, "max_route_rank": max_rank}
                    topic = ranker.recommendation_topic
                    if topic is not None:
                        result["recommendation_topic"] = {"budget": topic.budget, "margin": topic.margin,
                                                          "topics": len(topic.index.weights)}
                    older = ranker.recommendation_older_interest
                    if older is not None:
                        result["recommendation_older_interest"] = {"budget": older.budget, "margin": older.margin}
                    sequence = ranker.recommendation_sequence
                    if sequence is not None:
                        result["recommendation_sequence"] = sequence.health
            if self.scene == "search" and ranker.search_index is not None:
                result["query_nprobe"] = ranker.search_params.nprobe
                result["search_candidate_budget"] = ranker.search_candidate_budget
                projection = ranker.search_query_projection
                if projection is not None:
                    result["search_query_projection"] = {"method": projection.method, "strength": projection.strength}
                fusion = ranker.search_cover_fusion
                if fusion is not None:
                    result["search_cover_fusion"] = {"notes": fusion.notes, "weight": fusion.weight,
                                                    "manifest_sha256": fusion.manifest_sha256}
                if ranker.search_query_feedback is not None:
                    result["search_query_feedback"] = ranker.search_query_feedback.health
                result["text_feature_workers"] = ranker.text_feature_workers if ranker.text_feature_pool else 0
                if ranker.search_cache_size:
                    result["search_inference_cache_size"] = ranker.search_cache_size
                if ranker.search_cross_encoder is not None:
                    result["search_cross_encoder_depth"] = ranker.search_cross_encoder.depth
                    if ranker.search_cross_encoder.fallback_endpoint is not None:
                        result["search_cross_encoder_fallback"] = True
                if ranker.search_admission is not None:
                    settings = ranker.search_admission
                    result["search_admission"] = {"notes": settings.index.ntotal, "margin": settings.margin}
                    if settings.retrieval_endpoint is not None:
                        result["search_admission"]["retrieval"] = "cuda_with_cpu_fallback"
                    if settings.topic is not None:
                        result["search_admission"]["topic"] = {"topics": settings.topic.topics, "max_proposals": 1}
                context = ranker.search_context_admission
                if context is not None:
                    result["search_context_admission"] = {"weight": context.weight, "margin": context.margin,
                                                         "evaluation_sha256": context.evaluation_sha256,
                                                         "joint_scoring": context.joint_scoring}
                result["title_backfill_limit"] = ranker.title_backfill_limit
                if ranker.title_backfill_limit:
                    result["title_backfill_engine"] = "postings" if ranker.title_postings else "fts5"
                if ranker.full_search_source_model is not None:
                    result["search_source_weight"] = ranker.full_search_source_weight
        return {**result, "serving_mode": mode}

    def _search(self, db, query):
        return search_candidates(db, query)

    def _history(self, db, user_idx):
        recent = db.execute("""
            SELECT note_idx FROM behaviors
            WHERE user_idx = ? AND (click > 0 OR "like" > 0 OR collect > 0)
            ORDER BY ts DESC LIMIT 20
        """, (user_idx,)).fetchall()
        past = db.execute("SELECT note_idx FROM history WHERE user_idx = ? ORDER BY rank", (user_idx,))
        seed = self.runtime.ranker.interest_histories.get(user_idx, ()) if self.runtime.ranker else ()
        notes = [*(note for (note,) in recent), *seed, *(note for (note,) in past)]
        return list(dict.fromkeys(notes))[:20]

    def _recommend(self, db, history):
        # Edges and the popularity list belong to this immutable training index.
        # Clicks change the ordered history key; request exclusions and live trends run afterwards.
        key = tuple(history)
        with self._training_feed_lock:
            cached = self._training_feed_cache.get(key)
            if cached is not None:
                self._training_feed_cache.move_to_end(key)
                return list(cached)

        scores = Counter()
        for rank, note in enumerate(history, 1):
            for candidate, weight in db.execute("SELECT note_idx, weight FROM edges WHERE source_idx = ?", (note,)):
                scores[candidate] += weight / rank
        seen = set(history)
        ranked = []
        for note, score in sorted(scores.items(), key=lambda row: (-row[1], row[0])):
            if note not in seen:
                ranked.append((note, score, "来自近期兴趣"))
                seen.add(note)
        ranked.extend(row for row in self.runtime.popular if row[0] not in seen)
        with self._training_feed_lock:
            self._training_feed_cache[key] = tuple(ranked)
            self._training_feed_cache.move_to_end(key)
            if len(self._training_feed_cache) > 64:
                self._training_feed_cache.popitem(last=False)
        return ranked

    def build_feed(self, user_idx, query, page, page_size, refresh_key="", exclude_note_ids=None, record_exposure=True,
                   recent_note_ids=(), sequence_slate=None):
        started = time.perf_counter()
        request_ms = time.time_ns() // 1_000_000
        start = (page - 1) * page_size
        self._profile(user_idx)
        request_id = uuid.uuid4().int & ((1 << 53) - 1)
        strategy = "bm25" if self.scene == "search" and query.strip() else "recent_clicks"
        excluded = set(exclude_note_ids or ())
        context_applied = False
        ranked_with_model = False
        ranked_limit = 0
        with self.runtime.connect() as db:
            recall_ranks = {}
            if sequence_slate is not None:
                strategy, ids, recall_ranks = sequence_slate
                ranked = [(note, 1.0 / i, "根据近期阅读兴趣推荐") for i, note in enumerate(ids, 1)]
                ranked_with_model = True
                ranked_limit = len(ranked)
            elif strategy == "bm25":
                rank_scene, context = "search", query.strip()
                ranked = self._search(db, context)
            else:
                rank_scene, context = "rec", ""
                history = self._history(db, user_idx)
                ranked = self._recommend(db, history)
            eligible = [row for row in ranked if row[0] not in excluded]
            if sequence_slate is None and self.runtime.ranker is not None:
                ranker = self.runtime.ranker
                recall_ranks = {note: i for i, (note, _, _) in enumerate(eligible, 1)}
                try:
                    recalled, query_vector, fused = eligible, None, False
                    wide_recall_ranks = None
                    search_sources = None
                    trend_applied = False
                    cold_applied = False
                    admission_ranks = {}
                    topic_admitted = False
                    older_ranks = {}
                    sequence_ranks = {}
                    tail_ranks = {}
                    needs_tail = rank_scene == "rec" and ranker.recommendation_tail and start + page_size > 80
                    topic = ranker.recommendation_topic
                    topic_pools = ({} if rank_scene == "rec" and topic is not None
                                   and (start + page_size > topic.protected_prefix or needs_tail) else None)
                    if rank_scene == "search":
                        additions = configured_title_backfill(db, ranker, context, ranked, excluded)
                        recalled, query_vector, fused = ranker.augment_search(
                            eligible + additions, context, excluded,
                        )
                        search_sources = eligible, additions
                    else:
                        recalled, fused, wide_recall_ranks = ranker.recommendation_candidates(
                            eligible, history, excluded, topic_pools=topic_pools,
                        )
                        if wide_recall_ranks is not None and ranker.recommendation_trend is not None:
                            try:
                                recalled, trend_applied = ranker.apply_recommendation_trend(
                                    db, recalled, history, excluded, wide_recall_ranks, request_ms, topic_pools=topic_pools,
                                )
                            except (sqlite3.Error, ValueError) as error:
                                LOGGER.warning("Qilin trend ranking used the base recommendation: %s", error)
                        if history and not fused:
                            from backend.online.qilin_candidate_ranker import history_query

                            context = history_query(db, history)
                    adjusted, ranked_with_model = ranker.rerank(
                        db, recalled, context, rank_scene, query_vector=query_vector, full_context=fused,
                        search_sources=search_sources, result_start=start, user_idx=user_idx,
                    )
                    if rank_scene == "search" and fused and ranked_with_model and ranker.search_admission is not None:
                        adjusted, admission_ranks = ranker.apply_search_admission(
                            db, adjusted, context, query_vector, excluded, start + page_size,
                        )
                    if topic_pools is not None:
                        adjusted, admission_ranks = ranker.apply_recommendation_topic(
                            db, adjusted, history, excluded, topic_pools,
                        )
                        topic_admitted = bool(admission_ranks)
                        if ranker.recommendation_older_interest is not None:
                            adjusted, older_ranks = ranker.apply_recommendation_older_interest(
                                db, adjusted, history, excluded, topic_pools,
                            )
                            admission_ranks.update(older_ranks)
                        if ranker.recommendation_sequence is not None:
                            adjusted, sequence_ranks = ranker.apply_recommendation_sequence(
                                db, adjusted, history, excluded, topic_pools,
                            )
                            admission_ranks.update(sequence_ranks)
                    if rank_scene == "rec" and wide_recall_ranks is None:
                        adjusted, cold_applied = ranker.apply_recommendation_cold_fallback(
                            db, adjusted, history, excluded, request_ms,
                        )
                        if cold_applied:
                            recalled = adjusted
                        if recent_note_ids:
                            try:
                                adjusted, context_applied = ranker.apply_request_context(adjusted, history, recent_note_ids, excluded)
                            except (OSError, ValueError) as error:
                                LOGGER.warning("Qilin retained the cold recommendation: %s", error)
                            if context_applied:
                                recalled = adjusted
                    if needs_tail and wide_recall_ranks is not None:
                        try:
                            adjusted, tail_ranks = ranker.apply_recommendation_tail(db, adjusted, history, excluded, request_ms)
                            admission_ranks.update(tail_ranks)
                        except (OSError, ValueError, sqlite3.Error) as error:
                            LOGGER.warning("Qilin retained the original tail: %s", error)
                    if rank_scene == "rec" and wide_recall_ranks is not None and start < 10 and ranker.recommendation_head:
                        try:
                            adjusted = ranker.apply_recommendation_head(db, adjusted, history, request_ms)
                        except (ValueError, sqlite3.Error) as error:
                            LOGGER.warning("Qilin retained the original first page: %s", error)
                except (OSError, ValueError, KeyError, sqlite3.OperationalError) as error:
                    LOGGER.warning("Qilin candidate ranking fell back to %s: %s", strategy, error)
                else:
                    eligible = adjusted
                    ranked_limit = self.runtime.ranker.top_n
                    if rank_scene == "search" and fused and self.runtime.ranker.full_search_model is not None:
                        ranked_limit = self.runtime.ranker.full_search_rerank_limit
                    recall_ranks = {note: i for i, (note, _, _) in enumerate(recalled, 1)}
                    for note, rank in admission_ranks.items():
                        recall_ranks.setdefault(note, rank)
                    if wide_recall_ranks is not None:
                        recall_ranks.update(wide_recall_ranks)
                        ranked_with_model = True
                        strategy = "multi_interest_bge_lambdamart"
                        if trend_applied:
                            strategy += "_trend"
                        if topic_admitted:
                            strategy += "_topic"
                        if older_ranks:
                            strategy += "_older_interest"
                        if sequence_ranks:
                            strategy += "_sequence"
                        if tail_ranks:
                            strategy += "_tail_competition"
                    elif fused:
                        strategy = "bm25_bge_rrf" if rank_scene == "search" else "multi_interest_bge_rrf"
                    elif context_applied:
                        strategy = "request_history_cold_start"
                    elif cold_applied:
                        strategy = "recent_popularity_cold_start"
            window = eligible[start:start + page_size]
            media = self.runtime.media.lookup([note for note, _, _ in window])
            items = []
            for position, (note, score, reason) in enumerate(window, start + 1):
                row = self._note(db, note)
                source_image_count, images = media.get(note, (0, []))
                ranks = {"recall": recall_ranks.get(note, position), "rerank": position}
                if ranked_with_model and position <= ranked_limit:
                    ranks["ranking"] = position
                items.append({
                    "scene": self.scene, "request_id": request_id, "user_idx": user_idx, "note_idx": note,
                    "title": note_title(row), "content": display_text(row["body"])[:144],
                    "cover_image": images[0] if images else "", "image_count": len(images),
                    "source_image_count": source_image_count,
                    "recommendation_reason": reason, "scores": {"final": score},
                    "stage_ranks": ranks,
                })
        if ranked_with_model or context_applied:
            self.runtime.mark_ranked_request(self.scene, user_idx, request_id, items, ranking_enabled=ranked_with_model)
        elapsed = (time.perf_counter() - started) * 1000
        return {
            "scene": self.scene, "request_id": request_id, "user_idx": user_idx, "items": items,
            "page": page, "page_size": page_size, "total": len(eligible), "feed_session_key": refresh_key,
            "serving_mode": "qilin_ranked" if ranked_with_model else (
                "qilin_hybrid" if context_applied or strategy in {"bm25_bge_rrf", "multi_interest_bge_rrf"} else "text_baseline"
            ),
            "retrieval_strategy": strategy, "latency_ms": elapsed,
            "stages": {"preranking": {"enabled": False}, "ranking": {"enabled": ranked_with_model}},
        }

    def _profile(self, user_idx):
        if user_idx not in self.runtime.profiles:
            raise KeyError(f"user_idx not found: {user_idx}")
        return self.runtime.profiles[user_idx]

    @staticmethod
    def _note(db, note_idx):
        row = db.execute("SELECT * FROM notes WHERE note_idx = ?", (note_idx,)).fetchone()
        if row is None:
            raise KeyError(f"note_idx not found: {note_idx}")
        return row

    def get_note_detail(self, user_idx, request_id, note_idx, query="", meta_only=False):
        self._profile(user_idx)
        with self.runtime.connect() as db:
            row = dict(self._note(db, note_idx))
            event = db.execute("""
                SELECT "like", collect, share FROM behaviors
                WHERE user_idx = ? AND scene = ? AND request_id = ? AND note_idx = ?
            """, (user_idx, self.scene, request_id, note_idx)).fetchone()
        source_image_count, images = self.runtime.media.lookup([note_idx]).get(note_idx, (0, []))
        ranked, ranks = self.runtime.request_ranks(self.scene, user_idx, request_id, note_idx)
        return {
            "scene": self.scene, "user_idx": user_idx, "request_id": request_id, "note_idx": note_idx,
            "title": note_title(row), "content": display_text(row["body"]), "images": images,
            "source_image_count": source_image_count,
            "accum_like_num": row["accum_like_num"], "accum_collect_num": row["accum_collect_num"],
            "accum_comment_num": row["accum_comment_num"],
            "interaction_state": dict(event) if event else {},
            "stage_top500_ranks": ranks,
            "stage_enabled": {
                "preranking": False,
                "ranking": ranked,
            },
        }

    def get_user(self, user_idx):
        profile = self._profile(user_idx)
        with self.runtime.connect() as db:
            rows = db.execute("""
                SELECT b.*, n.title, n.body FROM behaviors b JOIN notes n USING(note_idx)
                WHERE b.user_idx = ? AND b.scene = ? ORDER BY b.ts DESC LIMIT 40
            """, (user_idx, self.scene)).fetchall()
        recent = [
            {**dict(row), "title": note_title(row),
             "interaction_score": calc_interaction_score(**{key: row[key] for key in ("click", "like", "collect", "comment", "share", "page_time")})}
            for row in rows
        ]
        return {"scene": self.scene, "user_idx": user_idx, "features": profile, "recent_behaviors": recent}

    def _record(self, user_idx, note_idx, request_id, query, *, click=0, engagement=None):
        self._profile(user_idx)
        like, collect, comment, share, page_time = engagement or (0, 0, 0, 0, 0.0)
        with self.runtime.connect() as db:
            self._note(db, note_idx)
            db.execute("""
                INSERT INTO behaviors VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_idx, scene, request_id, note_idx) DO UPDATE SET
                    ts = excluded.ts, query = excluded.query, click = max(behaviors.click, excluded.click)
            """, (user_idx, self.scene, request_id or 0, note_idx, query[:100], time.time_ns() // 1_000_000,
                  click, like, collect, comment, share, page_time))
            if engagement is not None:
                db.execute("""
                    UPDATE behaviors SET "like" = ?, collect = ?, comment = ?, share = ?, page_time = max(page_time, ?)
                    WHERE user_idx = ? AND scene = ? AND request_id = ? AND note_idx = ?
                """, (like, collect, comment, share, page_time, user_idx, self.scene, request_id or 0, note_idx))
            if click and self.scene == "rec":
                record_click_time(db, user_idx, request_id or 0, note_idx, time.time_ns() // 1_000_000)
        return True

    def record_click(self, user_idx, note_idx, request_id, query):
        return self._record(user_idx, note_idx, request_id, query, click=1)

    def record_view(self, user_idx, note_idx, request_id, query):
        return self._record(user_idx, note_idx, request_id, query)

    def record_engage(self, user_idx, note_idx, request_id, query, like, collect, comment, share, page_time):
        return self._record(user_idx, note_idx, request_id, query, engagement=(like, collect, comment, share, page_time))

    def _delete_event(self, db, user_idx, note_idx, ts, request_id):
        result = db.execute("""
            DELETE FROM behaviors WHERE user_idx = ? AND scene = ? AND note_idx = ?
            AND (? IS NULL OR ts = ?) AND (? IS NULL OR request_id = ?)
        """, (user_idx, self.scene, note_idx, ts, ts, request_id, request_id))
        return result.rowcount

    def delete_behavior(self, user_idx, note_idx, ts, request_id):
        with self.runtime.connect() as db:
            return bool(self._delete_event(db, user_idx, note_idx, ts, request_id))

    def delete_behaviors(self, user_idx, items):
        with self.runtime.connect() as db:
            return sum(self._delete_event(db, user_idx, **item) for item in items)

    def suggest_queries(self, query, limit):
        query = query.strip()[:100]
        if not query:
            return []
        with self.runtime.connect() as db:
            rows = db.execute("""
                SELECT query FROM queries WHERE substr(query, 1, length(?)) = ?
                ORDER BY uses DESC, query LIMIT ?
            """, (query, query, limit)).fetchall()
        return [{"text": row[0], "hint": "相关搜索"} for row in rows]
