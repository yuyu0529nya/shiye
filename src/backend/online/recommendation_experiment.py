"""Browser-stable recommendation split and viewable-impression attribution."""

import argparse
import base64
from contextlib import closing
import hashlib
import hmac
import json
import logging
import math
import secrets
import sqlite3
import time
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from backend.online.qwen4_attention import AttentionReranker
from backend.online.qwen4_reranker import Qwen4Reranker, cover_sheet, fuse_order

EXPERIMENT = "rec-bert-top10-v1"
QWEN4_EXPERIMENT = "rec-qwen4-top10-v1"
ATTENTION_EXPERIMENT = "rec-qwen4-attention-top10-v1"
HISTORY_EXPERIMENT = "rec-qwen4-history-top10-v1"
SEQUENCE_EXPERIMENT = "rec-sequence-mild-v1"
REALTIME_EXPERIMENT = "rec-realtime-preview-v1"
EXPERIMENTS = (REALTIME_EXPERIMENT, EXPERIMENT, QWEN4_EXPERIMENT, ATTENTION_EXPERIMENT, HISTORY_EXPERIMENT, SEQUENCE_EXPERIMENT)
ATTENTION_WEIGHT = 0.5
COOKIE = "shiye_experiment_visitor"
TOKEN_LIFETIME = 3600
LOG = logging.getLogger(__name__)
SCHEMA = """
CREATE TABLE IF NOT EXISTS impressions (
    experiment TEXT NOT NULL, visitor TEXT NOT NULL, request_id INTEGER NOT NULL,
    note_idx INTEGER NOT NULL, position INTEGER NOT NULL, assigned TEXT NOT NULL,
    served TEXT NOT NULL, status TEXT NOT NULL, exposed_at INTEGER NOT NULL,
    clicked_at INTEGER, PRIMARY KEY (experiment, visitor, request_id, note_idx)
);
"""


class RecommendationExperiment:
    cookie_name = COOKIE

    def __init__(self, directory: Path, scorer_port: int, *, qwen4_port: int | None = None,
                 qwen4_timeout: float = 3.0, qwen4_weight: float = 0.6,
                 attention_port: int | None = None, attention_timeout: float = 1.25):
        self.secret = (directory / "secret").read_bytes()
        if len(self.secret) != 32:
            raise ValueError("The experiment key must be 32 random bytes")
        self.database = directory / "events.sqlite3"
        self.scorer_url = f"http://127.0.0.1:{scorer_port}/score"
        self.scorer = build_opener(ProxyHandler({}))
        self.name = QWEN4_EXPERIMENT if qwen4_port else EXPERIMENT
        self.qwen4 = Qwen4Reranker(qwen4_port, qwen4_timeout) if qwen4_port else None
        self.attention = AttentionReranker(attention_port, attention_timeout) if attention_port else None
        if self.attention is not None:
            if self.qwen4 is not None:
                raise ValueError("Cannot enable both recommendation treatments")
            self.name = ATTENTION_EXPERIMENT
        if not 0 <= qwen4_weight <= 1 or min(qwen4_timeout, attention_timeout) <= 0:
            raise ValueError("Invalid Qwen4 ranking weight or timeout")
        self.qwen4_weight = qwen4_weight
        with closing(self.connect()) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    def connect(self):
        return sqlite3.connect(self.database, timeout=1)

    def sign(self, value):
        body = base64.urlsafe_b64encode(json.dumps(value, separators=(",", ":")).encode()).decode().rstrip("=")
        mac = hmac.new(self.secret, body.encode(), hashlib.sha256).hexdigest()
        return f"{body}.{mac}"

    def verify(self, token):
        body, separator, mac = (token or "").partition(".")
        expected = hmac.new(self.secret, body.encode(), hashlib.sha256).hexdigest()
        if not separator or not hmac.compare_digest(expected.encode(), mac.encode()):
            raise ValueError("Invalid experiment token")
        return json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))

    def visitor(self, cookie):
        try:
            kind, identifier = self.verify(cookie)
            if kind != "visitor" or not isinstance(identifier, str):
                raise ValueError("Invalid visitor")
            return identifier
        except ValueError:
            return None

    def assignment(self, visitor):
        bucket = hmac.new(self.secret, f"{self.name}:{visitor}".encode(), hashlib.sha256).digest()[0]
        return "control" if bucket < 128 else "treatment"

    def identify(self, request, response):
        visitor = self.visitor(request.cookies.get(self.cookie_name))
        if visitor is None:
            visitor = secrets.token_hex(16)
            response.set_cookie(self.cookie_name, self.sign(["visitor", visitor]), max_age=90 * 86400,
                                httponly=True, samesite="lax", secure=request.url.scheme == "https")
        response.headers["Cache-Control"] = "private, no-store"

        return visitor, self.assignment(visitor)

    def decorate(self, request, response, feed, registry, user_idx):
        visitor, assigned = self.identify(request, response)
        items = feed["items"][:10]
        order, served, status = self.select_order(registry, user_idx, items, assigned)
        if order is not None:
            items = [items[i] for i in order]
            feed["items"][:len(items)] = items
            feed["stages"]["ranking"]["enabled"] = True
        self.stamp(feed, visitor, assigned, served, status, reordered=order is not None)
        if order is not None and hasattr(registry, "mark_ranked_request"):
            registry.mark_ranked_request("rec", user_idx, feed["request_id"], feed["items"])

    def stamp(self, feed, visitor, assigned, served, status, *, reordered=False):
        items = feed["items"][:10]
        expiry = int(time.time()) + TOKEN_LIFETIME
        for position, item in enumerate(items, 1):
            if reordered:
                item["stage_ranks"]["ranking"] = position
                item["stage_ranks"]["rerank"] = position
            item["experiment_token"] = self.sign(
                [self.name, visitor, expiry, feed["request_id"], item["note_idx"],
                 position, assigned, served, status]
            )
        feed["experiment"] = {"name": self.name, "assigned": assigned, "served": served, "status": status}

    def select_order(self, registry, user_idx, items, assigned):
        if self.name == EXPERIMENT and assigned == "control":
            return None, "control", "control"
        fallback = "control" if self.name == EXPERIMENT else "baseline"
        try:
            prepared = self.ranking_inputs(registry, user_idx, items)
            if prepared is None:
                return None, fallback, "no_history"
            query, history, ids, notes = prepared
            passages = ["".join(notes[note])[:5000] for note in ids]
            bert = self.bert_order(query, passages)
        except (OSError, ValueError, sqlite3.Error) as error:
            LOG.warning("Recommendation experiment used the original ordering: %s", type(error).__name__)
            return None, fallback, "fallback"
        if self.name == EXPERIMENT:
            return bert, "treatment", "applied"
        if assigned == "control":
            return bert, "control", "control"
        if self.attention is not None:
            try:
                seed = f"{user_idx}:" + ",".join(str(note) for note in sorted(ids))
                proposed = self.attention.rank(
                    query, [notes.get(note, ("", ""))[0] for note in history],
                    [notes[ids[i]] for i in bert], seed=seed,
                )
                return [bert[i] for i in fuse_order(proposed, ATTENTION_WEIGHT)], "treatment", "applied"
            except (OSError, ValueError) as error:
                LOG.warning("Attention LoRA experiment used the BERT ordering: %s", type(error).__name__)
                return bert, "control", "attention_fallback"
        try:
            ranked_ids = [ids[i] for i in bert]
            media = registry.media
            assets = media.lookup(list(dict.fromkeys([*history, *ranked_ids])))
            paths = {note: media.root / available[0] for note, (_, available) in assets.items() if available}
            image = cover_sheet([paths.get(note) for note in history], [paths.get(note) for note in ranked_ids])
            if image is None:
                return bert, "control", "no_cover"
            proposed = self.qwen4.rank(query, [passages[i] for i in bert], image)
            return [bert[i] for i in fuse_order(proposed, self.qwen4_weight)], "treatment", "applied"
        except (OSError, ValueError, sqlite3.Error) as error:
            LOG.warning("Qwen4 experiment used the BERT ordering: %s", type(error).__name__)
            return bert, "control", "qwen4_fallback"

    def ranking_inputs(self, registry, user_idx, items):
        if len(items) < 2:
            return None
        with registry.connect() as db:
            recent = db.execute(
                'SELECT note_idx FROM behaviors WHERE user_idx = ? AND (click > 0 OR "like" > 0 OR collect > 0) '
                'ORDER BY ts DESC LIMIT 12', (user_idx,)
            ).fetchall()
            past = db.execute(
                "SELECT note_idx FROM history WHERE user_idx = ? ORDER BY rank LIMIT 3", (user_idx,)
            ).fetchall()
            history = list(dict.fromkeys(row[0] for row in [*recent, *past]))[:3]
            if not history:
                return None
            ids = [item["note_idx"] for item in items]
            selected = list(dict.fromkeys([*history, *ids]))
            placeholders = ",".join("?" for _ in selected)
            notes = {row[0]: (row[1] or "", row[2] or "") for row in db.execute(
                f"SELECT note_idx, title, body FROM notes WHERE note_idx IN ({placeholders})", selected
            )}
        query = " ".join((notes.get(note, ("", ""))[0] or notes.get(note, ("", ""))[1][:36])
                         for note in history).strip()[:200]
        if not query or any(note not in notes for note in ids):
            return None
        return query, history, ids, notes

    def bert_order(self, query, passages):
        data = json.dumps({"query": query, "passages": passages}).encode()
        request = Request(self.scorer_url, data=data, headers={"Content-Type": "application/json"})
        with self.scorer.open(request, timeout=1.25) as response:
            result = json.load(response)
        scores = result.get("scores", []) if isinstance(result, dict) else []
        if not isinstance(scores, list) or len(scores) != len(passages) or not all(
            isinstance(score, (int, float)) and math.isfinite(score) for score in scores
        ):
            raise ValueError("Invalid reranker result")
        ranked = sorted(range(len(scores)), key=lambda i: -scores[i])
        return ranked if self.attention is not None else fuse_order(ranked, 0.6)

    def record(self, cookie, events):
        visitor = self.visitor(cookie)
        if visitor is None:
            raise ValueError("Missing experiment visitor")
        now = int(time.time())
        rows = []
        for token, kind in events:
            experiment, owner, expiry, request_id, note_idx, position, assigned, served, status = self.verify(token)
            if experiment not in EXPERIMENTS or owner != visitor or expiry < now:
                raise ValueError("Expired or mismatched experiment token")
            rows.append((experiment, visitor, request_id, note_idx, position, assigned, served,
                         status, now, now if kind == "click" else None))
        with closing(self.connect()) as db, db:
            db.executemany("""
                INSERT INTO impressions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(experiment, visitor, request_id, note_idx) DO UPDATE SET
                    clicked_at = COALESCE(impressions.clicked_at, excluded.clicked_at)
            """, rows)


def main():
    parser = argparse.ArgumentParser(description="Summarize recommendation A/B impressions and clicks")
    parser.add_argument("database", type=Path)
    parser.add_argument("--experiment", choices=EXPERIMENTS, default=EXPERIMENT)
    args = parser.parse_args()
    with closing(sqlite3.connect(args.database.resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("""
            SELECT assigned, COUNT(DISTINCT visitor) AS browsers, COUNT(*) AS impressions,
                   COUNT(clicked_at) AS clicks, SUM(served != assigned) AS fallback_impressions,
                   ROUND(1.0 * COUNT(clicked_at) / COUNT(*), 6) AS ctr
            FROM impressions WHERE experiment = ? GROUP BY assigned ORDER BY assigned
        """, (args.experiment,))
        print(json.dumps([dict(row) for row in rows], indent=2))


if __name__ == "__main__":
    main()
