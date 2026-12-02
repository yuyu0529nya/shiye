"""Time boundaries and recorded-click snapshots for recommendation trends."""

from __future__ import annotations

from itertools import islice

BUCKET_SECONDS = 300
WINDOW_SECONDS = 3600
TREND_POOL = 1200
COLD_TOP_N = 100
COLD_PROTECTED_PREFIX = 10


def cold_fallback_order(current, recent, excluded, *, depth=COLD_TOP_N, protected=COLD_PROTECTED_PREFIX):
    """Fill the cold fallback below its protected head while preserving its size."""
    head = current[:protected]
    seen = set(head).union(excluded)
    capacity = max(0, min(len(current), depth) - len(head))
    additions = tuple(islice((note for note in recent if note not in seen), capacity))
    return list(dict.fromkeys((*head, *additions, *current)))[:len(current)]


def initialize_click_timing(db):
    db.executescript("""
        BEGIN;
        CREATE TABLE IF NOT EXISTS recommendation_click_times (
            user_idx INTEGER NOT NULL, request_id INTEGER NOT NULL, note_idx INTEGER NOT NULL, click_ms INTEGER NOT NULL,
            PRIMARY KEY(user_idx, request_id, note_idx, click_ms)
        ) WITHOUT ROWID;
        CREATE INDEX IF NOT EXISTS recommendation_click_times_window
            ON recommendation_click_times(click_ms, note_idx, user_idx);
        CREATE TRIGGER IF NOT EXISTS delete_recommendation_click_times
        AFTER DELETE ON behaviors WHEN OLD.scene = 'rec'
        BEGIN
            DELETE FROM recommendation_click_times
            WHERE user_idx = OLD.user_idx AND request_id = OLD.request_id AND note_idx = OLD.note_idx;
        END;
        COMMIT;
    """)


def record_click_time(db, user_idx, request_id, note_idx, click_ms):
    db.execute("""
        INSERT INTO recommendation_click_times (user_idx, request_id, note_idx, click_ms)
        VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING
    """, (user_idx, request_id, note_idx, click_ms))


def recommendation_trend_snapshot(db, reference_ms):
    bucket_ms = BUCKET_SECONDS * 1000
    cutoff_ms = reference_ms // bucket_ms * bucket_ms
    leaders = db.execute("""
        SELECT note_idx, count(DISTINCT user_idx) AS users
        FROM recommendation_click_times
        WHERE click_ms >= ? AND click_ms < ?
        GROUP BY note_idx
        ORDER BY users DESC, note_idx
        LIMIT ?
    """, (cutoff_ms - WINDOW_SECONDS * 1000, cutoff_ms, TREND_POOL))
    return cutoff_ms, dict(leaders)
