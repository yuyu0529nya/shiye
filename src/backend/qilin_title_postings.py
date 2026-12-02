"""Read bounded title-phrase candidates from a precomputed SQLite index."""

from __future__ import annotations

import heapq
import sqlite3
import struct
from collections import defaultdict
from contextlib import closing
from pathlib import Path


POSTING = struct.Struct("<qd")


class TitlePostings:
    def __init__(self, path: Path, expected_notes: int):
        self.uri = path.resolve(strict=True).as_uri() + "?mode=ro"
        with closing(sqlite3.connect(self.uri, uri=True)) as db:
            notes, self.depth = db.execute("SELECT notes, depth FROM index_info").fetchone()
        if notes != expected_notes or self.depth < 1:
            raise ValueError("Title phrase index does not match the serving catalog")

    def backfill(self, phrases, strict, limit):
        if not phrases or not limit:
            return []
        keys = [phrase[1:-1] for phrase in phrases]
        slots = ",".join("?" for _ in keys)
        seen = {note for note, _, _ in strict}
        scores = defaultdict(float)
        with closing(sqlite3.connect(self.uri, uri=True, timeout=8)) as db:
            rows = db.execute(f"SELECT packed FROM phrases WHERE phrase IN ({slots}) ORDER BY phrase", keys)
            for (packed,) in rows:
                for note, value in POSTING.iter_unpack(packed):
                    if note not in seen:
                        scores[note] += value
        selected = heapq.nsmallest(limit, scores.items(), key=lambda row: (-row[1], row[0]))
        return [(note, score, "") for note, score in selected]
