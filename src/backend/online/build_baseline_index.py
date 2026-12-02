"""Build the text serving index from Qilin notes and training-only click exports."""

from __future__ import annotations

import argparse
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from backend.online.text_baseline import text_tokens


def load_notes(source, target, note_files):
    target.executescript("""
        CREATE TABLE notes (
            note_idx INTEGER PRIMARY KEY, title TEXT, body TEXT,
            accum_like_num INTEGER, accum_collect_num INTEGER, accum_comment_num INTEGER
        );
        CREATE VIRTUAL TABLE note_fts USING fts5(title, body, content='', tokenize='unicode61');
    """)
    total = 0
    for shard in note_files:
        rows = source.execute("""
            SELECT note_idx, coalesce(note_title, ''), coalesce(note_content, ''),
                   try_cast(accum_like_num AS BIGINT), try_cast(accum_collect_num AS BIGINT),
                   try_cast(accum_comment_num AS BIGINT)
            FROM read_parquet(?)
        """, [str(shard)])
        while batch := rows.fetchmany(8192):
            target.executemany("INSERT INTO notes VALUES(?, ?, ?, ?, ?, ?)", batch)
            target.executemany(
                "INSERT INTO note_fts(rowid, title, body) VALUES (?, ?, ?)",
                ((note, " ".join(text_tokens(title)), " ".join(text_tokens(body[:512])))
                 for note, title, body, *_ in batch),
            )
            total += len(batch)
        target.commit()
        print(f"{shard.name}: {total:,} notes indexed", flush=True)
    target.execute("INSERT INTO note_fts(note_fts) VALUES ('optimize')")
    return total


def prepare_training(source, train_dir, published):
    if published:
        search = str(train_dir / "search_train" / "*.parquet")
        rec = str(train_dir / "recommendation_train" / "*.parquet")
        profiles = str(train_dir / "user_feat" / "*.parquet")
        source.execute("""
            CREATE TEMP TABLE clicks AS
            SELECT user_idx, search_idx AS request_id, exposure.note_idx,
                   exposure.search_timestamp AS event_ts, cast(exposure.position AS INTEGER) AS click_position, 0 AS scene
            FROM read_parquet(?), unnest(search_result_details_with_idx) AS results(exposure)
            WHERE exposure.click = 1
            UNION ALL
            SELECT user_idx, request_idx, exposure.note_idx,
                   exposure.request_timestamp, cast(exposure.position AS INTEGER), 1
            FROM read_parquet(?), unnest(rec_result_details_with_idx) AS results(exposure)
            WHERE exposure.click = 1
        """, [search, rec])
        source.execute("""
            CREATE TEMP TABLE source_profiles AS
            SELECT user_idx, gender, age, platform, location,
                   try_cast(fans_num AS BIGINT), try_cast(follows_num AS BIGINT)
            FROM read_parquet(?)
        """, [profiles])
        source.execute("""
            CREATE TEMP TABLE source_queries AS
            SELECT query, count(*) AS uses FROM read_parquet(?)
            WHERE length(trim(query)) > 0 GROUP BY query
        """, [search])
    else:
        source.execute("""
            CREATE TEMP TABLE clicks AS
            SELECT *, 0 AS scene FROM read_parquet(?)
            UNION ALL
            SELECT *, 1 AS scene FROM read_parquet(?)
        """, [str(train_dir / "search-clicks.parquet"), str(train_dir / "rec-clicks.parquet")])
        source.execute("CREATE TEMP TABLE source_profiles AS SELECT * FROM read_parquet(?)",
                       [str(train_dir / "users.parquet")])
        source.execute("CREATE TEMP TABLE source_queries AS SELECT query, uses FROM read_parquet(?)",
                       [str(train_dir / "search-queries.parquet")])


def load_training(source, target, train_dir, published=False):
    prepare_training(source, train_dir, published)
    target.executescript("""
        CREATE TABLE profiles (
            user_idx INTEGER PRIMARY KEY, gender TEXT, age TEXT, platform TEXT, location TEXT,
            fans_num INTEGER, follows_num INTEGER
        );
        CREATE TABLE history (
            user_idx INTEGER, note_idx INTEGER, rank INTEGER, PRIMARY KEY(user_idx, rank)
        ) WITHOUT ROWID;
        CREATE TABLE edges (
            source_idx INTEGER, note_idx INTEGER, weight INTEGER, PRIMARY KEY(source_idx, note_idx)
        ) WITHOUT ROWID;
        CREATE TABLE popular(note_idx INTEGER PRIMARY KEY, weight INTEGER);
        CREATE TABLE queries(query TEXT PRIMARY KEY, uses INTEGER) WITHOUT ROWID;
        CREATE TABLE behaviors (
            user_idx INTEGER, scene TEXT, request_id INTEGER, note_idx INTEGER, query TEXT, ts INTEGER,
            click INTEGER, "like" INTEGER, collect INTEGER, comment INTEGER, share INTEGER,
            page_time REAL, PRIMARY KEY(user_idx, scene, request_id, note_idx)
        ) WITHOUT ROWID;
        CREATE INDEX behaviors_recent ON behaviors(user_idx, ts DESC);
        CREATE TABLE index_info(notes INTEGER, training_clicks INTEGER);
    """)
    target.executemany(
        "INSERT INTO profiles VALUES (?, ?, ?, ?, ?, ?, ?)",
        source.execute("SELECT * FROM source_profiles").fetchall(),
    )
    target.executemany(
        "INSERT INTO history VALUES (?, ?, ?)",
        source.execute("""
            WITH last_click AS (
                SELECT user_idx, note_idx, max(event_ts) AS last_ts FROM clicks GROUP BY 1, 2
            )
            SELECT user_idx, note_idx, row_number() OVER (
                PARTITION BY user_idx ORDER BY last_ts DESC, note_idx
            ) AS rank FROM last_click QUALIFY rank <= 20
        """).fetchall(),
    )
    target.executemany(
        "INSERT INTO edges VALUES (?, ?, ?)",
        source.execute("""
            WITH pairs AS (
                SELECT user_idx, note_idx, lag(note_idx) OVER (
                    PARTITION BY user_idx ORDER BY event_ts, scene, request_id, click_position, note_idx
                ) AS source_idx FROM clicks
            ), weighted AS (
                SELECT source_idx, note_idx, count(DISTINCT user_idx) AS weight
                FROM pairs WHERE source_idx <> note_idx GROUP BY 1, 2
            )
            SELECT * FROM weighted QUALIFY row_number() OVER (
                PARTITION BY source_idx ORDER BY weight DESC, note_idx
            ) <= 50
        """).fetchall(),
    )
    target.executemany(
        "INSERT INTO popular VALUES (?, ?)",
        source.execute("SELECT note_idx, count(*) FROM clicks GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT 2000").fetchall(),
    )
    target.executemany(
        "INSERT INTO queries VALUES (?, ?)",
        source.execute("SELECT query, uses FROM source_queries").fetchall(),
    )
    return source.execute("SELECT count(*) FROM clicks").fetchone()[0]


def build(assets, output, expected_notes, published=False):
    shards = sorted((assets / "notes").glob("*.parquet" if published else "train-*.parquet"))
    if not shards or output.exists():
        raise ValueError("Supply note shards and a new output path")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".index-build-", dir=output.parent) as staging:
        path = Path(staging) / output.name
        with duckdb.connect(config={"threads": "4"}) as source, closing(sqlite3.connect(path)) as target:
            target.execute("PRAGMA journal_mode = OFF")
            target.execute("PRAGMA synchronous = OFF")
            target.execute("PRAGMA cache_size = -131072")
            notes = load_notes(source, target, shards)
            if expected_notes is not None and notes != expected_notes:
                raise ValueError(f"Expected {expected_notes:,} notes, loaded {notes:,}")
            clicks = load_training(source, target, assets if published else assets / "train", published=published)
            if not clicks:
                raise ValueError("No training clicks loaded")
            target.execute("INSERT INTO index_info VALUES (?, ?)", (notes, clicks))
            target.commit()
            if target.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise ValueError("SQLite consistency check failed")
        # Publish the complete database without replacing another build's live file.
        os.link(path, output)
    print(f"Ready: {notes:,} notes, {clicks:,} training clicks → {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--assets", type=Path, help="Notes and prepared training Parquet files")
    inputs.add_argument("--data-dir", type=Path, help="Published Qilin Parquet folders")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-notes", type=int)
    args = parser.parse_args()
    build(args.data_dir or args.assets, args.output, args.expected_notes, published=args.data_dir is not None)
