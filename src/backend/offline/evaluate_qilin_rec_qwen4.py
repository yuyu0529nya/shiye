"""Replay Qwen4 on the BERT shortlist of every public Qilin recommendation request."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
import csv
import hashlib
import json
from pathlib import Path
from queue import SimpleQueue
import sqlite3
from tempfile import TemporaryDirectory
import time

import duckdb
import numpy as np

from backend.online import qwen4_reranker
from backend.offline.evaluate_qilin_bm25 import load_examples, load_texts, metrics
from backend.online.note_media import NoteMedia
from backend.online.qwen4_reranker import InvalidRanking, Qwen4Reranker, cover_sheet, fuse_order


def input_digest(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def order_scores(path: Path, rows, start: int = 0):
    grouped = [{} for _ in rows]
    with path.open(encoding="utf-8", newline="") as stream:
        for record in csv.DictReader(stream):
            qid, note, score = int(record["qid"]), int(record["pid"]), float(record["score"])
            if not start <= qid < start + len(rows):
                continue
            scores = grouped[qid - start]
            if note in scores or not np.isfinite(score):
                raise ValueError(f"Invalid reference scores for request {qid}")
            scores[note] = score
    rankings = []
    for qid, ((_, candidates, _), scores) in enumerate(zip(rows, grouped, strict=True), start):
        if scores.keys() != set(candidates):
            raise ValueError(f"Reference scores do not cover the same candidates for request {qid}")
        rankings.append(sorted(candidates, key=scores.__getitem__, reverse=True))
    return rankings


def request_cover(qid, rows, references, paths):
    _, history, _ = rows[qid]
    return cover_sheet([paths.get(note) for note in history], [paths.get(note) for note in references[qid][:10]])


def cache_identity(metadata):
    return {name: metadata[name] for name in (
        "test_sha256", "bert_scores_sha256", "media_index_sha256", "scorer_sha256",
    )}


def build_image_cache(destination, rows, references, paths, metadata):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".qwen4-images-", dir=destination.parent) as temp:
        target = Path(temp) / destination.name
        with closing(sqlite3.connect(target)) as db, ThreadPoolExecutor(max_workers=6) as pool:
            db.executescript("""
                CREATE TABLE manifest (config TEXT NOT NULL);
                CREATE TABLE covers (qid INTEGER PRIMARY KEY, image TEXT);
            """)
            with db:
                db.execute("INSERT INTO manifest VALUES (?)", [json.dumps(cache_identity(metadata), sort_keys=True)])
            for start in range(0, len(rows), 96):
                qids = range(start, min(start + 96, len(rows)))
                images = list(pool.map(lambda qid: request_cover(qid, rows, references, paths), qids))
                with db:
                    db.executemany("INSERT INTO covers VALUES (?, ?)", zip(qids, images, strict=True))
                if start % 960 == 0:
                    print(f"Prepared {start + len(images)}/{len(rows)} image inputs", flush=True)
            counts = db.execute("SELECT COUNT(*), COUNT(image) FROM covers").fetchone()
            if counts[0] != len(rows) or not counts[1]:
                raise ValueError("Incomplete image input cache")
        target.replace(destination)
    print(json.dumps({"requests": counts[0], "with_image": counts[1], "cache": str(destination)}), flush=True)


def open_image_cache(path, metadata, expected):
    with closing(sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as db:
        manifest = json.loads(db.execute("SELECT config FROM manifest").fetchone()[0])
        coverage = db.execute("SELECT COUNT(*), MIN(qid), MAX(qid) FROM covers").fetchone()
        if manifest != cache_identity(metadata) or coverage != (expected, 0, expected - 1):
            raise ValueError("Image cache belongs to different inputs or has incomplete coverage")
    return input_digest(path)


def evaluate(args, rows, references, notes, paths, metadata):
    clients = SimpleQueue()
    for port in args.ports:
        clients.put(Qwen4Reranker(port, args.timeout))

    def score(task):
        qid, image = task
        query, _, _ = rows[qid]
        candidates = references[qid][:10]
        if len(candidates) < 2 or not (query or "").strip():
            return qid, "ineligible", "[]", 0.0, False
        start = time.perf_counter()
        if args.mode == "image" and not args.image_cache:
            image = request_cover(qid, rows, references, paths)
        if args.mode == "image" and image is None:
            return qid, "no_cover", "[]", 0.0, False
        client = clients.get()
        try:
            order = client.rank(query.strip()[:200], [notes[note] for note in candidates], image)
            return qid, "scored", json.dumps(order), time.perf_counter() - start, bool(image)
        except InvalidRanking:
            return qid, "invalid_ranking", "[]", time.perf_counter() - start, bool(image)
        except (OSError, ValueError) as error:
            return qid, type(error).__name__, "[]", time.perf_counter() - start, bool(image)
        finally:
            clients.put(client)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cache = closing(sqlite3.connect(args.image_cache.resolve().as_uri() + "?mode=ro", uri=True)) if args.image_cache else nullcontext()
    with closing(sqlite3.connect(args.output)) as db, cache as images:
        db.execute("CREATE TABLE IF NOT EXISTS run (id INTEGER PRIMARY KEY CHECK(id = 1), config TEXT NOT NULL)")
        db.execute("""CREATE TABLE IF NOT EXISTS results (
            qid INTEGER PRIMARY KEY, status TEXT NOT NULL, ranking TEXT NOT NULL, seconds REAL NOT NULL,
            with_image INTEGER NOT NULL
        )""")
        identity = json.dumps(metadata, sort_keys=True)
        with db:
            db.execute("INSERT OR IGNORE INTO run VALUES (1, ?)", [identity])
        if db.execute("SELECT config FROM run WHERE id = 1").fetchone()[0] != identity:
            raise ValueError("This output already belongs to a different model, input, or mode")
        if args.retry_failed:
            with db:
                db.execute("DELETE FROM results WHERE status NOT IN ('scored', 'ineligible', 'no_cover', 'invalid_ranking')")
        complete = {qid for (qid,) in db.execute("SELECT qid FROM results")}
        missing = [qid for qid in range(args.start, args.stop) if qid not in complete]
        width = 3 * len(args.ports)
        with ThreadPoolExecutor(max_workers=len(args.ports)) as pool:
            for offset in range(0, len(missing), width):
                qids = missing[offset:offset + width]
                inputs = {}
                if images is not None:
                    placeholders = ",".join("?" for _ in qids)
                    inputs = dict(images.execute(f"SELECT qid, image FROM covers WHERE qid IN ({placeholders})", qids))
                batch = list(pool.map(score, ((qid, inputs.get(qid)) for qid in qids)))
                with db:
                    db.executemany("INSERT INTO results VALUES (?, ?, ?, ?, ?)", batch)
                if offset % (width * 10) == 0:
                    print(f"{args.mode}: {min(len(complete) + offset + width, len(complete) + len(missing))}"
                          f"/{args.stop - args.start}", flush=True)
        return db.execute("SELECT * FROM results WHERE qid >= ? AND qid < ? ORDER BY qid",
                          (args.start, args.stop)).fetchall()


def reciprocal_rank(ranking, clicked):
    return next((1 / rank for rank, note in enumerate(ranking[:10], 1) if note in clicked), 0)


def move_head(baseline, order):
    return [baseline[i] for i in order] + baseline[len(order):]


def paired_interval(deltas):
    # Account for repeated requests from the same Qilin user.
    clusters = {}
    for user, delta in deltas:
        group = clusters.setdefault(user, [0.0, 0])
        group[0] += delta
        group[1] += 1
    summed, counts = np.asarray(list(clusters.values())).T
    rng = np.random.default_rng(20261207)
    draws = []
    for _ in range(2000):
        picks = rng.integers(0, len(clusters), len(clusters))
        draws.append(float(summed[picks].sum() / counts[picks].sum()))
    return np.percentile(draws, [2.5, 97.5]).tolist()


def summarize(records, rows, ranked, users, weight):
    groups = {label: [] for label in ("bert", "qwen4", "fusion")}
    deltas = []
    latencies = []
    for qid, status, raw, seconds, _ in records:
        baseline = ranked[qid]
        clicks = set(rows[qid][2])
        order = json.loads(raw)
        group_rankings = {
            "bert": baseline,
            "qwen4": move_head(baseline, order),
            "fusion": move_head(baseline, fuse_order(order, weight)),
        }
        for name, ranking in group_rankings.items():
            groups[name].append((ranking, clicks))
        deltas.append((users[qid], reciprocal_rank(group_rankings["fusion"], clicks) - reciprocal_rank(baseline, clicks)))
        if status == "scored":
            latencies.append(seconds)
    return {
        "requests": len(records),
        "counts": dict(Counter(record[1] for record in records)),
        "with_image": sum(record[4] for record in records),
        "scored_latency_seconds": dict(zip(("p50", "p95"), np.percentile(latencies, [50, 95]).tolist()))
        if latencies else None,
        "metrics": {label: metrics(rankings) for label, rankings in groups.items()},
        "fusion_mrr_delta_95_user_interval": paired_interval(deltas),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--qrels-dir", type=Path, required=True)
    parser.add_argument("--bert-scores", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--media-index", type=Path, required=True)
    parser.add_argument("--ports", type=int, nargs="+")
    parser.add_argument("--model-revision")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode", choices=("text", "image"), required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--retry-failed", action="store_true", help="Retry serving errors in an existing replay")
    parser.add_argument("--weight", type=float, default=0.6)
    image_options = parser.add_mutually_exclusive_group()
    image_options.add_argument("--prepare-images", type=Path, help="Prepare the full input cache without a running model")
    image_options.add_argument("--image-cache", type=Path, help="Use a verified image input cache")
    args = parser.parse_args()
    if (args.prepare_images or args.image_cache) and args.mode != "image":
        parser.error("Cover cache options require image mode")
    if args.prepare_images and (args.start != 0 or args.stop is not None):
        parser.error("Image preparation always covers the full test")
    if not args.prepare_images and (not args.output or not args.ports or not args.model_revision):
        parser.error("Replay requires --output, --ports and --model-revision")
    if args.image_cache and args.image_cache.resolve() == args.output.resolve():
        parser.error("The result database and image cache must be separate")
    if not 0 <= args.weight <= 1 or args.timeout <= 0 or any(not 1 <= port <= 65535 for port in args.ports or []):
        parser.error("Invalid weight, timeout, or serving port")
    with duckdb.connect(config={"threads": "6"}) as database:
        examples = load_examples(database, args.data_dir, args.qrels_dir, "recommendation", preserve_candidate_order=True)
        shard, = (args.data_dir / "recommendation_test").glob("train-*.parquet")
        attrs = database.execute(
            "SELECT recent_clicked_note_idxs, user_idx FROM read_parquet(?, file_row_number = true) ORDER BY file_row_number",
            [str(shard)],
        ).fetchall()
        references = order_scores(args.bert_scores, examples)
        rows = [(query, tuple((history or [])[:3]), clicks)
                for (query, _, clicks), (history, _) in zip(examples, attrs, strict=True)]
        args.stop = len(rows) if args.stop is None else args.stop
        if not 0 <= args.start < args.stop <= len(rows):
            parser.error("Invalid public request range")
        wanted = {note for ranking in references[args.start:args.stop] for note in ranking[:10]}
        notes = None if args.prepare_images else load_texts(database, args.data_dir, wanted, separator="")
    media = NoteMedia(args.media_index, args.image_dir)
    if args.mode == "image" and not args.media_index.is_file():
        parser.error("Image replay requires the installed media index")
    paths = {}
    if args.mode == "image" and not args.image_cache:
        wanted.update(note for _, history, _ in rows[args.start:args.stop] for note in history)
        ids = sorted(wanted)
        for i in range(0, len(ids), 500):
            for note, (_, available) in media.lookup(ids[i:i + 500]).items():
                if available:
                    paths[note] = args.image_dir / available[0].removeprefix("/").removeprefix("image/")
    metadata = dict(
        model=args.model_revision, mode=args.mode, bert_scores_sha256=input_digest(args.bert_scores),
        test_sha256=input_digest(shard), qrels_sha256=input_digest(args.qrels_dir / "recommendation.test.qrels.csv"),
        scorer_sha256=input_digest(Path(qwen4_reranker.__file__)),
        media_index_sha256=input_digest(args.media_index) if args.mode == "image" else None,
    )
    if args.prepare_images:
        build_image_cache(args.prepare_images, rows, references, paths, metadata)
        return
    if args.image_cache:
        metadata["image_cache_sha256"] = open_image_cache(args.image_cache, metadata, len(rows))
    records = evaluate(args, rows, references, notes, paths, metadata)
    slices = {"requested_range": records}
    first_official = [record for record in records if record[0] < 1000]
    if first_official and len(first_official) < len(records):
        slices["first_1000"] = first_official
        slices["after_1000"] = [record for record in records if record[0] >= 1000]
    report = dict(metadata, start=args.start, stop=args.stop, weight=args.weight, results={
        name: summarize(part, rows, references, [user for _, user in attrs], args.weight)
        for name, part in slices.items()
    })
    destination = args.output.with_suffix(".json")
    pending = destination.with_suffix(".json.tmp")
    pending.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    pending.replace(destination)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
