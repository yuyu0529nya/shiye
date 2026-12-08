"""Measure the incremental effect of covers after complete text and image replays."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import duckdb

from backend.offline.evaluate_qilin_bm25 import load_examples, metrics
from backend.offline.evaluate_qilin_rec_qwen4 import (
    input_digest, move_head, order_scores, paired_interval, reciprocal_rank,
)
from backend.online.qwen4_reranker import fuse_order


def read_scores(path, mode, count):
    with closing(sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as db:
        stamp = json.loads(db.execute("SELECT config FROM run WHERE id=1").fetchone()[0])
        rows = db.execute("SELECT qid, status, ranking, with_image FROM results ORDER BY qid").fetchall()
    if stamp.pop("mode") != mode or [row[0] for row in rows] != list(range(count)):
        raise ValueError(f"Incomplete or misaligned {mode} replay")
    return stamp, rows


def compare(examples, baseline, users, text, image, weight):
    results = {"all": [], "with_successful_image": []}
    text_only_success = 0
    for qid, (text_row, image_row) in enumerate(zip(text, image, strict=True)):
        clicked = set(examples[qid][2])
        first = move_head(baseline[qid], fuse_order(json.loads(text_row[2]), weight))
        second = move_head(baseline[qid], fuse_order(json.loads(image_row[2]), weight))
        delta = (users[qid], reciprocal_rank(second, clicked) - reciprocal_rank(first, clicked))
        results["all"].append(delta)
        if text_row[1] == image_row[1] == "scored" and image_row[3]:
            results["with_successful_image"].append(delta)
        elif text_row[1] == "scored":
            text_only_success += 1
    report = {"text_scored_without_paired_image": text_only_success}
    for name, rows in results.items():
        gains = [delta for _, delta in rows]
        report[name] = {
            "requests": len(rows),
            "mrr_delta_image_minus_text": sum(gains) / len(gains) if gains else None,
            "delta_95_user_interval": paired_interval(rows) if gains else None,
            "improved": sum(delta > 0 for delta in gains),
            "regressed": sum(delta < 0 for delta in gains),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "qrels-dir", "bert-scores", "image", "text", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--qwen2vl-scores", type=Path)
    parser.add_argument("--weight", type=float, default=0.6)
    args = parser.parse_args()
    if not 0 <= args.weight <= 1:
        parser.error("Invalid Qwen4 ranking weight")
    with duckdb.connect(config={"threads": "4"}) as db:
        examples = load_examples(db, args.data_dir, args.qrels_dir, "recommendation", preserve_candidate_order=True)
        shard, = (args.data_dir / "recommendation_test").glob("train-*.parquet")
        users = [row[0] for row in db.execute(
            "SELECT user_idx FROM read_parquet(?, file_row_number=true) ORDER BY file_row_number", [str(shard)]
        ).fetchall()]
    baseline = order_scores(args.bert_scores, examples)
    stamp_text, text = read_scores(args.text, "text", len(examples))
    stamp_image, image = read_scores(args.image, "image", len(examples))
    image_index = stamp_image.pop("media_index_sha256")
    image_cache = stamp_image.pop("image_cache_sha256", None)
    stamp_text.pop("media_index_sha256")
    expected = {"bert_scores_sha256": input_digest(args.bert_scores), "test_sha256": input_digest(shard),
                "qrels_sha256": input_digest(args.qrels_dir / "recommendation.test.qrels.csv")}
    if stamp_text != stamp_image or any(stamp_text.get(key) != value for key, value in expected.items()):
        raise ValueError("Replays must use the same model, code, candidates, and labels")
    report = dict(stamp_text, image_index_sha256=image_index, image_cache_sha256=image_cache, qwen4_weight=args.weight,
                  image_vs_text=compare(examples, baseline, users, text, image, args.weight))
    if args.qwen2vl_scores:
        qwen2vl = order_scores(args.qwen2vl_scores, examples[:1000])
        clicked = [row[2] for row in examples[:1000]]
        report["first_1000_qwen2vl"] = {
            "score_sha256": input_digest(args.qwen2vl_scores),
            "metrics": metrics(list(zip(qwen2vl, clicked, strict=True))),
        }
    temporary = args.output.with_suffix(".tmp")
    encoded = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    temporary.write_text(encoded, encoding="utf-8")
    temporary.replace(args.output)
    print(encoded, end="", flush=True)


if __name__ == "__main__":
    main()
