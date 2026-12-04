"""Verify and score a Qilin exposure-ranking CSV against the public test files."""

from __future__ import annotations

import argparse
import csv
import json
from math import isfinite
from pathlib import Path

import duckdb

from backend.offline.evaluate_qilin_bm25 import SCENES, load_examples, metrics


def evaluate_scores(path, examples, start):
    assigned = [{} for _ in examples]
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"qid", "pid", "score"}.issubset(reader.fieldnames or ()):
            raise ValueError("Expected qid, pid and score columns")
        for row in reader:
            qid, note, score = int(row["qid"]), int(row["pid"]), float(row["score"])
            offset = qid - start
            if not 0 <= offset < len(assigned):
                raise ValueError(f"Score for request outside the evaluation range: {qid}")
            if not isfinite(score) or note in assigned[offset]:
                raise ValueError(f"Non-finite or duplicate score for request {qid}, candidate {note}")
            assigned[offset][note] = score

    ranks = []
    for qid, ((_, candidates, labels), predictions) in enumerate(zip(examples, assigned, strict=True), start):
        if predictions.keys() != set(candidates):
            raise ValueError(f"Scores must match the complete official candidate set for request {qid}")
        # The original candidate order breaks ties.
        ranks.append((sorted(candidates, key=predictions.__getitem__, reverse=True), set(labels)))
    return metrics(ranks), sum(map(len, assigned))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--qrels-dir", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--scene", choices=SCENES, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    args = parser.parse_args()
    with duckdb.connect() as connection:
        rows = load_examples(connection, args.data_dir, args.qrels_dir, args.scene, preserve_candidate_order=True)
    stop = len(rows) if args.stop is None else args.stop
    if not 0 <= args.start < stop <= len(rows):
        parser.error(f"Expected 0 <= start < stop <= {len(rows)}")
    measured, candidates = evaluate_scores(args.scores, rows[args.start:stop], args.start)
    print(json.dumps(dict(scene=args.scene, start=args.start, stop=stop, requests=stop - args.start,
                          candidates=candidates, metrics=measured), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
