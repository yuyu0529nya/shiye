"""Replay the Qilin BM25 exposure-ranking baseline from the public Parquet release.

Ranking and metric conventions follow RED-Search/Qilin's BM25Evaluator at
299c02667e1dc98dd8e62aa5e13a8e04a9d0363b. The public notes table is adapted to
title + body text, and recommendation uses the released pseudo-query.

Run from the repository root with PYTHONPATH=src and
--qrels-dir pointing to RED-Search/Qilin's datasets directory. Install
rank-bm25 alongside the project's DuckDB and NumPy dependencies. The
optional Jieba comparison also needs jieba.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
from rank_bm25 import BM25Okapi


SCENES = {
    "search": ("search_results", "search_result_details_with_idx"),
    "recommendation": ("rec_results", "rec_result_details_with_idx"),
}
PAPER_MRR_MAP = {
    "search": {"MRR@10": 0.3388, "MRR@100": 0.3467, "MAP@10": 0.2399, "MAP@100": 0.3139},
    "recommendation": {"MRR@10": 0.5379, "MRR@100": 0.5418, "MAP@10": 0.3933, "MAP@100": 0.4634},
}
CUTOFFS = (10, 100)


def load_examples(connection, data_dir, qrels_dir, scene, *, preserve_candidate_order=False):
    candidates, exposures = SCENES[scene]
    files = sorted((data_dir / f"{scene}_test").glob("train-*.parquet"))
    if len(files) != 1:
        raise ValueError(f"Expected one public test shard for {scene}, got {len(files)}")

    # The published qrels use zero-based row positions instead of request IDs.
    examples = connection.execute(
        f"""
        SELECT query, {candidates}, list_transform(
            list_filter({exposures}, x -> x.click = 1), x -> x.note_idx
        ) AS clicks
        FROM read_parquet(?, file_row_number = true)
        ORDER BY file_row_number
        """,
        [str(files[0])],
    ).fetchall()
    qrels_path = qrels_dir / f"{scene}.test.qrels.csv"
    positives = {}
    with qrels_path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            positives.setdefault(int(row["qid"]), []).append(int(row["pid"]))
    if set(positives) != set(range(len(examples))):
        raise ValueError(f"{qrels_path} does not cover the published test rows")

    rows = []
    for qid, (query, candidates, clicks) in enumerate(examples):
        relevant = positives[qid]
        if set(relevant) != set(clicks) or not set(relevant).issubset(candidates):
            raise ValueError(f"{scene} row {qid} has misaligned labels or candidates")
        ordered = list(dict.fromkeys(candidates)) if preserve_candidate_order else list(set(candidates))
        rows.append((query, ordered, relevant))
    return rows


def load_texts(connection, data_dir, note_ids, *, separator=" "):
    if not note_ids:
        return {}
    shards = sorted((data_dir / "notes").glob("train-*.parquet"))
    # Scanning a temporary relation also supports training-size sets of note IDs.
    with TemporaryDirectory() as scratch:
        wanted = Path(scratch) / "note-ids.csv"
        np.savetxt(wanted, np.fromiter(note_ids, dtype=np.int64, count=len(note_ids)), fmt="%d")
        records = connection.execute(
            """
            SELECT notes.note_idx, coalesce(note_title, '') || ? || coalesce(note_content, '')
            FROM read_parquet(?) notes
            SEMI JOIN read_csv(?, header=false, columns={'note_idx': 'BIGINT'}) wanted USING (note_idx)
            """,
            [separator, [str(shard) for shard in shards], str(wanted)],
        ).fetchall()
    texts = dict(records)
    if len(records) != len(texts) or texts.keys() != note_ids:
        missing = len(note_ids.difference(texts))
        raise ValueError(f"Expected one text per candidate, {missing} note IDs are missing")
    return texts


def rank(query_tokens, candidates, notes):
    documents = [notes[note_id] for note_id in candidates]
    scores = BM25Okapi(documents).get_scores(query_tokens)
    # Keep the upstream integer-set candidate order and NumPy tie handling.
    return [candidates[index] for index in np.argsort(scores)[::-1][:max(CUTOFFS)]]


def metrics(rankings):
    scores = {}
    for k in CUTOFFS:
        mrr = map_sum = recall = precision = 0.0
        for ranked, positives in rankings:
            hits = [i for i, item in enumerate(ranked[:k], 1) if item in positives]
            if hits:
                mrr += 1 / hits[0]
                # Match the released evaluator's truncated denominator.
                map_sum += sum(i / place for i, place in enumerate(hits, 1)) / min(len(positives), k)
            recall += len(hits) / len(positives)
            precision += len(hits) / k
        scores.update({
            f"MRR@{k}": mrr / len(rankings),
            f"MAP@{k}": map_sum / len(rankings),
            f"Recall@{k}": recall / len(rankings),
            f"Precision@{k}": precision / len(rankings),
        })
    return scores


def evaluate(connection, data_dir, qrels_dir, tokenizer):
    examples = {
        scene: load_examples(connection, data_dir, qrels_dir, scene) for scene in SCENES
    }
    note_ids = {
        note_id for rows in examples.values() for _, candidates, _ in rows for note_id in candidates
    }
    texts = load_texts(connection, data_dir, note_ids)
    if tokenizer == "jieba":
        import jieba

        # An all-empty title and body is represented by a space, as in the source converter.
        texts = {note_id: jieba.lcut(text) for note_id, text in texts.items()}
        tokenize = jieba.lcut
    else:
        # BM25Okapi treats a supplied string as a sequence of characters.
        tokenize = str

    results = {}
    for scene, rows in examples.items():
        rankings = [
            (rank(tokenize(query), candidates, texts), positives)
            for query, candidates, positives in rows
        ]
        paper = PAPER_MRR_MAP[scene]
        slices = {}
        for name, subset in (("full", rankings), ("first_1000", rankings[:1000])):
            measured = metrics(subset)
            slices[name] = {
                "requests": len(subset),
                "metrics": measured,
                "delta_from_paper": {key: measured[key] - value for key, value in paper.items()},
            }
        results[scene] = {"paper": paper, **slices}
    return {
        "tokenizer": tokenizer,
        "numpy_version": np.__version__,
        "scored_candidate_notes": len(texts),
        "scenes": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("datasets"))
    parser.add_argument("--qrels-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", choices=("char", "jieba"), default="char")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    with duckdb.connect() as connection:
        result = evaluate(connection, args.data_dir, args.qrels_dir, args.tokenizer)
    report = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
