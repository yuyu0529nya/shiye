"""Prepare chronological Qilin exposure groups and unchanged BERT test shortlists."""

import argparse
from collections import Counter
from contextlib import ExitStack, closing
import json
from pathlib import Path
import random
import re
import sqlite3

import duckdb

from backend.offline.evaluate_qilin_bm25 import load_examples
from backend.offline.evaluate_qilin_rec_qwen4 import input_digest, order_scores
from backend.online.qwen4_attention import attention_prompt, clean, pack_request


SEED = 20261208
SHARD = "recommendation_test/train-00000-of-00001.parquet"
QRELS = "recommendation.test.qrels.csv"
ALLOWED_GPUS = (0, 1, 4, 7)
TERM = re.compile(r"[\u4e00-\u9fff]|[a-z0-9]+", re.I)


def train_events(db, training, ceiling):
    return db.execute(
        """
        WITH exposure AS (
            SELECT request_idx, user_idx, query, recent_clicked_note_idxs AS history,
                   rec_result_details_with_idx AS items,
                   list_min(list_transform(items, x -> x.request_timestamp)) AS started,
                   list_max(list_transform(items, x -> x.request_timestamp)) AS ended
            FROM read_parquet(?)
        )
        SELECT * FROM exposure
        WHERE ended <= ? AND list_has(list_transform(items, x -> x.click), 1)
          AND list_has(list_transform(items, x -> x.click), 0)
        ORDER BY started, ended, user_idx, request_idx
        """,
        [str(training), ceiling],
    ).fetchall()


def eval_events(db, data, qrels, scores):
    rows = load_examples(db, data, qrels, "recommendation", preserve_candidate_order=True)
    baseline = order_scores(scores, rows)
    context = db.execute(
        """
        SELECT user_idx, recent_clicked_note_idxs
        FROM read_parquet(?, file_row_number=true) ORDER BY file_row_number
        """,
        [str(data / SHARD)],
    ).fetchall()
    return [(u, q, h, ranked, sorted(set(truth)))
            for (q, _, truth), (u, h), ranked in zip(rows, context, baseline, strict=True)]


def get_notes(db, wanted):
    notes = {}
    ordered = sorted(wanted)
    for offset in range(0, len(ordered), 900):
        ids = ordered[offset:offset + 900]
        sql = "SELECT note_idx,title,body FROM notes WHERE note_idx IN (" + ",".join("?" for _ in ids) + ")"
        notes.update((note, (clean(title, 42), clean(body, 76))) for note, title, body in db.execute(sql, ids))
    return notes


def sample_exposures(query, history, items, notes, rng):
    exposures = sorted(items, key=lambda item: (item["position"] or 0, item["note_idx"]))
    clicked = {item["note_idx"] for item in exposures if item["click"] == 1}
    positive = sorted(clicked.intersection(notes))
    if not positive:
        return [], []
    if len(positive) > 5:
        positive = rng.sample(positive, 5)
    negatives = list(dict.fromkeys(item["note_idx"] for item in exposures
                    if item["click"] == 0 and item["note_idx"] in notes and item["note_idx"] not in clicked))
    interest = set(TERM.findall(clean(query, 120) + " " + " ".join(notes.get(note, ("", ""))[0]
                                                                 for note in (history or [])[:3])))
    by_overlap = sorted(negatives, key=lambda note: -len(interest.intersection(TERM.findall(" ".join(notes[note])))))
    chosen = list(dict.fromkeys(negatives[:3] + by_overlap[:3]))
    remain = [note for note in negatives if note not in chosen]
    chosen.extend(rng.sample(remain, min(len(remain), 10 - len(positive) - len(chosen))) if
                  10 - len(positive) > len(chosen) else [])
    return positive + chosen[:10 - len(positive)], positive


def write_prompt(out, qid, passages):
    out.write(pack_request(qid, passages))


def prompt(query, history, presented, notes):
    titles = [notes[note][0] for note in (history or [])[:3] if note in notes]
    return attention_prompt(query, titles, [notes[note] for note in presented])


def write_split(target, name, records, notes):
    counts = Counter()
    with ExitStack() as stack:
        files = [stack.enter_context((target / f"{name}-{gpu}.bin").open("wb")) for gpu in ALLOWED_GPUS]
        metadata = stack.enter_context((target / f"{name}.jsonl").open("w"))
        for qid, (user, query, history, baseline, relevant) in enumerate(records):
            rng = random.Random(SEED + qid)
            fit = name == "fit"
            if fit:
                baseline, relevant = sample_exposures(query, history, baseline, notes, rng)
                if not relevant or all(note in relevant for note in baseline):
                    counts["unusable_fit"] += 1
                    continue
            candidates = baseline[:10]
            if any(note not in notes for note in candidates):
                raise ValueError(f"Missing {name} notes on request {qid}")
            presented = list(candidates)
            rng.shuffle(presented)
            mask = [int(note in relevant) for note in presented]
            record = dict(qid=qid, user=user, baseline=baseline, presented=presented,
                          clicks=relevant, labels=mask)
            metadata.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            if len(presented) < 2:
                counts["ineligible"] += 1
                continue
            write_prompt(files[qid % len(files)], qid, prompt(query, history, presented, notes))
            counts["scored"] += 1
            counts["candidate_exposures"] += len(presented)
            counts["clicks_in_subset"] += sum(mask)
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--qrels", type=Path, required=True)
    parser.add_argument("--bert-scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frozen = json.loads((args.prior / "dev/manifest.json").read_text())
    assert frozen["last_bert_train_end"] < frozen["first_dev_start"] <= frozen["last_dev_end"] < frozen["first_public_exposure"]
    with closing(duckdb.connect(config={"threads": "6"})) as db:
        train = train_events(db, args.training, frozen["last_bert_train_end"])
        dev = eval_events(db, args.prior / "dev/datasets", args.prior / "dev/qrels",
                          args.prior / "dev/bert-scores.csv")
        test = eval_events(db, args.prior / "datasets", args.qrels, args.bert_scores)
    last_training = max(row[-1] for row in train)
    assert last_training < frozen["first_dev_start"] and len(dev) == 308 and len(test) == 11115
    test_hash = input_digest(args.prior / "datasets" / SHARD)
    assert test_hash == frozen["official_test_sha256"]
    fit = [(u, q, h, exposures, None) for _, u, q, h, exposures, _, _ in train]
    wanted = {item["note_idx"] for _, _, _, items, _ in fit for item in items}
    wanted.update(note for records in (dev, test) for _, _, _, ranked, _ in records for note in ranked[:10])
    wanted.update(note for records in (fit, dev, test) for _, _, history, _, _ in records for note in (history or [])[:3])
    with closing(sqlite3.connect(args.catalog.as_uri() + "?mode=ro", uri=True)) as catalog:
        notes = get_notes(catalog, wanted)
    args.output.mkdir(parents=True, exist_ok=True)
    splits = {name: write_split(args.output, name, rows, notes)
              for name, rows in (("dev", dev), ("fit", fit), ("test", test))}
    report = dict(splits=splits, raw_train_requests=len(train), first_train=min(row[-2] for row in train),
                  last_train=last_training, first_dev=frozen["first_dev_start"], last_dev=frozen["last_dev_end"],
                  first_public=frozen["first_public_exposure"], test_sha256=test_hash,
                  qrels_sha256=input_digest(args.qrels / QRELS),
                  training_sha256=input_digest(args.training), bert_sha256=input_digest(args.bert_scores),
                  inputs_sha256={path.name: input_digest(path) for path in sorted(args.output.glob("*"))
                                 if path.suffix in (".bin", ".jsonl")})
    pending = args.output / "manifest.pending"
    pending.write_text(json.dumps(report, indent=2) + "\n")
    pending.replace(args.output / "manifest.json")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
