"""Reproduce the two-round Qilin BERT recommendation reranker on public data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import duckdb
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from backend.offline.evaluate_qilin_bm25 import load_examples, load_texts, metrics


SEED = 20261204
TEST_SHARD = "recommendation_test/train-00000-of-00001.parquet"
QRELS = "recommendation.test.qrels.csv"


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def write_report(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    pending.replace(path)


def load_training(connection, data_dir, cutoff):
    train_path = str(data_dir / "recommendation_train/*.parquet")
    available = connection.execute(
        """
        WITH history AS (
            SELECT query, user_idx, recent_clicked_note_idxs,
                   list_distinct(list_transform(list_filter(rec_result_details_with_idx, x -> x.click=1), x -> x.note_idx)) AS clicked,
                   list_distinct(list_transform(list_filter(rec_result_details_with_idx, x -> x.click=0), x -> x.note_idx)) AS missed,
                   list_min(list_transform(rec_result_details_with_idx, x -> x.request_timestamp)) AS started,
                   list_max(list_transform(rec_result_details_with_idx, x -> x.request_timestamp)) AS ended
            FROM read_parquet(?)
        )
        SELECT * FROM history
        WHERE ended < ? AND len(clicked)>0
          AND len(list_filter(missed, id -> NOT list_contains(clicked, id)))>0
        ORDER BY started,ended,user_idx,query
        """,
        [train_path, cutoff],
    ).fetchall()
    if not available:
        raise ValueError("The training shard has no requests with usable positives and negatives before the test.")
    boundary = available[int(len(available) * .88)][-2]
    early = [row for row in available if row[-1] < boundary]
    later = [row for row in available if row[-2] >= boundary]
    last_train = max(row[-1] for row in early)
    assert last_train < min(row[-2] for row in later) and max(row[-1] for row in later) < cutoff
    fit = [(q, sorted(pos), sorted(set(neg) - set(pos))) for q, _, _, pos, neg, _, _ in early]
    dev = [(q, sorted(set(pos + neg)), set(pos)) for q, _, _, pos, neg, _, _ in later]
    identity = dict(training_requests=len(fit), selection_requests=len(dev), last_train_end=last_train)
    return fit, dev[::max(1, len(dev) // 400)][:400], identity


class BertCrossEncoder(nn.Module):
    def __init__(self, encoder_dir):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_dir, local_files_only=True, attn_implementation="sdpa")
        self.head = nn.Linear(self.encoder.config.hidden_size, 1)

    def forward(self, batch):
        return self.head(self.encoder(**batch).last_hidden_state[:, 0]).view(-1)


def encode(tokenizer, phrases):
    return tokenizer(phrases, padding=True, truncation=True, max_length=512,
                     pad_to_multiple_of=8, return_tensors="pt").to("cuda")


def phrase(query, passage):
    return f"{query or ''} [SEP] {passage}"


@torch.inference_mode()
def evaluate(model, tokenizer, texts, requests, microbatch, output=None):
    model.eval()
    scores = {}
    pending = []

    def flush():
        pending.sort(key=lambda row: min(len(row[3]), 512))
        for offset in range(0, len(pending), microbatch):
            group = pending[offset:offset + microbatch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                values = model(encode(tokenizer, [row[3] for row in group])).float().cpu().tolist()
            for (qid, position, note, _), value in zip(group, values, strict=True):
                scores.setdefault(qid, []).append((position, note, value))
        pending.clear()

    for qid, (query, candidates, _) in enumerate(requests):
        pending.extend((qid, position, note, phrase(query, texts[note]))
                       for position, note in enumerate(candidates))
        if len(pending) >= microbatch * 16:
            flush()
    flush()
    rankings = [
        ([note for _, note, _ in sorted(scores[qid], key=lambda row: (-row[2], row[0]))], truth)
        for qid, (_, _, truth) in enumerate(requests)
    ]
    if output:
        pending_file = output.with_suffix(".pending")
        with pending_file.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("qid", "pid", "score"))
            writer.writerows((qid, note, value) for qid, group in sorted(scores.items())
                             for _, note, value in group)
        pending_file.replace(output)
    return metrics(rankings)


def train_round(encoder_dir, tokenizer, texts, fit, dev, output, *, seed, microbatch, rate, warm_start=None):
    from torch_optimizer import Lamb

    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = BertCrossEncoder(encoder_dir).cuda()
    optimizer = Lamb(model.parameters(), lr=rate, weight_decay=0.)
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, total_iters=10)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "bert-cross.pt"
    history = []

    def select(step):
        metrics_at_step = evaluate(model, tokenizer, texts, dev, microbatch)
        record = dict(step=step, metrics=metrics_at_step)
        if not history or metrics_at_step["MRR@10"] > max(r["metrics"]["MRR@10"] for r in history):
            pending = checkpoint.with_suffix(".pending")
            torch.save(model.state_dict(), pending)
            pending.replace(checkpoint)
        history.append(record)
        print("Checkpoint", record, flush=True)

    if warm_start is not None:
        model.load_state_dict(torch.load(warm_start, map_location="cuda", weights_only=True))
        select(0)
    positions = list(range(len(fit)))
    rng.shuffle(positions)
    for step, offset in enumerate(range(0, len(positions), 512), 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        texts_for_step = []
        for index in positions[offset:offset + 512]:
            query, positives, negatives = fit[index]
            texts_for_step.extend((phrase(query, texts[rng.choice(positives)]),
                                   phrase(query, texts[rng.choice(negatives)])))
        order = sorted(range(len(texts_for_step)), key=lambda i: min(len(texts_for_step[i]), 512))
        for start in range(0, len(order), microbatch):
            chosen = order[start:start + microbatch]
            inputs = encode(tokenizer, [texts_for_step[i] for i in chosen])
            y = torch.tensor([i % 2 == 0 for i in chosen], dtype=torch.float32, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = nn.functional.binary_cross_entropy_with_logits(model(inputs), y, reduction="sum")
                loss = loss / len(texts_for_step)
            if not torch.isfinite(loss):
                raise RuntimeError(f"The loss became non-finite at step {step}")
            loss.backward()
        optimizer.step()
        scheduler.step()
        if step == 50 or offset + 512 >= len(positions):
            select(step)
    return checkpoint, history


def replay(encoder_dir, tokenizer, texts, public, checkpoint, output, identity, microbatch, history=None):
    model = BertCrossEncoder(encoder_dir).cuda()
    model.load_state_dict(torch.load(checkpoint, map_location="cuda", weights_only=True))
    output.mkdir(parents=True, exist_ok=True)
    scores = output / "official-scores.csv"
    report = dict(cohort=identity, official_prefix=evaluate(model, tokenizer, texts, public[:1000], microbatch),
                  full=evaluate(model, tokenizer, texts, public, microbatch, scores),
                  checkpoint_sha256=digest(checkpoint), scores_sha256=digest(scores), microbatch=microbatch)
    if history:
        report.update(selection=history, selected=max(history, key=lambda row: row["metrics"]["MRR@10"]))
    write_report(output / "report.json", report)
    print("Official prefix and full MRR@10", report["official_prefix"]["MRR@10"],
          report["full"]["MRR@10"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--qrels-dir", type=Path, required=True)
    parser.add_argument("--encoder-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Replay a saved second-round checkpoint without training")
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("This reproduction uses a CUDA GPU with bfloat16 support.")
    torch.set_num_threads(4)
    with duckdb.connect(config={"threads": "6"}) as connection:
        public = load_examples(connection, args.data_dir, args.qrels_dir, "recommendation",
                               preserve_candidate_order=True)
        public = [(q, candidates, set(truth)) for q, candidates, truth in public]
        test_path = args.data_dir / TEST_SHARD
        cutoff = connection.execute(
            """
            SELECT min(list_min(list_transform(rec_result_details_with_idx, x -> x.request_timestamp)))
            FROM read_parquet(?)
            """,
            [str(test_path)],
        ).fetchone()[0]
        identity = dict(public_requests=len(public), first_public=cutoff, public_parquet_sha256=digest(test_path),
                        qrels_sha256=digest(args.qrels_dir / QRELS))
        fit, dev = [], []
        if args.checkpoint is None:
            fit, dev, counts = load_training(connection, args.data_dir, cutoff)
            identity.update(counts)
        ids = {note for _, candidates, _ in public + dev for note in candidates}
        ids.update(note for _, positives, negatives in fit for selected in (positives, negatives) for note in selected)
        texts = load_texts(connection, args.data_dir, ids, separator="")
    tokenizer = AutoTokenizer.from_pretrained(args.encoder_dir, local_files_only=True)
    if args.checkpoint is not None:
        replay(args.encoder_dir, tokenizer, texts, public, args.checkpoint, args.output, identity, 32)
        return
    print("Training and evaluation cohort", identity, flush=True)
    first_dir = args.output / "one-round"
    first, history = train_round(args.encoder_dir, tokenizer, texts, fit, dev, first_dir,
                                 seed=SEED, microbatch=48, rate=.001)
    replay(args.encoder_dir, tokenizer, texts, public, first, first_dir, identity, 48, history)
    second_dir = args.output / "continued"
    second, history = train_round(args.encoder_dir, tokenizer, texts, fit, dev, second_dir,
                                  seed=SEED+1, microbatch=32, rate=.0004, warm_start=first)
    replay(args.encoder_dir, tokenizer, texts, public, second, second_dir, identity, 32, history)


if __name__ == "__main__":
    main()
