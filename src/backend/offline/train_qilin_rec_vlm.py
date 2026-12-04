"""Train the Qilin Qwen2-VL recommendation baseline on public Parquet files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import timedelta
from itertools import chain
from pathlib import Path

import duckdb
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from backend.offline.evaluate_qilin_bm25 import load_examples, metrics
from backend.offline.evaluate_qilin_rec_vlm import (
    MAX_RECENT_COVERS,
    VisionReranker,
    collator,
    load_notes,
)
from backend.offline.train_qilin_rec_bert import digest, write_report


SEED = 20261204


def input_fingerprints(args):
    features = args.feature_dir or args.data_dir
    return dict(
        recommendation_train={
            shard.name: digest(shard)
            for shard in sorted((args.data_dir / "recommendation_train").glob("*.parquet"))
        },
        notes={
            shard.name: digest(shard) for shard in sorted((features / "notes").glob("train-*.parquet"))
        },
        cover_paths=digest(args.cover_paths) if args.cover_paths else None,
        model_and_processor_configs={
            file.name: digest(file) for file in sorted(args.base_dir.glob("*.json"))
        },
        seed=SEED,
        training_batch=args.batch,
        validation_batch=args.eval_batch,
        validation_requests=args.validate_requests,
    )


def check_resume_inputs(output, inputs):
    previous_path = output / "training-inputs.json"
    if not (output / "selection.json").is_file() or not previous_path.is_file():
        return
    previous = json.loads(previous_path.read_text())
    for key in ("cohort", "base_revision", "fingerprints"):
        if key in previous and previous[key] != inputs[key]:
            raise ValueError(f"Resume inputs differ from the checkpoint for {key}")


def load_cohort(connection, data_dir, qrels_dir):
    (shard,) = sorted((data_dir / "recommendation_test").glob("train-*.parquet"))
    public = load_examples(
        connection, data_dir, qrels_dir, "recommendation", preserve_candidate_order=True
    )
    (first_public,) = connection.execute(
        """
        SELECT min(list_min(list_transform(rec_result_details_with_idx, x -> x.request_timestamp)))
        FROM read_parquet(?)
        """,
        [str(shard)],
    ).fetchone()
    rows = connection.execute(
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
        ORDER BY started, ended, user_idx, query
        """,
        [str(data_dir / "recommendation_train/*.parquet"), first_public],
    ).fetchall()
    if not rows or not public:
        raise ValueError("Expected the public recommendation train and test shards")
    boundary = rows[int(len(rows) * 0.88)][-2]
    fit = [row for row in rows if row[-1] < boundary]
    dev = [row for row in rows if row[-2] >= boundary]
    earliest_dev = min(row[-2] for row in dev)
    last_fit_end = max(row[-1] for row in fit)
    assert last_fit_end < earliest_dev and max(row[-1] for row in dev) < first_public
    identity = dict(
        training_requests=len(fit),
        selection_requests=len(dev),
        last_train_end=last_fit_end,
        first_public=first_public,
        public_parquet_sha256=digest(shard),
        qrels_sha256=digest(qrels_dir / "recommendation.test.qrels.csv"),
    )
    return fit, dev, identity


def validation_rows(dev, count):
    stride = max(1, len(dev) // count)
    return [(q, u, h, sorted(set(pos + neg)), pos) for q, u, h, pos, neg, *_ in dev[::stride][:count]]


def sampled_cover_requests(fit, steps):
    rng = random.Random(SEED)
    positions = list(range(len(fit)))
    rng.shuffle(positions)
    for position in positions[: steps * 8]:
        row = fit[position]
        notes = [pair[2] for pair in sample(row, rng)]
        yield row[0], row[1], row[2], notes, ()


def prepare_validation(rows, size, workers, encode):
    coordinates = []
    records = []
    encoded = []
    for index, (query, _, recent, candidates, _) in enumerate(rows):
        for note in candidates:
            coordinates.append((index, note))
            records.append((query, recent, note))
            if len(records) == size:
                encoded.append((coordinates, records))
                coordinates, records = [], []
    if records:
        encoded.append((coordinates, records))
    results = workers.map(encode, (records for _, records in encoded))
    return [(coordinates, batch) for (coordinates, _), batch in zip(encoded, results, strict=True)]


@torch.inference_mode()
def evaluate(model, rows, batches):
    model.eval()
    scores = [[] for _ in rows]
    for coordinates, inputs in batches:
        values = model(inputs.to("cuda")).float().cpu().tolist()
        for (index, note), score in zip(coordinates, values, strict=True):
            scores[index].append((note, score))
    ranked = [
        ([note for note, _ in sorted(prediction, key=lambda row: -row[1])], set(request[-1]))
        for request, prediction in zip(rows, scores, strict=True)
    ]
    return metrics(ranked)


def sample(row, rng):
    query, _, recent, positive, negative, *_ = row
    click = rng.choice(sorted(positive))
    available = sorted(set(negative) - set(positive))
    if not available:
        raise ValueError("No exposed negative distinct from positives")
    skip = rng.choice(available)
    return [(query, recent, click), (query, recent, skip)]


def fitting_batches(
    fit, positions, start, steps, batch, rng, workers, collate, ahead, rank=0, replicas=1
):
    prepared = deque()
    for step in steps:
        selected = positions[start : start + 8]
        assert selected
        start += len(selected)
        pairs = [record for index in selected for record in sample(fit[index], rng)]
        snapshot = rng.getstate()
        microbatches = [(i, pairs[i : i + batch], True) for i in range(0, len(pairs), batch)]
        # Every replica must reach the same gradient synchronization, even at a short final step.
        missing = (-len(microbatches)) % replicas
        microbatches.extend((0, microbatches[0][1], False) for _ in range(missing))
        tasks = [
            (i, len(records), real, workers.submit(collate, records))
            for i, records, real in microbatches[rank::replicas]
        ]
        prepared.append((step, start, len(pairs), snapshot, tasks))
        if len(prepared) == ahead:
            yield prepared.popleft()
    yield from prepared


def train(args, fit, dev, meta, texts, covers):
    from torch_optimizer import Lamb

    replicas = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if replicas > 1 else 0
    primary = rank == 0
    rng = random.Random(SEED)
    selection = args.output / "selection.json"
    prior = json.loads(selection.read_text()) if selection.is_file() else None
    iterations = min(args.steps, (len(fit) + 7) // 8)
    if (
        prior
        and prior["completed"]
        and not (args.extend_budget and iterations > prior["history"][-1]["step"])
    ):
        raise ValueError("Training is already complete in this output directory")
    latest = args.output / prior["history"][-1]["checkpoint"] if prior else None
    model = VisionReranker(args.base_dir, latest, training=True)
    scorer = model
    if replicas > 1:
        for param in model.parameters():
            if param.requires_grad:
                dist.broadcast(param.detach(), src=0)
        scorer = DistributedDataParallel(
            model,
            device_ids=[torch.cuda.current_device()],
            init_sync=False,
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
        )
    optimizer = Lamb([p for p in model.parameters() if p.requires_grad], lr=0.001, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, total_iters=100)
    positions = list(range(len(fit)))
    rng.shuffle(positions)
    target = validation_rows(dev, args.validate_requests)
    history = []
    train_id = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    start = 0
    last = 0
    best = -1.0
    first_step = 1
    if prior is not None:
        assert prior["cohort"] == meta and prior["base_revision"] == args.revision
        state = torch.load(latest / "resume.pt", map_location="cpu", weights_only=False)
        before = state["requested_steps"]
        if before != iterations and not (args.extend_budget and before < iterations):
            raise ValueError(
                "Changing the checkpoint's step budget requires --extend-budget and a larger target"
            )
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        rng.setstate(state["random"])
        rank_states = state.get("rank_rng") or [(state["torch"], state["cuda"])]
        if rank < len(rank_states):
            torch_state, cuda_state = rank_states[rank]
            torch.set_rng_state(torch_state)
            torch.cuda.set_rng_state(cuda_state)
        else:
            torch.manual_seed(SEED + rank + prior["history"][-1]["train_examples"])
        history = prior["history"]
        start = history[-1]["train_examples"]
        first_step = history[-1]["step"] + 1
        last = prior["selected"]
        best = max(row["metrics"]["MRR@10"] for row in history)
    elif rank:
        torch.manual_seed(SEED + rank)
    collate = collator(args.base_dir, "history", texts, covers, training=True, record_batches=True)
    validation_collate = collator(args.base_dir, "history", texts, covers, record_batches=True)
    validation_batches = None
    with ThreadPoolExecutor(max_workers=args.input_workers) as workers:
        steps = range(first_step, iterations + 1)
        prepared = fitting_batches(
            fit,
            positions,
            start,
            steps,
            args.batch,
            rng,
            workers,
            collate,
            args.prefetch_steps,
            rank,
            replicas,
        )
        for step, trained, number_of_pairs, sampled_state, tasks in prepared:
            scorer.train()
            optimizer.zero_grad(set_to_none=True)
            report = step % 10 == 0 or step == 1
            losses = []
            for batch_index, (offset, size, real, future) in enumerate(tasks):
                inputs = future.result()
                target_y = torch.as_tensor(
                    [(i + offset) % 2 == 0 for i in range(size)], dtype=torch.float32, device="cuda"
                )
                syncing = (
                    scorer.no_sync() if replicas > 1 and batch_index + 1 < len(tasks) else nullcontext()
                )
                with syncing:
                    prediction = scorer(inputs.to("cuda"))
                    loss = nn.functional.binary_cross_entropy_with_logits(
                        prediction, target_y, reduction="sum"
                    )
                    loss = loss * (replicas if real else 0) / number_of_pairs
                    assert torch.isfinite(loss)
                    loss.backward()
                if report:
                    losses.append(loss.detach())
            optimizer.step()
            scheduler.step()
            if report:
                loss_sum = torch.stack(losses).sum()
                if replicas > 1:
                    dist.reduce(loss_sum, dst=0, op=dist.ReduceOp.SUM)
                if primary:
                    print(
                        "step",
                        step,
                        "of",
                        iterations,
                        "loss",
                        round(float(loss_sum) / replicas, 5),
                        flush=True,
                    )
            if step in (args.first_checkpoint, iterations) or (
                step >= args.first_checkpoint and step % args.interval == 0
            ):
                local_rng = (torch.get_rng_state(), torch.cuda.get_rng_state())
                rank_rng = [local_rng]
                if replicas > 1:
                    rank_rng = [None] * replicas
                    dist.all_gather_object(rank_rng, local_rng)
                    if not primary:
                        dist.barrier()
                        continue
                if validation_batches is None:
                    validation_batches = prepare_validation(
                        target, args.eval_batch, workers, validation_collate
                    )
                measures = evaluate(model, target, validation_batches)
                check = args.output / f"step-{step:05}"
                model.save(check)
                torch.save(
                    dict(
                        optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(),
                        random=sampled_state,
                        torch=rank_rng[0][0],
                        cuda=rank_rng[0][1],
                        requested_steps=iterations,
                        rank_rng=rank_rng,
                    ),
                    check / "resume.pt",
                )
                history.append(
                    dict(
                        step=step,
                        train_examples=trained,
                        validation_requests=len(target),
                        metrics=measures,
                        checkpoint=check.name,
                    )
                )
                if measures["MRR@10"] > best:
                    best = measures["MRR@10"]
                    last = step
                write_report(
                    args.output / "selection.json",
                    dict(
                        history=history,
                        selected=last,
                        source=train_id,
                        cohort=meta,
                        completed=step == iterations,
                        base_revision=args.revision,
                        input_workers=args.input_workers,
                        prefetch_steps=args.prefetch_steps,
                        training_replicas=replicas,
                    ),
                )
                print("selection", history[-1], flush=True)
                if replicas > 1:
                    dist.barrier()
    if primary:
        assert history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path)
    parser.add_argument("--qrels-dir", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--cover-paths", type=Path)
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument(
        "--revision", required=True, help="Revision of the local Qwen2-VL model snapshot"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--prepare", action="store_true", help="Check splits and inputs before loading the GPU model"
    )
    parser.add_argument("--extend-budget", action="store_true")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--first-checkpoint", type=int, default=150)
    parser.add_argument("--interval", type=int, default=500)
    parser.add_argument("--validate-requests", type=int, default=192)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--eval-batch", type=int, default=12)
    parser.add_argument("--input-workers", type=int, default=8)
    parser.add_argument("--prefetch-steps", type=int, default=2)
    args = parser.parse_args()
    positive = (
        args.steps,
        args.first_checkpoint,
        args.interval,
        args.validate_requests,
        args.batch,
        args.eval_batch,
        args.input_workers,
        args.prefetch_steps,
    )
    if min(positive) < 1 or not args.image_dir.is_dir():
        parser.error("Expected positive run parameters and an extracted image directory")
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    args.output.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(config={"threads": "6"}) as connection:
        fit, dev, identity = load_cohort(connection, args.data_dir, args.qrels_dir)
        steps = min(args.steps, (len(fit) + 7) // 8)
        included = chain(
            sampled_cover_requests(fit, steps), validation_rows(dev, args.validate_requests)
        )
        corpus_rows = (
            (q, tuple((recent or ())[:MAX_RECENT_COVERS]), notes, labels)
            for q, _, recent, notes, labels in included
        )
        texts, covers = load_notes(
            connection,
            args.feature_dir or args.data_dir,
            corpus_rows,
            args.image_dir.resolve(),
            args.cover_paths,
        )
    inputs = dict(
        cohort=identity,
        steps=steps,
        loaded_notes=len(texts),
        mapped_covers=len(covers),
        base_revision=args.revision,
        fingerprints=input_fingerprints(args),
    )
    check_resume_inputs(args.output, inputs)
    if int(os.environ.get("RANK", "0")) == 0:
        print(inputs, flush=True)
        write_report(args.output / "training-inputs.json", inputs)
    if args.prepare:
        return
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=30))
    try:
        train(args, fit, dev, identity, texts, covers)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
