"""Train or replay Qilin search DCN using public features and frozen Chinese BERT."""

import argparse
import csv
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from torch_optimizer import Lamb

from backend.offline.evaluate_qilin_bm25 import metrics
from backend.offline.train_qilin_rec_bert import digest, write_report
from backend.offline.training.qilin_dcn import QilinSearchDCN


NOTE_DENSE = (
    "video_duration",
    "video_height",
    "video_width",
    "image_num",
    "content_length",
    "commercial_flag",
    "imp_num",
    "imp_rec_num",
    "imp_search_num",
    "click_num",
    "click_rec_num",
    "click_search_num",
    "like_num",
    "collect_num",
    "comment_num",
    "share_num",
    "screenshot_num",
    "hide_num",
    "rec_like_num",
    "rec_collect_num",
    "rec_comment_num",
    "rec_share_num",
    "rec_follow_num",
    "search_like_num",
    "search_collect_num",
    "search_comment_num",
    "search_share_num",
    "search_follow_num",
    "accum_like_num",
    "accum_collect_num",
    "accum_comment_num",
    "view_time",
    "rec_view_time",
    "search_view_time",
    "valid_view_times",
    "full_view_times",
)
USER_DENSE = tuple(f"dense_feat{i}" for i in range(1, 41)) + ("fans_num", "follows_num")
USER_CAPS = (3, 4, 10, 15483, 1096)
NOTE_CAPS = (8, 43, 311, 548, 1983940)
BUCKET = 1983938
SEED = 1237


def cases(dataset_dir, public_path, qrels_path):
    with duckdb.connect(config={"threads": "6"}) as db:
        public = db.execute(
            """
            select query,query_from_type,user_idx,recent_clicked_note_idxs,search_results,
                   list_transform(list_filter(search_result_details_with_idx, x->x.click=1), x->x.note_idx),
                   list_min(list_transform(search_result_details_with_idx, x->x.search_timestamp))
            from read_parquet(?,file_row_number=true) order by file_row_number
        """,
            [str(public_path)],
        ).fetchall()
        cutoff = min(row[-1] for row in public)
        earlier = db.execute(
            """
            with groups as (
                select query,query_from_type,user_idx,recent_clicked_note_idxs,
                       list_distinct(list_transform(list_filter(search_result_details_with_idx,x->x.click=1),x->x.note_idx)) positives,
                       list_distinct(list_transform(list_filter(search_result_details_with_idx,x->x.click=0),x->x.note_idx)) negatives,
                       list_min(list_transform(search_result_details_with_idx,x->x.search_timestamp)) started,
                       list_max(list_transform(search_result_details_with_idx,x->x.search_timestamp)) ended
                from read_parquet(?)
            )
            select * from groups where ended<? and len(positives)>0 and len(negatives)>0
            order by started, ended, user_idx, query
        """,
            [str(dataset_dir / "search_train/*.parquet"), cutoff],
        ).fetchall()
    start = earlier[int(len(earlier) * 0.85)][-2]
    train = [row for row in earlier if row[-1] < start]
    dev = [row for row in earlier if row[-2] >= start]
    assert train and dev and max(row[-1] for row in train) < min(row[-2] for row in dev)
    assert max(row[-1] for row in dev) < cutoff
    with qrels_path.open() as stream:
        labels = {}
        for row in csv.DictReader(stream):
            labels.setdefault(int(row["qid"]), set()).add(int(row["pid"]))
    assert len(public) == 6192 and set(labels) == set(range(len(public)))
    if any(labels[i] != set(row[5]) or not labels[i].issubset(row[4]) for i, row in enumerate(public)):
        raise ValueError("Published search exposures and qrels must match for every request")

    def core(row, started):
        text, source, user, past = row[:4]
        type_id = int(source) if source is not None and np.isfinite(source) and 0 <= source < 16 else 15
        recent = (list(past or ())[:10] + [BUCKET] * 10)[:10]
        return str(text or ""), type_id, user, recent, started

    fit = [(core(row, row[-2]), sorted(row[4]), sorted(set(row[5]) - set(row[4]))) for row in train]
    valid = [(core(row, row[-2]), sorted(set(row[4] + row[5])), set(row[4])) for row in dev]
    tests = [
        (core(row, row[-1]), list(dict.fromkeys(row[4])), labels[i]) for i, row in enumerate(public)
    ]
    return (
        fit,
        valid,
        tests,
        dict(train_last=max(row[-1] for row in train), dev_first=start, public_first=cutoff),
    )


def compact(values, keys):
    features = []
    for key in keys:
        x = np.ma.filled(values[key], 0)
        features.append(np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0))
    return np.column_stack(features)


def category(values, field, table=None, dimension=None):
    col = np.asarray(np.ma.filled(values[field], ""), dtype=object)
    if table is not None:
        return np.asarray([table.get(key, max(table.values()) + 1) for key in col], dtype=np.int64)
    if dimension is not None:
        return np.asarray([hash(key) % dimension if key else 0 for key in col], dtype=np.int64)
    return np.asarray(col, dtype=np.int64)


def metadata(note_ids, feature_dir):
    paths = sorted((feature_dir / "notes").glob("train-*.parquet"))
    if not paths:
        raise ValueError("The feature directory must contain the public notes shards")
    with TemporaryDirectory() as staging, duckdb.connect(config={"threads": "6"}) as db:
        ids_file = Path(staging) / "note-ids.csv"
        np.savetxt(ids_file, note_ids, fmt="%d")
        db.execute(
            "create temp table needed as select * from read_csv(?,header=false,columns={'note_idx':'BIGINT'})",
            [str(ids_file)],
        )
        cols = (
            "note_idx",
            "note_title",
            "note_content",
            "note_type",
            "taxonomy1_id",
            "taxonomy2_id",
            "taxonomy3_id",
            *NOTE_DENSE,
        )
        notes = db.execute(
            f"select {','.join(cols)} from read_parquet(?) semi join needed using(note_idx) order by note_idx",
            [[str(path) for path in paths]],
        ).fetchnumpy()
        users = db.execute(
            "select * from read_parquet(?) order by user_idx", [str(feature_dir / "user_feat/*.parquet")]
        ).fetchnumpy()
    assert np.array_equal(notes["note_idx"], note_ids)
    text = [
        f"{a or ''}{b or ''}"
        for a, b in zip(
            np.ma.filled(notes["note_title"], ""), np.ma.filled(notes["note_content"], ""), strict=True
        )
    ]
    user_ids = np.asarray(users["user_idx"], dtype=np.int64)
    lookup = np.full(USER_CAPS[3], -1, dtype=np.int32)
    lookup[user_ids] = np.arange(len(user_ids))
    gender = category(users, "gender", {"male": 0, "female": 1})
    platform = category(users, "platform", {"iOS": 0, "Android": 1, "Harmony": 2})
    age = category(
        users,
        "age",
        dict(
            zip(("1-12", "13-15", "16-18", "19-22", "23-25", "26-30", "31-35", "36-40", "40+"), range(9))
        ),
    )
    t = np.ma.filled(notes["note_type"], 0)
    user_features = dict(
        dense=compact(users, USER_DENSE),
        gender=gender,
        platform=platform,
        age=age,
        user_idx=user_ids,
        location=category(users, "location", dimension=1096),
    )
    note_features = dict(
        dense=compact(notes, NOTE_DENSE),
        note_idx=note_ids,
        note_type=np.asarray(t, dtype=np.int64),
        **{
            f"taxonomy{i}_id": category(notes, f"taxonomy{i}_id", dimension=NOTE_CAPS[i])
            for i in (1, 2, 3)
        },
    )
    assert (note_features["note_type"] >= 0).all() and (note_features["note_type"] < NOTE_CAPS[0]).all()
    return text, user_features, note_features, lookup


@torch.inference_mode()
def encode(model, tokenizer, texts, name):
    print("encoding", name, len(texts), flush=True)
    ordered = np.argsort([min(len(x), 512) for x in texts], kind="stable")
    output = np.empty((len(texts), 768), dtype=np.float16)
    start, next_report = 0, 32768
    while start < len(ordered):
        span = ordered[start : start + 128]
        length = max(16, min(512, len(texts[span[-1]]) + 8))
        size = min(len(span), max(8, min(128, 8192 // length)))
        span = span[:size]
        batch = tokenizer(
            [texts[i] for i in span],
            truncation=True,
            padding=True,
            max_length=512,
            pad_to_multiple_of=8,
            return_tensors="pt",
        ).to("cuda")
        last = model(**batch).last_hidden_state
        mask = batch.attention_mask
        pooled = (last * mask.unsqueeze(-1).float()).sum(dim=1) / mask.sum(dim=1).clamp_min(
            1e-9
        ).unsqueeze(1)
        output[span] = pooled.half().cpu().numpy()
        start += size
        if start >= next_report or start == len(ordered):
            print(name, start, "/", len(ordered), flush=True)
            next_report += 32768
    return output


def embeddings(notes, queries, texts, work, model_path, cache=None):
    path = work / "text-embeddings.npz"
    source = cache if cache is not None else path
    if cache is not None or path.exists():
        with np.load(source, allow_pickle=False) as p:
            assert np.array_equal(p["ids"], notes)
            assert str(p["queries_sha"]) == hashlib.sha256("\n".join(queries).encode()).hexdigest()
            return p["queries"], p["notes"]
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = (
        AutoModel.from_pretrained(
            model_path, local_files_only=True, torch_dtype=torch.float16, attn_implementation="sdpa"
        )
        .cuda()
        .eval()
    )
    q = encode(model, tokenizer, queries, "queries")
    n = encode(model, tokenizer, texts, "notes")
    pending = work / "text-embeddings.partial.npz"
    np.savez(
        pending,
        ids=notes,
        queries_sha=hashlib.sha256("\n".join(queries).encode()).hexdigest(),
        queries=q,
        notes=n,
    )
    pending.replace(path)
    return q, n


def fit_rows(fit, rng):
    return [
        (
            row,
            [int(rng.choice(pos)), *rng.choice(neg, min(20, len(neg)), replace=False).tolist()],
            sorted(pos),
        )
        for row, pos, neg in fit
    ]


class Features:
    def __init__(self, arrays, names, note_ids, lookup, activity=None):
        queries, users, notes = arrays
        self.queries = torch.from_numpy(queries).cuda()
        self.users = {k: torch.from_numpy(v).cuda() for k, v in users.items()}
        self.notes = {k: torch.from_numpy(v).cuda() for k, v in notes.items()}
        self.name = {text: i for i, text in enumerate(names)}
        self.ids, self.lookup = note_ids, lookup
        self.activity = activity

    def encode(self, rows):
        group, event, labels = zip(*rows, strict=True)
        spans = np.asarray([len(notes) for notes in event], dtype=np.int32)
        row_id = np.repeat(np.arange(len(rows)), spans)
        q_type = torch.as_tensor([x[1] for x in group], device="cuda")[row_id]
        query_ids = np.asarray([self.name[x[0]] for x in group])[row_id]
        found_users = self.lookup[np.asarray([x[2] for x in group])[row_id]]
        assert (found_users >= 0).all()
        notes = np.concatenate(event)
        index = np.searchsorted(self.ids, notes)
        assert np.array_equal(self.ids[index], notes)
        recent = torch.as_tensor(np.asarray([x[3] for x in group])[row_id], device="cuda")
        query = dict(question_embedding=self.queries[query_ids].float(), query_from_type=q_type)
        user = {k: v[found_users] for k, v in self.users.items()}
        user["recent_clicked_note_idxs"] = recent
        doc = {k: v[index] for k, v in self.notes.items()}
        doc["note_embedding"] = doc["note_embedding"].float()
        if self.activity is not None:
            times = np.asarray([item[4] for item in group])
            ids = np.asarray([item[2] for item in group])
            user_rows = self.activity.features(self.activity.users, ids, times)
            doc_rows = self.activity.features(self.activity.notes, notes, times[row_id])
            user["dense"][:, : user_rows.shape[1]] = torch.from_numpy(user_rows[row_id]).cuda()
            doc["dense"][:, 6 : 6 + doc_rows.shape[1]] = torch.from_numpy(doc_rows).cuda()
        y = np.concatenate([np.isin(ns, list(ps)) for ns, ps in zip(event, labels, strict=True)])
        return query, user, doc, torch.as_tensor(y, device="cuda", dtype=torch.float32), spans


@torch.inference_mode()
def evaluate(model, features, rows, block=96):
    model.eval()
    sorted_results, truth = {}, {}
    scores = []
    for start in range(0, len(rows), block):
        batch = rows[start : start + block]
        query, user, note, _y, group = features.encode(batch)
        y = model(query, user, note).float().cpu().numpy().reshape(-1)
        p = np.split(y, group.cumsum()[:-1])
        for idx, (_, ids, labels), pred in zip(range(start, start + len(batch)), batch, p, strict=True):
            sorted_results[idx] = np.asarray(ids)[np.argsort(-pred, kind="stable")].tolist()
            truth[idx] = list(labels)
            scores.extend(zip([idx] * len(ids), ids, pred.tolist()))
    return metrics([(ranking, set(truth[qid])) for qid, ranking in sorted_results.items()]), scores


def fit_model(model, features, train, dev, epochs, checkpoint):
    rng = np.random.default_rng(SEED)
    named = list(model.named_parameters())
    optimizer = Lamb(
        [
            dict(params=[p for k, p in named if "embedding" not in k]),
            dict(params=[p for k, p in named if "embedding" in k], lr=0.1),
        ],
        lr=0.001,
        weight_decay=0.01,
    )
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, total_iters=100)
    best = -1.0
    history = []
    for epoch in range(epochs):
        random = fit_rows(train, rng)
        permutation = rng.permutation(len(random))
        model.train()
        total = 0.0
        for start in range(0, len(random), 384):
            ids = permutation[start : start + 384]
            x, user, note, y, _groups = features.encode([random[j] for j in ids])
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x, user, note), y)
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += float(loss.detach())
        valid, _ = evaluate(model, features, dev)
        history.append(dict(epoch=epoch + 1, loss=total / ((len(random) + 383) // 384), **valid))
        print(history[-1], flush=True)
        if valid["MRR@10"] > best:
            best = valid["MRR@10"]
            pending = checkpoint.with_suffix(".pending")
            torch.save(model.state_dict(), pending)
            pending.replace(checkpoint)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--feature-dir",
        type=Path,
        help="Dataset root containing notes and user_feat, if stored separately",
    )
    parser.add_argument(
        "--public-test", type=Path, help="Full public search Parquet, if stored separately"
    )
    parser.add_argument("--qrels-dir", type=Path, required=True)
    parser.add_argument(
        "--encoder-dir", type=Path, help="Local bert-base-chinese snapshot for computing vectors"
    )
    parser.add_argument("--checkpoint", type=Path, help="Replay existing weights")
    parser.add_argument("--embedding-cache", type=Path, help="Use frozen BERT vectors from a prior run")
    parser.add_argument("--metadata", choices=("snapshot", "static", "rolling"), default="snapshot")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if os.environ.get("PYTHONHASHSEED") != "0":
        parser.error("Set PYTHONHASHSEED=0 for the benchmark categorical feature mapping")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    cache = args.embedding_cache or output / "text-embeddings.npz"
    if args.embedding_cache is not None and not cache.is_file():
        parser.error("--embedding-cache must point to a saved vector file")
    if not cache.is_file() and args.encoder_dir is None:
        parser.error("Supply --encoder-dir to compute vectors, or --embedding-cache to reuse them")
    qrels_path = args.qrels_dir / "search.test.qrels.csv"
    public_path = args.public_test or args.data_dir / "search_test/train-00000-of-00001.parquet"
    torch.manual_seed(SEED)
    train, dev, public, window = cases(args.data_dir, public_path, qrels_path)
    print("requests", len(train), len(dev), len(public), window, flush=True)
    assert all(len(neg) for _, _, neg in train)
    notes = np.unique(
        np.concatenate(
            [ids for _, pos, neg in train for ids in (pos, neg)] + [ids for _, ids, _ in [*dev, *public]]
        )
    )
    queries = list(dict.fromkeys(row[0][0] for row in [*train, *dev, *public]))
    print("loading public note and user features for", len(notes), "notes", flush=True)
    doc_text, users, docs, lookup = metadata(notes, args.feature_dir or args.data_dir)
    q, n = embeddings(notes, queries, doc_text, output, args.encoder_dir, args.embedding_cache)
    docs["note_embedding"] = n
    activity = None
    if args.metadata in ("static", "rolling"):
        users["dense"].fill(0.0)
        docs["dense"][:, 6:] = 0.0
    if args.metadata == "rolling":
        from backend.offline.training.qilin_dcn_activity import RollingActivity

        activity = RollingActivity(args.data_dir)
        print("past-only note and user statistics", activity.protocol, flush=True)
    features = Features((q, users, docs), queries, notes, lookup, activity)
    model = QilinSearchDCN().cuda()
    checkpoint = args.checkpoint or output / "dcn.pt"
    history = (
        fit_model(model, features, train, dev, args.epochs, checkpoint)
        if args.checkpoint is None
        else []
    )
    model.load_state_dict(torch.load(checkpoint, map_location="cuda", weights_only=True))
    prefix, _ = evaluate(model, features, public[:1000])
    full, scores = evaluate(model, features, public)
    scores_path = output / "official-scores.csv"
    partial = scores_path.with_suffix(".pending")
    with partial.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("qid", "pid", "score"))
        writer.writerows(scores)
    partial.replace(scores_path)
    write_report(
        output / "report.json",
        dict(
            official_prefix=prefix,
            full=full,
            selection=history,
            cohort=dict(fit=len(train), dev=len(dev), public=len(public), **window),
            public_candidate_file=digest(public_path),
            qrels_sha256=digest(qrels_path),
            checkpoint_sha256=digest(checkpoint),
            scores_sha256=digest(scores_path),
            embedding_cache_sha256=digest(args.embedding_cache or output / "text-embeddings.npz"),
            category_hash_seed=os.environ.get("PYTHONHASHSEED"),
            metadata=args.metadata,
            rolling_metadata=activity.protocol if activity is not None else None,
            method="Qilin DCN with frozen public Chinese BERT",
        ),
    )
    print(prefix, full, flush=True)


if __name__ == "__main__":
    main()
