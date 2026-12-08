"""Freeze a Qwen4 fusion weight on a development split earlier than the public test."""

import argparse
import json
from pathlib import Path

import duckdb

from backend.offline.compare_qilin_rec_qwen4 import read_scores
from backend.offline.evaluate_qilin_bm25 import load_examples, metrics
from backend.offline.evaluate_qilin_rec_qwen4 import input_digest, move_head, order_scores, paired_interval, reciprocal_rank
from backend.online import qwen4_reranker
from backend.online.qwen4_reranker import fuse_order


WEIGHTS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def select_weight(baselines, orders, clicks, users):
    control = [reciprocal_rank(ranking, truth) for ranking, truth in zip(baselines, clicks, strict=True)]
    options = []
    for weight in WEIGHTS:
        ranked = [
            move_head(baseline, fuse_order(order, weight))
            for baseline, order in zip(baselines, orders, strict=True)
        ]
        deltas = [
            (user, reciprocal_rank(ranking, truth) - before)
            for user, ranking, truth, before in zip(users, ranked, clicks, control, strict=True)
        ]
        options.append({
            "weight": weight,
            "metrics": metrics(list(zip(ranked, clicks, strict=True))),
            "delta_95_user_interval": paired_interval(deltas),
            "requests_reordered": sum(left != right for left, right in zip(baselines, ranked, strict=True)),
        })
    # A positive weight keeps Qwen4 in the treatment. The zero-weight arm
    # remains in the report as the development baseline.
    chosen = max(options[1:], key=lambda item: (item["metrics"]["MRR@10"], -item["weight"]))
    return chosen["weight"], options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data-dir", "qrels-dir", "bert-scores", "manifest", "official-test", "image-replay", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not manifest["last_bert_train_end"] < manifest["first_dev_start"] <= manifest["last_dev_end"] < manifest["first_public_exposure"]:
        raise ValueError("The development split must follow BERT training and precede the public test")
    official_sha = input_digest(args.official_test)
    if official_sha != manifest["official_test_sha256"]:
        raise ValueError("The public test does not match the recorded split")
    shard, = (args.data_dir / "recommendation_test").glob("train-*.parquet")
    fingerprints = {
        "test_sha256": input_digest(shard),
        "qrels_sha256": input_digest(args.qrels_dir / "recommendation.test.qrels.csv"),
        "bert_scores_sha256": input_digest(args.bert_scores),
    }
    if fingerprints["test_sha256"] == official_sha or any(manifest[key] != value for key, value in fingerprints.items()):
        raise ValueError("Unexpected development examples, labels, or BERT scores")
    with duckdb.connect(config={"threads": "4"}) as db:
        examples = load_examples(db, args.data_dir, args.qrels_dir, "recommendation", preserve_candidate_order=True)
        users = [row[0] for row in db.execute(
            "SELECT user_idx FROM read_parquet(?, file_row_number=true) ORDER BY file_row_number", [str(shard)]
        ).fetchall()]
    if len(examples) != manifest["requests"]:
        raise ValueError("Incomplete development split")
    replay, raw = read_scores(args.image_replay, "image", len(examples))
    if replay["scorer_sha256"] != input_digest(Path(qwen4_reranker.__file__)) or any(
        replay[key] != value for key, value in fingerprints.items()
    ):
        raise ValueError("The development replay used different inputs or scoring code")
    decisions = [row[1] for row in raw]
    if not decisions.count("scored") or set(decisions) - {"scored", "ineligible", "no_cover", "invalid_ranking"}:
        raise ValueError("The development ranking service did not finish a valid replay")
    clicks = [set(row[2]) for row in examples]
    baselines = order_scores(args.bert_scores, examples)
    orders = [json.loads(row[2]) for row in raw]
    weight, options = select_weight(baselines, orders, clicks, users)
    if abs(options[0]["metrics"]["MRR@10"] - manifest["mrr10_frozen_bert"]) > 1e-12:
        raise ValueError("The recorded development BERT baseline did not reproduce")
    result = {
        "selected_weight": weight, "requests": len(examples), "scored": decisions.count("scored"),
        "options": options, "model": replay["model"], "dev_manifest_sha256": input_digest(args.manifest),
        "dev_replay_sha256": input_digest(args.image_replay), "dev_test_sha256": fingerprints["test_sha256"],
        "official_test_sha256": official_sha,
    }
    temp = args.output.with_suffix(".pending")
    encoded = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    temp.write_text(encoded, encoding="utf-8")
    temp.replace(args.output)
    print(encoded, end="", flush=True)


if __name__ == "__main__":
    main()
