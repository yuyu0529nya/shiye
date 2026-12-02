"""Reproduce a chronological item-to-item recommendation baseline on Qilin's public training log."""

import argparse
import json
import math
from collections import Counter, defaultdict, deque
from pathlib import Path

import duckdb
import numpy as np

from backend.reading_history_ranking import admit_recent_tail, fuse_reading_rankings, interleave_history


def read_requests(parquet):
    sql = """
        SELECT request_idx, user_idx,
               list_min(list_transform(rec_result_details_with_idx, x -> x.request_timestamp)) AS start_ts,
               list_max(list_transform(rec_result_details_with_idx, x -> x.request_timestamp)) AS end_ts,
               recent_clicked_note_idxs,
               list_transform(list_sort(list_transform(list_filter(rec_result_details_with_idx, x -> x.click = 1),
                       x -> struct_pack(ts := x.request_timestamp, note := x.note_idx))), x -> x.note) AS clicks
        FROM read_parquet(?) WHERE len(rec_result_details_with_idx) > 0
        ORDER BY start_ts, request_idx
    """
    with duckdb.connect() as db:
        rows = db.execute(sql, [str(parquet)]).fetchall()
    return [(rid, uid, start, end, list(dict.fromkeys(history or ()))[:20], clicks)
            for rid, uid, start, end, history, clicks in rows if clicks]


def fit(rows, cutoff):
    popular = Counter()
    counts = defaultdict(Counter)
    for _, _, _, end, history, clicks in rows:
        if end >= cutoff:
            continue
        targets = set(clicks)
        popular.update(targets)
        for note in history[:4]:
            counts[note].update(targets.difference(history))
    neighbors = {}
    for note, destinations in counts.items():
        weighted = [(n, count / math.sqrt(popular[n])) for n, count in destinations.items()]
        neighbors[note] = sorted(weighted, key=lambda row: (-row[1], row[0]))[:100]
    return neighbors, sorted(popular, key=lambda n: (-popular[n], n))


def recommend(history, excluded, neighbors, popular):
    scores = Counter()
    for i, anchor in enumerate(history[:4], 1):
        for note, score in neighbors.get(anchor, ()):
            if note not in excluded:
                scores[note] += score / i
    ranked = sorted(scores, key=lambda n: (-scores[n], n))[:100]
    seen = set(ranked) | excluded
    for note in popular:
        if len(ranked) == 100:
            break
        if note not in seen:
            ranked.append(note)
    return ranked


def metrics(order, positives):
    hits = [i for i, n in enumerate(order, 1) if n in positives]
    return len(hits)/len(positives), 1/hits[0] if hits and hits[0] <= 10 else 0., len(hits)


def summarize(samples, users):
    control = np.asarray(samples["stable"])
    users = np.asarray(users)
    _, inverse, counts = np.unique(users, return_inverse=True, return_counts=True)
    report = {}
    for name, data in samples.items():
        values = np.asarray(data)
        delta = np.bincount(inverse, weights=values[:, 0]-control[:, 0])
        rng = np.random.default_rng(423)
        estimates = []
        for _ in range(1000):
            draw = rng.integers(len(counts), size=len(counts))
            estimates.append(delta[draw].sum()/counts[draw].sum())
        report[name] = {"recall_at_100": float(values[:, 0].mean()), "mrr_at_10": float(values[:, 1].mean()),
                        "hits_at_100": int(values[:, 2].sum()), "recall_delta_ci95": np.quantile(estimates, [.025, .975]).tolist()}
    return report


def run(parquet):
    rows = read_requests(parquet)
    if len(rows) < 10:
        raise ValueError("Expected a Qilin recommendation log with at least ten clicked requests")
    train_cut = rows[int(.70*len(rows))][2]
    test_cut = rows[int(.85*len(rows))][2]
    neighbors, popular = fit(rows, train_cut)
    if len(popular) < 100:
        raise ValueError("The training partition contains fewer than 100 distinct clicked notes")
    completed = sorted(rows, key=lambda row: (row[3], row[0]))
    history_by_user = defaultdict(lambda: deque(maxlen=20))
    users, positive_count, cursor = [], 0, 0
    samples = {name: [] for name in ("stable", "recent", "interleaved", "fused", "bounded")}
    for _, user, start, _, recent, clicks in rows:
        if start < test_cut:
            continue
        while cursor < len(completed) and completed[cursor][3] < start:
            _, uid, _, _, _, past = completed[cursor]
            saved = history_by_user[uid]
            for n in past:
                if n in saved:
                    saved.remove(n)
                saved.appendleft(n)
            cursor += 1
        old = list(history_by_user[user])
        # All arms exclude the same already-read notes. Cold profiles share the identical fallback.
        blocked = set(old) | set(recent)
        stable = recommend(old, blocked, neighbors, popular)
        if recent and old:
            full = list(dict.fromkeys([*recent, *old]))
            updated = recommend(full, blocked, neighbors, popular)
            mixed = recommend(interleave_history(old, recent), blocked, neighbors, popular)
        else:
            updated = mixed = stable
        fused = fuse_reading_rankings(stable, updated)
        bounded = admit_recent_tail(stable, updated)
        if bounded[:90] != stable[:90] or len(set(bounded)) != 100:
            raise ValueError("The bounded ranker did not preserve its result contract")
        if len(set(fused)) != 100 or fused[:10] != stable[:10]:
            raise ValueError("The two-stream ranker did not preserve its result contract")
        positives = set(clicks)
        for key, order in zip(samples, (stable, updated, mixed, fused, bounded), strict=True):
            samples[key].append(metrics(order, positives))
        users.append(user)
        positive_count += len(positives)
    return {"requests": len(users), "users": len(set(users)), "click_targets": positive_count, "train_before": train_cut,
            "test_from": test_cut, "catalog_of_clicked_notes": len(popular), "models": summarize(samples, users)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parquet", help="Qilin recommendation_train parquet file or glob")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    report = json.dumps(run(args.parquet), indent=2, allow_nan=False)+"\n"
    if args.output:
        args.output.write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
