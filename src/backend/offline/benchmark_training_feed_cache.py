"""Compare cached and uncached training-index recommendation on the same read-only SQLite snapshot."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sqlite3
from statistics import median, quantiles
from time import perf_counter_ns
from types import SimpleNamespace

from backend.online.text_baseline import TextBaselineScene


def uncached(db, history, popular):
    scores = Counter()
    for rank, note in enumerate(history, 1):
        for candidate, weight in db.execute("SELECT note_idx, weight FROM edges WHERE source_idx=?", (note,)):
            scores[candidate] += weight / rank
    seen = set(history)
    result = []
    for note, value in sorted(scores.items(), key=lambda pair: (-pair[1], pair[0])):
        if note not in seen:
            result.append((note, value, "来自近期兴趣"))
            seen.add(note)
    result.extend(row for row in popular if row[0] not in seen)
    return result


def measure(fn):
    start = perf_counter_ns()
    result = fn()
    return result, (perf_counter_ns() - start) / 1e6


def run(path, seed):
    with sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True) as db:
        popular = tuple((n, w, "热门笔记") for n, w in db.execute(
            "SELECT note_idx,weight FROM popular ORDER BY weight DESC,note_idx"))
        users = [r[0] for r in db.execute("SELECT DISTINCT user_idx FROM history ORDER BY user_idx")]
        chosen = random.Random(seed).sample(users, min(256, len(users)))
        if len(chosen) < 2:
            raise ValueError("Expected at least two users with training histories")
        scene = TextBaselineScene(SimpleNamespace(popular=popular), "rec")
        times = {n: [] for n in ("uncached", "first_request", "repeat_request")}
        count = 0
        for i, user in enumerate(chosen):
            history = [r[0] for r in db.execute(
                "SELECT note_idx FROM history WHERE user_idx=? ORDER BY rank", (user,))]

            def reference(): return uncached(db, history, popular)
            def trial(): return scene._recommend(db, history)
            functions = [(reference, "uncached"), (trial, "first_request")]
            if i % 2:
                functions.reverse()
            tested = {}
            for fn, name in functions + [(trial, "repeat_request")]:
                tested[name], ms = measure(fn)
                times[name].append(ms)
            if not tested["uncached"] == tested["first_request"] == tested["repeat_request"]:
                raise AssertionError("Changed a candidate, score or reason")
            count += len(tested["uncached"])
        scene._recommend(db, history).clear()
        assert scene._recommend(db, history) == uncached(db, history, popular)
        changed = list(reversed(history))
        assert scene._recommend(db, changed) == uncached(db, changed, popular)
        db_queries = []
        db.set_trace_callback(db_queries.append)
        scene._recommend(db, changed)
        db.set_trace_callback(None)
        assert not db_queries
        return {"users": len(chosen), "compared_candidates": count, "seed": seed,
                "full_candidate_payloads_equal": True, "repeat_queries": len(db_queries),
                "cached_histories": len(scene._training_feed_cache), "timing_ms": {
                    k: {"median": median(v), "p95": quantiles(v, n=20, method="inclusive")[-1]} for k, v in times.items()}}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("database", type=Path)
    p.add_argument("--seed", type=int, default=254)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    value = json.dumps(run(args.database, args.seed), indent=2)+"\n"
    if args.output:
        args.output.write_text(value)
    print(value, end="")
