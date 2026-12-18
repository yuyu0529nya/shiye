"""Binary relevance is the set of observed clicks per request, including missed positives."""

import json
from pathlib import Path
import numpy as np

SIZE = 1983938
STAGES = ("evening", "last")
FIELDS = ("recall10", "hit10", "mrr10", "ndcg10", "map10", "hits10", "recall100", "hits100")


def require(ok, name):
    if not ok:
        raise ValueError(name)


def match(ids, targets):
    """Row-wise membership, ignoring negative padding."""
    require(len(ids) == len(targets), "unaligned")
    offset = np.arange(len(ids), dtype=np.int64)[:, None] * SIZE
    keys = (targets + offset)[targets >= 0]
    return (ids >= 0) & np.isin(ids + offset, keys, kind="sort")


def check(ids, k, unique=True):
    require(ids.shape[1] == k and ids.min() >= 0 and ids.max() < SIZE, ("catalog", k))
    if unique:
        require(np.all(np.diff(np.sort(ids)) > 0), ("duplicate", k))


def score(top, y):
    check(top, 100)
    n = (y >= 0).sum(1)
    require(n.min() > 0, "empty label")
    rel = match(top, y)
    ten = rel[:, :10]
    ranks = np.arange(1, 11)
    discount = 1 / np.log2(1 + ranks)
    hits = ten.sum(1)
    return np.column_stack(
        (
            hits / n,
            hits > 0,
            (ten / ranks).max(1),
            (ten * discount).sum(1) / discount.cumsum()[np.minimum(n, 10) - 1],
            (ten * ten.cumsum(1) / ranks).sum(1) / np.minimum(n, 10),
            hits,
            rel.sum(1) / n,
            rel.sum(1),
        )
    )


def summary(scores, top):
    out = {
        k: (int(a.sum()) if k.startswith("hits") else float(a.mean()))
        for k, a in zip(FIELDS, scores.T)
    }
    out["users_hit_requests"] = int(scores[:, 1].sum())
    out["distinct10"] = len(np.unique(top[:, :10]))
    out["catalog_coverage10"] = out["distinct10"] / SIZE
    out["requests"] = len(top)
    return out


def paired(u, scores, ref, reps=4000, fields=FIELDS):
    """Cluster bootstrap of paired differences. Every draw reweights requests by user."""
    _, inv, count = np.unique(u, return_inverse=True, return_counts=True)
    diff = scores - ref
    sums = np.stack([np.bincount(inv, x) for x in diff.T], axis=1)
    rng = np.random.default_rng(6321)
    draws = []
    for i in range(0, reps, 100):
        ix = rng.integers(len(count), size=(min(100, reps - i), len(count)))
        draws.append(sums[ix].sum(1) / count[ix].sum(1)[:, None])
    bounds = np.quantile(np.vstack(draws), [0.025, 0.975], axis=0)
    return {
        k: [float(x.mean()), *ci.tolist()]
        for k, x, ci in zip(fields, diff.T, bounds.T)
        if not k.startswith("hits")
    }


def collect(arm):
    totals = []
    snapshots = []
    for s in STAGES:
        d = dict(np.load(s + ".npz"))
        y = np.load(s + "-labels.npy")
        if arm == "archive":
            route, pool, top = d["seq"], d["pool"], np.load(s + "-top.npy")
        else:
            with np.load(s + "-" + arm + ".npz") as z:
                route, pool, top = (z[k] for k in ("route", "pool", "top"))
        check(route, 300)
        check(pool, 210)
        check(d["fixed"], 2700, False)
        check(top, 100)
        require(match(top, pool).all(), "top outside pool")
        n = (y >= 0).sum(1)
        # Work in chunks. Count each known click once even when several routes retrieved it.
        rec = []
        for j in range(0, len(y), 256):
            sl = slice(j, j + 256)
            full = np.column_stack((d["fixed"][sl], route[sl]))
            require(match(pool[sl], full).all(), "pool outside retrieval")
            require(not match(route[sl], d["fixed"][sl]).any(), "extra route overlap")
            require(not match(route[sl], d["h"][sl]).any(), "history")
            rec.append(match(y[sl], full).sum(1))
        for row, a, b in zip(route, d["ptr"][:-1], d["ptr"][1:]):
            require(set(row).isdisjoint(d["seen"][a:b]), "already shown")
        totals.append(
            np.column_stack((n, np.concatenate(rec), match(pool, y).sum(1), match(route, y).sum(1)))
        )
        cold = dict(np.load(s + "-fallback.npz"))
        for user, times, result, labels in [
            (d["u"], d["t"], top, y),
            (cold["u"], cold["t"], cold["top"], cold["y"]),
        ]:
            snapshots.append((user, times, result, score(result, labels)))
    u, t, top, scores = [np.concatenate(block) for block in zip(*snapshots)]
    require(
        len(u) == 12313 and len(set(zip(u, t))) == 12313 and len(np.unique(u)) == 4672, "requests"
    )
    n, r, p, a = np.vstack(totals).T
    require(len(n) == 12268 and (r >= p).all(), "warm")
    rows = summary(scores, top)
    rows["warm"] = dict(
        n=len(n),
        recall3000=float((r / n).mean()),
        recall210=float((p / n).mean()),
        extra_recall=float((a / n).mean()),
        hits3000=int(r.sum()),
        hits210=int(p.sum()),
        extra_hits=int(a.sum()),
    )
    rows["hour"] = {}
    for hour in [19, 20, 21]:
        ix = (t // 3600 + 8) % 24 == hour
        rows["hour"][hour] = summary(scores[ix], top[ix])
    if arm == "archive":
        require(
            rows["hits100"] == 3721 and abs(rows["recall100"] - 0.11163856754505967) < 1e-10,
            "reference",
        )
        require(rows["warm"]["hits210"] == 6192, "reference pool")
    return rows, u, t, top, scores


if __name__ == "__main__":
    import sys

    for arm in sys.argv[1:] or ["archive"]:
        rows, u, t, top, scores = collect(arm)
        np.savez("scored-" + arm + ".npz", u=u, t=t, top=top, scores=scores)
        Path("report-" + arm + ".json").write_text(json.dumps(rows, indent=2) + "\n")
        print(arm, {k: v for k, v in rows.items() if k != "hour"}, flush=True)
