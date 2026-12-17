"""Check pairs, temporal coverage and teacher quality on out-of-time training windows."""

import json
from pathlib import Path

import numpy as np
from common import C

z = np.load(C / "train.npz")
s = np.load("splits.npz")
fold = s["fold"]
n = z["sizes"]
y = z["label"].astype(int)
q = np.repeat(np.arange(len(n)), n)
valid = fold[q] >= 0
a = np.load("mined.npz")
scores = {
    "ctr": np.load("ctr.npy"),
    "rank": np.load("rank.npy"),
    "net": np.mean([np.load(f"net-{i}.npy") for i in (8101, 8102, 8103)], 0),
    "ensemble": a["target"][:, 0].copy(),
}
scores["ensemble"][~valid] = np.nan
assert all(np.array_equal(np.isfinite(x), valid) for x in scores.values())
assert np.all((a["target"][:, 1] > 0) == valid)
starts = np.cumsum(n) - n
aux = np.load("inputs/aux.npz")["aux"]
counts = {}
for k in ["random", "mixed", "high", "similar"]:
    pairs = a[k]
    i, j = np.where(pairs >= 0)
    p = starts[q[i]] + pairs[i, j]
    assert (
        valid[i]
        & (y[i] == 1)
        & (q[p] == q[i])
        & (y[p] == 0)
        & ~aux[p].astype(bool).any(1)
    ).all()
    assert ((pairs[:, 1] < 0) | (pairs[:, 0] != pairs[:, 1])).all()
    counts[k] = [len(np.unique(q[i])), len(np.unique(i)), len(i), len(np.unique(p))]
assert len({tuple(x[:3]) for x in counts.values()}) == 1
print(counts)
summary = {}
for name, v in scores.items():
    x = []
    for r in np.flatnonzero(fold >= 0):
        sl = slice(starts[r], starts[r] + n[r])
        order = np.argsort(-v[sl], kind="stable")
        hits = np.where(y[sl][order][:10])[0] + 1
        x.append(
            [
                1 / hits[0] if len(hits) else 0,
                (np.arange(1, len(hits) + 1) / hits).sum() / min(10, y[sl].sum()),
            ]
        )
    x = np.array(x)
    summary[name] = [x.mean(0).tolist()] + [
        x[fold[fold >= 0] == f].mean(0).tolist() for f in range(4)
    ]
    print(name, summary[name][0])
Path("check.json").write_text(
    json.dumps({"scores": summary, "pairs": counts}, indent=2)
)
print("DONE")
