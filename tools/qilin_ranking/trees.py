"""Train chronological pointwise and ranking teachers on CPU only."""

import sys

import lightgbm as lgb
import numpy as np
from common import C, extra, static

z = np.load(C / "train.npz")
n = z["sizes"].astype(int)
start = n.cumsum() - n
s = np.load("splits.npz")
fold = s["fold"]
y = z["label"].astype(int)
# Do not use a history embedding centered on later requests in the teacher.
x = np.column_stack((static("train"), extra("train")[:, :-7])).astype("f")
ids = [
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    16,
    17,
    18,
    21,
    23,
    25,
    27,
    29,
    32,
    33,
    34,
    39,
    42,
    43,
    44,
    49,
    52,
    55,
    59,
    63,
    67,
    70,
    73,
    76,
    79,
    81,
    82,
    83,
    85,
    86,
    90,
    95,
    100,
    105,
    110,
    115,
    120,
]
a = x[:, ids]
avg = np.add.reduceat(a, start, axis=0) / n[:, None]
hi = np.maximum.reduceat(a, start, axis=0)
x = np.column_stack(
    [x, np.repeat(n, n), a - np.repeat(avg, n, 0), a - np.repeat(hi, n, 0)]
).astype("f")
for method in sys.argv[1:]:
    out = np.full(len(y), np.nan, dtype="f")
    for f in range(4):
        fit = s["fit" + str(f)]
        score = np.flatnonzero(fold == f)
        mask = np.repeat(np.isin(np.arange(len(n)), fit), n)
        test = np.repeat(fold == f, n)
        assert not (mask & test).any()
        rank = method == "rank"
        ds = lgb.Dataset(
            x[mask],
            label=y[mask],
            group=n[fit] if rank else None,
            weight=None if rank else np.repeat(n[fit] ** (-0.7), n[fit]),
        )
        params = {
            "objective": "lambdarank" if rank else "binary",
            "verbosity": -1,
            "num_threads": 7,
            "learning_rate": 0.065,
            "num_leaves": 31,
            "min_data_in_leaf": 220,
            "feature_fraction": 0.78,
            "seed": 20261 + f,
            "max_bin": 63,
            "lambda_l2": 4.0,
            "lambdarank_truncation_level": 10,
            "force_col_wise": True,
        }
        model = lgb.train(params, ds, num_boost_round=135)
        model.save_model(f"{method}-{f}.txt")
        out[test] = model.predict(x[test], raw_score=True, num_threads=6)
        print(method, f, len(fit), len(score), int(test.sum()), flush=True)
    assert np.array_equal(np.isfinite(out), np.repeat(fold >= 0, n))
    np.save(method + ".npy", out)
    print("DONE", method)
