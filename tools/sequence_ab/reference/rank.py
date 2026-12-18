"""Train a common pointwise admission model and a within-request LambdaRank head."""

import sys
import lightgbm as lgb
import numpy as np

from metrics import SIZE, STAGES, match, require, check


def coords(ids, lookup):
    # First occurrence in each lane, separate row key spaces.
    n = len(ids)
    delta = np.arange(n, dtype="i8")[:, None] * SIZE
    code = (lookup + delta).ravel()
    ix = np.argsort(code, kind="stable")
    p = code[ix]
    q = ids + delta
    where = np.searchsorted(p, q).clip(max=len(p) - 1)
    return np.where(p[where] == q, ix[where] % lookup.shape[1], -1)


def values(stage, z, route, sl, target=None):
    fixed, extra = z["fixed"][sl], z["extra"][sl]
    pop = z["pop"]
    if target is None:
        ids = fixed
    else:
        ids = target[sl]
    x = []
    for left, right in [(0, 200), (200, 1200), (1200, 2200), (2200, 2700)]:
        pos = coords(ids, fixed[:, left:right])
        x.append(np.where(pos < 0, 0, 1 / np.log2(2 + pos.clip(min=0))))
    if target is None:
        rank = np.broadcast_to(1 / np.log2(2 + np.arange(300)), extra.shape)
        x = [np.pad(a, ((0, 0), (0, 300))) for a in x]
        x.append(np.pad(rank, ((0, 0), (2700, 0))))
        ids = np.column_stack((fixed, extra))
        sim = np.concatenate((z["sf"][sl], z["se"][sl]), axis=1)
    else:
        pos = coords(ids, extra)
        x.append(np.where(pos < 0, 0, 1 / np.log2(2 + pos.clip(min=0))))
        at = coords(ids, np.column_stack((fixed, extra)))
        require((at >= 0).all(), "pool subset")
        sim = np.concatenate((z["sf"][sl], z["se"][sl]), axis=1)[np.arange(len(ids))[:, None], at]
    x.extend([np.sum(x, axis=0), np.sum(np.array(x) > 0, axis=0)])
    shown, clicked = pop[ids].transpose(2, 0, 1)
    x.extend([np.log1p(shown), np.log1p(clicked), (clicked + 0.5) / (shown + 3)])
    x.extend(sim.transpose(2, 0, 1))
    x.extend([np.maximum(sim[:, :, 2], sim[:, :, 7]), sim[:, :, 2] * sim[:, :, 7]])
    return ids, np.stack(x, axis=2, dtype="f")


def load(stage, route):
    z = dict(np.load(stage + ".npz"))
    z["extra"] = z["seq"] if route == "seq" else np.load(stage + "-" + route + ".npy")
    z["sf"], z["se"] = [
        np.load(stage + "-" + name + "-sim.npy", mmap_mode="r") for name in ["fixed", route]
    ]
    z["pop"] = np.load("pop.npy")
    return z


def chunks(n):
    for i in range(0, n, 192):
        yield slice(i, min(i + 192, n))


def allowed(ids, h):
    # Remove duplicates and recent clicks before selecting. The fixed lanes may contain
    # older impressions (as in the archive). The new 300 slots exclude those too.
    order = np.argsort(ids, kind="stable")
    val = np.take_along_axis(ids, order, axis=1)
    keep = ~match(ids, h)
    row, col = np.where(np.diff(val) == 0)
    keep[row, order[row, col + 1]] = False
    return keep


def learn():
    z = load("dev", "seq")
    y = np.load("dev-labels.npy")
    require(z["t"].max() < 1732705200, "training cutoff")
    rng = np.random.default_rng(1117)
    rows, labels, rank_x, rank_y = [], [], [], []
    for sl in chunks(len(y)):
        ids, x = values("dev", z, "seq", sl)
        rel = match(ids, y[sl])
        keep = allowed(ids, z["h"][sl]) & (rel | (rng.random(ids.shape) < 0.06))
        rows.append(x[keep])
        labels.append(rel[keep])
        pool, px = values("dev", z, "seq", sl, z["pool"])
        rank_x.append(px)
        rank_y.append(match(pool, y[sl]))
    for name, xx, yy in [("admit", rows, labels), ("final", rank_x, rank_y)]:
        a, b = np.concatenate(xx), np.concatenate(yy)
        params = dict(
            objective="binary",
            num_leaves=15,
            min_data_in_leaf=120,
            learning_rate=0.07,
            num_threads=5,
            verbosity=-1,
            seed=1117,
            deterministic=True,
            force_col_wise=True,
            lambda_l2=3.0,
            max_bin=63,
        )
        group = None
        if name == "final":
            params.update(objective="lambdarank", lambdarank_truncation_level=12)
            group = [210] * len(y)
        print(name, a.shape, int(b.sum()))
        model = lgb.train(
            params,
            lgb.Dataset(a.reshape(-1, a.shape[-1]), label=b.astype("i").ravel(), group=group),
            num_boost_round=75,
        )
        model.save_model(name + ".txt")


def predict(model, x):
    return model.predict(x.reshape(-1, x.shape[-1]), num_threads=5, raw_score=True).reshape(
        x.shape[:2]
    )


def order(ids, x, k, model):
    return np.take_along_axis(ids, np.argsort(-predict(model, x), kind="stable")[:, :k], axis=1)


def evaluate(stage, route, original=False):
    z = load(stage, route)
    admit, final = [lgb.Booster(model_file=k + ".txt") for k in ("admit", "final")]
    pools, tops = [], []
    if original:
        original100 = np.load(stage + "-top.npy")
    for sl in chunks(len(z["u"])):
        if original:
            pool = z["pool"][sl]
            ids, x = values(stage, z, route, sl, original100)
            top = order(ids, x, 100, final)
            require(np.array_equal(np.sort(top), np.sort(original100[sl])), "changed membership")
        else:
            ids, x = values(stage, z, route, sl)
            mask = allowed(ids, z["h"][sl])
            # Hold the central 105 fixed across routes; the remaining positions compete.
            scores = np.where(mask, predict(admit, x), -np.inf)
            core = np.argsort(-scores[:, :2700], kind="stable")[:, :105]
            row = np.arange(len(ids))[:, None]
            scores[row, core] = -np.inf
            extra = np.argsort(-scores, kind="stable")[:, :105]
            take = np.column_stack((core, extra))
            pool = ids[row, take]
            check(pool, 210)
            top = order(pool, x[row, take], 100, final)
        pools.append(pool)
        tops.append(top)
    name = "rerank" if original else route
    np.savez(
        stage + "-" + name + ".npz", route=z["extra"], pool=np.vstack(pools), top=np.vstack(tops)
    )
    print(stage, name, "done")


if __name__ == "__main__":
    for task in sys.argv[1:]:
        if task == "train":
            learn()
        else:
            for s in STAGES:
                evaluate(s, "seq" if task == "rerank" else task, task == "rerank")
