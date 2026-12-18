"""Request-time reader profile and fixed-budget CPU retrieval, shared by replay and serving."""
from pathlib import Path

import faiss
import numpy as np

FRESH = 24
WINDOW = 1800
N = 1983938


class Catalog:
    def __init__(self, root):
        root = Path(root)
        self.index = faiss.read_index(str(root / "catalog.faiss"))
        self.vec = np.load(root / "vectors.npy", mmap_mode="r")
        with np.load(root / "topics.npz") as meta:
            self.topic, self.sub = meta["topic"], meta["sub"]
        if self.index.ntotal != N or self.vec.shape != (N, self.index.d):
            raise ValueError("invalid semantic index")

    def context(self, uid, at, profile, events):
        # Each row is [available time, user, note, strength, search]. Oldest first.
        if len(events) and (events[-1, 0] >= at or events[0, 0] < at - WINDOW):
            raise ValueError("event outside causal window")
        mine = events[events[:, 1] == uid]
        weights = {}
        for ts, _, item, strength, search in mine[::-1]:
            w = (1 + .25 * search) * strength * np.exp(-(at - ts) / 900.)
            weights[item] = max(weights.get(item, 0.), w)
        anchors = list(weights)[:12]
        hist = [int(x) for x in profile if x >= 0 and x not in weights][:20]
        notes = anchors + hist
        if not notes:
            return None
        w = np.array([weights[v] for v in anchors] + [.46 * .82**i for i in range(len(hist))], "f")
        w /= w.sum()
        vs = self.vec[notes]
        center = w @ vs
        center /= max(1e-7, np.linalg.norm(center))
        query = .72 * center + .28 * vs[0]
        return (notes, w, vs, query, len(anchors), set(weights))

    def retrieve(self, uid, at, ctx, events, excluded):
        faiss.omp_set_num_threads(1)
        notes, w, vs, query, n_recent, seen = ctx
        banned = excluded | seen | set(notes)
        # Previous readers' recent clicks provide an independent short-lived source.
        other = events[events[:, 1] != uid]
        if len(other):
            ids, inv, count = np.unique(other[:, 2], return_inverse=True, return_counts=True)
            age = at - other[:, 0]
            impulse = np.bincount(inv, np.exp(-age / 420.) * np.minimum(2., other[:, 3]))
            hot = self.vec[ids] @ query + .22 * np.log1p(count) + .15 * np.log1p(impulse)
            take = min(len(ids), 384)
            ix = np.argpartition(-hot, take - 1)[:take]
            recent = ids[ix[np.lexsort((ids[ix], -hot[ix]))]]
        else:
            ids, count, impulse, recent = (np.empty(0, "i"),) * 4
        # Exactly 24 slots are available, including semantic backfill.
        extra = []
        for v in recent:
            if v not in banned:
                extra.append(int(v))
                if len(extra) == 16:
                    break
        n_trend = len(extra)
        omit = np.array(sorted(banned | set(extra)), dtype=np.int64)
        omitted = faiss.IDSelectorBatch(omit)
        allowed = faiss.IDSelectorNot(omitted)
        params = faiss.SearchParametersIVF(nprobe=12, sel=allowed)
        semantic = self.index.search(query.reshape(1, -1), FRESH-n_trend, params=params)[1][0]
        if np.any(semantic < 0):
            raise ValueError("insufficient fresh items")
        extra.extend(semantic.tolist())
        return np.asarray(extra, "i"), n_trend, (ids, count, impulse)

    def features(self, ids, rank, scores, ctx, popularity, sources):
        notes, w, vectors, query, n_recent, _ = ctx
        topic, sub = self.topic, self.sub
        a = self.vec[ids]
        sim = a @ vectors.T
        same1 = topic[ids, None] == topic[notes]
        same2 = sub[ids, None] == sub[notes]
        hot, count, impulse = popularity
        pos = np.searchsorted(hot, ids)
        hit = (np.r_[hot, -1][pos] == ids)
        freq = np.r_[count, 0][pos] * hit
        burst = np.r_[impulse, 0][pos] * hit
        recent = sim[:, :max(n_recent, 1)]
        return np.column_stack([
            rank, scores, scores - scores[0], sources,
            np.log1p(freq), np.log1p(burst), a @ query, sim[:, 0],
            sim.max(1), sim @ w, recent.max(1), recent.mean(1),
            same1 @ w, same2 @ w, same1[:, 0], same2[:, 0],
            (a[:, :128] @ vectors[:, :128].T).max(1),
            (a[:, 128:] @ vectors[:, 128:].T).max(1),
            np.full(len(ids), n_recent),
        ]).astype("f")

    def frame(self, base, i, at, events, exclusions=()):
        uid = base["users"][i]
        ctx = self.context(uid, at, base["hist"][i], events)
        if ctx is None or ctx[4] == 0:
            return None
        old = base["ids"][i]
        fixed = np.concatenate([base["fixed"][i], base["seq"][i, :-FRESH]])
        live = set(fixed.tolist())
        ptr = base["ptr"]
        exclude = set(exclusions) | set(base["seen"][ptr[i]:ptr[i+1]].tolist())
        extra, n, pop = self.retrieve(uid, at, ctx, events, live | exclude | set(old.tolist()))
        positions = {v: j for j, v in enumerate(old.tolist())}
        # Reuse retained front members, then fill the 186 static slots strictly
        # from the surviving original pool. No widening of the 210 or 100.
        keep = [v for v in old.tolist() if v in live]
        tail = [v for v in base["pool"][i].tolist() if v in live and v not in positions]
        kept = (keep + tail)[:210-FRESH]
        ids = np.array(kept + extra.tolist(), "i")
        if len(ids) != 210 or len(set(ids.tolist())) != 210:
            raise ValueError("candidate budget")
        rank = np.array([positions.get(v, 100) for v in kept] + [100]*FRESH)
        scores = base["scores"][i][rank.clip(max=99)].astype("f")
        sources = np.r_[np.where(rank[:-FRESH] < 100, 0, 1), np.full(n, 2), np.full(FRESH-n, 3)]
        x = self.features(ids, rank, scores, ctx, pop, sources)
        return ids, x, ctx[-1]


def select(pool, x, seen, prediction, blend, bonus, quota, profile_boost=0.):
    """Score [batch,210] with no access to labels. Reserve a bounded fresh tail."""
    row = np.arange(len(x))[:, None]
    incumbents = x[:, :, 0] < 100
    fresh = x[:, :, 3] >= 2
    prior = x[:, :, 1]
    center = (prior[:, :1] - prediction[:, :1])
    learned = prediction + np.clip(center, -1.5, 1.5)
    utility = np.where(incumbents, prior + blend*(learned-prior),
                       learned + bonus - .9*fresh)
    utility += profile_boost * (.6*x[:, :, 6] + .4*x[:, :, 13])
    utility = np.where(seen, -100., utility)
    choose = np.argsort(-utility, axis=1, kind="stable")[:, :100]
    if quota:
        best = np.argsort(-np.where(fresh, utility, -np.inf), axis=1, kind="stable")[:, :quota]
        tmp = utility.copy()
        tmp[row, best] = np.inf
        chosen = np.argsort(-tmp, axis=1, kind="stable")[:, :100]
        choose = np.take_along_axis(chosen, np.argsort(-utility[row, chosen], axis=1, kind="stable"), axis=1)
    return pool[row, choose], utility[row, choose].astype("f"), choose


def protected(pool, x, prediction, params, counts, delivered, blocked, topic, sub, *, fresh=True):
    """Keep mild on eligible incumbents. Show the best semantic discovery after the head."""
    from backend.online.sequence_experiment import mild

    blocked = set(blocked)
    allowed = [i for i,v in enumerate(pool.tolist()) if v not in blocked]
    incumbents = [i for i in allowed if x[i, 0] < 100]
    old = pool[incumbents]
    head = mild(old.tolist(),x[incumbents,1],topic[old],sub[old],counts,delivered)[:10]
    seen = np.ones(len(pool),bool)
    seen[allowed] = False
    if not fresh:
        seen |= x[:,3] >= 2
    ranked, _, _ = select(pool[None],x[None],seen[None],prediction[None],**dict(params,quota=0))
    discoveries = [i for i in allowed if x[i,3] >= 2]
    if fresh and discoveries:
        best = max(discoveries, key=lambda i: x[i,6] + .15*x[i,13])
        head.append(int(pool[best]))
    valid = set(pool[~seen].tolist())
    return list(dict.fromkeys(head + [v for v in ranked[0].tolist() if v in valid]))[:100]
