"""Materialize two rankings on a single verified top 100 per user."""
import json
import os
from pathlib import Path

import numpy as np
from score import OLD, J, W, base, bank, calibrate, check, guard, lgb, nets, rank100, require
from retrieve import digest


def main():
    guard(True)
    cfg = json.loads((Path(os.environ["REPLAY"]) / "frozen.json").read_text())
    for name, checksum in cfg["sha"].items():
        if Path(name).is_absolute() or name.endswith((".pt", ".npy", ".npz")):
            require(digest(name) == checksum, name)
    pool = np.load("mid/pool.npy").astype("i")
    front = np.load("mid/front.npy").astype("i")
    check(pool, 210)
    check(front, 100)
    d = dict(np.load("site.npz"))
    require(np.array_equal(d["u"], np.load("pub/queries.npz")["user"][np.load("pub/control.npz")["active"]]), "profile")
    d["pool"] = pool
    np.savez("slate.npz", **d)
    os.replace("slate.npz", "site.npz")
    np.save("site-top.npy", front)
    d = base.load("site", "seq")
    model = lgb.Booster(model_file=str(OLD / "final.txt"))
    old, slots = [], []
    for sl in base.chunks(len(pool)):
        ids, x = base.values("site", d, "seq", sl, front)
        old.append(base.order(ids, x, 100, model))
        full = np.column_stack([d["fixed"][sl], d["seq"][sl]])
        require((base.coords(pool[sl], full) >= 0).all(), "outside retrieval")
        require((base.coords(ids, pool[sl]) >= 0).all(), "outside pool")
        slots.append(base.coords(ids, full) + 1)
    calibrate.OLD = W
    new = lgb.Booster(model_file=str(J / "cal-joint.txt"))
    x, _, _, members = calibrate.features("site", "seq", bank(), nets("joint"))
    scores = .75 * base.predict(new, x) + .25 * x[:, :, 0]
    ordered, utility = rank100(pool, members, scores)
    idx = base.coords(ordered, front)
    rank = np.take_along_axis(np.vstack(slots), idx, axis=1)
    meta = np.load(Path(os.environ["SNAPSHOT"]) / "base/context/meta.npz")
    require(np.array_equal(np.sort(ordered), np.sort(np.vstack(old))), "membership")
    require(np.isfinite(utility).all(), "score")
    np.savez("release.tmp.npz", users=d["u"], old=np.vstack(old), new=ordered, utility=utility.astype("f"),
             topic=meta["topic"][ordered].astype("i"), subtopic=meta["subtopic"][ordered].astype("i"),
             positions=rank.astype("i"), version="rec-sequence-mild-v1")
    os.replace("release.tmp.npz", "release.npz")
    print("rows", len(ordered), "first changed", int(np.sum(ordered[:, 0] != np.vstack(old)[:, 0])),
          "sha256", digest("release.npz"))


if __name__ == "__main__":
    main()
