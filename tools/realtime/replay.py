"""Produce chronological state from historical events, score labels separately."""
import os
import sys
from pathlib import Path
from multiprocessing import Pool

import duckdb
import numpy as np

from backend.online.realtime import Catalog, WINDOW, FRESH

R = Path(os.environ["REPLAY"])
J = Path(os.environ["JOINT"])
S = Path(os.environ["SNAPSHOT"])
PUBLIC = Path(os.environ["PUBLIC"])
START, SPLIT, TEST = 1732705200, 1732711500, 1732716000


def events_and_targets(test):
    rows, labels, finish = [], {}, {}
    with duckdb.connect(config={"threads": 4}) as db:
        streams = [(S/"logs/recommendation_train", False), (S/"logs/search_train", True)]
        if test:
            streams.append((PUBLIC, False))
        for path, search in streams:
            col = "search_result_details_with_idx" if search else "rec_result_details_with_idx"
            stamp = "search_timestamp" if search else "request_timestamp"
            data = db.execute(f"""
              SELECT user_idx, list_min(list_transform({col},x->x.{stamp})) t,
                     list_max(list_transform({col},x->x.{stamp})) last_ts,
                     list_transform(list_filter({col},x->x.click>0 OR x.like>0 OR x.collect>0),
                         x-> [x.note_idx, x.click, x.like, x.collect])
              FROM read_parquet(?) WHERE last_ts>=? AND t<?""",
              [str(path/"*.parquet"), START-WINDOW-61, TEST if path != PUBLIC else TEST+4200]).fetchall()
            for u, t, end, actions in data:
                is_label = not search and (path == PUBLIC if test else path != PUBLIC)
                if is_label and t >= (TEST if test else START):
                    key = (int(u), int(t))
                    assert key not in labels
                    labels[key] = sorted({int(v) for v,c,l,b in actions if c})
                    finish[key] = int(end) + 60
                for v, c, like, save in actions:
                    rows.append((int(end)+60, u, int(v), 1+int(like>0)+2*int(save>0), int(search)))
    return np.array(sorted(set(rows)), "i"), labels, finish


def state(test):
    parts = ["public"] if test else ["evening", "last"]
    packs, cold = [], []
    for name in parts:
        raw = dict(np.load(R / (name + ".npz")))
        d = dict(np.load(R / (name + "-exact.npz")))
        assert all(np.array_equal(raw[k], d[k]) for k in ("u", "t"))
        packs.append(dict(users=d["u"], t=d["t"], ids=d["new"], scores=d["score"].astype("f"),
                          hist=raw["h"], sizes=np.diff(raw["ptr"]), **{k:raw[k] for k in ("seq","fixed","pool","seen")}))
        cold.append(dict(np.load(R/"public-cold.npz" if test else J/(name+"-fallback.npz"))))
    base = {k:np.concatenate([p[k] for p in packs]) for k in packs[0]}
    base["ptr"] = np.r_[0, np.cumsum(base.pop("sizes"))]
    all_u, all_t, all_ids = [np.concatenate([base[k]]+[c[a] for c in cold])
                             for k,a in (("users","u"),("t","t"),("ids","top"))]
    ix = np.lexsort((all_u,all_t))
    row = np.where(ix<len(base["users"]), ix, -1)
    assert np.array_equal(row[row>=0], np.arange(len(base["users"])))
    return base, dict(u=all_u[ix], t=all_t[ix], row=row, ids=all_ids[ix], scores=base["scores"])


def frame(i):
    t = int(base["t"][i])
    lo, hi = times.searchsorted([t-WINDOW, t])
    e = events[max(lo,hi-50000):hi]
    out = catalog.frame(base,i,t,e)
    if out is None:
        return None
    ids, x, seen = out
    fixed = np.r_[base["fixed"][i], base["seq"][i,:-FRESH]]
    assert len(fixed)+FRESH==3000 and set(ids[:-FRESH]) <= set(fixed)
    assert set(ids[-FRESH:]).isdisjoint(fixed)
    return i, ids, x, np.isin(ids,list(seen)), np.isin(base["ids"][i],list(seen))


def main(test, frozen=False):
    global events,base,catalog,times
    tag = "test" if test else "dev"
    base,d = state(test)
    events,labels,finish = events_and_targets(test)
    if frozen:
        tag = "frozen"
        # Each reader's earliest list is reused unchanged. A first cold list stays cold.
        first = {}
        take = []
        rows = []
        for j,u in enumerate(d["u"]):
            k = first.setdefault(u,j)
            d["ids"][j]=d["ids"][k]
            original = d["row"][k]
            rows.append(len(take) if original >= 0 else -1)
            if original >= 0:
                take.append(original)
        seen, ptr = base["seen"],base["ptr"]
        base = {k:v[take] for k,v in base.items() if k not in ("seen","ptr","t")}
        d["row"]=np.array(rows)
        base["t"]=d["t"][d["row"]>=0]
        d["scores"]=base["scores"]
        base["seen"]=np.concatenate([seen[ptr[i]:ptr[i+1]] for i in take])
        base["ptr"]=np.r_[0,np.cumsum(np.diff(ptr)[take])]
    times = events[:,0]
    assert len(labels)==len(d["u"])
    y = np.full((len(labels), max(map(len,labels.values()))),-1,"i")
    done = []
    for i,k in enumerate(zip(d["u"],d["t"])):
        y[i,:len(labels[k])] = labels[k]
        done.append(finish[k])
    assert np.all(y[:,0]>=0)
    del labels,finish
    print(tag,len(y),int((y>=0).sum()),len(events),flush=True)
    catalog = Catalog("assets")
    active = []
    with Pool(6) as workers:
        for j,item in enumerate(workers.imap(frame, range(len(base["users"])),chunksize=48)):
            if item is not None:
                active.append(item)
            if not j%2000:
                print(tag,j,len(active),flush=True)
    for k,v in zip(("active","pool","x","seen","old_seen"),zip(*active)):
        d[k] = np.stack(v)
    np.savez(tag+"-features.npz",**d)
    np.savez(tag+"-targets.npz",y=y,done=done)
    print(tag,len(active),"updated", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] in ("test","frozen"),sys.argv[1]=="frozen")
