"""Tune on completed evening examples. The test set is never used to choose a gate."""
import hashlib
import json
from pathlib import Path

import numpy as np
from history_io import base, labels, CUT, H21, R, J
from metrics import check, match, score, summary
from policy import diversify, full

MILD = [.05,.08,.325,2]
KEEP = 186


def load(tag, idx):
    return {k:v[idx] for k,v in np.load(tag+"-value.npz").items()}


def utility(z, w):
    return sum(a*z[k] for a,k in zip(w, ("prior","weighted","click","live")))


def front(ids, val):
    idx = np.argsort(-val,axis=1,kind="stable")[:,:100]
    return tuple(np.take_along_axis(a,idx,1) for a in (ids,val))


def mild(u,t,ids,val):
    check(ids,100)
    top = diversify(dict(u=u,t=t,warm=np.ones(len(t),bool),new=ids,score=val),MILD)
    return full(top,ids)


def digest(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def choose():
    d = base("evening")
    y,_,end = labels("evening",d["u"],d["t"])
    m = (d["t"]>=CUT)&(end<H21)&(y[:,0]>=0)
    u,t,y = d["u"][m],d["t"][m],y[m]
    z = load("evening",m)
    c = load("evening-control",m)
    original = mild(u,t,d["ids"][m],d["score"][m])
    def evaluate(ids):
        stats = score(ids,y)
        return summary(stats,ids)
    ref = evaluate(original)
    grid = []
    for w in ([1,0,0,0],[.75,.25,0,0],[.5,.5,0,0],[.25,.75,0,0],[0,1,0,0],
              [.4,.25,.35,0],[.35,.4,.15,.10],[.25,.5,0,.25],[.6,0,.4,0]):
        row = dict(weights=w)
        for name,p in [("joint",z),("unchanged",c)]:
            ids = mild(u,t,*front(p["ids"],utility(p,w)))
            row[name] = evaluate(ids)
        grid.append(row)
    best = max(grid,key=lambda r:(r["joint"]["ndcg10"],r["joint"]["hits10"]))
    w = best["weights"]
    # Best proposal for a one-slot exploration diagnostic only.
    # Main arm always competes by learned utility without quotas.
    val = utility(z,w)
    gap = val[:,KEEP:].max(1) - np.sort(val[:,:KEEP])[:,-10]
    threshold = float(np.quantile(gap,.95))
    extra = dict(reference=ref,best=best,grid=grid,first=int(t.min()),last_available=int(end[m].max()),
                 gated_min_margin=threshold,design="natural, original-210, drop-new, explore-5pct, force-one, last-request cache",
                 criterion="dev mean ndcg10, ties by hits10",mild=MILD,budget=[3000,210,100,10],
                 seeds=[231218,736,6321])
    files = [*Path("scripts").glob("*.py"),Path("joint.pt"),Path("click.lgb"),Path("weighted.lgb"),
             Path("diverse.so"),R/"policy.py",J/"cal-joint.txt",*Path(".").glob("joint-*.pt")]
    extra["sha256"] = {str(f):digest(f) for f in files}
    with open("frozen.json","x") as f:
        json.dump(extra,f,indent=2)
    print("baseline",ref,"choice",best,"gate",threshold)


if __name__ == "__main__":
    choose()
