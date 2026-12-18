"""Select a ranking blend on pre-21:00 requests, preserve the previous slot-10 rule."""
import hashlib
import json
from pathlib import Path

import numpy as np
from metrics import match, score, summary, check
from decision import mild, front
from history_io import J
from pool_inputs import SOURCE, snapshot, split, old

ARCHIVE = json.loads((SOURCE/"frozen.json").read_text())
PREV = [.25,.75,0.,0.]
assert ARCHIVE["best"]["weights"]==PREV
GRID = [PREV,[1,0,0,0],[0,0,1,0],[0,0,0,1],[.5,0,.5,0],[0,.5,.5,0],
        [0,0,.5,.5],[.25,.25,.25,.25],[0,.5,0,.5]]


def values(z,w):
    return sum(a*z[k] for a,k in zip(w,("prior","weighted","request","residual")))


def page(d,z,w):
    ids = z["ids"]
    score = values(z,w)
    top = mild(d["u"],d["t"],*front(ids,score))
    # Keep the exploratory position decision on its frozen historical scale.
    # It can only select a new note actually admitted to this request.
    prior = values(z,PREV)
    new = match(ids,d["fresh"][:,-24:])
    candidate = np.where(new,prior,-np.inf)
    old10 = np.partition(np.where(new,-np.inf,prior),-10,axis=1)[:,-10]
    gate = candidate.max(1)-old10>=ARCHIVE["gated_min_margin"]
    row = np.flatnonzero(gate)
    choice = ids[row,candidate[row].argmax(1)]
    out = top.copy()
    for i,v in zip(row,choice):
        items = top[i].tolist()
        if v not in items[:10]:
            out[i] = (items[:9]+[v]+[j for j in items[9:] if j!=v])[:100]
    check(out,100)
    assert match(out,ids).all()
    return out,top


def digest(path):
    h = hashlib.sha256()
    with open(path,"rb") as f:
        for buf in iter(lambda:f.read(2**20),b""):
            h.update(buf)
    return h.hexdigest()


def files():
    return [*sorted(Path("code").glob("*.py")),*sorted(Path(".").glob("*.lgb")),
            *sorted(Path(".").glob("*.pt")),Path("diverse.so"),Path("gate.json"),
            J/"cal-joint.txt",SOURCE/"frozen.json",SOURCE/"scripts/decision.py"]


def seal():
    d = snapshot("evening")
    y,_,tr,dev = split(d)
    y = y[dev]
    d = {k:d[k][dev] for k in ("u","t","fresh")}
    def read(name):
        return {k:v[dev] for k,v in np.load("evening-"+name+".npz").items()}
    fixed,dyn = read("fixed"),read("dynamic")
    def evaluate(a):
        return summary(score(a,y),a)
    base = evaluate(mild(d["u"],d["t"],*[v[dev] for v in old("evening")]))
    previous = evaluate(page(d,fixed,PREV)[0])
    grid = []
    for w in GRID:
        a,_ = page(d,dyn,w)
        result = evaluate(a)
        grid.append(dict(weights=w,**result))
        print(w,result["users_hit_requests"],round(result["ndcg10"],6),result["distinct10"])
    # Optimize the requested Hit@10. Reject material losses in head quality.
    safe = [z for z in grid if z["ndcg10"]>=.98*grid[0]["ndcg10"]]
    choice = max(safe,key=lambda r:(r["users_hit_requests"],r["ndcg10"]))
    print("old, fixed, selected",base["users_hit_requests"],previous["users_hit_requests"],choice)
    seal = dict(train=len(tr),development=len(dev),reference=base,previous=previous,
                grid=grid,choice=choice,gate=json.load(open("gate.json"))["selected"],
                criterion="dev Hit@10, NDCG@10 >= 98% of gate-only, tie by NDCG@10",
                budget=[3000,210,100,10],test=["early","later","extra"],
                sha256={str(f):digest(f) for f in files()})
    with open("locked.json","x") as f:
        json.dump(seal,f,indent=2)


if __name__=="__main__":
    seal()
