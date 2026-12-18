"""Rebuild chronological views with the previous run's positive and skip filters."""
import json
import os
from collections import Counter
from pathlib import Path
import numpy as np
from profiles import S, H19, logs, A
from pool_inputs import CUT, snapshot, take

HARD = Path(os.environ["HARD"])


def pack(z,select):
    idx=np.flatnonzero(select)
    n=len(idx)
    hist=np.full((n,20),-1,"i")
    ids=np.full((n,max(map(len,z["ids"][idx]))),-1,"i")
    clicks=np.zeros_like(ids,dtype="f")
    for i,j in enumerate(idx):
        h,v,y=z["h0"][j],z["ids"][j],z["hits"][j]
        hist[i,:len(h)]=h
        ids[i,:len(v)]=v
        clicks[i,:len(y)]=y
    return dict(u=z["u"][idx],t=z["ts"][idx],end=z["fin"][idx],hist=hist,ids=ids,y=clicks)


def main():
    z=logs(S/"logs/recommendation_train",CUT,True)
    train=pack(z,z["fin"]<H19)
    valid=pack(z,z["ts"]>=H19)
    old=np.load(HARD/"train.npz")
    m=train["ids"]>=0
    assert np.array_equal(old["ids"],train["ids"][m])
    assert np.array_equal(old["y"],train["y"][m])
    assert train["end"].max()<valid["t"].min() and valid["end"].max()<CUT
    counts=Counter()
    past={}
    for uid,row in zip(train["u"],train["hist"]):
        h=row.tolist()
        a=past.get(uid)
        if a is not None and -1 not in a and -1 not in h and h!=a:
            counts["changed"]+=1
            for j in range(1,16):
                if a[j:]==h[:-j]:
                    counts["append"]+=1
                    break
                if a[:-j]==h[j:]:
                    counts["prepend"]+=1
                    break
        past[uid]=h
    assert counts["prepend"]>counts["append"]
    stats=dict(order=counts)
    for tag,d in (("fit",train),("valid",valid)):
        np.savez(tag+".npz",**d)
        stats[tag]=dict(requests=len(d["u"]),impressions=int((d["ids"]>=0).sum()),
                        clicks=int(d["y"].sum()),max_visible=int(d["end"].max()))
    print(stats,flush=True)
    Path("examples.json").write_text(json.dumps(stats,indent=2))
    for tag in ("evening","early","later","extra"):
        d=snapshot(tag)
        ids=np.load(A/(tag+"-dynamic.npz"))["ids"]
        assert np.array_equal(ids,take(d["options"],np.load(A/(tag+"-chosen.npy"))))
        assert (d["h"][:,0]>=0).all()
        np.savez(tag+".npz",hist=d["h"],ids=ids,u=d["u"],t=d["t"])


if __name__=="__main__":
    main()
