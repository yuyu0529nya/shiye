"""Post-hoc attribution: erase recent reader interests while retaining all 210 candidates,
the actual refresh schedule, duplicate suppression and contemporaneous popularity.
This tests the interest features used for selection, not the retrieval query.
"""
import json
import sys
import numpy as np
import lightgbm as lgb

from backend.online.realtime import Catalog
from evaluate import get, ASSETS, metrics, paired, score
from guard import serve
from replay import state


def main(tag):
    d = get(tag)
    base, data = state(True)
    by_user = {}
    for i,u in enumerate(base["users"]):
        by_user.setdefault(u,i)
    cat = Catalog(ASSETS)
    for j,r in enumerate(d["which"]):
        u=d["u"][r]
        i=by_user[u] if tag=="frozen" else data["row"][r]
        assert u==base["users"][i] and np.array_equal(d["ids"][r],base["ids"][i])
        ctx=cat.context(u,d["t"][r],base["hist"][i],np.empty((0,5),dtype="i"))
        old=d["x"][j]
        empty=(np.empty(0,"i"),)*3
        new=cat.features(d["pool"][j],old[:,0],old[:,1],ctx,empty,old[:,3])
        new[:,:6]=old[:,:6]
        d["x"][j]=new
    model=lgb.Booster(model_file=str(ASSETS/"update.txt"))
    params=json.loads((ASSETS/"policy.json").read_text())
    frozen=serve(d,model,params,"guard")
    full=np.load(tag+"-guard.npz")["guard"]
    mask=np.ones(len(full),bool)
    v=dict(long_only=metrics(d,frozen,mask),updated=metrics(d,full,mask),
           paired=paired(d["u"],score(full,d["y"]),score(frozen,d["y"])),
           changed100=int(np.any(np.sort(full)!=np.sort(frozen),axis=1).sum()))
    print(tag,"increment from interest features",v["paired"]["recall100"],v["changed100"])
    with open(tag+"-isolate.json","w") as f:
        json.dump(v,f,indent=2)


if __name__=="__main__":
    main(sys.argv[1])
