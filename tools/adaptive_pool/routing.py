"""Exploratory recency split. Render both branches with one exposure history."""
import json
import numpy as np
from history_io import H21, J
from pool_inputs import snapshot,old,prefix,split,take,check,match
from lock_policy import PREV, digest, page,mild,values


def routes(name,idx,weights):
    d = snapshot(name)
    fold = {k:d[k][idx] for k in ("u","t","fresh")}
    base = mild(fold["u"],fold["t"],*[v[idx] for v in old(name)])
    fixed,dynamic = [{k:v[idx] for k,v in np.load(name+"-"+arm+".npz").items()}
                     for arm in ("fixed","dynamic")]
    recent = np.load(prefix(name)+"-nrecent.npy")[idx]>0
    blend = [np.where(recent[:,None],a,b) for a,b in zip(PREV,weights)]
    result = dict(reference=base,fixed=page(fold,fixed,PREV)[0],
                  adaptive=page(fold,dynamic,weights)[0],routed=page(fold,dynamic,blend)[0])
    return fold,recent,result


def public(name,weights):
    d,r,pages = routes(name,slice(None),weights)
    cold = np.load(prefix(name)+"-cold.npz")
    u,t = np.r_[d["u"],cold["u"]],np.r_[d["t"],cold["t"]]
    idx = np.lexsort((u,t))
    prev = np.load(name+"-predictions.npz")
    assert np.array_equal(prev["u"],u[idx]) and np.array_equal(prev["t"],t[idx])
    for k in pages:
        pages[k] = np.vstack([pages[k],cold["top"]])[idx]
        if k!="routed":
            assert np.array_equal(pages[k],prev[k])
    np.savez("route-"+name+".npz",u=u[idx],t=t[idx],**pages)


def unseen(weights):
    d = snapshot("evening")
    _,_,tr,dev = split(d)
    # All held-out warm requests start after training. The final minute starts
    # strictly after the latest development request. No label from either subset
    # was used to select the candidate gate, the weights or the recency split.
    idx = np.setdiff1d(np.flatnonzero(d["t"]>=1732709700),dev)
    assert not np.intersect1d(idx,tr).size and d["t"][dev].max()<H21-60
    for key,sel in (("pending",idx),("minute",idx[d["t"][idx]>=H21-60])):
        z,recent,outs = routes("evening",sel,weights)
        np.savez("route-"+key+".npz",u=z["u"],t=z["t"],**outs)


if __name__=="__main__":
    locked = json.load(open("locked.json"))
    for path,sha in locked["sha256"].items():
        assert digest(path)==sha
    weights = locked["choice"]["weights"]
    for k in locked["test"]:
        public(k,weights)
    unseen(weights)
    paths = ["route-"+k+".npz" for k in locked["test"]+["pending","minute"]]
    with open("route-lock.json","x") as f:
        json.dump({p:digest(p) for p in paths+["code/routing.py","locked.json"]},f,indent=2)
