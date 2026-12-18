"""Lock all ranked lists independent of the test targets. Verify the archived control."""
import json

import numpy as np

from policy_fit import load,render,subset,NAMES,digest
from profiles import A
from pool_inputs import prefix,match,check


def run(name,config):
    old = np.load(A/("route-"+name+".npz"))
    tag = "evening" if name in ("pending","minute") else name
    d = load(tag)
    if tag=="evening":
        keys = {(u,t):i for i,(u,t) in enumerate(zip(d["u"],d["t"]))}
        d = subset(d,[keys[k] for k in zip(old["u"],old["t"])])
        cold = dict(u=[],t=[],top=np.empty((0,100),"i"))
    else:
        cold = np.load(prefix(tag)+"-cold.npz")
    u = np.r_[d["u"],cold["u"]].astype("i")
    t = np.r_[d["t"],cold["t"]].astype("i")
    ix = np.lexsort((u,t))
    assert np.array_equal(u[ix],old["u"]) and np.array_equal(t[ix],old["t"])
    result = dict(u=u[ix],t=t[ix],warm=ix.argsort()[:len(d["t"])])
    choice = config["chosen"]
    arms = dict(baseline={},selected={k:choice[k] for k in ("kind","alpha","beta")})
    for k in NAMES:
        arms[k] = dict(kind=k,**config["matched_test"])
    for arm,opt in arms.items():
        a = render(d,**opt)
        result[arm] = np.vstack([a,cold["top"]])[ix]
        check(result[arm],100)
    assert np.array_equal(result["baseline"],old["routed"])
    assert match(result["selected"][result["warm"]],d["ids"]).all()
    print(name,len(ix),np.sum(result["selected"][:,:10]!=old["routed"][:,:10]),flush=True)
    np.savez(name+"-pred.npz",**result)


if __name__=="__main__":
    seal = json.load(open("sealed.json"))
    for f,sha in seal["sha256"].items():
        assert digest(f)==sha,f
    names = ["early","later","extra","pending","minute"]
    for fold in names:
        run(fold,seal)
    paths = ["sealed.json","code/predict.py"]+[s+"-pred.npz" for s in names]
    with open("manifest.json","x") as f:
        json.dump({p:digest(p) for p in paths},f,indent=2)
