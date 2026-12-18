"""Freeze score fusion on completed requests before 21:00. Preserve all 210 IDs."""
import json
from pathlib import Path
import numpy as np
from scipy.special import log_expit
from examples_seq import HARD
from profiles import A
from pool_inputs import snapshot,split
from lock_policy import page,digest
from policy_fit import subset,centered,utility
from metrics import score,summary,check,match

SEEDS=(182,473,901)
# (click correction, context correction, fraction of old preference to remove).
GRID=[(.3,0,0),(.65,0,0),(.3,.06,0),(.65,.06,0),(.45,.15,0),
      (0,.1,0),(.5,.05,.5),(.8,.1,1.)]


def data(tag):
    raw=snapshot(tag)
    z=dict(np.load(A/(tag+"-dynamic.npz")))
    d=dict(np.load(tag+".npz"))
    for k in ("u","t"):
        assert np.array_equal(d[k],raw[k])
    assert np.array_equal(d["ids"],z["ids"])
    from pool_inputs import prefix
    recent=np.load(prefix(tag)+"-nrecent.npy")>0
    # Retain the archive's float64 arithmetic to reproduce near-ties exactly.
    from lock_policy import values,PREV
    base=values(z,[np.where(recent[:,None],a,b) for a,b in zip(PREV,[0.,0.,.5,.5])])
    p=dict(np.load(HARD/(tag+"-preference.npz")))
    d.update(z,base=base,exposure=np.load(HARD/(tag+"-exposure.npy")),fresh=raw["fresh"],
             signal_ctr=p["ctr"],signal_random=p["random"])
    d["baseline"]=utility(d,"random",.25,.60)
    d["old_pref"]=d["baseline"]-utility(d,"random",.25,0.)
    return d


def signals(tag,kind,idx,seeds=SEEDS):
    model="set" if kind=="set" else "seq"
    key="shuffled" if kind=="shuffled" else "normal"
    return np.mean([np.load(f"{model}-{seed}-{tag}.npz")[key][idx] for seed in seeds],axis=0)


def render(d,s=None,config=None):
    value=d["baseline"]
    if s is not None:
        beta,alpha,replace=config
        ctr,rel=s[:,:,0],s[:,:,1]
        value=value+beta*centered(log_expit(ctr))+alpha*centered(rel)-replace*d["old_pref"]
    assert np.isfinite(value).all()
    out=page(d,dict(d,request=value),[0,0,1,0])[0]
    assert match(out,d["ids"]).all()
    return out


def seal():
    y,_,_,idx=split(snapshot("evening"))
    d=subset(data("evening"),idx)
    s=signals("evening","seq",idx)
    def test(a):
        return summary(score(a,y[idx]),a)
    base=test(render(d))
    trials=[]
    for params in GRID:
        r=test(render(d,s,params))
        trials.append(dict(params=params,**r))
        print(params,r["users_hit_requests"],r["ndcg10"])
    safe=[r for r in trials if r["ndcg10"]>=base["ndcg10"]*.98 and r["recall100"]>=base["recall100"]*.98]
    winner=max(safe or trials,key=lambda r:(r["users_hit_requests"],r["ndcg10"]))
    paths=[*sorted(Path("code").glob("*.py")),*sorted(Path(".").glob("*.pt")),
           *sorted(Path(".").glob("*-*-*.npz")),HARD/"sealed.json",A/"locked.json",
           HARD/"code/policy_fit.py",A/"code/lock_policy.py"]
    for tag in ("evening","early","later","extra"):
        paths.extend([A/(tag+"-dynamic.npz"),HARD/(tag+"-exposure.npy"),HARD/(tag+"-preference.npz")])
    result=dict(baseline=base,grid=trials,chosen=winner,passed_guard=bool(safe),seeds=SEEDS,
                guard="at least 98% of reference ndcg10 and recall100 on dev, then hit10 and ndcg10",
                sha256={str(p):digest(p) for p in paths})
    print("base",base,"winner",winner)
    with open("frozen.json","x") as f:
        json.dump(result,f,indent=2)


if __name__=="__main__":
    seal()
