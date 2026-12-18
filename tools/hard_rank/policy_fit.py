"""No test labels: select only on the pre-21:00 development replay."""
import json
from pathlib import Path

import numpy as np
from scipy.special import log_expit
from metrics import match,score,summary,check
from profiles import A
from pool_inputs import split,snapshot,prefix
from lock_policy import page,values,digest,PREV

NAMES = ("ctr","random","hard","pairs")
ROUTED = [0.,0.,.5,.5]


def load(name):
    d = snapshot(name)
    z = dict(np.load(A/(name+"-dynamic.npz")))
    recent = np.load(prefix(name)+"-nrecent.npy")>0
    blend = [np.where(recent[:,None],a,b) for a,b in zip(PREV,ROUTED)]
    baseline = values(z,blend)
    pref = dict(np.load(name+"-preference.npz"))
    pref["pairs"] = np.load(name+"-pairs.npy")
    exposure = np.load(name+"-exposure.npy")
    assert np.isfinite(baseline).all() and all(v.shape==baseline.shape for v in pref.values())
    return dict(u=d["u"],t=d["t"],fresh=d["fresh"],**z,base=baseline,exposure=exposure,
                **{"signal_"+k:v for k,v in pref.items()})


def subset(pack,idx):
    return {k:v[idx] for k,v in pack.items()}


def centered(v):
    return v-v.mean(1,keepdims=True)


def utility(d,kind,alpha,beta):
    if kind=="baseline":
        return d["base"]
    # Balance the scales of the matched pairwise arms before blending.
    click = centered(log_expit(d["signal_ctr"]))
    if kind!="ctr":
        other = centered(d["signal_"+kind])
        other *= click.std(1,keepdims=True)/other.std(1,keepdims=True).clip(min=.05)
        click = .45*click+.55*other
    # alpha controls the exposure model and beta the conditional click signal.
    return d["base"]+alpha*centered(d["exposure"]-d["base"])+beta*click


def render(d,kind="baseline",alpha=0,beta=0):
    v = utility(d,kind,alpha,beta)
    # Reuse exact previous mild deduplication and slot-ten rule.
    # Only the final ranking utility changes. 'prior' and 'weighted' stay intact.
    a = page(d,dict(d,request=v),[0,0,1,0])[0]
    check(a,100)
    assert match(a,d["ids"]).all()
    return a


def paired_order(notes,y,views,signals):
    hit = match(notes,y)
    neg = match(notes,views)&~hit
    rows = np.flatnonzero(hit.any(1)&neg.any(1))
    res = dict(requests=len(rows))
    for k,m in signals.items():
        diff = np.concatenate([np.subtract.outer(m[i,hit[i]],m[i,neg[i]]).ravel() for i in rows])
        res["pairs_count"] = len(diff)
        res[k] = float(((diff>0)+.5*(diff==0)).mean())
    return res


def seal():
    d = load("evening")
    y,v,_,dev = split(d)
    d = subset(d,dev)
    y,v = y[dev],v[dev]
    diagnostic = paired_order(d["ids"],y,v,{k:d["signal_"+k] for k in NAMES})
    print("pair diagnostic",diagnostic)
    reference = render(d)
    base = summary(score(reference,y),reference)
    grid = []
    for alpha,beta in [(0,.4),(0,.85),(.25,.6),(.5,.85)]:
        for kind in NAMES:
            page_ids = render(d,kind,alpha,beta)
            r = summary(score(page_ids,y),page_ids)
            grid.append(dict(kind=kind,alpha=alpha,beta=beta,**r))
            print(kind,alpha,beta,r["users_hit_requests"],round(r["ndcg10"],6))
    eligible = [r for r in grid if r["ndcg10"]>=base["ndcg10"]*.98]
    chosen = max(eligible or grid,key=lambda r:(r["users_hit_requests"],r["ndcg10"]))
    print("baseline",base,"selected",chosen)
    files = sorted(Path("code").glob("*.py"))+sorted(Path(".").glob("*.lgb"))
    files += [Path("code/profile.cpp"),Path("profile.so"),A/"code/lock_policy.py",
              A/"locked.json",A/"route-lock.json",A/"manifest.json"]
    files += [A/(tag+"-dynamic.npz") for tag in ("early","later","extra","evening")]
    config = dict(baseline=base,grid=grid,chosen=chosen,diagnostic=diagnostic,
                  criterion="development Hit@10 then NDCG@10, 98% NDCG guard if eligible",
                  matched_test=dict(alpha=.25,beta=.6),budget=[3000,210,100,10],
                  sha256={str(p):digest(p) for p in files})
    with open("sealed.json","x") as f:
        json.dump(config,f,indent=2)


if __name__=="__main__":
    seal()
