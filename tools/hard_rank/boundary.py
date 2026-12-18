"""Exploratory, one-slot counterfactual on notes absent from the old fixed slate."""
import json
import numpy as np
from profiles import A
from policy_fit import load, subset, render, utility, digest
from pool_inputs import snapshot, split, match, check, S, P
from verify import ground_truth,delta
from metrics import score

ARM = dict(kind="random",alpha=.25,beta=.6)


def compare(d,fixed,slate):
    ids = d["ids"]
    scores = utility(d,**ARM)
    eligible = ~match(ids,fixed)&~match(ids,slate[:,:10])
    potential = np.where(eligible,scores,-np.inf)
    r = np.arange(len(ids))
    best = ids[r,potential.argmax(1)]
    margin = potential.max(1)-scores[r,(ids==slate[:,9,None]).argmax(1)]
    return margin,best


def change(slate,margin,best,cut):
    out = slate.copy()
    for i in np.flatnonzero(np.isfinite(margin)&(margin>=cut)):
        v = best[i]
        out[i] = (slate[i,:9].tolist()+[v]+[a for a in slate[i,9:].tolist() if a!=v])[:100]
    check(out,100)
    return out


def count(slate,a,y,eligible):
    b,c = [match(y,row[:,:10]) for row in (slate,a)]
    return dict(changed=int((slate[:,9]!=a[:,9]).sum()),clicks=delta(c,b),
                requests=delta(c.any(1),b.any(1)),recovered=int((eligible&c).sum()),
                previous=int((eligible&b).sum()))


def develop():
    y,_,_,dev = split(snapshot("evening"))
    d = subset(load("evening"),dev)
    old = render(d,**ARM)
    fixed = np.load(A/"evening-fixed.npz")["ids"][dev]
    margin,best = compare(d,fixed,old)
    cohort = match(y[dev],d["ids"])&~match(y[dev],fixed)
    trials = []
    for ask in (0,.025,.05,.10,.20,1.):
        cut = 1e6 if ask==0 else float(np.quantile(margin[np.isfinite(margin)],1-ask))
        a = change(old,margin,best,cut)
        trials.append(dict(rate=ask,cut=cut,**count(old,a,y[dev],cohort)))
    chosen = max(range(len(trials)),key=lambda i:(trials[i]["requests"]["net"],trials[i]["clicks"]["net"],-i))
    with open("boundary-plan.json","x") as f:
        json.dump(dict(grid=trials,chosen=chosen,code=digest("code/boundary.py")),f,indent=2)
    return trials,chosen


def run(trials,chosen):
    result = {}
    for tag in ("early","later","extra"):
        d = load(tag)
        z = np.load(tag+"-pred.npz")
        old = z["random"][z["warm"]]
        assert np.array_equal(old,render(d,**ARM))
        fixed = np.load(A/(tag+"-fixed.npz"))["ids"]
        margin,best = compare(d,fixed,old)
        truth = ground_truth(S/"logs/recommendation_train" if tag=="extra" else P,
                             int(d["t"].min()),int(d["t"].max())+1)
        y = np.full((len(old),128),-1,"i")
        for i,k in enumerate(zip(d["u"],d["t"])):
            rel = truth[k][2]
            y[i,:len(rel)] = sorted(rel)
        cohort = match(y,d["ids"])&~match(y,fixed)
        stats = []
        for trial in trials:
            a = change(old,margin,best,trial["cut"])
            assert match(a,d["ids"]).all()
            stats.append(count(old,a,y,cohort))
        result[tag] = stats
        print(tag,chosen,[(r["changed"],r["requests"]["net"],r["recovered"]) for r in stats])
    with open("boundary-results.json","x") as f:
        json.dump(result,f,indent=2)


if __name__=="__main__":
    run(*develop())
