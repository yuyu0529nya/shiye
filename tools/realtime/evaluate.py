"""Locked time split: historical training and validation, then a single later replay."""
import hashlib
import json
import os
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
from backend.online.realtime import select, FRESH
from metrics import match, score, summary, paired, check, FIELDS
from policy import diversify, full, variety
from replay import R, SPLIT, TEST

PARAMS = [.05, .08, .325, 2]
ASSETS = Path("assets")


def get(tag):
    d = dict(np.load(tag+"-features.npz"))
    d.update(np.load(tag+"-targets.npz"))
    d["warm"] = d["row"] >= 0
    d["which"] = np.flatnonzero(d["warm"])[d["active"]]
    d["utility"] = np.zeros(d["ids"].shape, "f")
    d["utility"][d["warm"]] = d["scores"]
    return d


def train(d, cutoff):
    mask = d["done"][d["which"]] < cutoff
    sel = d["which"][mask]
    assert d["t"][sel].max() < cutoff and d["done"][sel].max() < cutoff
    x = d["x"][mask]
    y = match(d["pool"][mask], d["y"][sel])
    print("fit", len(y), int(y.sum()), "latest completion + margin", int(d["done"][sel].max()))
    data = lgb.Dataset(x.reshape(-1, x.shape[-1]), label=y.astype("i").ravel())
    return lgb.train(dict(objective="binary", num_leaves=12, min_data_in_leaf=1800, learning_rate=.075,
                          num_threads=6, seed=913, feature_fraction=.9, lambda_l2=4., verbosity=-1,
                          force_col_wise=True, deterministic=True), data, num_boost_round=85)


def predict(model, d):
    x = d["x"]
    return model.predict(x.reshape(-1, x.shape[-1]), raw_score=True, num_threads=6).reshape(x.shape[:2])


def slate(d, candidate=None, branch="full"):
    ids, utility = d["ids"].copy(), d["utility"].copy()
    if candidate is not None:
        pool, x, seen, p, params = candidate
        if branch == "existing":
            # Only reorder the archived 100. Restore any omitted incumbent in place.
            a, b = np.where(x[:,:,0] < 100)
            ranks = x[a,b,0].astype(int)
            cur = d["which"][a]
            assert np.array_equal(ids[cur, ranks], pool[a,b])
            _, val, ix = select(pool,x,seen,p,**params)
            blend = params["blend"]
            z = p + np.clip(x[:,:1,1]-p[:,:1], -1.5, 1.5)
            bumped = x[:,:,1] + blend*(z-x[:,:,1]) + params["profile_boost"]*(.6*x[:,:,6]+.4*x[:,:,13])
            utility[cur, ranks] = np.where(seen,-100.,bumped)[a,b]
            order = np.argsort(-utility,axis=1,kind="stable")
            ids = np.take_along_axis(ids,order,axis=1)
            utility = np.take_along_axis(utility,order,axis=1)
        else:
            if branch == "no_fresh":
                params = dict(params,quota=0)
                seen = seen | (x[:,:,3]>=2)
            chosen, u, ix = select(pool,x,seen,p,**params)
            ids[d["which"]],utility[d["which"]] = chosen,u
    top = diversify(dict(u=d["u"],t=d["t"],warm=d["warm"],new=ids,score=utility),PARAMS)
    return full(top,ids)


def metrics(d, ids, mask):
    s = score(ids[mask],d["y"][mask])
    return {**summary(s,ids[mask]),**variety(ids[mask,:10],d["u"][mask])}


def tune():
    d = get("dev")
    baseline = slate(d)
    assert np.array_equal(baseline,np.load(R/"slates-tune-exact.npz")["mild"])
    mask = (d["t"] >= SPLIT) & (d["done"] < TEST)
    print("validation",mask.sum())
    model = train(d,SPLIT)
    pred = predict(model,d)
    prior = metrics(d,baseline,mask)
    print("baseline", prior)
    # Automatic model selection on the late development window only.
    rows=[]
    for blend in (0.,.20,.45,.75):
        for bonus in (-2.,-1.,-.45,.0):
            for boost in (0.,.45):
                params=dict(blend=blend,bonus=bonus,quota=1,profile_boost=boost)
                new=slate(d,(d["pool"],d["x"],d["seen"],pred,params))
                m=metrics(d,new,mask)
                value=sum(w*(m[k]/prior[k]-1) for w,k in
                          [(2,"hit10"),(2,"ndcg10"),(1,"recall100"),(.25,"distinct")])
                rows.append(dict(config=params,value=value,metrics=m))
    best=max(rows,key=lambda a:a["value"])
    print("choice",best,flush=True)
    Path("validation.json").write_text(json.dumps(dict(baseline=prior,grid=rows,choice=best),indent=2))
    model=train(d,TEST)
    model.save_model(str(ASSETS/"update.txt"))
    (ASSETS/"policy.json").write_text(json.dumps(best["config"],indent=2))


def evaluate():
    d = get("test")
    p = predict(lgb.Booster(model_file=str(ASSETS/"update.txt")),d)
    params = json.loads((ASSETS/"policy.json").read_text())
    base = slate(d)
    assert np.array_equal(base,np.load(R/"slates-public-exact.npz")["mild"])
    assert len(base)==6167 and int((d["y"]>=0).sum())==24278
    results = dict(config=params,requests=len(base),users=len(np.unique(d["u"])),
                   clicks=int((d["y"]>=0).sum()),updated=len(d["which"]),arms={})
    all_rows = np.ones(len(base),bool)
    touched = np.zeros(len(base),bool)
    touched[d["which"]]=True
    outputs = dict(baseline=base)
    for branch in ["existing","no_fresh","full"]:
        outputs[branch]=slate(d,(d["pool"],d["x"],d["seen"],p,params),branch)
    labels=d["y"]
    for k,ids in outputs.items():
        check(ids,100)
        m = metrics(d,ids,all_rows)
        m["updated_only"] = metrics(d,ids,touched)
        for name,mask in [("early",d["t"]<1732717800),("late",d["t"]>=1732717800)]:
            m[name]=metrics(d,ids,mask)
        results["arms"][k]=m
        print(k,{a:round(m[a],6) for a in ("hit10","ndcg10","recall100","hits100","distinct","repeat")},flush=True)
    results["paired"]={}
    for k,b in [("full","baseline"),("existing","baseline"),("full","no_fresh")]:
        left,right=[score(outputs[a],labels) for a in (k,b)]
        rec=paired(d["u"],left,right)
        for n in [10,100]:
            a,c=[match(labels,outputs[z][:,:n]) for z in (k,b)]
            rec["clicks"+str(n)]=[int((a&~c).sum()),int((c&~a).sum())]
            rec["requests"+str(n)]=[int((a.any(1)&~c.any(1)).sum()),int((c.any(1)&~a.any(1)).sum())]
        results["paired"][k+" vs "+b]=rec
    i=d["which"]
    extra=d["pool"][:,-FRESH:]
    front=outputs["full"][i]
    assert match(front,d["pool"]).all()
    fresh=match(extra,labels[i])
    results["dynamic"] = {str(n):dict(positions=int(match(extra,front[:,:n]).sum()),
                        clicks=int((fresh & match(extra,front[:,:n])).sum())) for n in (10,100)}
    results["dynamic"]["210"]=dict(positions=int(extra.size),clicks=int(fresh.sum()))
    results["changed10"]=int(np.any(outputs["full"][:,:10]!=base[:,:10],1).sum())
    Path("results.json").write_text(json.dumps(results,indent=2))
    np.savez("outputs.npz",**outputs)


if __name__=="__main__":
    if sys.argv[1]=="tune":
        tune()
    else:
        evaluate()
