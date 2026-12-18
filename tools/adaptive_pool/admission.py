"""A learned gate, independent of the expensive list head and of test labels."""
import json
import sys
import numpy as np
import lightgbm as lgb

from pool_inputs import features, snapshot, split, take, check, match


def model(x,y,seed,rounds=100,leaves=14,objective="poisson"):
    ds = lgb.Dataset(x,label=y.astype("f"))
    params = dict(objective=objective, learning_rate=.072,num_leaves=leaves,
                  min_data_in_leaf=350,lambda_l2=2.5,feature_fraction=.8,max_bin=96,
                  num_threads=6,seed=seed,verbosity=-1,deterministic=True,force_col_wise=True)
    return lgb.train(params,ds,num_boost_round=rounds)


def predict(m,x):
    return m.predict(x.reshape(-1,x.shape[-1]),num_threads=6,raw_score=True).reshape(x.shape[:2])


def raw(name):
    return np.concatenate([np.load(name+"-gate.npy"),features(name)],axis=2)


def select(score,legal,margin):
    # A new item has to beat the displaced incumbent after subtracting a fixed
    # risk margin. Number admitted is data-dependent, not a per-request quota.
    value = score.copy()
    value[:,210:] -= margin
    value[~legal] = -np.inf
    idx = np.argsort(-value,axis=1,kind="stable")[:,:210]
    assert take(legal,idx).all()
    return np.sort(idx,axis=1)


def fit():
    d = snapshot("evening")
    y,v,tr,dev = split(d)
    opt,legal = d["options"],d["legal"]
    hits,views = match(opt,y),match(opt,v)
    x = raw("evening")
    m = np.zeros_like(legal)
    m[tr] = legal[tr]
    m &= legal
    learner = model(x[m],(hits+.35*views)[m],379)
    learner.save_model("admission.lgb")
    score = predict(learner,x[dev])
    grid = []
    for margin in [-.6,-.3,0.,.3,.6,.9,1.2,1.6,2.]:
        idx = select(score,legal[dev],margin)
        h = take(hits[dev],idx)
        fresh = idx>=210
        rescued = int((h&fresh).sum())
        lost = int(hits[dev,:210].sum()-(h&~fresh).sum())
        grid.append(dict(margin=margin,rescued=rescued,lost=lost,net=rescued-lost,
                         exposures=int(take(views[dev],idx).sum()),mean=float(fresh.sum(1).mean())))
    # Ties favor exposure support and then less adjustment.
    best = max(grid,key=lambda r:(r["net"],r["exposures"],-abs(r["margin"])))
    print(grid)
    print("gate",best)
    with open("gate.json","x") as f:
        json.dump(dict(grid=grid,selected=best,fit=len(tr),dev=len(dev)),f,indent=2)


def run(name):
    config = json.load(open("gate.json"))
    d = snapshot(name)
    m = lgb.Booster(model_file="admission.lgb")
    score = predict(m,raw(name))
    idx = select(score,d["legal"],config["selected"]["margin"])
    chosen = take(d["options"],idx)
    check(chosen,210)
    assert match(chosen,d["items"]).all()
    np.save(name+"-chosen.npy",idx)
    print(name, np.quantile((idx>=210).sum(1),[0,.1,.5,.9,1]))


if __name__=="__main__":
    if sys.argv[1]=="fit":
        fit()
    for fold in sys.argv[2:]:
        run(fold)
