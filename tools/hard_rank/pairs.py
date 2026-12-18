"""Pairwise boosting over all observed positive/skip pairs in each slate."""
import json

import lightgbm as lgb
import numpy as np
from scipy.special import expit

from profiles import SOURCE
from mine import SPLIT, PARAMS


def pairs(z,x,vec,start):
    y,ids,ptr = z["y"],z["ids"],z["ptr"]
    left,right,weight = [],[],[]
    for i in np.flatnonzero(z["t"]>=SPLIT):
        lo,hi = ptr[i:i+2]
        p = np.flatnonzero(y[lo:hi])+lo
        n = np.flatnonzero(y[lo:hi]==0)+lo
        if not len(p) or not len(n):
            continue
        sim = vec[ids[p]] @ vec[ids[n]].T
        same = (x[p,2,None]==x[n,2])
        # Symmetric hardness: swapping the click and skip does not change
        # the pair's weight. No high-scoring skip is deterministically censored.
        w = 1.+same*1.5+np.clip((sim-.25)*6,0,3)
        w = w/w.sum()*np.sqrt(w.size)
        left.append(np.repeat(p,len(n))-start)
        right.append(np.tile(n,len(p))-start)
        weight.append(w.ravel())
    return np.concatenate(left),np.concatenate(right),np.concatenate(weight)


def run():
    x = np.load("train-profile.npy",mmap_mode="r")
    z = dict(np.load("train.npz"))
    begin = z["ptr"][np.searchsorted(z["t"],SPLIT)]
    vec = np.load(SOURCE/"assets/vectors.npy",mmap_mode="r")
    a,b,w = pairs(z,x,vec,begin)
    x = x[begin:]
    assert np.all(z["y"][begin:][a]==1) and np.all(z["y"][begin:][b]==0)
    print("pairs",len(a),flush=True)
    teacher = lgb.Booster(model_file="teacher.lgb")
    initial = teacher.predict(x,raw_score=True,num_threads=6)
    def loss(pred,train_data):
        logit = pred+initial
        miss = expit(logit[b]-logit[a])
        g = w*miss
        h = g*(1-miss)
        grad = np.bincount(b,g,len(x))-np.bincount(a,g,len(x))
        hess = np.bincount(a,h,len(x))+np.bincount(b,h,len(x))
        return grad,hess
    ds = lgb.Dataset(x,label=z["y"][begin:])
    opts = dict(PARAMS,objective=loss,num_leaves=15,learning_rate=.042,
                boost_from_average=False,min_data_in_leaf=350)
    residual = lgb.train(opts,ds,num_boost_round=65)
    residual.save_model("pairwise.lgb")
    with open("pair-info.json","w") as f:
        json.dump(dict(rows=len(x),pairs=len(a),rounds=65),f)
    for name in ["evening","early","later","extra"]:
        block = np.load(name+"-profile.npy",mmap_mode="r")
        raw = sum(m.predict(block,raw_score=True,num_threads=6) for m in [teacher,residual])
        np.save(name+"-pairs.npy",raw.reshape(-1,210).astype("f"))
        print(name,flush=True)


if __name__=="__main__":
    run()
