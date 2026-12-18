"""Estimate click and exposure value using both frozen sequence and live context."""
import sys
import numpy as np
import lightgbm as lgb
from metrics import match
from network import KEEP, feats
from history_io import CUT, H21, labels, base


def compute(tag):
    train = tag == "evening"
    d = base(tag.removesuffix("-control"))
    a = np.load(tag+"-admit.npz")
    b = np.load(tag+"-teacher.npz")
    ids, neural, prior = a["ids"], a["logits"], b["prior"]
    live = np.take_along_axis(feats(tag, slice(None)),a["ix"][...,None],1)
    x = np.concatenate([prior[...,None],b["x"],neural,live],axis=2)
    assert np.isfinite(x).all()
    params = dict(learning_rate=.065, num_leaves=13, min_data_in_leaf=330, verbosity=-1,
                  lambda_l2=2., deterministic=True, force_col_wise=True, seed=736,
                  feature_fraction=.81, num_threads=6, max_bin=96)
    if train:
        y,v,end = labels(tag,d["u"],d["t"])
        m = (end<CUT)&(y[:,0]>=0)
        assert end[m].max()<CUT and (d["t"][m]<CUT).all()
        hits, show = match(ids[m],y[m]),match(ids[m],v[m])
        print("train",m.sum(),"fresh clicks and impressions",hits[:,KEEP:].sum(),show[:,KEEP:].sum())
    scores = {}
    for name in ("click","weighted"):
        path = name+".lgb"
        if train:
            target = hits if name=="click" else hits+.35*show
            ds = lgb.Dataset(x[m].reshape(-1,x.shape[-1]),label=target.ravel().astype("f"))
            model = lgb.train(dict(**params,objective="poisson"),ds,num_boost_round=100)
            model.save_model(path)
        else:
            model = lgb.Booster(model_file=path)
        scores[name] = model.predict(x.reshape(-1,x.shape[-1]),num_threads=6,
                                    raw_score=True).reshape(ids.shape).astype("f")
    np.savez(tag+"-value.npz",ids=ids,prior=prior,live=neural[:,:,-1],ret=neural[:,:,0],**scores)
    if train:
        val = (d["t"]>=CUT)&(end<H21)&(y[:,0]>=0)
        rel = match(ids[val],y[val])
        print("dev",val.sum(),rel[:,:KEEP].sum(),rel[:,KEEP:].sum())
        for k in ("prior","live","ret","click","weighted"):
            z = np.load(tag+"-value.npz")[k][val]
            top = np.argsort(-z,axis=1)[:,:10]
            fresh = np.argmax(z[:,KEEP:],axis=1)+KEEP
            print(k,"hits",np.take_along_axis(rel,top,1).sum(),"fresh top10 slots",
                  (top>=KEEP).sum(),"best fresh hits",rel[np.arange(len(rel)),fresh].sum(),
                  "fresh score gap",np.quantile(z.max(1)-z[:,KEEP:].max(1),[.1,.5,.9]))


if __name__ == "__main__":
    compute(sys.argv[1])
