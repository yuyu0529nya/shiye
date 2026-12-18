"""Train residual and hit-oriented scorers; score both allocations with the same head."""
import sys

import lightgbm as lgb
import numpy as np
from history_io import J
from pool_inputs import features,prefix,snapshot,split,take,check,match
from admission import model,predict


def matrix(name, fixed=False):
    p = prefix(name)
    if fixed:
        a = np.load(p+"-admit.npz")
        ids = a["ids"]
        prior = np.load(p+"-teacher.npz")
        live = take(np.load(p+"-features.npy",mmap_mode="r"),a["ix"])
        live[...,25:39] = np.log1p(live[...,25:39])
        seen = take(np.load(p+"-consumed.npy"),a["ix"])
        data = np.concatenate([prior["x"],a["logits"],live,seen[...,None]],2)
        pre = prior["prior"]
    else:
        d = snapshot(name)
        idx = np.load(name+"-chosen.npy")
        ids = take(d["options"],idx)
        assert match(ids,d["items"]).all()
        x = np.load(name+"-rank.npy")
        pre = .75*predict(lgb.Booster(model_file=str(J/"cal-joint.txt")),x[:,:,:37])+.25*x[:,:,0]
        data = np.concatenate([x,take(features(name),idx)],2)
    check(ids,210)
    x = np.concatenate([pre.astype("f")[...,None],data],2)
    assert np.isfinite(x).all() and x.shape[2]==84
    return ids,x


def train():
    ids,x = matrix("evening")
    y,v,tr,_ = split(snapshot("evening"))
    hit,view = match(ids[tr],y[tr]),match(ids[tr],v[tr])
    # Reward at least one relevant item per request, downweight many-positive slates.
    target = hit/np.sqrt(hit.sum(1,keepdims=True).clip(min=1))+.12*view
    z = x[tr].reshape(-1,x.shape[-1])
    print("fit",z.shape,hit.sum(),view.sum())
    ranker = model(z,target.ravel(),492,115,12)
    ranker.save_model("request.lgb")
    # Residual learner starts from the archived prior, retaining its raw log scale.
    ds = lgb.Dataset(z,label=(hit+.2*view).ravel(),init_score=z[:,0])
    params = dict(objective="poisson",learning_rate=.045,num_leaves=9,
                  min_data_in_leaf=525,lambda_l2=5,feature_fraction=.75,
                  num_threads=6,seed=582,verbosity=-1,deterministic=True,force_col_wise=True)
    correction = lgb.train(params,ds,num_boost_round=65)
    correction.save_model("residual.lgb")


def run(name,fixed):
    ids,x = matrix(name,fixed)
    values = {"ids":ids,"prior":x[:,:,0]}
    for k in ("weighted","request","residual"):
        values[k] = predict(lgb.Booster(model_file=k+".lgb"),x).astype("f")
    values["residual"] += values["prior"]
    if fixed and name!="extra":
        archived = np.load(prefix(name)+"-value.npz")
        assert np.array_equal(archived["ids"],ids)
        assert np.allclose(archived["weighted"],values["weighted"],atol=1e-5)
    np.savez(name+("-fixed" if fixed else "-dynamic")+".npz",**values)
    print(name, fixed, ids.shape,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="fit":
        train()
    for tag in sys.argv[2:]:
        run(tag,False)
        run(tag,True)
