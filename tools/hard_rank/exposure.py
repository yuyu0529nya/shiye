"""Estimate historical exposure propensity, independently of the click heads."""
import sys

import lightgbm as lgb
import numpy as np
from profiles import A
from pool_inputs import prefix, snapshot, match, split
from admission import model,predict


def assemble(name):
    d = snapshot(name)
    p = prefix(name)
    ids = np.load(A/(name+"-dynamic.npz"))["ids"]
    # Use the same precomputed catalog matches. Do not use the in-sample
    # adaptive gate predictions or in-sample click head outputs for training.
    raw = np.load(A/(name+"-rank.npy"),mmap_mode="r")[:,:,:37]
    seq = np.load(p+"-seq-content.npy",mmap_mode="r")
    fresh = np.load(p+"-fresh-content.npy",mmap_mode="r")
    bank = np.empty((*ids.shape,69),dtype="f")
    for i,row in enumerate(d["items"]):
        v,pos = np.unique(row,return_index=True)
        q = pos[np.searchsorted(v,ids[i])]
        assert np.array_equal(row[q],ids[i])
        bank[i] = seq[i,q]
        mask = q>=2700
        bank[i,mask] = fresh[i,q[mask]-2700]
    profile = np.load(name+"-profile.npy",mmap_mode="r").reshape(*ids.shape,80)
    x = np.concatenate([raw,bank,profile],2)
    assert np.isfinite(x).all()
    if name=="evening":
        _,shown,tr,_ = split(d)
        exposure = match(ids[tr],shown[tr])
        print("exposure",x.shape,exposure.sum(),flush=True)
        fit = model(x[tr].reshape(-1,x.shape[-1]),exposure.ravel(),941,115,14)
        fit.save_model("exposure.lgb")
    m = lgb.Booster(model_file="exposure.lgb")
    np.save(name+"-exposure.npy",predict(m,x).astype("f"))
    print("done",name,flush=True)


if __name__=="__main__":
    for tag in sys.argv[1:]:
        assemble(tag)
