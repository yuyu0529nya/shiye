"""Evaluate three conditional-click heads on the same 210 notes."""
import sys

import lightgbm as lgb
import numpy as np

from profiles import A


def predict(name):
    ids = np.load(A/(name+"-dynamic.npz"))["ids"]
    profile = np.load(name+"-profile.npy",mmap_mode="r")
    assert len(profile)==ids.size
    heads = {}
    for k in ("ctr","hard","random"):
        m = lgb.Booster(model_file=k+".lgb")
        raw = m.predict(profile,num_threads=6,raw_score=True).reshape(ids.shape)
        heads[k] = raw.astype("f")
    np.savez(name+"-preference.npz",**heads)
    print(name,[(k,float(v.std(1).mean())) for k,v in heads.items()],flush=True)


if __name__=="__main__":
    for tag in sys.argv[1:]:
        predict(tag)
