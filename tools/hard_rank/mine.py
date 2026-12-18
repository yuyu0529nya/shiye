"""A past-only click teacher mines difficult skips. Never mine from unshown notes."""
import json
import numpy as np
import lightgbm as lgb
from profiles import SOURCE

SPLIT = 1732683600  # 13:00 Asia/Shanghai
PARAMS = dict(num_leaves=24,learning_rate=.064,min_data_in_leaf=190,
              num_threads=6,max_bin=95,lambda_l2=5.,verbosity=-1,
              deterministic=True,force_col_wise=True,seed=1729,feature_fraction=.85)


def binary(x,y,path):
    m = lgb.train(dict(PARAMS,objective="binary"),lgb.Dataset(x,label=y),num_boost_round=120)
    m.save_model(path)
    return m


def fit():
    x = np.load("train-profile.npy",mmap_mode="r")
    train = np.load("train.npz")
    y,ptr,ids,t,end = [train[k] for k in ("y","ptr","ids","t","end")]
    mask = np.repeat(end<SPLIT,np.diff(ptr))
    print("teacher",mask.sum(),flush=True)
    teacher = binary(x[mask],y[mask],"teacher.lgb")
    first = ptr[np.searchsorted(t,SPLIT)]
    assert not mask[first:].any() and np.all(np.diff(t)>=0)
    logits = np.zeros(len(x))
    logits[first:] = teacher.predict(x[first:],num_threads=6,raw_score=True)
    vec = np.load(SOURCE/"assets/vectors.npy",mmap_mode="r")
    # Do not give the final learner the mining score, note identity or display position.
    hard,random,sizes = [],[],[]
    totals = np.zeros((2,5))
    rng = np.random.default_rng(2801)
    for i in np.flatnonzero(t>=SPLIT):
        lo,hi = ptr[i:i+2]
        pos = np.flatnonzero(y[lo:hi])+lo
        neg = np.flatnonzero(y[lo:hi]==0)+lo
        if not len(pos) or not len(neg):
            continue
        sim = (vec[ids[neg]] @ vec[ids[pos]].T).max(1)
        same = (x[neg,2,None]==x[pos,2]).any(1)
        coarse = (x[neg,1,None]==x[pos,1]).any(1)
        difficulty = logits[neg] + 1.5*sim + .4*same + .2*coarse
        count = min(len(neg),max(2,2*len(pos)))
        chosen = np.argsort(-difficulty,kind="stable")[:count]
        control = rng.permutation(len(neg))[:count]
        for j,(dest,order) in enumerate(((hard,chosen),(random,control))):
            ix = np.sort(np.r_[pos,neg[order]])
            assert len(ix)==len(pos)+count and y[ix].sum()==len(pos)
            dest.append(ix)
            totals[j] += [count,logits[neg[order]].sum(),sim[order].sum(),
                          same[order].sum(),coarse[order].sum()]
        sizes.append(len(pos)+count)
    info = dict(teacher_rows=int(mask.sum()),groups=len(sizes),rows=len(y),
                clicks=int(y.sum()),requests=len(t),train_finish=int(end.max()))
    for key,ix,stat in zip(("hard","random"),(hard,random),totals):
        count,*means = stat
        info[key] = dict(negatives=int(count),positives=int(sum(sizes)-count),
                         logit=means[0]/count,similarity=means[1]/count,
                         subtopic=means[2]/count,topic=means[3]/count)
        idx = np.concatenate(ix)
        ds = lgb.Dataset(x[idx],label=y[idx],group=sizes)
        p = dict(PARAMS,objective="lambdarank",num_leaves=16,lambdarank_truncation_level=10)
        model = lgb.train(p,ds,num_boost_round=100)
        model.save_model(key+".lgb")
    print(info,flush=True)
    with open("mining.json","w") as f:
        json.dump(info,f,indent=2)
    binary(x,y,"ctr.lgb")


if __name__=="__main__":
    fit()
