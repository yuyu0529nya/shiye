"""Post-hoc order-only delta and independent set-based check of the primary replay."""
import json
from pathlib import Path

import numpy as np
from scipy.special import log_expit
from compare_seq import HARD,SEEDS,signals,subset,data,digest,centered
from profiles import A
from pool_inputs import P,S,match
from sequence_replay import ARMS,WINDOWS
from lock_policy import page
from metrics import score,summary,paired,check
from evaluate import outcomes
from verify import delta


def predicted(name,cfg):
    z=dict(np.load(name+"-replay.npz"))
    row=z["warm"]
    tag="evening" if name=="pending" else name
    d=data(tag)
    idx=slice(None)
    if name=="pending":
        keys={(a,b):i for i,(a,b) in enumerate(zip(d["u"],d["t"]))}
        idx=np.array([keys[k] for k in zip(z["u"][row],z["t"][row])])
        d=subset(d,idx)
    heads={k:signals(tag,k,idx) for k in ARMS[1:]}
    assert np.array_equal(d["u"],z["u"][row]) and np.array_equal(d["t"],z["t"][row])
    beta,alpha,_=cfg
    def bonus(s):
        return beta*centered(log_expit(s[:,:,0]))+alpha*centered(s[:,:,1])
    diff=bonus(heads["seq"])-bonus(heads["set"])
    a=page(d,dict(d,request=d["baseline"]+diff),[0,0,1,0])[0]
    assert match(a,d["ids"]).all()
    z["isolated"]=z["baseline"].copy()
    z["isolated"][row]=a
    check(z["isolated"],100)
    fixed=np.load(A/(tag+"-fixed.npz"))["ids"][idx]
    return z,d["ids"],fixed,heads


def audit(name,bundle,truth,ref):
    z,ids,fixed,heads=bundle
    y=np.full((len(z["u"]),128),-1,"i")
    v=y.copy()
    clicks=[]
    for i,key in enumerate(zip(z["u"],z["t"])):
        _,hits,shown=truth[key]
        clicks.append(set(hits))
        y[i,:len(hits)]=hits
        v[i,:len(shown)]=shown
    focus=[set() for _ in y]
    row=z["warm"]
    for j,i in enumerate(row):
        focus[i]=clicks[i] & (set(ids[j])-set(fixed[j]))
    for k in ARMS:
        a=ref[name]["arms"][k]
        actual=[c.intersection(lst[:10]) for c,lst in zip(clicks,z[k])]
        assert sum(map(bool,actual))==a["users_hit_requests"]
        assert sum(map(len,actual))==a["hits10"]
        assert sum(len(c&r) for c,r in zip(actual,focus))==a["focus"]["10"]
    prior=score(z["baseline"],y)
    s=score(z["isolated"],y)
    pos=match(ids,y[row])
    neg=match(ids,v[row])&~pos
    valid=np.flatnonzero(pos.any(1)&neg.any(1))
    ctr={}
    for k,model in heads.items():
        diffs=np.concatenate([np.subtract.outer(model[i,pos[i],0],model[i,neg[i],0]).ravel()
                              for i in valid])
        ctr[k]=dict(pairs=len(diffs),wins=int((diffs>0).sum()),ties=int((diffs==0).sum()),
                    accuracy=float(((diffs>0)+.5*(diffs==0)).mean()))
    return z["u"],prior,s,z["isolated"],dict(queries=len(valid),ctr=ctr)


def main():
    for p,h in json.load(open("manifest.json")).items():
        assert digest(p)==h
    cfg=json.load(open("frozen.json"))["chosen"]["params"]
    ref=json.load(open("results.json"))
    preds={k:predicted(k,cfg) for k in WINDOWS}
    logs,train=outcomes(P),outcomes(S/"logs/recommendation_train")
    verified={k:audit(k,preds[k],logs if k in ("early","later") else train,ref) for k in WINDOWS}
    verified["public"]=[np.concatenate([verified[k][i] for k in ("early","later")]) for i in range(4)]+[{}]
    results={}
    for k,(u,b,s,a,extra) in verified.items():
        results[k]=dict(summary=summary(s,a),requests=delta(s[:,1]>0,b[:,1]>0),
                        delta_ci95=paired(u,s,b),**extra)
        print(k,int(s[:,1].sum()),results[k]["requests"],flush=True)
    Path("isolate.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
