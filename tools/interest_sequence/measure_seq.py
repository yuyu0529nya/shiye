"""Test only after predictions and blend are locked. Cluster by user across hours."""
import json
import numpy as np

from profiles import A
from pool_inputs import S,P,snapshot
from sequence_replay import WINDOWS, ARMS
from compare_seq import digest,SEEDS
from metrics import score,summary,match,paired
from verify import ground_truth,delta


def read(name):
    pred=dict(np.load(name+"-replay.npz"))
    u,t=pred["u"],pred["t"]
    row=pred.pop("warm")
    path=P if name in ("early","later") else S/"logs/recommendation_train"
    truth=ground_truth(path.resolve(),int(t.min()),int(t.max())+1)
    keys=list(zip(u,t))
    assert len(set(keys))==len(u)
    if name!="pending":
        assert len(truth)==len(u)
    y=np.full((len(u),128),-1,"i")
    req=[]
    for i,k in enumerate(keys):
        q,_,items=truth[k]
        req.append(q)
        y[i,:len(items)]=sorted(items)
    tag="evening" if name=="pending" else name
    doc=np.load(tag+".npz")
    if tag=="evening":
        positions={k:i for i,k in enumerate(zip(doc["u"],doc["t"]))}
        idx=np.array([positions[keys[i]] for i in row])
    else:
        idx=slice(None)
    ids=doc["ids"][idx]
    assert np.array_equal(ids,np.load(A/(tag+"-dynamic.npz"))["ids"][idx])
    fixed=np.load(A/(tag+"-fixed.npz"))["ids"][idx]
    focus=np.zeros_like(y,bool)
    focus[row]=match(y[row],ids)&~match(y[row],fixed)
    # Diagnostic: no common topic between last 4 clicks and the previous 16.
    h=doc["hist"][idx]
    topic=np.load(S/"base/context/meta.npz")["topic"]
    overlap=(topic[h[:,:4,None]]==topic[h[:,None,4:]])&(h[:,None,4:]>=0)
    shift=np.zeros(len(u),bool)
    shift[row]=(h[:,7]>=0)&~overlap.any((1,2))
    return dict(pred,req=np.array(req),y=y,focus=focus,shift=shift)


def measure(d):
    y=d["y"]
    assert len(np.unique(d["req"]))==len(y)
    out=dict(requests=len(y),users=len(np.unique(d["u"])),clicks=int((y>=0).sum()),
             recovered=int(d["focus"].sum()),arms={},comparisons={},single_seeds={})
    scored={}
    for arm in ARMS:
        s=score(d[arm],y)
        scored[arm]=s
        focus={k:int((d["focus"]&match(y,d[arm][:,:k])).sum()) for k in (10,20,50,100)}
        out["arms"][arm]=dict(summary(s,d[arm]),focus=focus)
    for kind in ("set","seq"):
        out["single_seeds"][kind]={seed:int(match(d[kind+str(seed)][:,:10],y).any(1).sum()) for seed in SEEDS}
    values,fields=[],[]
    for a,b in (("seq","baseline"),("seq","set"),("seq","shuffled"),("set","baseline")):
        k=a+"_vs_"+b
        m,n=scored[a],scored[b]
        c1,c2=[match(y,d[arm][:,:10]) for arm in (a,b)]
        out["comparisons"][k]=dict(requests=delta(m[:,1]>0,n[:,1]>0),
                                    clicks=delta(c1,c2),focus=delta(c1&d["focus"],c2&d["focus"]),
                                    changed=int((d[a][:,:10]!=d[b][:,:10]).any(1).sum()))
        for j,field in ((1,"hit10"),(2,"mrr10"),(3,"ndcg10"),(6,"recall100")):
            fields.append(k+"_"+field)
            values.append(m[:,j]-n[:,j])
    mat=np.column_stack(values)
    out["delta_ci95"]=paired(d["u"],mat,np.zeros_like(mat),fields=fields)
    out["topic_shift"]=dict(requests=int(d["shift"].sum()),
        hit_requests={k:int(v[d["shift"],1].sum()) for k,v in scored.items()})
    print(len(y),[(k,v["users_hit_requests"],v["hits10"],v["focus"][10]) for k,v in out["arms"].items()],flush=True)
    return out


if __name__=="__main__":
    for p,h in json.load(open("manifest.json")).items():
        assert digest(p)==h
    data={k:read(k) for k in WINDOWS}
    data["public"]={k:np.concatenate([data[t][k] for t in ("early","later")]) for k in data["early"]}
    assert not np.intersect1d(data["extra"]["req"],data["public"]["req"]).size
    results={k:measure(v) for k,v in data.items()}
    public=results["public"]
    assert public["recovered"]==449 and public["arms"]["baseline"]["users_hit_requests"]==857
    with open("results.json","x") as f:
        json.dump(results,f,indent=2)
