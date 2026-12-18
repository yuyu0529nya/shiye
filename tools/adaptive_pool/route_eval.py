"""Keep post-hoc comparisons separate from the primary frozen test."""
import json
import numpy as np
from verify import ground_truth,delta
from pool_inputs import S,P,H21,H22
from metrics import score,paired,summary
from lock_policy import digest


def dataset(name):
    z = dict(np.load("route-"+name+".npz"))
    u,t = z.pop("u"),z.pop("t")
    path = P if name in ("early","later") else S/"logs/recommendation_train"
    available = ground_truth(path,int(t.min()),int(t.max())+1)
    y = np.full((len(u),128),-1,"i")
    for i,key in enumerate(zip(u,t)):
        h = available[key][2]
        y[i,:len(h)] = sorted(h)
    return dict(u=u,y=y,**z)


def report(d):
    y,u = d.pop("y"),d.pop("u")
    scores = {k:score(v,y) for k,v in d.items()}
    a = scores["routed"]
    out = dict(users=len(np.unique(u)),arms={},contrasts={})
    for k,b in scores.items():
        out["arms"][k] = summary(b,d[k])
        if k!="routed":
            out["contrasts"][k] = dict(**delta(a[:,1]>0,b[:,1]>0),paired=paired(u,a,b))
    print(len(y),{k:v["users_hit_requests"] for k,v in out["arms"].items()},
          out["contrasts"]["fixed"]["paired"]["hit10"],flush=True)
    return out


if __name__=="__main__":
    for path,sha in json.load(open("route-lock.json")).items():
        assert digest(path)==sha
    sets = {k:dataset(k) for k in ["early","later","extra","pending","minute"]}
    sets["public"] = {k:np.concatenate([sets[t][k] for t in ("early","later")])
                       for k in sets["early"]}
    with open("route-results.json","x") as f:
        json.dump({k:report(v) for k,v in sets.items()},f,indent=2)
