"""Post-hoc exposure vs preference decomposition, plus set-based recount."""
import json

import numpy as np

from policy_fit import load,render,digest,NAMES
from profiles import A
from pool_inputs import P,S
from metrics import score,summary,paired
from verify import ground_truth,delta


def block(name):
    path = P if name!="extra" else S/"logs/recommendation_train"
    old = dict(np.load(name+"-pred.npz"))
    d = load(name)
    warm = old.pop("warm")
    u,t = old.pop("u"),old.pop("t")
    assert np.array_equal(u[warm],d["u"]) and np.array_equal(t[warm],d["t"])
    for label,a,b in [("exposure_only",.25,0),("random_only",0,.6)]:
        out = old["baseline"].copy()
        out[warm] = render(d,"random",a,b)
        old[label] = out
    y = np.full((len(u),128),-1,"i")
    gained = np.zeros_like(y,bool)
    fixed = np.load(A/(name+"-fixed.npz"))["ids"]
    truth = ground_truth(path,int(t.min()),int(t.max())+1)
    for i,key in enumerate(zip(u,t)):
        clicks = sorted(truth[key][2])
        y[i,:len(clicks)] = clicks
    for j,i in enumerate(warm):
        new = set(d["ids"][j])-set(fixed[j])
        gained[i] = [item in new for item in y[i]]
    return dict(u=u,y=y,gained=gained,**old)


def audit(z,ref):
    u,y,special = [z[k] for k in ("u","y","gained")]
    metrics = {}
    arms = {}
    truth = [set(v[v>=0].tolist()) for v in y]
    cohort = [set(row[m].tolist()) for row,m in zip(y,special)]
    base = z["baseline"]
    focus = [h.intersection(row[:10].tolist()) for h,row in zip(cohort,base)]
    for k,v in z.items():
        if k in ("u","y","gained"):
            continue
        metrics[k] = score(v,y)
        s = summary(metrics[k],v)
        actual = [h.intersection(row[:10].tolist()) for h,row in zip(truth,v)]
        assert sum(map(len,actual))==s["hits10"]
        assert sum(map(bool,actual))==s["users_hit_requests"]
        hit = [a&b for a,b in zip(actual,cohort)]
        n = sum(map(len,hit))
        if k in ref["arms"]:
            expected = ref["arms"][k]
            assert s["users_hit_requests"]==expected["users_hit_requests"]
            assert n==expected["recovered"]["10"]
        s.update(recovered_top10=n,newly_promoted=sum(len(a-b) for a,b in zip(hit,focus)),
                 newly_lost=sum(len(b-a) for a,b in zip(hit,focus)))
        arms[k] = s
    pairs = [(k,"baseline") for k in metrics if k!="baseline"]
    pairs += [("random","random_only"),("random","exposure_only"),("hard","random"),("pairs","random")]
    contrasts = {}
    diffs,keys = [],[]
    for a,b in pairs:
        name = a+"_vs_"+b
        m,n = metrics[a],metrics[b]
        contrasts[name] = delta(m[:,1]>0,n[:,1]>0)
        diffs.append(m[:,1]-n[:,1])
        keys.append(name)
    mat = np.column_stack(diffs)
    return dict(arms=arms,contrasts=contrasts,hit10_delta_ci95=paired(u,mat,np.zeros_like(mat),fields=keys))


if __name__=="__main__":
    for path,sha in json.load(open("manifest.json")).items():
        assert digest(path)==sha
    ref = json.load(open("results.json"))["windows"]
    data = {k:block(k) for k in ("early","later","extra")}
    data["public"] = {k:np.concatenate([data[t][k] for t in ("early","later")]) for k in data["early"]}
    result = {k:audit(v,ref[k]) for k,v in data.items()}
    print(result["public"]["contrasts"],result["public"]["hit10_delta_ci95"],flush=True)
    with open("attribution.json","x") as f:
        json.dump(result,f,indent=2)
