"""Independent attribution. Recount by Python sets, without vectorized ranking helpers."""
import json
from pathlib import Path

import numpy as np

from pool_inputs import H21,H22,P,S,snapshot
from verify import ground_truth
from lock_policy import digest


def audit(name):
    data = np.load("route-"+name+".npz")
    z = np.load(name+"-predictions.npz")
    d = snapshot(name)
    old = np.load(name+"-fixed.npz")["ids"]
    new = np.load(name+"-dynamic.npz")["ids"]
    for k in ("u","t","fixed","reference","adaptive"):
        assert np.array_equal(z[k],data[k])
    y = ground_truth(S/"logs/recommendation_train" if name=="extra" else P,
                     int(data["t"].min()),int(data["t"].max())+1)
    req = list(zip(data["u"],data["t"]))
    rel = [y[key][2] for key in req]
    assert len(rel)==len(y)
    def row(x):
        return set(x.tolist())
    counts = {}
    for k in ("reference","fixed","adaptive","routed"):
        tally = [len(h.intersection(r[:10].tolist())) for h,r in zip(rel,data[k])]
        counts[k] = dict(hits=sum(tally),requests=sum(v>0 for v in tally))
    stages = {}
    for j,i in enumerate(z["warm"]):
        assert req[i]==(d["u"][j],d["t"][j])
        orig,fixed,dyn = row(d["pool"][j]),row(old[j]),row(new[j])
        fresh = row(d["fresh"][j,-24:])
        assert len(orig)==len(fixed)==len(dyn)==210
        assert fixed|dyn<=row(d["items"][j]) and not fresh & orig
        assert dyn<=orig|fresh
        for key,items in (("regained",dyn-fixed),("displaced",fixed-dyn),("fresh",dyn&fresh)):
            stat = stages.setdefault(key,dict(pool=0,top100=0,top10=0))
            target = items & rel[i]
            stat["pool"]+=len(target)
            if target:
                page = data["fixed" if key=="displaced" else "routed"][i]
                stat["top100"]+=len(target&row(page))
                stat["top10"]+=len(target&row(page[:10]))
    return dict(counts=counts,stages=stages)


if __name__=="__main__":
    for manifest in ("manifest.json","route-lock.json"):
        for path,sha in json.load(open(manifest)).items():
            assert digest(path)==sha
    results = json.load(open("route-results.json"))
    all_stats = {}
    for name in ("early","later","extra"):
        a = audit(name)
        print(name,a["stages"],flush=True)
        for arm,v in a["counts"].items():
            r = results[name]["arms"][arm]
            assert v["hits"]==r["hits10"] and v["requests"]==r["users_hit_requests"]
        all_stats[name] = a
    with open("trace.json","x") as f:
        json.dump(all_stats,f,indent=2)
