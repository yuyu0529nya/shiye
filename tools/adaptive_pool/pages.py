"""Write all test predictions before opening current-request outcomes."""
import json
from pathlib import Path
import numpy as np

from pool_inputs import snapshot, old, prefix, FOLDS, match, check
from lock_policy import PREV, page, mild, digest


def run(name, weights):
    d = snapshot(name)
    z = {k:dict(np.load(name+"-"+k+".npz")) for k in ("fixed","dynamic")}
    u,t = d["u"],d["t"]
    valid = d["items"]
    for m in z.values():
        check(m["ids"],210)
        assert match(m["ids"],valid).all()
    a = {"reference":mild(u,t,*old(name))}
    a["fixed"] = page(d,z["fixed"],PREV)[0]
    a["gate_only"] = page(d,z["dynamic"],PREV)[0]
    a["rank_only"] = page(d,z["fixed"],weights)[0]
    a["adaptive"],a["no_probe"] = page(d,z["dynamic"],weights)
    cold = np.load(prefix(name)+"-cold.npz")
    uu = np.r_[u,cold["u"]]
    tt = np.r_[t,cold["t"]]
    order = np.lexsort((uu,tt))
    data = dict(u=uu[order],t=tt[order],warm=np.argsort(order)[:len(u)])
    for k,v in a.items():
        data[k] = np.vstack([v,cold["top"]])[order]
        check(data[k],100)
    if name!="extra":
        archived = np.load(FOLDS[name][0]/"locked-predictions.npz")
        for k,v in [("u","u"),("t","t"),("reference","reference"),("fixed","explore")]:
            assert np.array_equal(data[k],archived[v]),(name,k)
    np.savez(name+"-predictions.npz",**data)
    print(name,len(u),len(tt),flush=True)


if __name__=="__main__":
    config = json.load(open("locked.json"))
    for path,sha in config["sha256"].items():
        assert digest(path)==sha,path
    for name in config["test"]:
        run(name,config["choice"]["weights"])
    paths = [name+"-"+key+".npz" for name in config["test"]
             for key in ("predictions","fixed","dynamic")]+["locked.json"]
    with open("manifest.json","x") as f:
        json.dump({p:digest(p) for p in paths},f,indent=2)
