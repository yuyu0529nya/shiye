"""Archive blind predictions, with identical fusion parameters for all history variants."""
import json
import numpy as np
from metrics import check
from compare_seq import HARD,SEEDS,render,data,subset,signals,digest

WINDOWS=("early","later","extra","pending")
ARMS=("baseline","set","seq","shuffled")


def replay(name,params):
    old=np.load(HARD/(name+"-pred.npz"))
    tag="evening" if name=="pending" else name
    d=data(tag)
    row=old["warm"]
    if tag=="evening":
        lookup={k:i for i,k in enumerate(zip(d["u"],d["t"]))}
        idx=np.array([lookup[k] for k in zip(old["u"][row],old["t"][row])])
        d=subset(d,idx)
    else:
        idx=slice(None)
    assert np.array_equal(d["u"],old["u"][row]) and np.array_equal(d["t"],old["t"][row])
    result=dict(u=old["u"],t=old["t"],warm=row)
    def put(key,a):
        v=old["random"].copy()
        v[row]=a
        check(v,100)
        result[key]=v
    put("baseline",render(d))
    assert np.array_equal(result["baseline"],old["random"])
    for kind in ARMS[1:]:
        s=signals(tag,kind,idx)
        put(kind,render(d,s,params))
        if kind=="shuffled":
            continue
        for seed in SEEDS:
            solo=signals(tag,kind,idx,(seed,))
            put(kind+str(seed),render(d,solo,params))
    np.savez(name+"-replay.npz",**result)
    print(name,len(row),len(old["t"]),flush=True)


if __name__=="__main__":
    cfg=json.load(open("frozen.json"))
    for p,h in cfg["sha256"].items():
        assert digest(p)==h,p
    assert cfg["passed_guard"]
    for name in WINDOWS:
        replay(name,cfg["chosen"]["params"])
    files=["code/sequence_replay.py","frozen.json"]+[s+"-replay.npz" for s in WINDOWS]
    with open("manifest.json","x") as f:
        json.dump({p:digest(p) for p in files},f,indent=2)
