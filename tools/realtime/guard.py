"""Post-hoc guarded policy and first-request snapshot stress test."""
from collections import Counter, defaultdict
from itertools import groupby
import json
import sys

import numpy as np
from backend.online.realtime import protected
from backend.online.sequence_experiment import mild
from evaluate import get, predict, metrics, paired, score, match, ASSETS, lgb
from policy import TOPIC, SUB
from replay import R


def serve(d, model, params, branch):
    p = predict(model,d)
    active = dict(zip(d["which"].tolist(),range(len(p))))
    history = defaultdict(set)
    count = Counter()
    out = np.empty_like(d["ids"])
    for _, group in groupby(range(len(out)),d["t"].__getitem__):
        pending = []
        for i in group:
            row = d["row"][i]
            ids = d["ids"][i]
            if row < 0:
                out[i] = ids
                continue
            u = int(d["u"][i])
            if i not in active or branch == "baseline":
                slate = mild(ids.tolist(),d["scores"][row],TOPIC[ids],SUB[ids],count,history[u])
            else:
                j = active[i]
                pool = d["pool"][j]
                slate = protected(pool,d["x"][j],p[j],params,count,history[u],
                                  pool[d["seen"][j]],TOPIC,SUB,fresh=branch=="guard")
                assert len(slate)==100 and len(set(slate))==100 and set(slate)<=set(pool)
            out[i] = slate
            pending.append((u,slate[:10]))
        for u,slate in pending:
            count.update(slate)
            history[u].update(slate)
    return out


def main(tag):
    d = get(tag)
    model = lgb.Booster(model_file=str(ASSETS/"update.txt"))
    params = json.loads((ASSETS/"policy.json").read_text())
    arms = {k:serve(d,model,params,k) for k in ("baseline","guard","no_fresh")}
    if tag=="test":
        assert np.array_equal(arms["baseline"],np.load(R/"slates-public-exact.npz")["mild"])
    each = np.ones(len(d["u"]),bool)
    triggered = np.zeros_like(each)
    triggered[d["which"]]=True
    repeated = each.copy()
    repeated[np.unique(d["u"],return_index=True)[1]]=False
    groups = {"all":each, "repeat_request":repeated,"updated":triggered,
              "early":d["t"]<1732717800, "late":d["t"]>=1732717800}
    res = {}
    for group,keep in groups.items():
        a = {k:metrics(d,items,keep) for k,items in arms.items()}
        for name, m in a.items():
            print(group,name,*(round(m[key],6) for key in
                  ("requests","hits100","recall100","users_hit_requests","ndcg10","distinct","repeat")))
        for other in ("baseline","no_fresh"):
            s,b = arms["guard"][keep],arms[other][keep]
            y = d["y"][keep]
            v = paired(d["u"][keep],score(s,y),score(b,y))
            for n in [10,100]:
                ok,ref = match(y,s[:,:n]),match(y,b[:,:n])
                v["clicks"+str(n)] = [int((ok & ~ref).sum()),int((ref & ~ok).sum())]
                v["requests"+str(n)] = [int((ok.any(1) & ~ref.any(1)).sum()),int((ref.any(1)&~ok.any(1)).sum())]
            a["guard vs "+other] = v
        res[group]=a
    fresh = d["pool"][:,-24:]
    test = arms["guard"][d["which"]]
    hit = match(fresh,d["y"][d["which"]])
    res["fresh"]={str(n):[int(match(fresh,test[:,:n]).sum()),int((match(fresh,test[:,:n])&hit).sum())]
                  for n in (10,20,100)}
    res["fresh"]["210"]=[int(fresh.size),int(hit.sum())]
    res["changed20"]=int((arms["baseline"][:,:20]!=arms["guard"][:,:20]).any(1).sum())
    with open(tag+"-guard.json","w") as f:json.dump(res,f,indent=2)
    np.savez(tag+"-guard.npz",**arms)


if __name__=="__main__":
    main(sys.argv[1])
