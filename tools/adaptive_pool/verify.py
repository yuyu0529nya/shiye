"""Paired replay with independent set membership checks and user-cluster intervals."""
import json

import duckdb
import numpy as np
from metrics import match,score,summary,paired
from lock_policy import digest
from pool_inputs import snapshot, prefix, H21, H22, S, P

ARMS = ["reference","fixed","gate_only","rank_only","adaptive","no_probe"]


def ground_truth(path,lo,hi):
    with duckdb.connect(config={"threads":3}) as db:
        raw = db.execute("""select request_idx,user_idx,session_idx,
          list_min(list_transform(rec_result_details_with_idx,x->x.request_timestamp)) ts,
          list_transform(list_filter(rec_result_details_with_idx,x->x.click>0),x->x.note_idx)
          from read_parquet(?) where ts>=? and ts<?""",[str(path/"*.parquet"),lo,hi]).fetchall()
    rows = {(u,t):(q,s,set(y)) for q,u,s,t,y in raw}
    assert len(rows)==len(raw) and all(y for q,s,y in rows.values())
    return rows


def read(name):
    z = dict(np.load(name+"-predictions.npz"))
    lo,hi = (H22,1732720142) if name=="later" else (H21,H22)
    test = ground_truth(S/"logs/recommendation_train" if name=="extra" else P,lo,hi)
    keys = list(zip(z["u"],z["t"]))
    assert len(keys)==len(test)==len(set(keys))
    assert len(keys)==dict(early=4775,later=6167,extra=1181)[name]
    y = np.full((len(keys),128),-1,"i")
    qids = []
    sessions = []
    for i,k in enumerate(keys):
        q,s,h = test[k]
        y[i,:len(h)] = sorted(h)
        qids.append(q)
        sessions.append(s)
    z["y"],z["q"],z["sessions"] = y,np.array(qids),np.array(sessions)
    d = snapshot(name)
    rows = z.pop("warm")
    assert np.array_equal(z["u"][rows],d["u"]) and np.array_equal(z["t"][rows],d["t"])
    z["iswarm"] = np.zeros(len(keys),bool)
    z["iswarm"][rows] = True
    for label in ["reference","fixed","dynamic"]:
        pool = d["pool"] if label=="reference" else np.load(name+"-"+label+".npz")["ids"]
        z["pool_"+label] = np.zeros_like(y,dtype=bool)
        z["pool_"+label][rows] = match(y[rows],pool)
        # Recount without vectorized offsets, from raw note sets.
        for i,items in zip(rows,pool):
            assert len(set(items.tolist()))==210
            assert len(test[keys[i]][2].intersection(items.tolist()))==z["pool_"+label][i].sum()
    new = d["fresh"][:,276:]
    opt = np.load(name+"-dynamic.npz")["ids"]
    z["quota"] = np.zeros(len(keys),"i")
    z["quota"][rows] = match(opt,new).sum(1)
    z["recent"] = np.zeros(len(keys),bool)
    z["recent"][rows] = np.load(prefix(name)+"-nrecent.npy")>0
    z["novel"] = np.zeros_like(y,dtype=bool)
    z["novel"][rows] = match(y[rows],new)
    assert not (z["novel"]&z["pool_reference"]).any()
    for arm in ARMS:
        rel = match(y,z[arm][:,:10])
        assert int(rel.any(1).sum())==sum(bool(test[k][2].intersection(a.tolist()))
                                          for k,a in zip(keys,z[arm][:,:10]))
    return z


def delta(a,b):
    return dict(gained=int((a&~b).sum()),lost=int((b&~a).sum()),net=int(a.sum()-b.sum()))


def report(z):
    users,y = z["u"],z["y"]
    assert len(np.unique(z["q"]))==len(y)
    quota = z["quota"][z["iswarm"]]
    out = dict(requests=len(y),users=len(np.unique(users)),clicks=int((y>=0).sum()),
               cold=int((~z["iswarm"]).sum()),quota_mean=float(quota.mean()),
               quota_hist=np.bincount(quota,minlength=25).tolist(),arms={},pairs={},pool={})
    pool = out["pool"]
    for arm in ["reference","fixed","dynamic"]:
        rel = z["pool_"+arm]
        pool[arm] = dict(hits=int(rel.sum()),**delta(rel,z["pool_reference"]))
    pool["dynamic_vs_fixed"] = delta(z["pool_dynamic"],z["pool_fixed"])
    pool["recovered_incumbent"] = int((z["pool_reference"]&~z["pool_fixed"]&z["pool_dynamic"]).sum())
    pool["sacrificed_fresh"] = int((z["novel"]&z["pool_fixed"]&~z["pool_dynamic"]).sum())
    counts = np.column_stack([z["pool_"+a].sum(1) for a in ("reference","fixed","dynamic")])
    s = {}
    for a in ARMS:
        s[a] = score(z[a],y)
        out["arms"][a] = dict(**summary(s[a],z[a]),novel_hits10=int((match(y,z[a][:,:10])&z["novel"]).sum()))
    contrasts = [("adaptive","fixed"),("adaptive","reference"),("gate_only","fixed"),
                 ("adaptive","gate_only"),("adaptive","rank_only"),("adaptive","no_probe")]
    diff,fields = [],[]
    for a,b in contrasts:
        key = a+"_vs_"+b
        pair = dict(requests=delta(s[a][:,1]>0,s[b][:,1]>0),
                    clicks=delta(match(y,z[a][:,:10]),match(y,z[b][:,:10])))
        out["pairs"][key] = pair
        for col,field in [(1,"hit10"),(3,"ndcg10"),(6,"recall100")]:
            diff.append(s[a][:,col]-s[b][:,col])
            fields.append(key+"_"+field)
    diff.extend([counts[:,2]-counts[:,0],counts[:,2]-counts[:,1]])
    fields.extend(["pool_vs_reference","pool_vs_fixed"])
    matrix = np.column_stack(diff)
    out["paired95"] = paired(users,matrix,np.zeros_like(matrix),fields=fields)
    out["segments"] = {}
    for title,m in [("recent",z["recent"]),("other",~z["recent"])]:
        out["segments"][title] = dict(requests=int(m.sum()),
            hits={a:int(s[a][m,1].sum()) for a in ARMS},
            pool=delta(z["pool_dynamic"][m],z["pool_reference"][m]))
    print(len(y),pool,flush=True)
    print([(k,m["users_hit_requests"],m["hits10"],round(m["recall100"],5)) for k,m in out["arms"].items()],flush=True)
    return out


if __name__=="__main__":
    for path,sha in json.load(open("manifest.json")).items():
        assert digest(path)==sha
    data = {k:read(k) for k in ("early","later","extra")}
    data["public"] = {k:np.concatenate([data[t][k] for t in ("early","later")]) for k in data["early"]}
    assert not np.intersect1d(data["extra"]["q"],data["public"]["q"]).size
    out = {k:report(v) for k,v in data.items()}
    assert out["public"]["pool"]["fixed"]["net"]==-165
    assert [out[k]["arms"]["fixed"]["users_hit_requests"] for k in ("early","later")]==[409,421]
    with open("results.json","x") as f:
        json.dump(out,f,indent=2)
