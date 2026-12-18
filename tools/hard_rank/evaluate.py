"""One audit across the archived time windows. No fitting or leaderboard selection."""
import json

import duckdb
import numpy as np
from metrics import score,summary,paired,match
from profiles import A
from pool_inputs import S,P
from policy_fit import NAMES,digest,paired_order
from verify import delta

ARMS = ("baseline","selected",*NAMES)


def outcomes(path):
    with duckdb.connect(config={"threads":3}) as db:
        data = db.execute("""SELECT request_idx,user_idx,
              list_min(list_transform(rec_result_details_with_idx,x->x.request_timestamp)) t,
              list_distinct(list_transform(list_filter(rec_result_details_with_idx,x->x.click>0),x->x.note_idx)),
              list_distinct(list_transform(list_filter(rec_result_details_with_idx,
                  x->x.like=0 AND x.collect=0 AND x.share=0 AND x.comment=0 OR x.click>0),x->x.note_idx))
              FROM read_parquet(?) WHERE t>=1732709700 AND t<1732720142""",
              [str(path.resolve()/"*.parquet")]).fetchall()
    result = {(u,t):(q,clicked,shown) for q,u,t,clicked,shown in data}
    assert len(data)==len(result)
    return result


def read(name,truth):
    d = dict(np.load(name+"-pred.npz"))
    tag = "evening" if name in ("pending","minute") else name
    rows = d.pop("warm")
    ids = np.load(A/(tag+"-dynamic.npz"))["ids"]
    fixed = np.load(A/(tag+"-fixed.npz"))["ids"]
    if tag=="evening":
        z = np.load(A/"evening-dynamic.npz")
        from pool_inputs import snapshot
        raw = snapshot(tag)
        lookup = {k:i for i,k in enumerate(zip(raw["u"],raw["t"]))}
        idx = np.array([lookup[k] for k in zip(d["u"],d["t"])])
    else:
        idx = np.arange(len(ids))
    ids,fixed = ids[idx],fixed[idx]
    y = np.full((len(d["u"]),128),-1,"i")
    v = np.full_like(y,-1)
    requests = []
    for i,k in enumerate(zip(d["u"],d["t"])):
        q,hits,shown = truth[k]
        requests.append(q)
        y[i,:len(hits)] = hits
        v[i,:len(shown)] = shown
    d["q"] = np.array(requests)
    d["y"] = y
    d["recovered"] = np.zeros_like(y,dtype=bool)
    d["recovered"][rows] = match(y[rows],ids)&~match(y[rows],fixed)
    assert np.array_equal(d["baseline"],np.load(A/("route-"+name+".npz"))["routed"])
    for arm in ARMS:
        assert match(d[arm][rows],ids).all()
    signals = {k:a[idx] for k,a in np.load(tag+"-preference.npz").items()}
    signals["pairs"] = np.load(tag+"-pairs.npy")[idx]
    diag = paired_order(ids,y[rows],v[rows],signals)
    return d,diag


def evaluate(d):
    y = d["y"]
    assert len(y)==len(np.unique(d["q"]))
    result = dict(requests=len(y),users=len(np.unique(d["u"])),clicks=int((y>=0).sum()),
                  recovered=int(d["recovered"].sum()),arms={},contrasts={})
    s = {}
    for name in ARMS:
        a = d[name]
        s[name] = score(a,y)
        recovered = {}
        for n in (10,20,50,100):
            recovered[n] = int((match(y,a[:,:n])&d["recovered"]).sum())
        result["arms"][name] = dict(summary(s[name],a),recovered=recovered)
    pairs = [("selected","baseline"),("hard","random"),("pairs","random"),("pairs","ctr")]
    diff,cols = [],[]
    for a,b in pairs:
        key = a+"_vs_"+b
        m,n = s[a],s[b]
        result["contrasts"][key] = dict(requests=delta(m[:,1]>0,n[:,1]>0),
            clicks=delta(match(y,d[a][:,:10]),match(y,d[b][:,:10])))
        for j,field in ((1,"hit10"),(2,"mrr10"),(3,"ndcg10"),(6,"recall100")):
            diff.append(m[:,j]-n[:,j])
            cols.append(key+"_"+field)
    diffs = np.column_stack(diff)
    result["delta_ci95"] = paired(d["u"],diffs,np.zeros_like(diffs),fields=cols)
    print(len(y),[(k,m["users_hit_requests"],m["hits10"],m["recovered"][10]) for k,m in result["arms"].items()],flush=True)
    return result


if __name__=="__main__":
    for path,sha in json.load(open("manifest.json")).items():
        assert digest(path)==sha
    pub,train = outcomes(P),outcomes(S/"logs/recommendation_train")
    data,diagnostic = {},{}
    for name in ("early","later","extra","pending","minute"):
        data[name],diagnostic[name] = read(name,pub if name in ("early","later") else train)
    data["public"] = {k:np.concatenate([data[t][k] for t in ("early","later")]) for k in data["early"]}
    assert not np.intersect1d(data["public"]["q"],data["extra"]["q"]).size
    results = {k:evaluate(d) for k,d in data.items()}
    assert results["public"]["recovered"]==449
    assert results["public"]["arms"]["baseline"]["users_hit_requests"]==836
    assert results["public"]["arms"]["baseline"]["recovered"][10]==4
    with open("results.json","x") as f:
        json.dump(dict(windows=results,diagnostic=diagnostic),f,indent=2)
