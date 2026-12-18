"""Paired, time-ordered replay. Does not fit a model or choose a threshold."""
import json
import duckdb
import numpy as np
from history_io import base, labels, H21, H22, S, P
from decision import digest, load, utility, front, mild, KEEP
from metrics import score, summary, match, paired, check


def session_mask(u,t):
    with duckdb.connect(config={"threads":3}) as db:
        rows = db.execute("""with prior as (
          select distinct user_idx,session_idx from read_parquet(?)
          where list_max(list_transform(rec_result_details_with_idx,x->x.request_timestamp))+60 < ?
        ) select user_idx,list_min(list_transform(rec_result_details_with_idx,x->x.request_timestamp)) ts
          from read_parquet(?) semi join prior using(user_idx,session_idx)
          where ts >= ? and ts < ?""",
          [str(S/"logs/recommendation_train/*.parquet"),H21,str(P/"*.parquet"),H21,H22]).fetchall()
    blocked=set(rows)
    return np.array([k not in blocked for k in zip(u,t)])


def compare(u,y,a,b,intervals=True):
    sa,sb = score(a,y),score(b,y)
    aa,bb = match(y,a[:,:10]),match(y,b[:,:10])
    record = dict(gained=int((aa&~bb).sum()),lost=int((bb&~aa).sum()),
                  requests_gained=int((aa.any(1)&~bb.any(1)).sum()),
                  requests_lost=int((bb.any(1)&~aa.any(1)).sum()))
    assert record["gained"]-record["lost"]==int(sa[:,5].sum()-sb[:,5].sum())
    if intervals:
        record["mean_delta_lo_hi"] = paired(u,sa,sb)
    return record


def explore(old, add, mask):
    # One-slot diagnostic after diversification, fixed first nine. Move a duplicate
    # out of the tail if required. Do not feed probes into the exposure counters.
    out = old.copy()
    for i in np.flatnonzero(mask):
        v = add[i]
        row = old[i].tolist()
        if v not in row[:10]:
            out[i] = (row[:9]+[v]+[j for j in row[9:] if j!=v])[:100]
    check(out,100)
    return out


def cache(d, current, y, end, old, new):
    # Secondary task. Compare a cached previous page to recomputing all routes.
    # Use the most recent completed warm request in this hour only.
    last, prev, idx = {}, [], []
    for i,(u,t) in enumerate(zip(d["u"],d["t"])):
        past = last.setdefault(u,[])
        j = next((j for j in reversed(past) if end[j]<t),None)
        if j is not None:
            idx.append(i)
            prev.append(j)
        past.append(i)
    a,b = np.array(idx),np.array(prev)
    assert (end[b]<d["t"][a]).all() and (d["u"][a]==d["u"][b]).all()
    # Avoid rewarding a refresh for simply hiding known past clicks.
    cached = old[b].copy()
    for i,row in enumerate(cached):
        seen = set(d["h"][a[i]].tolist()) | set(y[b[i]].tolist())
        cached[i] = sorted(row,key=lambda v:v in seen)
    uu,yy = d["u"][a],y[a]
    out = dict(users=len(np.unique(uu)),requests=len(a),cached=summary(score(cached,yy),cached))
    for k,r in [("original",old[a]),("joint",new[a])]:
        top = r[:,:10]
        outside = ~match(top,current[b])
        out[k] = dict(summary=summary(score(r,yy),r),paired=compare(uu,yy,r,cached),
                      outside_previous_3000=int((match(top,yy)&outside).sum()))
    return out


def run(expected=4775):
    frozen = json.load(open("frozen.json"))
    for path,value in frozen["sha256"].items():
        assert digest(path)==value,path
    weights = frozen["best"]["weights"]
    d = base("public")
    z,c = [load(tag,slice(None)) for tag in ("public","public-control")]
    u,t = d["u"],d["t"]
    assert (np.diff(t)>=0).all()
    orig = np.column_stack([d["fixed"],d["seq"]])
    dyn = np.column_stack([d["fixed"],np.load("public-fresh.npy")])
    assert orig.shape==dyn.shape==(len(t),3000)
    fresh = z["ids"][:,KEEP:]
    assert np.array_equal(dyn[:,-24:],fresh)
    assert not match(fresh,orig).any() and match(z["ids"],dyn).all()
    assert np.array_equal(np.sort(c["ids"]),np.sort(d["pool"]))
    check(z["ids"],210)
    val = utility(z,weights)
    slate = {"reference":mild(u,t,d["ids"],d["score"]),
             "original210":mild(u,t,*front(c["ids"],utility(c,weights))),
             "drop_new":mild(u,t,*front(z["ids"][:,:KEEP],val[:,:KEEP])),
             "joint":mild(u,t,*front(z["ids"],val))}
    best = fresh[np.arange(len(t)),val[:,KEEP:].argmax(1)]
    margin = val[:,KEEP:].max(1) - np.sort(val[:,:KEEP])[:,-10]
    gate = margin>=frozen["gated_min_margin"]
    slate["explore"] = explore(slate["joint"],best,gate)
    slate["force"] = explore(slate["joint"],best,np.ones_like(gate))
    # Cold fallback bypasses the counter in the reference implementation.
    cold = np.load("public-cold.npz")
    u,t = np.r_[u,cold["u"]],np.r_[t,cold["t"]]
    idx = np.lexsort((u,t))
    u,t = u[idx],t[idx]
    all_rows = {k:np.vstack([v,cold["top"]])[idx] for k,v in slate.items()}
    assert len(t)==expected and t.min()>=H21 and t.max()<H22 and len(set(zip(u,t)))==len(t)
    np.savez("locked-predictions.npz",u=u,t=t,**all_rows)
    y,_,end = labels("public",u,t)
    inv = idx.argsort()[:len(orig)]
    yw = y[inv]
    rec = np.load("public-nrecent.npy")
    out = dict(frozen=digest("frozen.json"),prediction_sha=digest("locked-predictions.npz"),
               warm=len(orig),cold=len(cold["u"]),users=len(np.unique(u)),
               clicks=int((y>=0).sum()),eligible=int(gate.sum()),arms={},paired={},new={},slices={})
    for k,a in all_rows.items():
        out["arms"][k] = summary(score(a,y),a)
        if k!="reference":
            out["paired"][k+"_vs_reference"] = compare(u,y,a,all_rows["reference"],k in ("joint","original210"))
        w = slate[k]
        out["new"][k] = {}
        for width in (10,100):
            added = match(w[:,:width],fresh)
            hits = match(w[:,:width],yw)
            assert np.array_equal(added,~match(w[:,:width],orig))
            out["new"][k][width] = dict(positions=int(added.sum()),clicks=int((hits&added).sum()),
                                        outside_original_100=int((hits&~match(w[:,:width],d["ids"])).sum()))
    for a,b in [("joint","original210"),("joint","drop_new"),("force","joint"),("explore","joint")]:
        out["paired"][a+"_vs_"+b] = compare(u,y,all_rows[a],all_rows[b])
    out["pool"] = dict(new_clicks=int(match(fresh,yw).sum()),
        removed_3000=int((match(yw,orig)&~match(yw,dyn)).sum()),
        removed_210=int((match(yw,d["pool"])&~match(yw,z["ids"])).sum()),
        original210=int(match(d["pool"],yw).sum()),joint210=int(match(z["ids"],yw).sum()))
    out["cached_comparison"] = cache(d,orig,yw,end[inv],slate["reference"],slate["joint"])
    recent = np.zeros(len(u),bool)
    recent[inv] = rec>0
    for label,mask in [("recent",recent),("no_recent",~recent),("separate_sessions",session_mask(u,t)),
                       ("first_half",t<H21+1800),("second_half",t>=H21+1800)]:
        arms = {k:summary(score(all_rows[k][mask],y[mask]),all_rows[k][mask])
                for k in ("reference","original210","joint")}
        out["slices"][label] = arms
    with open("results.json","x") as f:
        json.dump(out,f,indent=2)
    print(out["pool"],out["new"]["joint"])
    for k,z in out["arms"].items():
        print(k,z["hits10"],z["hits100"],z["ndcg10"])


if __name__=="__main__":
    run()
