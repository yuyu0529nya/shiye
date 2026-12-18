"""Recount from raw public clicks with independent set operations, verify retained slot membership."""
from pathlib import Path
import json
import duckdb
import numpy as np
from replay import PUBLIC, R


def check(tag, data, labels):
    z = dict(np.load(tag+"-features.npz"))
    o = dict(np.load(tag+"-guard.npz"))
    report = json.loads(Path(tag+"-guard.json").read_text())
    assert len(labels)==len(z["u"])==6167
    assert len(set(u for u,t in labels))==2940
    assert sum(map(len,labels.values()))==24278
    assert list(zip(z["u"],z["t"]))==sorted(labels,key=lambda k:(k[1],k[0]))
    if tag=="test":
        assert np.array_equal(o["baseline"],np.load(R/"slates-public-exact.npz")["mild"])
    warm = np.flatnonzero(z["row"]>=0)
    lookup = {k:i for i,k in enumerate(zip(data["u"],data["t"]))}
    for j,r in enumerate(z["active"]):
        uid = z["u"][warm[r]]
        if tag=="frozen":
            i=first_warm[uid]
            assert data['t'][i]<=z['t'][warm[r]]
        else:
            i=lookup[uid,z['t'][warm[r]]]
        kept = set(data["fixed"][i].tolist())|set(data["seq"][i,:276].tolist())
        ids = z["pool"][j]
        fresh = set(ids[186:].tolist())
        assert len(ids)==len(set(ids.tolist()))==210 and len(fresh)==24
        assert set(ids[:186].tolist()) <= kept & set(data["pool"][i].tolist())
        assert fresh.isdisjoint(kept) and set(o["guard"][warm[r]])<=set(ids)
        assert np.min(ids)>=0 and np.max(ids)<1983938
    for arm,items in o.items():
        hits,per,req = 0,[],0
        for (u,t),front in zip(zip(z["u"],z["t"]),items):
            s = set(front.tolist())
            assert len(s)==100 and min(s)>=0 and max(s)<1983938
            y = labels[u,t]
            n = len(s & y)
            hits+=n
            per.append(n/len(y))
            req+=bool(set(front[:10].tolist())&y)
        m = report["all"][arm]
        assert hits==m["hits100"] and req==m["users_hit_requests"]
        assert abs(np.mean(per)-m["recall100"])<1e-12
    print(tag,"OK",len(z["active"]),"active slates checked")


if __name__=="__main__":
    with duckdb.connect(config={"threads":3}) as conn:
        raw = conn.execute("""
          WITH log AS (SELECT user_idx u, request_idx r, unnest(rec_result_details_with_idx) e
                    FROM read_parquet(?))
          SELECT u,min(e.request_timestamp),list(distinct e.note_idx) FILTER (WHERE e.click>0)
          FROM log GROUP BY u,r HAVING min(e.request_timestamp)>=1732716000
        """,[str(PUBLIC/"*.parquet")]).fetchall()
    labels={(u,t):set(v) for u,t,v in raw}
    assert len(raw)==len(labels)
    data=dict(np.load(R/"public.npz"))
    first_warm={}
    for i,u in enumerate(data["u"]):
        first_warm.setdefault(u,i)
    for tag in ("test","frozen"):
        check(tag,data,labels)
