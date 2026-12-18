"""Independent set-based recount from parquet, with stricter session exclusions."""
import json
from pathlib import Path
import hashlib
import duckdb
import numpy as np
from history_io import P,S


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(root,truth,train):
    prediction = root/"locked-predictions.npz"
    r = json.loads((root/"results.json").read_text())
    assert r["prediction_sha"]==sha(prediction) and r["frozen"]==sha(root/"frozen.json")
    z = dict(np.load(prediction))
    d = np.load(root/"public.npz")
    keys = list(zip(z.pop("u"),z.pop("t")))
    warm = dict(zip(zip(d["u"],d["t"]),range(len(d["u"]))))
    assert len(set(keys))==len(keys)
    orig = np.c_[d["fixed"],d["seq"]]
    fresh = np.load(root/"public-fresh.npy")[:,-24:]
    old100 = np.load(root/"public-exact.npz")["new"]
    keep = np.load(root/"public-admit.npz")["ids"]
    gained = dict(previous100=0,previous3000_only=0,outside3000=0)
    tally = {k:[0,0,0,0] for k in z}
    unique_session = clicks = 0
    delta = []
    users = []
    for i,key in enumerate(keys):
        sid,y = truth[key]
        clicks += len(y)
        separate = sid not in train
        unique_session += int(separate)
        hits = {}
        for name,slate in z.items():
            row = slate[i].tolist()
            assert len(set(row))==100
            hits[name] = y.intersection(row[:10])
            cnt = len(hits[name])
            tally[name][0]+=cnt
            tally[name][1]+=len(y.intersection(row))
            tally[name][2]+=cnt*separate
        if key in warm:
            j = warm[key]
            outer = set(orig[j].tolist())
            new = set(fresh[j].tolist())
            assert len(new)==24 and not new.intersection(outer)
            assert set(z["joint"][i]).issubset(keep[j])
            for name in z:
                tally[name][3] += len(hits[name]&new)
            for v in hits["explore"]-hits["reference"]:
                k = "previous100" if v in old100[j] else ("previous3000_only" if v in outer else "outside3000")
                gained[k]+=1
        users.append(key[0])
        delta.append([len(hits[a])-len(hits[b]) for a,b in
                      [("joint","reference"),("explore","joint"),("explore","reference")]])
    for name,(ten,hundred,_,novel) in tally.items():
        assert [ten,hundred,novel]==[r["arms"][name]["hits10"],r["arms"][name]["hits100"],
                                     r["new"][name]["10"]["clicks"]]
    assert clicks==r["clicks"] and sum(gained.values())==r["paired"]["explore_vs_reference"]["gained"]
    audit = dict(requests=len(keys),clicks=clicks,separate_session_requests=unique_session,
                 fields=["hits10","hits100","separate_hits10","outside3000_hits10"],counts=tally,
                 gained_by_explore_vs_reference=gained)
    audit["net_hits_per_1000"] = intervals(users,delta)
    return audit, users, delta


def intervals(users, delta):
    _,inv,counts = np.unique(users,return_inverse=True,return_counts=True)
    diff = np.asarray(delta)
    grouped = np.column_stack([np.bincount(inv,v) for v in diff.T])
    rng = np.random.default_rng(6321)
    draws = []
    for _ in range(40):
        idx = rng.integers(len(counts),size=(100,len(counts)))
        draws.append(grouped[idx].sum(1)/counts[idx].sum(1)[:,None])
    results = np.vstack([diff.mean(0),np.quantile(np.vstack(draws),[.025,.975],axis=0)])*1000
    return dict(zip(["joint_vs_reference","explore_vs_joint","explore_vs_reference"],results.T.tolist()))


if __name__=="__main__":
    with duckdb.connect(config={"threads":3}) as db:
        rows = db.execute("""select user_idx,session_idx,rec_result_details_with_idx
                              from read_parquet(?)""",[str(P/"*.parquet")]).fetchall()
        train = {a[0] for a in db.execute("select distinct session_idx from read_parquet(?)",
                                          [str(S/"logs/recommendation_train/*.parquet")]).fetchall()}
    truth = {(u,min(x["request_timestamp"] for x in p)):(s,{x["note_idx"] for x in p if x["click"]>0})
             for u,s,p in rows}
    first,a,b = audit(Path("."),truth,train)
    later,c,d = audit(Path("late"),truth,train)
    total = dict(primary=first,recheck=later,pooled_per_1000=intervals(a+c,b+d))
    Path("audit.json").write_text(json.dumps(total,indent=2))
    print(first["counts"],later["counts"],total["pooled_per_1000"])
