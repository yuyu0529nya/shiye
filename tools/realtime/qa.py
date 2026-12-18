"""Integration tests only on a disposable local copy, including an HTTP latency sample."""
from pathlib import Path
import sqlite3, json, time, uuid
from http.cookiejar import CookieJar
from urllib.request import ProxyHandler, HTTPCookieProcessor, build_opener, Request
from urllib.parse import urlencode

import numpy as np

client=build_opener(ProxyHandler({}), HTTPCookieProcessor(CookieJar()))
root="http://127.0.0.1:18966"
uid=15128


def call(path, method="GET", **params):
    req=Request(root+path+"?"+urlencode(params),method=method)
    with client.open(req,timeout=12) as r:
        d=json.load(r)
        assert d["ok"]
        return d


def feed(key, user=uid, page=1, omit=(), scene="rec", query=""):
    return call("/api/feed",scene=scene,ab=1,user_idx=user,refresh_key=key,page=page,
                exclude_note_ids=",".join(map(str,omit)),query=query)["feed"]


def ids(f):
    return [v["note_idx"] for v in f["items"]]


def action(kind,v,request,user=uid,scene="rec",**kw):
    url,method = ("/api/behavior","DELETE") if kind=="delete" else ("/api/behavior/"+kind,"POST")
    out=call(url,method,scene=scene,user_idx=user,note_idx=v,request_id=request,**kw)
    assert out["accepted"]


def main():
    if not __debug__ or not Path("qa/disposable").exists():
        raise RuntimeError("Only disposable QA allowed")
    original = feed("first")
    assert original["experiment"]["name"]=="rec-realtime-preview-v1"
    assert original["experiment"]["status"]=="no_recent_feedback"
    second = feed("first",page=2)
    prior = ids(original)
    note, rid = prior[0],original["request_id"]
    action("view",note,rid)
    assert ids(feed("view"))==prior
    action("click",note,rid)
    action("click",note,rid)
    updated=feed("refresh")
    assert updated["experiment"]["status"]=="updated",updated["experiment"]
    assert ids(feed("first",page=2))==ids(second)
    assert ids(feed("first"))==prior
    assert note not in ids(updated)
    assert updated["items"][10]["stage_ranks"]["recall"]>2976
    assert len(set(ids(updated)))==20 and prior!=ids(updated)
    all_ids=sum([ids(feed("refresh",page=i)) for i in range(1,6)],[])
    assert len(set(all_ids))==len(all_ids)==100
    assert set(ids(feed("omit",omit=prior))).isdisjoint(prior)
    assert feed("other",user=0)["experiment"]["status"]=="no_recent_feedback"
    with sqlite3.connect("file:qa/index.sqlite3?mode=ro",uri=True) as conn:
        assert conn.execute("SELECT count(*) FROM behaviors WHERE request_id=? AND note_idx=?",(rid,note)).fetchone()[0]==1
    pause=Path("qa/events/pause-realtime")
    pause.touch(exist_ok=False)
    try:
        assert ids(feed("pause"))==prior
    finally:
        pause.unlink()
    assert feed("resume")["experiment"]["status"]=="updated"
    action("delete",note,rid)
    assert ids(feed("reset"))==prior
    for key in ("like","collect"):
        action("engage",note,rid,**{key:1})
        assert feed(key)["experiment"]["status"]=="updated"
        action("engage",note,rid,**{key:0})
        assert ids(feed(key+"Undo"))==prior
    action("delete",note,rid)
    result = {}
    for q in ["滑雪","咖啡"]:
        s=feed("q",scene="search",query=q)
        assert "experiment" not in s
        for v in ids(s)[:3]:
            action("click",v,s["request_id"],scene="search")
        out=feed(q)
        assert out["experiment"]["status"]=="updated"
        result[q]=[out["items"][10]["title"][:36],out["items"][10]["stage_ranks"]["recall"]]
        for v in ids(s)[:3]:
            action("delete",v,s["request_id"],scene="search")
    print("PASS view, click, retries, deletion, like/save + undo, topic change, pause/resume, five pages, exclusions",result)
    # Batched simulated readers with fresh request keys, no response cache.
    users=np.load("assets/base.npz")["users"][:100].tolist()
    sample=[]
    for user in users:
        first=feed(uuid.uuid4().hex,user)
        action("click",ids(first)[0],first["request_id"],user)
        sample.append((user,ids(first)[0],first["request_id"]))
    ms=[]
    try:
        for u in users*3:
            t=time.perf_counter()
            f=feed(uuid.uuid4().hex,u)
            ms.append(1000*(time.perf_counter()-t))
            assert f["experiment"]["status"]=="updated"
            assert len(ids(f))==20 and len(set(ids(f)))==20
    finally:
        for user,n,r in sample:
            action("delete",n,r,user)
    stats=dict(users=len(users),requests=len(ms),p50_ms=float(np.median(ms)),p95_ms=float(np.quantile(ms,.95)),
               p99_ms=float(np.quantile(ms,.99)),max_ms=max(ms))
    print(stats)
    Path("qa-metrics.json").write_text(json.dumps(stats,indent=2))


if __name__=="__main__":
    main()
