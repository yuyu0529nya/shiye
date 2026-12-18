"""Strict event-time splits. Target labels are fetched separately from retrieval inputs."""
import os
from pathlib import Path

import duckdb
import numpy as np

H19, CUT, H21, H22 = 1732705200, 1732709700, 1732712400, 1732716000
R = Path(os.environ["REPLAY"])
S = Path(os.environ["SNAPSHOT"])
J = Path(os.environ["JOINT"])
P = Path(os.environ["PUBLIC"])
W = Path.cwd()


def stream(public=False):
    # Prior events become visible only after the entire slate plus a 60s embargo.
    # For public validation include earlier public feedback, never the ongoing request.
    tables = [(S/"logs/recommendation_train", False), (S/"logs/search_train", True)]
    if public:
        tables.append((P,False))
    events = []
    with duckdb.connect(config={"threads":3}) as db:
        for folder, search in tables:
            col = "search_result_details_with_idx" if search else "rec_result_details_with_idx"
            ts = "search_timestamp" if search else "request_timestamp"
            e = db.execute(f"""WITH raw AS (
                SELECT user_idx u,list_max(list_transform({col},x->x.{ts})) + 60 last_ts,
                       unnest({col}) x FROM read_parquet(?) WHERE last_ts < ? AND last_ts > ?
                )
                SELECT last_ts::int t, u::int uid, x.note_idx::int note,
                       (x.click>0 OR x.like>0 OR x.collect>0)::int y,
                       ((x.like>0)::int + 2*(x.collect>0)::int)::int w,
                       {int(search)}::int s FROM raw WHERE x.note_idx>=0 AND x.note_idx<1983938""",
                [str(folder/"*.parquet"),H22 if public else H21,1732636800]).fetchnumpy()
            events.append(np.column_stack(list(e.values())))
    events=np.vstack(events).astype("i")
    return events[np.argsort(events[:,0],kind="stable")]


def labels(tag, u, t):
    public=tag=="public"
    path = P if public else S/"logs/recommendation_train"
    limit = H22 if public else H21
    lower = H21 if public else int(t.min())
    with duckdb.connect(config={"threads":3}) as db:
        data=db.execute("""SELECT user_idx, list_min(list_transform(rec_result_details_with_idx,x->x.request_timestamp)) t,
            list_max(list_transform(rec_result_details_with_idx,x->x.request_timestamp))+60 finish,
            list_distinct(list_transform(rec_result_details_with_idx,x->x.note_idx)),
            list_distinct(list_transform(list_filter(rec_result_details_with_idx,x->x.click>0),x->x.note_idx))
            FROM read_parquet(?) WHERE t>=? AND t<? AND (? OR finish<?)""",
            [str(path/"*.parquet"),lower,limit,public,limit]).fetchall()
    items={(a,b):(end,shown,clicked) for a,b,end,shown,clicked in data}
    assert len(items)==len(data)
    y=np.full((len(u),128),-1,"i")
    views=np.full_like(y,-1)
    finish=np.full(len(u),2**31-1,"i")
    for i,k in enumerate(zip(u,t)):
        if k not in items:
            assert not public
            continue
        end,hits,clicks=items[k]
        finish[i]=end
        y[i,:len(clicks)]=clicks
        views[i,:len(hits)]=hits
    return y, views, finish


def base(tag):
    if tag=="public":
        folder=W
    elif tag in ("fit","dev"):
        folder=J
    else:
        folder=R
    raw=dict(np.load(folder/(tag+".npz")))
    if tag in ("evening","public"):
        score=np.load(folder/(tag+"-exact.npz"))
        assert np.array_equal(score["u"],raw["u"]) and np.array_equal(score["t"],raw["t"])
        raw["ids"]=score["new"]
        raw["score"]=score["score"].astype("f")
    return raw
