"""Build label-independent, point-in-time preferences for displayed and ranked notes."""
import ctypes
import os
from pathlib import Path

import duckdb
import numpy as np

from pool_inputs import FOLDS, S, P, SOURCE, H21, H22, snapshot, check, take
from history_io import H19

A = Path(os.environ["ADAPT"])
N = 1983938
START = 1732636800
FOLDS["extra"] = (A,"public")


def logs(folder, limit, examples=False):
    raw = """WITH q AS (
        SELECT user_idx u, request_idx req, recent_clicked_note_idxs h,
        list_min(list_transform(rec_result_details_with_idx,r->r.request_timestamp)) ts,
        list_max(list_transform(rec_result_details_with_idx,r->r.request_timestamp))+60 fin,
        unnest(rec_result_details_with_idx) x
        FROM read_parquet(?) WHERE ts>=? AND fin<? )
    """
    if examples:
        # A skipped item with another explicit positive signal is not a negative.
        sql = """SELECT u,ts,fin,req,any_value(h) h0,
                 list(x.note_idx::int order by x.note_idx) ids,
                 list(y order by x.note_idx) hits FROM
                 (SELECT u,ts,fin,req,h,x,(x.click>0)::int y FROM q
                  QUALIFY row_number() OVER (PARTITION BY req,x.note_idx ORDER BY x.click DESC,
                      (x.like+x.collect+x.share+x.comment) DESC,x.position)=1)
                 WHERE y=1 OR (x.like=0 AND x.collect=0 AND x.share=0 AND x.comment=0)
                 GROUP BY req,u,ts,fin ORDER BY ts,u,req"""
    else:
        sql = """SELECT fin::int t,u::int uid,x.note_idx::int v,(x.click>0)::int y FROM q
                 ORDER BY fin,u,req,x.position,x.note_idx"""
    with duckdb.connect(config={"threads":4}) as db:
        return db.execute(raw+sql,[str(folder.resolve()/"*.parquet"),START,limit]).fetchnumpy()


def examples():
    z = logs(S/"logs/recommendation_train", H19, True)
    assert z["fin"].max()<H19
    hist = np.full((len(z["u"]),20),-1,"i")
    for i,v in enumerate(z["h0"]):
        hist[i,:len(v)]=v
    sizes = np.array(list(map(len,z["ids"])))
    ptr = np.r_[0,sizes.cumsum()]
    ids = np.concatenate(z["ids"])
    y = np.concatenate(z["hits"]).astype("i1")
    assert len(ids)==len(y) and set(np.unique(y))=={0,1}
    assert not (np.diff(ids)==0)[np.setdiff1d(np.arange(len(ids)-1),ptr[1:-1]-1)].any()
    np.savez("train.npz",ptr=ptr,y=y,t=z["ts"],end=z["fin"],ids=ids)
    print("train",len(sizes),len(ids),int(y.sum()),flush=True)
    return z["u"],z["ts"],hist,ptr,ids


def inputs(name):
    d = snapshot(name)
    z = np.load(A/(name+"-dynamic.npz"))
    ids = z["ids"]
    check(ids,210)
    assert np.array_equal(ids,take(d["options"],np.load(A/(name+"-chosen.npy"))))
    return d["u"],d["t"],d["h"],np.arange(len(ids)+1)*210,ids.ravel()


def run():
    meta = np.load(S/"base/context/meta.npz")
    m = np.column_stack([meta[k] for k in ("note_type","topic","subtopic","photos",
                                         "duration","title","chars","ratio")]).astype("f")
    m = np.nan_to_num(m,nan=-1.,posinf=-1.,neginf=-1.)
    v = np.load(SOURCE/"assets/vectors.npy",mmap_mode="r")
    assert m.shape==(N,8) and v.shape==(N,192) and v.dtype==np.float32
    assert m.flags.c_contiguous and v.flags.c_contiguous
    records = []
    for folder in (S/"logs/recommendation_train",P):
        records.append(np.column_stack(list(logs(folder,1732720142).values())))
    events = np.vstack(records)
    events = events[np.argsort(events[:,0],kind="stable")]
    assert events[:,2].min()>=0 and events[:,2].max()<N
    fn = ctypes.CDLL("./profile.so").make
    fn.argtypes = [ctypes.c_int]*4+[ctypes.c_void_p]*9
    for name in ("train","evening","early","later","extra"):
        u,t,h,ptr,ids = examples() if name=="train" else inputs(name)
        assert (np.diff(t)>=0).all() and ids.min()>=0 and ids.max()<N
        assert h.shape==(len(u),20) and h.max()<N and ptr[-1]==len(ids)
        event = events if name in ("early","later","extra") else records[0]
        assert (np.diff(event[:,0])>=0).all()
        args = [np.ascontiguousarray(x,dtype="i") for x in (event,u,t,h,ptr,ids)]
        out = np.lib.format.open_memmap(name+"-profile.npy","w+",dtype="f",shape=(len(ids),80))
        assert fn(N,len(u),len(event),80,*[a.ctypes.data for a in [*args,m,v,out]])==0
        assert np.isfinite(out).all()
        out.flush()
        print(name,out.shape,flush=True)


if __name__=="__main__":
    run()
