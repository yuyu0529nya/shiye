"""Read immutable artifacts. Labels are only joined in train/dev and the audit."""
import os
from pathlib import Path

import numpy as np
from history_io import CUT, H21, H22, S, P, labels
from metrics import check, match

ROOT = Path.cwd()
SOURCE = Path(os.environ["SOURCE"])
FOLDS = {"evening":(SOURCE,"evening"), "early":(SOURCE,"public"),
         "later":(SOURCE/"late","public"), "extra":(ROOT,"public")}


def prefix(name):
    root,tag = FOLDS[name]
    return str(root/tag)


def snapshot(name):
    p = prefix(name)
    d = dict(np.load(p+".npz"))
    d["fresh"] = np.load(p+"-fresh.npy")
    d["items"] = np.column_stack([d["fixed"],d["fresh"]])
    assert d["fixed"].shape[1]==2700 and d["fresh"].shape[1]==300
    assert np.array_equal(d["fresh"][:,:276],d["seq"][:,:276])
    assert not match(d["fresh"][:,276:],np.column_stack([d["fixed"],d["seq"]])).any()
    check(d["pool"],210)
    check(d["fresh"],300)
    d["options"] = np.column_stack([d["pool"],d["fresh"][:,276:]])
    d["legal"] = np.ones(d["options"].shape,bool)
    d["legal"][:,:210] = ~match(d["pool"],d["seq"][:,276:])
    check(d["options"],234)
    assert (d["legal"].sum(1)>=210).all()
    return d


def old(name):
    z = np.load(Path(os.environ["REPLAY"])/"evening-exact.npz" if name=="evening" else prefix(name)+"-exact.npz")
    return z["new"],z["score"]


def split(d):
    assert d["t"].max()<H21
    y,views,finish = labels("evening",d["u"],d["t"])
    train = np.flatnonzero((finish<CUT)&(y[:,0]>=0))
    dev = np.flatnonzero((finish<H21)&(d["t"]>=CUT)&(y[:,0]>=0))
    assert len(train)==5601 and len(dev)==3138
    assert finish[train].max()<d["t"][dev].min() and finish[dev].max()<H21
    return y,views,train,dev


def take(x,ii):
    return x[np.arange(len(x))[:,None],ii]


def features(name):
    p = prefix(name)
    ix = np.load(p+"-admit.npz")["ix"][:,186:]
    assert np.array_equal(take(np.load(p+"-items.npy"),ix),np.load(p+"-fresh.npy")[:,276:])
    assert np.array_equal(np.load(p+"-control-items.npy"),np.load(p+".npz")["pool"])
    parts = []
    for field in ["features","consumed"]:
        extra = take(np.load(p+"-"+field+".npy",mmap_mode="r"),ix)
        old = np.load(p+"-control-"+field+".npy",mmap_mode="r")
        parts.append(np.concatenate([old,extra],axis=1))
    x = parts[0]
    x[...,25:39] = np.log1p(x[...,25:39])
    return np.concatenate([x,parts[1][...,None]],axis=2)
