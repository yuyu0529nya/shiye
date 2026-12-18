"""Recompute frozen joint-model utilities on the actual replacement slate."""
import sys
import numpy as np
import torch
import lightgbm as lgb
from history_io import J
from serve import guard, gpu, bank, nets, infer, head, pos, query, block
from embed import table, features


@torch.inference_mode()
def run(tag):
    s = tag.removesuffix("-control")
    guard(True)
    if s == tag:
        features(s, "fresh", table())
        torch.cuda.empty_cache()
    models, keys = nets("joint"), bank()
    d = dict(np.load(s+".npz"))
    items = np.column_stack([d["fixed"], np.load(s+"-fresh.npy") if s == tag else d["seq"]])
    pool = np.load(tag+"-admit.npz")["ids"]
    q = gpu(query(s))
    mask,a,c = block(s,"seq")
    if s == tag:
        _,b,e = block(s,"fresh")
    rows = []
    for j in range(0,len(q),96):
        guard()
        sl = slice(j,j+96)
        ids = gpu(items[sl]).int()
        chosen = gpu(pool[sl]).int()
        p = pos(ids,chosen)
        raw = torch.cat([gpu(a[sl]),gpu(c[sl])],2)
        flags = gpu(mask[sl])
        if s == tag:
            raw[:,2700:] = torch.cat([gpu(b[sl]),gpu(e[sl])],2)
            flags[:,2700:] = 1
        states = [infer(m,raw,q[sl],keys,ids) for m in models]
        scores = head(states,models,p)
        r = torch.arange(len(p),device="cuda")[:,None]
        parts = []
        for (ad,h,v),m in zip(states,models):
            _,ex,cl = m.output(h[r,p]).unbind(2)
            parts.append(torch.stack([ad[r,p],ex,cl,v[r,p]],2))
        shared = torch.stack(parts).mean(0)
        col = (chosen[:,:,None] == gpu(d["pool"][sl])[:,None,:]).int()
        col = torch.where(col.any(2),col.argmax(2),210)
        small = torch.stack([scores,scores-scores.mean(1,keepdim=True),col,
                             (col<105).float(),(flags[r,p]==2).float()],2)
        rows.append(torch.cat([small,shared,raw[r,p,:28].float()],2).cpu().numpy())
    x = np.vstack(rows)
    model = lgb.Booster(model_file=str(J/"cal-joint.txt"))
    util = model.predict(x.reshape(-1,x.shape[-1]),raw_score=True,num_threads=5)
    prior = .75*util.reshape(pool.shape)+.25*x[:,:,0]
    assert np.isfinite(prior).all()
    np.savez(tag+"-teacher.npz",prior=prior.astype("f"),x=x)
    print(s, x.shape)


if __name__ == "__main__":
    run(sys.argv[1])
