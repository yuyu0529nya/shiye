"""Stage one computes only admission logits. Stage two scores the chosen 210."""
import sys
import numpy as np
import torch
from serve import guard, gpu, bank, nets, infer, head, pos, query, block
from network import Joint
from pool_inputs import prefix, snapshot, take, features


@torch.inference_mode()
def run(name, rank, models, keys, live):
    d = snapshot(name)
    p = prefix(name)
    q = gpu(query(p))
    mask,a,c = block(p,"seq")
    _,b,e = block(p,"fresh")
    if rank:
        pick = np.load(name+"-chosen.npy")
        chosen = take(d["options"],pick)
        col = pick.clip(max=210)
        assert chosen.shape[1]==210 and take(d["legal"],pick).all()
    else:
        # Out-of-route notes are never admitted. Use a valid id for padding.
        chosen = np.where(d["legal"],d["options"],d["items"][:,:1])
        col = np.broadcast_to(np.arange(234).clip(max=210),chosen.shape)
    out = []
    f = features(name)
    for j in range(0,len(q),96):
        guard()
        sl = slice(j,j+96)
        ids = gpu(d["items"][sl]).int()
        loc = pos(ids,gpu(chosen[sl]).int())
        raw = torch.cat([gpu(a[sl]),gpu(c[sl])],2)
        raw[:,2700:] = torch.cat([gpu(b[sl]),gpu(e[sl])],2)
        flags = gpu(mask[sl])
        flags[:,2700:] = 1
        states = [infer(m,raw,q[sl],keys,ids) for m in models]
        r = torch.arange(len(loc),device="cuda")[:,None]
        cols = gpu(np.array(col[sl]))
        meta = torch.stack([cols,(cols<105).float(),(flags[r,loc]==2).float()],2)
        x = gpu(f[sl] if not rank else take(f[sl],pick[sl]))
        h = live.shared(((x-live.mean)/live.scale).clamp(-8,8))
        ret = live.retrieve(h).squeeze(2)-6
        if not rank:
            pooled = torch.stack([ad[r,loc] for ad,_,_ in states]).mean(0)
            vec = torch.stack([v[r,loc] for _,_,v in states]).mean(0)
            row = torch.cat([meta,pooled[...,None],vec[...,None],ret[...,None],
                             raw[r,loc,:28].float()],2)
        else:
            scores = head(states,models,loc)
            parts = []
            for (ad,hidden,v),m in zip(states,models):
                _,ex,cl = m.output(hidden[r,loc]).unbind(2)
                parts.append(torch.stack([ad[r,loc],ex,cl,v[r,loc]],2))
            shared = torch.stack(parts).mean(0)
            logits = live.refine(h)
            show = .45*ret + logits[...,0] - 2
            ctr = logits[...,1] - 1
            value = show + torch.nn.functional.logsigmoid(ctr)
            small = torch.stack([scores,scores-scores.mean(1,keepdim=True)],2)
            row = torch.cat([small,meta,shared,raw[r,loc,:28].float(),
                             torch.stack([ret,show,ctr,value],2)],2)
        out.append(row.cpu().numpy())
    result = np.vstack(out)
    assert np.isfinite(result).all()
    np.save(name+("-rank" if rank else "-gate")+".npy",result)
    print(name,rank,result.shape,flush=True)


if __name__ == "__main__":
    guard(True)
    live = Joint()
    live.load_state_dict(torch.load("joint.pt",map_location="cpu",weights_only=True))
    live = live.eval().cuda()
    models,keys = nets("joint"),bank()
    for fold in sys.argv[2:]:
        assert sys.argv[1] in ("rank","gate")
        run(fold,sys.argv[1]=="rank",models,keys,live)
