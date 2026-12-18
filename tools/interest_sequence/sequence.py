"""Matched position-aware and permutation-invariant interest encoders."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from vectors import guard
from history_io import S
from profiles import SOURCE


def table():
    banks = []
    for f in [SOURCE/"assets/vectors.npy",SOURCE/"key-0.npy",SOURCE/"key-2.npy"]:
        a = torch.as_tensor(np.load(f,mmap_mode="c"),device="cuda",dtype=torch.float16)
        banks.append(a)
    z = np.load(S/"base/context/meta.npz")
    fields = ("note_type","topic","subtopic","duration","photos","chars","title")
    meta = np.stack([z[k] for k in fields],axis=1)
    meta[:,3:] = np.log1p(meta[:,3:])
    x = torch.as_tensor(meta,device="cuda")
    return F.pad(torch.cat(banks,1),(0,0,0,1)),F.pad(x,(0,0,0,1))


class Interest(nn.Module):
    def __init__(self,ordered):
        super().__init__()
        self.ordered = ordered
        self.topic = nn.Embedding(44,8)
        self.sub = nn.Embedding(312,12)
        self.kind = nn.Embedding(3,4)
        self.note = nn.Sequential(nn.Linear(540,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.1),nn.Linear(96,64))
        self.position = nn.Parameter(torch.randn(20,64)*.06)
        self.context = nn.TransformerEncoderLayer(64,4,128,dropout=.10,batch_first=True,
                                                  activation="gelu",norm_first=True)
        self.key = nn.Linear(64,64)
        self.query = nn.Linear(64,64)
        self.bias = nn.Parameter(torch.zeros(20))
        self.scale = nn.Parameter(torch.tensor([1.,1.,1.,.5,.25,.2]))
        self.predict = nn.Sequential(nn.Linear(64*4+18+7,96),nn.SiLU(),nn.Dropout(.12),
                                     nn.Linear(96,32),nn.SiLU(),nn.Linear(32,2))

    def encode(self,v,m):
        k,t,s = m[...,:3].long().unbind(-1)
        data = torch.cat([v.float()*7,self.kind(k),self.topic(t),self.sub(s),m[...,3:]],2)
        return self.note(data)

    def forward(self,h,c,banks):
        vec,meta = banks
        a,b = vec[h],vec[c]
        ma,mb = meta[h],meta[c]
        x = self.encode(a,ma)
        q = self.encode(b,mb)
        valid = h>=0
        # The sentinel keeps attention finite for histories that are empty.
        safe = valid.clone()
        safe[:,0] = True
        if self.ordered:
            x = x+self.position
        x = self.context(x,src_key_padding_mask=~safe)
        x = x*valid.unsqueeze(-1)
        mask = valid[:,None] & (c[:,:,None]!=h[:,None])
        signals = [(b[:,:,lo:hi] @ a[:,:,lo:hi].transpose(1,2)).float()
                   for lo,hi in ((0,192),(192,384),(384,512))]
        signals.extend([(mb[:,:,None,i]==ma[:,None,:,i]).float() for i in (1,2,0)])
        sim = torch.stack(signals,3)*mask.unsqueeze(-1)
        attn = self.query(q) @ self.key(x).transpose(1,2)/8
        attn = attn+(sim*self.scale).sum(-1)
        if self.ordered:
            attn = attn+self.bias
        weights = attn.masked_fill(~mask,-1e4).softmax(-1)*mask
        focus = weights @ x
        avg = x.sum(1,keepdim=True)/valid.sum(1).clamp(min=1)[:,None,None]
        context = avg.expand_as(q)
        match = torch.cat([sim.amax(2),sim.mean(2),(weights[...,None]*sim).sum(2)],2)
        shape = torch.cat([mb[...,3:],F.one_hot(mb[...,0].long(),3).float()],2)
        return self.predict(torch.cat([q,focus,q*focus,context,match,shape],2)).float()


def data(tag):
    z = np.load(tag+".npz")
    return {k:torch.as_tensor(z[k],device="cuda") for k in z.files}


def loss(net,banks,d,idx):
    h,c,y,u = [d[k][idx] for k in ("hist","ids","y","u")]
    # Different users supply context distractors only. They never enter the
    # binary click loss, which uses exclusively observed impressions.
    other = c.roll(1,0)
    full = torch.cat([c,other],1)
    logit = net(h,full,banks)
    click = logit[:,:c.size(1),0]
    m = c>=0
    ctr = (F.binary_cross_entropy_with_logits(click,y,reduction="none")*m).sum()/m.sum()
    valid = (other>=0)&(u!=u.roll(1,0))[:,None]&~(other[:,:,None]==c[:,None,:]).any(2)
    plus,minus = logit[:,:,1].chunk(2,1)
    align = ((F.softplus(-plus)*m).sum()/m.sum()+
             (F.softplus(minus)*valid).sum()/valid.sum().clamp(min=1))*.5
    list_loss = -(F.log_softmax(click.masked_fill(~m,-1e4),1)*y).sum()/y.sum().clamp(min=1)
    return ctr+.35*align+.15*list_loss


@torch.no_grad()
def estimate(net,banks,d,permute=False):
    net.eval()
    h,c = d["hist"],d["ids"]
    if permute:
        gen = torch.Generator(device="cuda").manual_seed(302)
        random = torch.rand(h.shape,device="cuda",generator=gen)
        h = h.gather(1,random.masked_fill(h<0,2).argsort(1))
    out = []
    for i in range(0,len(h),160):
        guard()
        with torch.autocast("cuda",dtype=torch.bfloat16):
            out.append(net(h[i:i+160],c[i:i+160],banks))
    return torch.cat(out)


def main(mode,seed):
    guard(True)
    assert mode in ("set","seq")
    torch.manual_seed(seed)
    torch.backends.mha.set_fastpath_enabled(False)
    banks = table()
    fit,dev = data("fit"),data("valid")
    net = Interest(mode=="seq").cuda()
    optimizer = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.025)
    prefix = f"{mode}-{seed}"
    best = float("inf")
    stats = []
    for epoch in range(7):
        if epoch==5:
            optimizer.param_groups[0]["lr"]=.0006
        net.train()
        for step,idx in enumerate(torch.randperm(len(fit["u"]),device="cuda").split(384)):
            if step%20==0:
                guard()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                objective = loss(net,banks,fit,idx)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            optimizer.step()
        pred = estimate(net,banks,dev)[:,:,0]
        valid = dev["ids"]>=0
        nll = F.binary_cross_entropy_with_logits(pred[valid],dev["y"][valid]).item()
        assert math.isfinite(nll)
        stats.append(nll)
        print(mode,seed,epoch,nll,round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
        if nll<best:
            best = nll
            torch.save(net.state_dict(),prefix+".pt")
    Path(prefix+".json").write_text(json.dumps(dict(loss=stats,epoch=int(np.argmin(stats))+1)))
    net.load_state_dict(torch.load(prefix+".pt",map_location="cuda",weights_only=True))
    for tag in ("evening","early","later","extra"):
        d = data(tag)
        score = estimate(net,banks,d)
        shuffled = estimate(net,banks,d,True)
        assert torch.isfinite(score).all() and torch.isfinite(shuffled).all()
        print(tag,score.shape,(score-shuffled).abs().mean().item(),flush=True)
        np.savez(prefix+"-"+tag+".npz",normal=score.cpu().numpy(),shuffled=shuffled.cpu().numpy())


if __name__=="__main__":
    main(sys.argv[1],int(sys.argv[2]))
