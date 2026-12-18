"""Replay the staged budgets. No test labels are read in this module."""
import json,time
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
from vectors import guard,gpu
from loaders import block,query
from metrics import require,STAGES
from prepare import OLD
from retrieve import KINDS,nets,digest,bank

# Fixed matched controls plus full-catalog learned routes.
POLICIES=[('seq','joint'),('prior','joint'),('prior','detached'),
          ('joint','joint'),('detached','detached')]
def name(route,net):
    return net+'-'+route

def pos(whole,part):
    # Indices of first occurrences, local to each request.
    val,idx=whole.sort(stable=True)
    where=torch.searchsorted(val,part.contiguous()).clamp_max(val.shape[1]-1)
    require(torch.equal(val.gather(1,where),part),'missing member')
    return idx.gather(1,where)

def infer(m,raw,q,keys,items):
    # Use only the admission logit over the full list; the final head sees 210 items.
    r=m.project(q)
    v=torch.bmm(keys[items],r.half().unsqueeze(2)).squeeze(2).float()
    x=((raw.float()-m.mu)/m.sd).clamp(-6,6)
    rel=v-v.mean(1,keepdim=True)
    a=F.silu(m.input(torch.cat([x,6*v.unsqueeze(-1),8*rel.unsqueeze(-1)],2)))
    h=m.hidden(a+m.cross(a)*torch.tanh(a))
    first=F.linear(h,m.output.weight[:1],m.output.bias[:1]).squeeze(2)+2*v
    return first,h,v

def head(states,models,p):
    i=torch.arange(len(p),device='cuda')[:,None]
    scores=[]
    for (_,h,v),m in zip(states,models):
        admit,shown,ctr=m.output(h[i,p]).unbind(2)
        scores.append(shown+F.logsigmoid(ctr)+.35*admit+2*v[i,p])
    return torch.stack(scores).mean(0)

def select(admit,valid,core):
    ok=(valid==1)
    ok.scatter_(1,core,False)
    fill=admit.masked_fill(~ok,-1e6).topk(105,1).indices
    return torch.cat([core,fill],1)

def hundred(score):
    # Protect 10 before reordering, hold 70 other original members and freely fill 20.
    protected=torch.arange(10,device='cuda').expand(len(score),-1)
    sure=score[:,10:100].topk(70,1).indices+10
    first=torch.cat([protected,sure],1)
    remaining=score.clone().scatter_(1,first,-1e6).topk(20,1).indices
    return torch.cat((first,remaining),1)

def fixed_ids(arch,mask,ordered):
    where=mask.long().cumsum(1)-1
    return torch.where(mask,ordered.gather(1,where.clamp_min(0)),arch)

def rank_top(ids,score,cols):
    sel=ids.gather(1,cols)
    return sel.gather(1,score.gather(1,cols).argsort(1,descending=True))

@torch.inference_mode()
def replay(s,keys,models):
    start=time.monotonic()
    z=dict(np.load(s+'.npz'))
    orig=gpu(np.load(OLD/(s+'-top.npy'))).int()
    archive=gpu(z['pool']).int()
    q=gpu(query(s))
    fixed=gpu(z['fixed']).int()
    old=gpu(z['seq']).int()
    control=[gpu(np.load(OLD/(s+'-top.npy'))).int()]
    alt={k:gpu(np.load(s+'-'+k+'.npy')).int() for k in ('prior','joint','detached')}
    routes={'seq':old,**alt}
    maps={k:block(s,k) for k in routes}
    memo={}
    def record(n,pool,top):
        row=memo.setdefault(n,[[],[]])
        row[0].append(pool.cpu().numpy())
        row[1].append(top.cpu().numpy())
    for j in range(0,len(q),96):
        guard()
        sl=slice(j,j+96)
        core=pos(fixed[sl],archive[sl,:105])
        is_extra=pos(torch.cat((fixed[sl],old[sl]),1),archive[sl])>=2700
        oldrows=pos(archive[sl],orig[sl])
        old_extra=is_extra.gather(1,oldrows)
        ma,a,c=[gpu(v[sl]) for v in maps['seq']]
        shared=torch.cat([a,c],2)
        for route,kind in POLICIES:
            extra=routes[route][sl]
            ids=torch.cat((fixed[sl],extra),1)
            if route=='seq':
                valid,raw=ma,shared
            else:
                m,u,v=[gpu(t[sl]) for t in maps[route]]
                valid=torch.cat((ma[:,:2700],m),1)
                raw=torch.cat((shared[:,:2700],torch.cat((u,v),2)),1)
            nets_=models[kind]
            state=[infer(net,raw,q[sl],keys,ids) for net in nets_]
            ad=torch.stack([v[0] for v in state]).mean(0)
            label=name(route,kind)
            # Same per-request replacement counts as the previous experiment.
            ordered=extra.gather(1,ad[:,2700:].argsort(1,descending=True))
            locked=fixed_ids(archive[sl],is_extra,ordered)
            front=fixed_ids(orig[sl],old_extra,ordered)
            loc=pos(ids,locked)
            score=head(state,nets_,loc)
            record('locked-'+label,locked,rank_top(locked,score,pos(locked,front)))
            # Same total seats; allow supplements to compete across sources.
            pick=select(ad,valid,core)
            pool=ids.gather(1,pick)
            score=head(state,nets_,pick)
            score=score.masked_fill(valid.gather(1,pick)!=1,-1e5)
            record(label,pool,rank_top(pool,score,hundred(score)))
            if route=='seq':
                # Strict order-only comparison on the archived strong slate.
                loc=pos(ids,archive[sl])
                score=head(state,nets_,loc)
                record('order-only',archive[sl],rank_top(archive[sl],score,oldrows))
                # Keep archived admission and let the downstream head choose the hundred.
                record('head-only',archive[sl],rank_top(archive[sl],score,hundred(score)))
    for n,(pool,top) in memo.items():
        route='seq' if n.endswith('only') else n.split('-')[-1]
        np.savez(s+'-'+n+'.npz',route=routes[route].cpu().numpy(),pool=np.vstack(pool),top=np.vstack(top))
    print(s,len(memo),round(time.monotonic()-start,2),torch.cuda.max_memory_allocated()/2**30)
if __name__=='__main__':
    guard(True)
    plan=json.load(open('plan.json'))
    for k,v in plan['files'].items():
        require(digest(k)==v,k)
    models={k:nets(k) for k in KINDS}
    keys=bank()
    for s in ('last','evening'):
        replay(s,keys,models)
