"""Listwise joint retrieval and ranking with differentiable score transfer."""
import json,sys,time
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from metrics import require
from vectors import gpu,guard
from loaders import ids,query,block

def bank():
    return torch.cat([gpu(np.load(f'key-{i}.npy',mmap_mode='c')) for i in (0,2)],1)

class Joint(nn.Module):
    def __init__(self,kind='joint'):
        super().__init__()
        self.kind=kind
        norm=np.load('scale.npz')
        self.register_buffer('mu',torch.from_numpy(norm['mu']))
        self.register_buffer('sd',torch.from_numpy(norm['sd']))
        self.reader=nn.Sequential(nn.Linear(320,128),nn.LayerNorm(128),nn.SiLU(),nn.Dropout(.18),nn.Linear(128,320))
        self.input=nn.Linear(99,80)
        self.cross=nn.Linear(80,80)
        self.hidden=nn.Sequential(nn.SiLU(),nn.Dropout(.10),nn.Linear(80,40),nn.SiLU())
        self.output=nn.Linear(40,3)
    def project(self,q):
        return F.normalize(self.reader(q.float()).float(),dim=-1)
    def forward(self,raw,q,keys,items):
        # A query projection used for full-catalog retrieval receives downstream gradients.
        r=self.project(q)
        residual=torch.bmm(keys[items],r.half().unsqueeze(-1)).squeeze(-1).float()
        retrieve=11*raw[:,:,-1].float()+5*residual
        if self.kind=='detached':
            residual=residual.detach()
        if self.kind=='rank':
            residual=residual*0
        x=((raw.float()-self.mu)/self.sd).clamp(-6,6)
        rel=residual-residual.mean(1,keepdim=True)
        a=F.silu(self.input(torch.cat([x,6*residual.unsqueeze(-1),8*rel.unsqueeze(-1)],2)))
        z=a+self.cross(a)*torch.tanh(a)
        admit,shown,ctr=self.output(self.hidden(z)).float().unbind(2)
        # Exposure and conditional click logits form a joint score. Admission is a residual.
        rank=shown+F.logsigmoid(ctr)+.35*admit+2*residual
        return retrieve,admit+2*residual,shown,ctr,rank

def losses(model,out,targets,mask):
    valid=(mask==1)
    exp=(targets>0)&valid
    hit=(targets==2)&valid
    e=exp.float()
    y=hit.float()
    def listwise(score,positive):
        weight=positive/positive.sum(1,keepdim=True).clamp_min(1.)
        return -(F.log_softmax(score.masked_fill(~valid,-1e4),1)*weight).sum(1).mean()
    ret,admit,shown,ctr,rank=out
    binary=(F.binary_cross_entropy_with_logits(ctr,y,reduction='none')*e).sum()/e.sum().clamp_min(1)
    first=listwise(ret,y+.28*e)
    second=listwise(admit,y+.32*e)
    final=listwise(rank,y)
    total=final+.45*second+.45*listwise(shown,e)+.65*binary
    if model.kind!='rank':
        total=total+.55*first
    return total

def data(stage,device):
    mask,x,v=block(stage,'seq')
    pack=(x,v,query(stage),ids(stage),np.load(stage+'-targets.npy'),mask)
    return tuple(gpu(a) for a in pack) if device else pack

def batch(pack,sl):
    x,v,q,i,y,mask=(gpu(a[sl]) for a in pack)
    return (torch.cat((x,v),2),q,i),y,mask

@torch.no_grad()
def validate(net,keys,dev):
    net.eval()
    totals=[]
    for j in range(0,len(dev[0]),48):
        guard()
        inp,y,m=batch(dev,slice(j,j+48))
        with torch.autocast('cuda',dtype=torch.bfloat16):
            ret,admit,shown,ctr,rank=net(*inp[:2],keys,inp[2])
        def choose(score,n,eligible):
            return score.masked_fill(~eligible,-1e6).topk(n,1).indices
        step=choose(.55*admit+.45*rank,210,m==1)
        cols=rank.gather(1,step).topk(100,1).indices
        pos=y.gather(1,step).gather(1,cols)==2
        hits=(y==2).gather(1,step).sum(1)
        best=choose(ret,300,m==1)
        dcg=(pos[:,:10]/torch.log2(2+torch.arange(10,device='cuda'))).sum(1)
        totals.append(torch.stack([(y.gather(1,best)==2).sum(1),hits,pos.sum(1),pos[:,:10].any(1),dcg],1))
    return torch.cat(totals).sum(0).tolist()

def run(kind,seed,train,dev,keys):
    torch.manual_seed(seed)
    net=Joint(kind).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0022,weight_decay=.025,fused=True)
    best=-1
    records=[]
    start=time.monotonic()
    for epoch in range(7):
        net.train()
        for ix in torch.randperm(len(train[0]),device='cuda').split(48):
            guard()
            inp,targets,mask=batch(train,ix)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                scores=net(*inp[:2],keys,inp[2])
            loss=losses(net,scores,targets,mask)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
        stats=validate(net,keys,dev)
        grade=stats[4]+.35*stats[3]+.06*stats[2]+.02*stats[1]
        records.append(dict(epoch=epoch+1,stats=stats,utility=grade))
        print(kind,seed,epoch+1,stats,round(grade,2),round(time.monotonic()-start,2),round(torch.cuda.max_memory_allocated()/2**30,2))
        if grade>best:
            best=grade
            torch.save(net.state_dict(),f'{kind}-{seed}.pt')
    with open(f'{kind}-{seed}.json','w') as f:
        json.dump(records,f,indent=2)

if __name__=='__main__':
    guard(True)
    keys=bank()
    fit=data('fit',True)
    dev=data('dev',False)
    print('loaded',torch.cuda.memory_allocated()/2**30)
    for a in sys.argv[1:]:
        kind,seed=a.split(':')
        run(kind,int(seed),fit,dev,keys)
