"""Local and contextual matches. All encoders are frozen before the fit split."""
import sys,os
from pathlib import Path
import torch
import numpy as np
from metrics import SIZE,require
from vectors import guard,gpu
from intent_route import old_index
from cold_keys import posts
from prepare import PREV,SNAP

@torch.inference_mode()
def build_query():
    d=np.load('fit.npz')
    root=Path.cwd()
    os.chdir(SNAP)
    _,_,u,t,h=posts('fit')
    ix={(a,b):i for i,(a,b) in enumerate(zip(u,t))}
    take=np.array([ix[k] for k in zip(d['u'],d['t'])])
    require(np.array_equal(h[take],d['h']),'history')
    keys,q=old_index(u,t,h)
    for i,k in enumerate(keys):
        require(np.array_equal(k.cpu().numpy(),np.load(root/f'key-{i}.npy',mmap_mode='r')),'key')
    os.chdir(root)
    np.savez('fit-query.npz',*[a[take].cpu().numpy() for a in q])
    if not Path('dev-query.npz').exists():
        Path('dev-query.npz').symlink_to(PREV/'dev-query.npz')
    print('fit query ok',len(take))

def table():
    keys=[]
    for name in ['text','cover','key-0','key-1','key-2']:
        v=gpu(np.load(name+'.npy',mmap_mode='c'))
        if len(v)==SIZE:
            v=torch.cat([v,torch.zeros_like(v[:1])])
        keys.append(v)
    return keys

@torch.inference_mode()
def features(stage,mode,keys):
    d=np.load(stage+'.npz')
    ids=np.column_stack([d['fixed'],d['seq']]) if mode=='seq' else np.load(stage+'-'+mode+'.npy')
    past=gpu(np.load(stage+'-past.npy')).long()
    query=[gpu(a) for a in np.load(stage+'-query.npz').values()]
    out=None
    for i in range(0,len(ids),48):
        guard()
        sl=slice(i,i+48)
        c=gpu(ids[sl]).long()
        h=past[sl]
        signals=[]
        a,b,q,loc,prior,pen=[v[sl] for v in query]
        for j,bank in enumerate(keys):
            z=bank[c]
            if j<3:
                prod=torch.bmm(z,bank[h].transpose(1,2))
                prod.masked_fill_((c[:,:,None]==h[:,None,:])|(h[:,None,:]<0),0.)
                for block in prod.split([20,32,64,32,64],2):
                    val=block.float()
                    signals.extend((val.amax(2),val[:,:,:4].amax(2),val.mean(2),
                                    ((val-.35)*8).exp().mean(2).log()))
            if j==2:
                pos=torch.bmm(z,loc.transpose(1,2))-pen[:,None,:]
                old=torch.bmm(z,prior.transpose(1,2)).amax(2)
                glob=torch.bmm(z,q.unsqueeze(2)).squeeze(2)
                best=pos.amax(2)
                next_score=.46*glob.float()+.54*torch.maximum(best.float(),.95*old.float()-.045)
                signals.extend([glob,best,old,next_score])
            if j==3:
                prod=torch.bmm(z,a.transpose(1,2))
                click,prev=prod[:,:,:20].amax(2),prod[:,:,20:].amax(2)
                signals.extend([click,prev])
            if j==4:
                full=torch.bmm(z,b.unsqueeze(2)).squeeze(2)
                teacher=.38*full.float()+.62*torch.maximum(click.float(),.95*prev.float()-.045)
                seq=.55*teacher+.45*next_score
                signals.extend([full,teacher,seq])
        if out is None:
            out=np.lib.format.open_memmap(stage+'-'+mode+'-content.npy','w+',dtype='f2',shape=(*ids.shape,len(signals)))
        out[sl]=torch.stack(signals,2).half().cpu().numpy()
    out.flush()
    print(stage,mode,out.shape,torch.cuda.max_memory_allocated()/2**30)

if __name__=='__main__':
    guard(True)
    if sys.argv[1]=='prepare':
        build_query()
        torch.cuda.empty_cache()
    keys=table()
    for task in sys.argv[2:]:
        features(*task.split(':'),keys)
