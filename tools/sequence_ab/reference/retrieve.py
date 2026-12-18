"""Score all catalog items; retain a single top-300 block for each policy."""
import sys,time,json,hashlib
from pathlib import Path
import numpy as np
import torch
from metrics import require,match,STAGES
from vectors import gpu,guard
from prior import indices
from intent_route import old_score
from semantic import exclusions
from learn import Joint,bank
from loaders import query

KINDS=('joint','detached')
SEEDS=(1203,1204,1205)
WEIGHTS=(.05,.125,.25,5/11)
def checkpoints():
    return [f'{kind}-{seed}.pt' for kind in KINDS for seed in SEEDS]

def nets(kind):
    out=[]
    for seed in SEEDS:
        m=Joint(kind)
        m.load_state_dict(torch.load(f'{kind}-{seed}.pt',map_location='cpu',weights_only=True))
        out.append(m.eval().cuda())
    return out

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

@torch.inference_mode()
def run(s):
    guard(True)
    dev=s=='dev'
    if not dev:
        plan=json.load(open('plan.json'))
        for k,v in plan['files'].items():
            require(digest(k)==v,k)
    z=dict(np.load(s+'.npz'))
    q=gpu(query(s))
    h={kind:torch.stack([net.project(q) for net in nets(kind)]).mean(0).half() for kind in KINDS}
    ix=([gpu(np.load(f'key-{j}.npy',mmap_mode='c')) for j in range(3)],
        [gpu(v) for v in np.load(s+'-query.npz').values()])
    table=bank()
    group=gpu(indices(z)).long()
    prior=gpu(np.load('opportunity.npy'))
    ptr,row,col=exclusions(z)
    outputs={}
    start=time.monotonic()
    def keep(k,values):
        ids=values.topk(300,1).indices.int().cpu().numpy()
        outputs.setdefault(k,[]).append(ids)
    for j in range(0,len(q),32):
        guard()
        sl=slice(j,j+32)
        sub=slice(ptr[j],ptr[j+len(q[sl])])
        baseline=old_score(ix,sl)
        baseline[row[sub]-j,col[sub]]=-torch.inf
        require(torch.equal(baseline.topk(300,1).indices,gpu(z['seq'][sl]).long()),'legacy mismatch')
        anchor=baseline+.05*prior[group[sl]]
        keep('prior',anchor)
        for k in KINDS:
            residual=(h[k][sl]@table.T).float()
            if dev:
                for w in WEIGHTS:
                    keep(k+'-'+str(w),anchor+w*residual)
            else:
                keep(k,anchor+plan['w']*residual)
        if j%2048==0: print(s,j,round(time.monotonic()-start,1))
    results={k:np.vstack(v) for k,v in outputs.items()}
    if dev:
        y=np.load('dev-truth.npz')['y']
        n=(y>=0).sum(1)
        stats={}
        for k,v in results.items():
            pos=match(v,y)
            stats[k]=dict(macro=float((pos.sum(1)/n).mean()),hits=int(pos.sum()),early=float((pos[:,:100].sum(1)/n).mean()))
        # Balanced across both training recipes. The zero-weight prior is reported separately.
        def utility(w):
            return sum(stats[k+'-'+str(w)]['macro']+.20*stats[k+'-'+str(w)]['early'] for k in KINDS)
        best=max(WEIGHTS,key=utility)
        plan=dict(w=best,dev=stats,files={k:digest(k) for k in checkpoints()+['learn.py','retrieve.py','scale.npz','opportunity.npy']})
        print('selection',best,stats)
        with open('plan.json','x') as f: json.dump(plan,f,indent=2)
    else:
        require(np.array_equal(results['prior'],np.load(s+'-prior.npy')),'prior mismatch')
        for k in KINDS:
            np.save(s+'-'+k+'.npy',results[k])
    print('replayed',s,len(q),torch.cuda.max_memory_allocated()/2**30)

if __name__=='__main__':
    run(sys.argv[1])
