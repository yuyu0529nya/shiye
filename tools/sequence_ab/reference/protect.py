"""Hold on to common incumbents and test one new challenger per request."""
from serve import (torch,np,json,gpu,guard,OLD,STAGES,pos,infer,head,rank_top,
                   fixed_ids,query,block,require,nets,bank,digest,KINDS)

def present(ids,part):
    values=ids.sort(1).values
    col=torch.searchsorted(values,part.contiguous()).clamp_max(values.shape[1]-1)
    return values.gather(1,col)==part

def replace(ids,mask,score,new):
    require(mask.any(1).all().item(),'no movable member')
    col=score.masked_fill(~mask,1e6).argmin(1,keepdim=True)
    return torch.where((ids==new).any(1,keepdim=True),ids,ids.scatter(1,col,new))

@torch.inference_mode()
def replay(s,keys,models):
    z=dict(np.load(s+'.npz'))
    orig=gpu(np.load(OLD/(s+'-top.npy'))).int()
    archive=gpu(z['pool']).int()
    q=gpu(query(s))
    fixed=gpu(z['fixed']).int()
    old=gpu(z['seq']).int()
    routes={k:gpu(np.load(s+'-'+k+'.npy')).int() for k in ('prior','joint','detached')}
    routes['seq']=old
    maps={k:block(s,k) for k in routes}
    memo={}
    def record(n,pool,top):
        row=memo.setdefault(n,[[],[]])
        row[0].append(pool.cpu().numpy())
        row[1].append(top.cpu().numpy())
    cols=torch.arange(210,device='cuda')
    for j in range(0,len(q),96):
        guard()
        sl=slice(j,j+96)
        arc=archive[sl]
        front=orig[sl]
        ma,a,c=[gpu(v[sl]) for v in maps['seq']]
        shared=torch.cat([a,c],2)
        for route,extra_all in routes.items():
            extra=extra_all[sl]
            ids=torch.cat([fixed[sl],extra],1)
            if route=='seq':
                raw=shared
            else:
                _,u,v=[gpu(t[sl]) for t in maps[route]]
                raw=torch.cat((shared[:,:2700],torch.cat((u,v),2)),1)
            kind='detached' if route in ['detached','seq'] else 'joint'
            group=models[kind]
            state=[infer(net,raw,q[sl],keys,ids) for net in group]
            if route=='seq':
                score=head(state,group,pos(ids,arc))
                record('order-detached',arc,rank_top(arc,score,pos(arc,front)))
                continue
            ad=torch.stack([v[0] for v in state]).mean(0)
            new=~present(old[sl],extra)
            require(new.any(1).all().item(),'no challenger')
            # Common incumbents are retained only if they still belong to the same 3000.
            avail=~present(arc,extra)
            order=ad[:,2700:].masked_fill(~avail,-1e6).argsort(1,descending=True)
            fill=extra.gather(1,order)
            pool=fixed_ids(arc,~present(ids,arc),fill)
            top=fixed_ids(front,~present(ids,front),fill)
            score=head(state,group,pos(ids,pool))
            record('keep-'+route,pool,rank_top(pool,score,pos(pool,top)))
            # One of 105 supplemental seats. Select using admission scores alone.
            index=ad[:,2700:].masked_fill(~new,-1e6).argmax(1,keepdim=True)
            challenger=extra.gather(1,index)
            pool=replace(pool,(cols>=105)&~present(top,pool),ad.gather(1,pos(ids,pool)),challenger)
            score=head(state,group,pos(ids,pool))
            prior_col=pos(pool,top)
            movable=torch.where((prior_col>=100).any(1,keepdim=True),prior_col>=100,prior_col>=10)
            top=replace(top,movable,score.gather(1,prior_col),challenger)
            ordered=rank_top(pool,score,pos(pool,top))
            record('admit-'+route,pool,ordered)
            # Exposure diagnostic, not a production rule. Move the challenger to slot 10
            # only if it did not already reach the top ten. No other membership change.
            ix=pos(ordered,challenger)
            forced=torch.where(ix<10,ordered,ordered.scatter(1,ix,ordered[:,9:10]).scatter(1,ix.clamp_max(9),challenger))
            record('explore-'+route,pool,forced)
            record('gate-'+route,pool,torch.where(index<50,forced,ordered))
    for n,(pool,top) in memo.items():
        route='seq' if n=='order-detached' else n.split('-')[-1]
        np.savez(s+'-'+n+'.npz',route=routes[route].cpu().numpy(),pool=np.vstack(pool),top=np.vstack(top))
    print(s,len(memo),torch.cuda.max_memory_allocated()/2**30)
if __name__=='__main__':
    guard(True)
    for k,v in json.load(open('plan.json'))['files'].items():
        require(digest(k)==v,k)
    models={k:nets(k) for k in KINDS}
    keys=bank()
    for s in ('last','evening'):
        replay(s,keys,models)
