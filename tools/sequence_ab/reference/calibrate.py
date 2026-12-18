"""Use the historical development slate to map head outputs to comparable utilities."""
import lightgbm as lgb
from serve import (torch,np,json,gpu,guard,OLD,STAGES,pos,infer,head,
                   query,block,require,nets,bank,digest,KINDS)
from protect import present
from metrics import match

@torch.inference_mode()
def features(s,kind,keys,models):
    d=dict(np.load(s+'.npz'))
    base=s=='dev' or kind=='seq'
    pool=d['pool'] if base else np.load(s+'-admit-'+kind+'.npz')['pool']
    route=d['seq'] if base else np.load(s+'-'+kind+'.npy')
    members=None if s=='dev' else (np.load(OLD/(s+'-top.npy')) if base else np.load(s+'-keep-'+kind+'.npz')['top'])
    q=gpu(query(s))
    mask,a,c=block(s,'seq')
    if not base:
        _,b,e=block(s,kind)
    rows=[]
    for j in range(0,len(q),96):
        guard()
        sl=slice(j,j+96)
        ids=gpu(np.column_stack([d['fixed'][sl],route[sl]])).int()
        arc=gpu(d['pool'][sl]).int()
        selected=gpu(pool[sl]).int()
        p=pos(ids,selected)
        raw=torch.cat([gpu(a[sl]),gpu(c[sl])],2)
        flags=gpu(mask[sl])
        if not base:
            raw[:,2700:]=torch.cat([gpu(b[sl]),gpu(e[sl])],2)
            flags[:,2700:]=1
        # Input and scoring are restricted to this arm's single 210-note slate.
        states=[infer(m,raw,q[sl],keys,ids) for m in models]
        scores=head(states,models,p)
        row=torch.arange(len(p),device='cuda')[:,None]
        parts=[]
        for (ad,h,v),m in zip(states,models):
            _,ex,cl=m.output(h[row,p]).unbind(2)
            parts.append(torch.stack([ad[row,p],ex,cl,v[row,p]],2))
        shared=torch.stack(parts).mean(0)
        incumbent=present(arc,selected)
        col=torch.arange(210,device='cuda').expand_as(p)
        require(((selected==arc)|~incumbent).all().item(),'unexpected incumbent move')
        col=torch.where(incumbent,col,210)
        small=torch.stack([scores,scores-scores.mean(1,keepdim=True),
            col, (col<105).float(), (flags[row,p]==2).float()],2)
        rows.append(torch.cat([small,shared,raw[row,p,:28].float()],2).cpu().numpy())
    return np.vstack(rows),pool,route,members

def fit(x,pool):
    z=np.load('dev-truth.npz')
    y=match(pool,z['y'])+.22*match(pool,z['show'])
    train=lgb.Dataset(x.reshape(-1,x.shape[-1]),label=y.ravel())
    return lgb.train(dict(objective='poisson',learning_rate=.09,num_leaves=12,
        min_data_in_leaf=450,lambda_l2=2.,num_threads=5,seed=527,verbosity=-1,
        deterministic=True,force_col_wise=True),train,num_boost_round=85)

def policy(s,k,x,pool,route,members,model):
    score=model.predict(x.reshape(-1,x.shape[-1]),raw_score=True,num_threads=5).reshape(pool.shape)
    utility=.75*score+.25*x[:,:,0]
    member=match(pool,members)
    require((member.sum(1)==100).all(),'retained')
    col=np.arange(210)
    def best(mask,n):
        return np.argsort(-np.where(mask,utility,-np.inf),kind='stable')[:,:n]
    def emit(tag,chosen):
        require((chosen.sum(1)==100).all(),'size')
        top=np.take_along_axis(pool,best(chosen,100),1)
        np.savez(s+'-'+tag+'-'+k+'.npz',route=route,pool=pool,top=top)
    emit('sort',member)
    # Permit a single change to the competitive twenty only for a substantially stronger challenger.
    row=np.arange(len(pool))
    weakest=np.where(member&(col>=100),utility,np.inf).argmin(1)
    challenger=best(~member,1)[:,0]
    delta=utility[row,challenger]-utility[row,weakest]
    for tag,threshold in [('margin',np.log(2.)),('swap',0.)]:
        use=delta>threshold
        m=member.copy()
        m[row[use],weakest[use]]=False
        m[row[use],challenger[use]]=True
        emit(tag,m)
        print(s,k,tag,use.sum())
    # Optimize all free places under the 10/80/100 membership constraints.
    chosen=np.broadcast_to(col<10,pool.shape).copy()
    chosen[row[:,None],best((col>=10)&(col<100),70)]=True
    chosen[row[:,None],best(~chosen,20)]=True
    emit('free',chosen)

if __name__=='__main__':
    guard(True)
    for k,v in json.load(open('plan.json'))['files'].items():
        require(digest(k)==v,k)
    keys=bank()
    for kind in KINDS:
        group=nets(kind)
        x,pool,_,_=features('dev',kind,keys,group)
        model=fit(x,pool)
        model.save_model('cal-'+kind+'.txt')
        for k in ([kind,'seq','prior'] if kind=='joint' else [kind]):
            for s in STAGES:
                policy(s,k,*features(s,k,keys,group),model)
