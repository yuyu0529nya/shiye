"""Chronological, label-free reranking. Tune only on the previously used 19-22 replay."""
import os,ctypes,json,hashlib
from pathlib import Path
import numpy as np
from metrics import SIZE,match,require,check,score
J=Path(os.environ['JOINT'])
meta=np.load(Path(os.environ['SNAPSHOT'])/'base/context/meta.npz')
TOPIC,SUB=[meta[k].astype('i') for k in ('topic','subtopic')]
require(TOPIC.min()>=1 and TOPIC.max()<=43 and SUB.min()>=1 and SUB.max()<=311,'taxonomy')
def digest(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def take(stages,rule):
    packs=[]
    for s in stages:
        z=dict(np.load(s+'-'+rule+'.npz'))
        z['warm']=np.ones(len(z['u']),bool)
        packs.append(z)
        if s!='dec':
            cold=np.load('public-cold.npz' if s=='public' else J/(s+'-fallback.npz'))
            packs.append(dict(u=cold['u'],t=cold['t'],old=cold['top'],new=cold['top'],
                      score=np.zeros_like(cold['top'],dtype=float),warm=np.zeros(len(cold['u']),bool)))
    joined={k:np.concatenate([d[k] for d in packs]) for k in packs[0]}
    idx=np.lexsort((joined['u'],joined['t']))
    d={k:a[idx] for k,a in joined.items()}
    for k in ('new','old'):check(d[k],100)
    require(np.array_equal(np.sort(d['new']),np.sort(d['old'])),'equal slates')
    return d
def diversify(d,params):
    u,t,ids,sc=[np.ascontiguousarray(d[k],dtype='i' if k!='score' else 'f') for k in ('u','t','new','score')]
    n=len(u)
    ids=ids.copy()
    ids[~d['warm']]=-1
    out=np.empty((n,10),'i')
    fn=ctypes.CDLL('./diverse.so').replay
    fn.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*6+[ctypes.c_float]*3+[ctypes.c_int,ctypes.c_void_p]
    fn.restype=None
    fn(n,SIZE,*[a.ctypes.data for a in (u,t,ids,sc,TOPIC,SUB)],*params,out.ctypes.data)
    out[~d['warm']]=d['new'][~d['warm'],:10]
    check(out,10)
    require((np.diff(t)>=0).all() and (out[:,:,None]==d['new'][:,None,:]).any(2).all(),'scope')
    return out
def full(top,front):
    keep=~(front[:,:,None]==top[:,None,:]).any(2)
    return np.column_stack([top,front[keep].reshape(-1,90)])
def variety(top,u):
    def uniq(x):return float(1+np.count_nonzero(np.diff(np.sort(x)),axis=1).mean())
    unique,count=np.unique(top,return_counts=True)
    return dict(distinct=len(unique),topics=uniq(TOPIC[top]),subtopics=uniq(SUB[top]),
                repeat=1-len(np.unique(u[:,None].astype('i8')*SIZE+top))/top.size,
                share100=int(np.sort(count)[-100:].sum())/top.size)
def development(d):
    by={}
    for s in ('evening','last'):
        for z,y in [(np.load(s+'.npz'),np.load(J/(s+'-labels.npy'))),
                    (np.load(J/(s+'-fallback.npz')),np.load(J/(s+'-fallback.npz'))['y'])]:
            by.update({key:item for key,item in zip(zip(z['u'],z['t']),y)})
    y=np.full((len(by),64),-1,'i')
    for i,k in enumerate(zip(d['u'],d['t'])):
        row=by[k]
        y[i,:len(row)]=row
    return y
def quality(top,y):
    x=(top[:,:,None]==y[:,None,:]).any(2)
    den=(y>=0).sum(1)
    w=1/np.log2(np.arange(2,12))
    return dict(ndcg=float(((x@w)/w.cumsum()[np.minimum(den,10)-1]).mean()),requests=int(x.any(1).sum()),clicks=int(x.sum()))
def seal():
    d=take(['evening','last'],'exact')
    y=development(d)
    def test(top):
        return dict(**quality(top,y),**variety(top,d['u']))
    ref=test(d['new'][:,:10])
    old=test(d['old'][:,:10])
    require(ref['requests']==1176 and old['requests']==724,'archive')
    grid=[]
    for a in (0.,.10,.20,.32,.48):
        for b in (0.,.08,.16,.28):
            for c in (0.,.65):
                p=[a,b,c,2]
                m=test(diversify(d,p))
                utility=(min(m['distinct']/old['distinct'],1.05)+.55*m['topics']/ref['topics']+
                         .25*m['subtopics']/ref['subtopics']-.75*m['repeat'])
                eligible=all(m[k]>=.98*ref[k] for k in ('ndcg','requests','clicks'))
                grid.append(dict(params=p,eligible=eligible,utility=utility,**m))
    choice=max((r for r in grid if r['eligible']),key=lambda r:r['utility'])
    files=['score.py','policy.py','diverse.cpp','collect.py','pool.sh','snapshot.py','prepare_fold.py','bank.py',
           'key-0.npy','key-1.npy','key-2.npy','joint-1203.pt','joint-1204.pt','joint-1205.pt','scale.npz',
           J/'cal-joint.txt',J/'learn.py',J/'calibrate.py',Path(os.environ['OLD'])/'final.txt']
    sealed=dict(source='19:00-22:00 previous replay',reference=ref,old=old,choice=choice,grid=grid,
                sha={str(f):digest(f) for f in files})
    with open('frozen.json','x') as out:json.dump(sealed,out,indent=2)
    print(old,ref,choice)
if __name__=='__main__':seal()
