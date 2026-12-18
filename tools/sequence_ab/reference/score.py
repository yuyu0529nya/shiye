"""Recompute both frozen scorers. No target label access."""
import sys,os,hashlib
from pathlib import Path
import numpy as np
import lightgbm as lgb
import calibrate
from prepare import OLD
from serve import guard,bank,nets
from metrics import match,require,check
import importlib.util
spec=importlib.util.spec_from_file_location('baseline',OLD/'rank.py')
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
J=Path(os.environ['JOINT'])
W=Path.cwd()

def pick210(pool,score):
    # Select exactly 80 from core and 20 from the remaining 110.
    order=lambda a,b,n:np.argsort(-score[:,a:b],axis=1,kind='stable')[:,:n]+a
    return np.column_stack([pool[:,:10],np.take_along_axis(pool,order(10,100,70),1),
                            np.take_along_axis(pool,order(100,210,20),1)])

def rank100(pool,front,score):
    member=match(pool,front)
    require((member.sum(1)==100).all(),'alignment')
    order=np.argsort(-np.where(member,score,-np.inf),axis=1,kind='stable')[:,:100]
    return np.take_along_axis(pool,order,1),np.take_along_axis(score,order,1)

def main(stages):
    guard(True)
    group=nets('joint')
    keys=bank()
    calibrate.OLD=W
    new=lgb.Booster(model_file=str(J/'cal-joint.txt'))
    old=lgb.Booster(model_file=str(OLD/'final.txt'))
    for s in stages:
        if s=='public':
            z=dict(np.load(s+'.npz'))
            z['pool']=np.load('mid/pool.npy').astype('i')
            np.savez('public-tmp.npz',**z)
            os.replace('public-tmp.npz','public.npz')
        d=base.load(s,'seq')
        pool=d['pool']
        check(pool,210)
        raw=[]
        for sl in base.chunks(len(pool)):
            ids,x=base.values(s,d,'seq',sl,pool)
            raw.append(base.predict(old,x))
        legacy=np.vstack(raw)
        conservative=pick210(pool,legacy)
        if s=='public':
            np.save('public-top.npy',conservative)
        x,pool,route,front=calibrate.features(s,'seq',keys,group)
        score=.75*base.predict(new,x)+.25*x[:,:,0]
        require(np.isfinite(score).all(),'score')
        for rule,f in [('exact',front),('common',conservative),('fixed',np.column_stack([pool[:,:80],pool[:,105:125]]))]:
            if rule=='exact' and s=='public':continue
            index=base.coords(f,pool)
            require((index>=0).all(),'legacy alignment')
            original=np.take_along_axis(legacy,index,1)
            old100=np.take_along_axis(f,np.argsort(-original,axis=1,kind='stable'),1)
            new100,values=rank100(pool,f,score)
            if rule=='exact' and s in ('evening','last'):
                for m,top in [('rerank',old100),('sort-seq',new100)]:
                    ref=np.load(J/(s+'-'+m+'.npz'))['top']
                    print(s,m,'mismatches',np.sum(top!=ref))
                    require(np.array_equal(top,ref),'archive')
            np.savez(s+'-'+rule+'.npz',u=d['u'],t=d['t'],old=old100,new=new100,score=values)
        print(s,len(pool),'ok')
if __name__=='__main__':main(sys.argv[1:])
