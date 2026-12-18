"""Frozen boundary-policy inference, all donor rows come from earlier logs."""
import os,json
from pathlib import Path
import numpy as np
from boundary_audience import inputs,history,encode,compute
from boundary_policy import load,apply,fit,correction
from boundary_reader import estimate
root=Path(os.environ['SNAPSHOT'])/'prior'
target=inputs('last','test')
u,t,h,ids=target
assert t.min()>=1732712400
os.chdir(root)
past=[inputs('base',s) for s in ['train','test']]+[inputs(s,'test') for s in ['dev','evening','last']]
prior=[np.concatenate(x) for x in zip(*past)]
early=prior[1]<1732712400
a,b,c,d=[x[early] for x in prior]
assert b.max()<t.min()
log=history(a,b,d)
log=log[log[:,0]+60<t.min()]
assert log[:,0].max()+60<t.min()
os.chdir(Path(os.environ['WORK'])/'mid')
info=[np.concatenate(v) for v in zip((a,b,c,d),target)]
assert len(set(zip(info[0],info[1])))==len(info[1])
aud=compute(info[0],info[1],info[3],encode(info[2]),log)
np.save('last-audience.npy',aud[len(b):])
cfg=json.load(open(root/'boundary-dev.json'))
def predict():
    data=load('last')
    data['learned']=correction(data['x'],cfg['params'])
    estimate(data,fit,correction,params=cfg['reader'])
    idx=apply(data,'balanced')
    return np.take_along_axis(data['ids'],idx,1)
front=predict()
assert np.array_equal(ids,np.load('pool.npy'))
assert all(len(set(v[:100]).intersection(x))>=80 and set(v[:10])<=set(x) for v,x in zip(ids,front))
np.save('front.npy',front)
print('front',front.shape)
os.chdir(root)
old=predict()
assert np.array_equal(old,np.load('last-policy-balanced.npy')[np.load('last-boundary.npz')['rows']])
print('legacy boundary policy replayed')
