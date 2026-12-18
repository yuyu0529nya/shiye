"""Shared input layout across original and counterfactual routes."""
import numpy as np
from metrics import match,require

def block(s,k):
    return [np.load(s+'-'+k+'-'+field+'.npy',mmap_mode='c') for field in ('mask','stream','content')]

def query(s):
    with np.load(s+'-query.npz') as q:
        return np.column_stack((q['arr_2'],q['arr_1']))

def ids(s):
    z=np.load(s+'.npz')
    return np.column_stack((z['fixed'],z['seq']))

def labels(s,items):
    z=np.load(s+'-truth.npz')
    ret=np.empty(items.shape,dtype='i1')
    for j in range(0,len(items),256):
        sl=slice(j,j+256)
        # A one-hit target can appear on multiple lanes, but duplicate positions are masked.
        ret[sl]=match(items[sl],z['show'][sl]).astype('i1')+match(items[sl],z['y'][sl])
    return ret

def build(s):
    items=ids(s)
    mask,stream,content=block(s,'seq')
    y=labels(s,items)
    print(s,np.bincount(y[mask==1]),'blocked clicks',int(((y==2)&(mask==2)).sum()))
    np.save(s+'-targets.npy',y)
    if s=='fit':
        take=np.arange(0,len(items),37)
        x=np.concatenate([v[take] for v in (stream,content)],2).astype('f')
        x=x[mask[take]==1]
        require(np.isfinite(x).all(),'values')
        np.savez('scale.npz',mu=x.mean(0,dtype=np.float64).astype('f'),sd=x.std(0,dtype=np.float64).clip(min=.035).astype('f'))

if __name__=='__main__':
    for stage in ['fit','dev']:
        build(stage)
