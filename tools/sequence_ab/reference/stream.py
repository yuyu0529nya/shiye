"""Chronological CPU features, masking duplicates and past recommendations."""
import ctypes
import os,sys
import numpy as np
from pathlib import Path
from metrics import SIZE,require
from prior import group

def build(s,mode):
    log=np.load(Path(os.environ['SNAPSHOT'])/'prior/mid/mid-events.npy',mmap_mode='r')
    require(log.dtype==np.int32 and log.shape[1]==8 and np.array_equal(group(log[:,1]),log[:,6]),'fold')
    require(np.all(np.diff(log[:,0])>=0) and log[:,2].min()>=0 and log[:,2].max()<SIZE and log[:,7].min()>=0 and log[:,7].max()<3,'event')
    z=dict(np.load(s+'.npz'))
    ids=np.column_stack((z['fixed'],z['seq'])) if mode=='seq' else np.load(s+'-'+mode+'.npy')
    n,w=ids.shape
    require(ids.min()>=0 and ids.max()<SIZE and (np.diff(z['t'])>=0).all(),'snapshot')
    require(z['seen'].min()>=0 and z['seen'].max()<SIZE and z['h'].max()<SIZE and z['h'].shape==(n,20),'ids')
    require(z['ptr'][0]==0 and z['ptr'][-1]==len(z['seen']) and np.all(np.diff(z['ptr'])>=0),'offsets')
    args=[np.ascontiguousarray(a,dtype='i') for a in [log,z['u'],z['t'],z['ptr'],z['seen'],z['h'],ids]]
    x=np.empty((n,w,28),dtype='f')
    mask=np.empty((n,w),'i1')
    fn=ctypes.CDLL('./stream.so').build
    fn.argtypes=[ctypes.c_int]*4+[ctypes.c_void_p]*9+[ctypes.c_int]
    require(fn(SIZE,n,len(log),w,*[a.ctypes.data for a in [*args,x,mask]],5)==0,'index')
    np.save(s+'-'+mode+'-mask.npy',mask)
    out=np.lib.format.open_memmap(s+'-'+mode+'-stream.npy','w+',dtype='f2',shape=x.shape)
    for i in range(0,n,256):
        out[i:i+256]=x[i:i+256]
    out.flush()
    print(s,mode,n,w,(mask==1).mean())

if __name__=='__main__':
    for pair in sys.argv[1:]:
        build(*pair.split(':'))
