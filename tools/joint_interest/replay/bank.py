import os
from pathlib import Path
import numpy as np
import torch
from intent_route import old_index
from prepare import SNAP
from vectors import guard,bank,features
from embed import table,features as content
from metrics import require
@torch.inference_mode()
def run():
    guard(True)
    root=Path.cwd()
    for s in ['public']:
        z=dict(np.load(s+'.npz'))
        os.chdir(SNAP)
        k,q=old_index(z['u'],z['t'],z['h'])
        os.chdir(root)
        for j,v in enumerate(k):
            require(np.array_equal(v.cpu().numpy(),np.load('key-%d.npy'%j,mmap_mode='r')),'index')
        np.savez(s+'-query.npz',*[v.cpu().numpy() for v in q])
        del k,q,v
        torch.cuda.empty_cache()
        content(s,'seq',table())
        vec=bank()
        for key in ('fixed','seq'):
            features(s,key,z[key],vec,z['h'])
        del vec
        torch.cuda.empty_cache()
if __name__=='__main__':run()
