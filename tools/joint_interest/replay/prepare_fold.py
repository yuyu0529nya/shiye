"""Read original query histories, never target clicks. Save separate blocks for replay."""
import os,sys
from pathlib import Path
import numpy as np
from intent_data import stage_data,blocked
from next_route import lanes
from cold_affinity import histories
from metrics import require,match
from prepare import SNAP,OLD
W=Path.cwd()
J=Path(os.environ['JOINT'])
def link(a,b):
    if not b.exists(): b.symlink_to(a)
    require(b.samefile(a),'snapshot link')
for f in ['text.npy','cover.npy','pop.npy','key-0.npy','key-1.npy','key-2.npy','scale.npz','joint-1203.pt','joint-1204.pt','joint-1205.pt','stream.so']:
    link(J/f,W/f)
for s in ['last','evening']:
    for f in ['.npz','-seq-stream.npy','-seq-mask.npy','-seq-content.npy','-query.npz','-top.npy','-fixed-sim.npy','-seq-sim.npy']:
        p=s+f
        link((J if (J/p).exists() else OLD)/p,W/p)
os.chdir(SNAP)
for s in ['public']:
    if s=='dec':
        u,t,h,fixed,seq,pool=stage_data('last')
        ix=t>=1735315200
        u,t,h,fixed,seq,pool=[v[ix] for v in (u,t,h,fixed,seq,pool)]
        require(len(u)==4 and len(np.unique(u))==1,'dec')
        np.save(W/'dec-top.npy',np.load('prior/last-policy-balanced.npy')[-4:])
    else:
        root=W/'pub'
        z=np.load(root/'queries.npz')
        warm=np.where(z['profile'][:,0]>=0)[0]
        u,t,h=[z[k][warm] for k in ('user','time','profile')]
        fixed=np.column_stack(lanes(root,warm))
        seq=np.load(root/'bridge.npy')[warm,500:]
        pool=np.empty((len(t),0),'i')
        cold=np.where(z['profile'][:,0]<0)[0]
        np.savez(W/'public-cold.npz',u=z['user'][cold],t=z['time'][cold],top=np.load(root/'hot.npz')['ids'][cold,:100])
    before=blocked(u,t)
    require((np.diff(t)>=0).all() and fixed.shape==(len(t),2700) and seq.shape==(len(t),300),'budget')
    require(all(len(set(r))==300 and set(r).isdisjoint(a) and set(r).isdisjoint(b) and set(r).isdisjoint(c) for a,b,c,r in zip(fixed,h,before,seq)),'route')
    np.savez(W/(s+'.npz'),u=u,t=t,h=h,fixed=fixed,seq=seq,pool=pool,ptr=np.cumsum([0]+list(map(len,before))),seen=np.concatenate(before).astype('i'))
    past=[h]
    for scene in ('recommendation','search'):
        src=np.load('base/context/'+scene+'.npz')
        for clicked,width in [(True,32),(False,64)]:
            sel=src['click']==int(clicked)
            past.append(histories(u,t,[src[k][sel] for k in ('completed','uid','note')],width))
    np.save(W/(s+'-past.npy'),np.column_stack(past))
    print(s,len(t),len(set(u)))
