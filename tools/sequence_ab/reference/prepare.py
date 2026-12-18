"""Freeze time-respecting inputs. The scoring labels for the evening stay in the archive."""
import os
from pathlib import Path
import numpy as np
from history import fetch,END,START
from cold_keys import posts
from cold_affinity import histories
from next_route import lanes
from metrics import require,match
from intent_data import blocked

OLD=Path(os.environ['OLD'])
PREV=Path(os.environ['PREV'])
SNAP=Path(os.environ['SNAPSHOT'])
CUT=END-3600
def pad(rows):
    out=np.full((len(rows),max(map(len,rows))),-1,'i')
    for i,v in enumerate(rows):
        out[i,:len(v)]=sorted(set(v))
    return out

def main():
    root=Path.cwd()
    os.chdir(SNAP)
    folder,rows,u,t,h=posts('fit')
    truth={(a,b):(e,shown,y) for a,b,e,_,shown,y in fetch(END,START)}
    stages={}
    for s in ['fit','dev','evening','last']:
        if s=='fit':
            take=np.array([truth.get(k,(END,))[0]+60<CUT for k in zip(u,t)])
            uu,tt,hh=u[take],t[take],h[take]
            fixed=np.column_stack(lanes(folder,rows[take]))
            route=np.load('prior/fit-joint-route.npy',mmap_mode='r')[take]
            before=blocked(uu,tt)
            z=dict(u=uu,t=tt,h=hh,fixed=fixed,seq=route,ptr=np.cumsum([0]+list(map(len,before))),seen=np.concatenate(before))
            require(tt.min()>=START and tt.max()<CUT,'fit split')
        else:
            z=dict(np.load(OLD/(s+'.npz')))
        if s in ['fit','dev']:
            events=[truth[k] for k in zip(z['u'],z['t'])]
            require(max(x[0] for x in events)+60<(CUT if s=='fit' else END),'completion')
            shown,clicked=[pad([x[k] for x in events]) for k in [1,2]]
            np.savez(root/(s+'-truth.npz'),y=clicked,show=shown)
        hist=[]
        for scene in ('recommendation','search'):
            src=np.load('base/context/'+scene+'.npz')
            for clicked,width in [(True,32),(False,64)]:
                sel=src['click']==int(clicked)
                hist.append(histories(z['u'],z['t'],[src[k][sel] for k in ('completed','uid','note')],width))
        arr=np.column_stack([z['h'],*hist])
        np.save(root/(s+'-past.npy'),arr)
        if s=='fit':
            np.savez(root/'fit.npz',**z)
        require(z['fixed'].shape[1]==2700 and z['seq'].shape[1]==300,'slots')
        print(s,len(z['t']),z['t'].min(),z['t'].max(),z['fixed'].min())
    os.chdir(root)
    for name in ['dev','evening','last']:
        (root/(name+'.npz')).symlink_to(OLD/(name+'.npz'))
    for name in ['text.npy','cover.npy','pop.npy']:
        (root/name).symlink_to(OLD/name)
    for name in ['evening','last']:
        for suffix in ['-prior.npy','-query.npz']:
            (root/(name+suffix)).symlink_to(PREV/(name+suffix))
    for name in ['key-0.npy','key-1.npy','key-2.npy','opportunity.npy']:
        (root/name).symlink_to(PREV/name)
    for name in ['evening','last']:
        target=root/(name+'-fallback.npz')
        target.symlink_to(OLD/target.name)
        target=root/(name+'-labels.npy')
        target.symlink_to(OLD/target.name)

if __name__=='__main__':
    main()
