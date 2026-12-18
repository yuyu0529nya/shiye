"""Only read finished events and current histories. Never open click targets here."""
import sys
import time
import multiprocessing as mp
from collections import defaultdict
import faiss
import numpy as np

from history_io import stream, base, W

N=1983938
K=144
CAP=24
KEEP=210-CAP


def build_window(t):
    global snapshot, hot_ids, hot_vec, popular, heat
    snapshot=t//120*120
    a,b=times.searchsorted([snapshot-3600,snapshot])
    r=events[a:b]
    r=r[r[:,5]==0]
    ids,inv=np.unique(r[:,2],return_inverse=True)
    age=snapshot-r[:,0]
    views=np.bincount(inv)
    clicks=np.bincount(inv,weights=r[:,3])
    fresh=np.bincount(inv,weights=np.exp(-age/420))
    burst=np.bincount(inv,weights=np.exp(-age/420)*r[:,3])
    latest=np.full(len(ids),3601)
    np.minimum.at(latest,inv,age)
    # Use a short rolling bank with a sparse semantic backstop.
    hot_ids=ids[(latest<1000)|(views>=3)]
    hot_vec=vec[hot_ids]
    heat=.105*np.log1p(fresh)+.14*np.log1p(burst)+.048*np.log1p(views)
    heat=heat[np.searchsorted(ids,hot_ids)].astype("f")
    popular=(ids,np.column_stack((views,clicks,fresh,burst,latest,clicks/(views+3))).astype("f"))


def current(i):
    u,t,h=d["u"][i],int(d["t"][i]),d["h"][i]
    if t//120*120!=snapshot:
        build_window(t)
    log=by_user.get(u)
    clicks={}
    if log is not None:
        lo,hi=np.searchsorted(log[:,0],[t-1800,t])
        for end,_,item,y,like,search in log[lo:hi][::-1]:
            if y:
                clicks[item]=max(clicks.get(item,0.), (1+.25*search)*(1+like)*np.exp((end-t)/900))
    short=list(clicks)[:12]
    past=[v for v in h if v>=0 and v not in clicks]
    anchors=short+past
    assert anchors
    vectors=vec[anchors]
    wt=np.array([clicks[v] for v in short]+[.46*.82**k for k in range(len(past))],"f")
    wt/=wt.sum()
    center=wt@vectors
    query=.72*center/max(np.linalg.norm(center),1e-7)+.28*vectors[0]
    old=np.r_[d["fixed"][i],d["seq"][i]]
    prior=set(old.tolist())
    start,end=d["ptr"][i:i+2]
    banned=prior|set(anchors)|set(clicks)|set(d["seen"][start:end].tolist())
    if control:
        ids=d["pool"][i]
        return describe(ids, np.zeros(len(ids)), np.zeros(len(ids)), anchors, vectors,
                        query, wt, short, past, clicks, u, t)
    sim=hot_vec@query
    score=sim+heat
    def best(x,width):
        count=min(len(x),width)
        sel=np.argpartition(-x,count-1)[:count]
        return sel[np.lexsort((hot_ids[sel],-x[sel]))]
    picks=[]
    for seq,quota in ((best(score,416),80),(best(sim,256),104),(best(heat,512),112)):
        for k in seq:
            v=hot_ids[k]
            if v in banned:
                continue
            picks.append(v)
            banned.add(v)
            if len(picks)>=quota:
                break
    used=len(picks)
    omit=faiss.IDSelectorBatch(np.array(sorted(banned),dtype="i8"))
    allow=faiss.IDSelectorNot(omit)
    extra=index.search(query[None],K-used,params=faiss.SearchParametersIVF(nprobe=12,sel=allow))[1][0]
    assert extra.min()>=0
    added=np.r_[np.asarray(picks,"i"),extra].astype("i")
    assert len(set(added))==K and not prior.intersection(added)
    allowed=set(old[:-CAP].tolist())
    if "ids" in d:
        keep=[v for v in dict.fromkeys([*d["ids"][i].tolist(),*d["pool"][i].tolist()]) if v in allowed][:KEEP]
    elif "pool" in d:
        keep=[v for v in d["pool"][i].tolist() if v in allowed][:KEEP]
    else:
        # Auxiliary period has no original shortlist. Use high-ranked incumbents from each route.
        keep=list(dict.fromkeys([v for start in (0,200,1200,2200,2700) for v in old[start:start+55].tolist()]))[:KEEP]
    ids=np.r_[keep,added].astype("i")
    assert len(ids)==len(set(ids))==K+KEEP
    src=np.r_[np.full(KEEP,0),np.full(used,1),np.full(K-used,2)]
    return describe(ids, src, np.r_[np.zeros(KEEP),np.arange(K)], anchors, vectors,
                    query, wt, short, past, clicks, u, t)


def describe(ids, src, position, anchors, vectors, query, wt, short, past, clicks, u, t):
    a=vec[ids]
    cross=a@vectors.T
    tx=a[:,:128]@vectors[:,:128].T
    im=a[:,128:]@vectors[:,128:].T
    main=topic[ids,None]==topic[anchors]
    child=sub[ids,None]==sub[anchors]
    features=[a@query,main@wt,child@wt,main[:,0],child[:,0],main.mean(1),child.mean(1)]
    for b in (cross,tx,im):
        features.extend((b[:,0],b@wt,b.max(1),b.mean(1),b[:,:max(1,len(short))].max(1)))
    features.extend([np.full(len(ids),len(short)),np.full(len(ids),len(past)),np.linalg.norm(a[:,128:],axis=1)])
    hot,stats=popular
    ix=np.searchsorted(hot,ids).clip(max=len(hot)-1)
    pop=stats[ix]
    pop[hot[ix]!=ids]=0
    features.extend(pop.T)
    # Short-term co-reading signals. For each match, use previous readers only.
    matches=defaultdict(float)
    for j,v in enumerate(anchors[:8]):
        readers=by_item.get(v)
        if readers is None:continue
        lo,hi=readers[:,0].searchsorted([t-10800,t])
        for ts,other,_ in readers[max(lo,hi-20):hi]:
            if other!=u:
                matches[other]+=1/(j+1)
    social=np.zeros((len(ids),3),"f")
    if matches:
        pos={v:k for k,v in enumerate(ids.tolist())}
        for other,weight in sorted(matches.items(),key=lambda pair:-pair[1])[:24]:
            stream0=by_user[other]
            lo,hi=stream0[:,0].searchsorted([t-3600,t])
            for _,_,item,clicked,_,_ in stream0[max(lo,hi-90):hi]:
                k=pos.get(item)
                if k is not None:
                    social[k,0]+=weight
                    social[k,1]+=weight*clicked
                    social[k,2]+=1
    features.extend(social.T)
    features.extend([meta[v][ids] for v in ["photos","chars","duration","note_type","title"]])
    features.extend([src, position])
    return ids,np.column_stack(features).astype("f"),np.isin(ids,list(clicks)),len(short)


def split_by(array,key):
    a=array[np.argsort(array[:,key],kind="stable")]
    return {z[0,key]:z for z in np.split(a,np.flatnonzero(np.diff(a[:,key]))+1)}


def main(tag):
    global snapshot,events,times,by_user,by_item,vec,index,topic,sub,d,meta
    faiss.omp_set_num_threads(1)
    global control
    control=tag.endswith("-control")
    snapshot=-1
    d=base(tag.removesuffix("-control"))
    events=stream(tag.startswith("public"))
    times=events[:,0]
    by_user=split_by(events,1)
    by_item=split_by(events[events[:,3]>0][:,[0,1,2]],2)
    vec=np.load("assets/vectors.npy",mmap_mode="r")
    index=faiss.read_index("assets/catalog.faiss")
    from history_io import S
    meta=dict(np.load(S/"base/context/meta.npz"))
    topic,sub=meta["topic"],meta["subtopic"]
    total=len(d["t"])
    print(tag,total,events.shape,flush=True)
    start=time.monotonic()
    names=["items","features","consumed","nrecent"]
    with mp.get_context("fork").Pool(8) as workers:
        for i,row in enumerate(workers.imap(current,range(total),chunksize=128)):
            if i==0:
                stores=[np.lib.format.open_memmap(f"{tag}-{k}.npy","w+",dtype=np.asarray(v).dtype,
                        shape=(total,*np.shape(v))) for k,v in zip(names,row)]
            for dst,v in zip(stores,row):
                dst[i]=v
            if i%2048==0:print(i,round(time.monotonic()-start,1),flush=True)
    for z in stores:z.flush()
    print("complete",total,round(time.monotonic()-start,1))


if __name__=="__main__":
    main(sys.argv[1])
