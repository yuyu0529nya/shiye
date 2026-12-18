"""Independent set-based check against raw Parquet, including the fallback."""
import math,os,json,sys,duckdb
import numpy as np
from pathlib import Path
from collections import Counter
from policy import take,require,TOPIC,SUB,J
from metrics import paired
def verify(stage,rule):
    name=stage+'-'+rule
    spec=json.load(open(name+'.json'))
    d=take([stage],rule)
    with duckdb.connect(config={'threads':4}) as db:
        path=os.environ['PUBLIC'] if stage=='public' else os.environ['SNAPSHOT']+'/logs/recommendation_train'
        data=db.execute("""with a as (select user_idx,request_idx,unnest(rec_result_details_with_idx) v
                    from read_parquet(?)) select user_idx,min(v.request_timestamp),list(distinct v.note_idx)
                    filter(where v.click>0) from a group by user_idx,request_idx having min(v.request_timestamp)>=?""",
                    [path+'/*.parquet',1732716000 if stage=='public' else 1735315200]).fetchall()
    y={(u,t):set(items) for u,t,items in data}
    require(len(y)==len(data)==len(d['u']) and sum(map(len,y.values()))==spec['clicks'],'request audit')
    z=dict(np.load(stage+'.npz'))
    warm=np.where(d['warm'])[0]
    check=np.load('mid/front.npy') if name=='public-exact' else np.load('dec-top.npy') if stage=='dec' else d['new'][warm]
    for i,k in enumerate(warm):
        a,b,c,p=[set(v.tolist()) for v in (z['fixed'][i],z['seq'][i],z['pool'][i],d['new'][k])]
        require(len(z['fixed'][i])==2700 and len(b)==300 and not a&b and len(c)==210 and len(p)==100,'slots')
        require(p==set(check[i].tolist()) and p<=c<=a|b,'membership')
        require(set(z['pool'][i,:10])<=p and len(set(z['pool'][i,:100])&p)>=80,'preserved')
    preds=np.load('slates-'+name+'.npz')
    rows={}
    orders=[]
    for arm in ('new','old','mild','balanced'):
        top=preds[arm]
        assert np.array_equal(np.sort(top),np.sort(d['new']))
        val=[]
        unique=set()
        user_unique=set()
        weights=[1/math.log2(j+2) for j in range(10)]
        for uid,t,front in zip(d['u'],d['t'],top):
            labels=y[uid,t]
            first=front[:10].tolist()
            hit=set(first)&labels
            unique.update(first)
            user_unique.update((int(uid),p) for p in first)
            dcg=sum(a for a,b in zip(weights,first) if b in labels)/sum(weights[:len(labels)])
            val.append([len(hit)/len(labels),int(bool(hit)),dcg,len(hit),len(labels&set(front))/len(labels),len(set(TOPIC[first])),len(set(SUB[first]))])
        x=np.array(val)
        m=spec['arms'][arm]
        fields=['recall10','hit10','ndcg10','hits10','recall100','topics','subtopics']
        require(all(abs(m[f]-(x[:,j].sum() if f=='hits10' else x[:,j].mean()))<1e-10 for j,f in enumerate(fields)),'score')
        require(len(unique)==m['distinct'] and abs(m['repeat']+len(user_unique)/top[:,:10].size-1)<1e-10,'coverage')
        rows[arm]=x
    comparisons={}
    if stage=='public':
        for a,b in [('mild','old'),('balanced','old'),('mild','new'),('balanced','new')]:
            comparisons[a+' vs '+b]=paired(d['u'],rows[a],rows[b],fields=fields)
    return dict(passed=True,requests=len(y),clicks=spec['clicks'],paired=comparisons)
if __name__=='__main__':
    tests={k:verify(*k.split('-')) for k in sys.argv[1:]}
    Path('verification.json').write_text(json.dumps(tests,indent=2))
    print('Independent check passed',list(tests))
