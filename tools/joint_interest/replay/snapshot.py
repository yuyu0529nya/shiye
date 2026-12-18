import duckdb,os,hashlib,json
from pathlib import Path
import numpy as np
old=Path(os.environ['SNAPSHOT'])/'forward'
for p in old.iterdir():
    if p.is_symlink() and p.name not in ('old',):
        Path(p.name).symlink_to(p.resolve(strict=True))
with duckdb.connect(config={'threads':4}) as db:
    for table,path in [('pub',os.environ['PUBLIC']),('hist','logs/recommendation_train')]:
        db.execute(f"""create table {table} as select user_idx u,request_idx r,session_idx sid,
        list_min(list_transform(rec_result_details_with_idx,e->e.request_timestamp)) t,
        recent_clicked_note_idxs h from read_parquet('{path}/*.parquet')""")
    data=db.sql("select u,r,t,h from pub where t>=1732712400 and t<1732716000 order by t,u,r").fetchall()
    audit={}
    for table in ('pub','hist'):
        audit[table]=db.sql(f"select strftime(to_timestamp(t)+interval '8 hours','%Y-%m-%d'),count(*),count(distinct u) from {table} group by 1 order by 1").fetchall()
    for k in ['r','sid','(u,t)']:
        audit[k]=db.sql(f"select count(*) from pub where t>=1732712400 and t<1732716000 and {k} in (select {k} from hist)").fetchone()[0]
    assert audit['r']==audit['(u,t)']==0
u,r,t=[np.array(a,'i') for a in list(zip(*data))[:3]]
h=np.full((len(t),20),-1,'i')
for i,(_,_,_,v) in enumerate(data):h[i,:len(v)]=v
assert len(data)==4775 and len(set(zip(u,t)))==4775 and np.sum(h[:,0]>=0)>4600
audit.update(n=len(data),users=len(set(u)),warm=int(sum(h[:,0]>=0)),start=int(t.min()),end=int(t.max()))
np.savez('queries.npz',user=u,time=t,profile=h,request=r)
Path('inventory.json').write_text(json.dumps(audit,indent=2))
print(audit)
