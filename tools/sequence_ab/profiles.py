"""Capture serving histories from a read-only transaction. No evaluation requests."""
import os, sqlite3, json
from pathlib import Path
from collections import defaultdict
import numpy as np
from contextlib import closing

def main():
    source = Path(os.environ["SNAPSHOT"]) / "forward"
    for p in source.iterdir():
        if p.is_symlink() and p.name != "old":
            Path(p.name).symlink_to(p.resolve(strict=True))
    histories = defaultdict(dict)
    with closing(sqlite3.connect(Path(os.environ["INDEX"]).resolve().as_uri()+"?mode=ro",uri=True)) as db:
        db.execute("BEGIN")
        users = [u for u, in db.execute("SELECT user_idx FROM profiles ORDER BY user_idx")]
        for sql in [
            'SELECT user_idx,note_idx FROM behaviors WHERE click>0 OR "like">0 OR collect>0 ORDER BY user_idx,ts DESC',
            'SELECT user_idx,note_idx FROM history ORDER BY user_idx,rank',
        ]:
            for uid,nid in db.execute(sql):
                if len(histories[uid])<20 and 0<=nid<1983938:
                    histories[uid][nid]=None
    h=np.full((len(users),20),-1,'i')
    for i,u in enumerate(users):
        seq=list(histories[u])
        h[i,:len(seq)]=seq
    assert len(users)==15482 and (h[:,0]>=0).sum()>10000
    # Anchor to the end of the historical feature bank. Never substitute held-out profiles.
    t=np.full(len(h),1732720200,'i')
    np.savez('queries.npz',user=np.asarray(users,'i'),time=t,profile=h)
    print('serving profiles',len(h),'warm',int((h[:,0]>=0).sum()))
if __name__=='__main__':main()
