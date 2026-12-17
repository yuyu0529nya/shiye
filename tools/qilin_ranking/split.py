"""Each teacher sees a strictly earlier prefix. Purge same sessions and a 60s margin."""

import json
from pathlib import Path

import duckdb
import numpy as np
from common import C

db = duckdb.connect(config={"threads": 4})
data = db.sql("""select file_row_number q,session_idx sess,user_idx u,request_idx req,
list_min(list_transform(rec_result_details_with_idx,x->x.request_timestamp)) t0,
list_max(list_transform(rec_result_details_with_idx,x->x.request_timestamp)) t1
from read_parquet('inputs/recommendation_train/*.parquet',file_row_number=true) order by q""").fetchnumpy()
z = np.load(C / "train.npz")
n = z["sizes"]
idx = n.cumsum() - n
q = z["qid"][idx]
assert np.array_equal(np.repeat(q, n), z["qid"])
u, s, r, a, b = (data[k][q] for k in ["u", "sess", "req", "t0", "t1"])
assert np.array_equal(u, np.load(C / "hist-train.npz")["user"])
assert (
    len(q) == 59073
    and b.max() == 1732699483
    and (a <= b).all()
    and len(set(zip(u, r))) == len(q)
)
cuts = np.quantile(a, [0.2, 0.4, 0.6, 0.8], method="lower")
fold = np.searchsorted(cuts, a, side="right") - 1
meta = []
d = {}
for f, left in enumerate(cuts):
    score = np.where(fold == f)[0]
    allowed = b < left - 60
    train = np.where(allowed & ~np.isin(s, s[score]))[0]
    assert (
        b[train].max() < a[score].min() - 60
        and not np.intersect1d(s[train], s[score]).size
    )
    assert not np.intersect1d(q[train], q[score]).size
    d["fit" + str(f)] = train
    info = {
        "fold": f,
        "fit": len(train),
        "scored": len(score),
        "pairs": int(n[score].sum()),
        "fit_end": float(b[train].max()),
        "start": float(a[score].min()),
        "last_start": float(a[score].max()),
        "purged": int(allowed.sum() - len(train)),
        "session_overlap": 0,
    }
    meta.append(info)
    print(info)
np.savez("splits.npz", fold=fold, **d)
Path("splits.json").write_text(json.dumps(meta, indent=2))
print("DONE")
