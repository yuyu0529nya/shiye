"""Freeze the semantic index and serving quota. CPU only, uses no replay labels."""
import os
from pathlib import Path

import faiss
import numpy as np

root = Path("assets")
joint, snap, site = [Path(os.environ[k]) for k in ("JOINT", "SNAPSHOT", "SITE")]
n, width = 1983938, 192
faiss.omp_set_num_threads(8)
meta = np.load(snap / "base/context/meta.npz")
np.savez(root / "topics.npz", topic=meta["topic"].astype("i"), sub=meta["subtopic"].astype("i"))
text, cover = [np.load(joint / (k + ".npy"), mmap_mode="r") for k in ("text", "cover")]
v = np.lib.format.open_memmap(root / "vectors.npy", "w+", dtype="f", shape=(n, width))
for i in range(0, n, 32768):
    s = slice(i, min(n, i + 32768))
    v[s, :128] = text[s].astype("f") * np.sqrt(.76)
    v[s, 128:] = cover[s].astype("f") * np.sqrt(.24)
    faiss.normalize_L2(v[s])
v.flush()
idx = faiss.IndexIVFFlat(faiss.IndexFlatIP(width), width, 2048, faiss.METRIC_INNER_PRODUCT)
idx.cp.niter = 12
idx.cp.spherical = True
idx.train(v[np.random.default_rng(987).choice(n, 100000, replace=False)])
print("trained", flush=True)
for i in range(0, n, 65536):
    idx.add(v[i:i+65536])
assert idx.ntotal == n
idx.nprobe = 12
faiss.write_index(idx, str(root / "catalog.faiss"))
print("indexed", idx.ntotal)
d = np.load(site / "site.npz")
r = np.load(site / "release.npz")
assert np.array_equal(r["users"], d["u"])
np.savez(root / "base.npz", users=d["u"], hist=d["h"], fixed=d["fixed"], seq=d["seq"], pool=d["pool"],
         ptr=d["ptr"], seen=d["seen"], ids=r["new"], scores=r["utility"])
print("serving snapshot", len(d["u"]))
