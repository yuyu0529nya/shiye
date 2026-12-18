"""Build the frozen model's inputs for serving profiles, never test-log requests."""
import os
from pathlib import Path

import numpy as np
import torch

from cold_affinity import histories
from embed import table, features as content
from intent_data import blocked
from intent_route import old_index
from metrics import require
from next_route import lanes
from prepare import SNAP
from chronological import build
from vectors import guard, bank, features


@torch.inference_mode()
def main():
    root = Path.cwd()
    joint = Path(os.environ["JOINT"])
    for f in ("text.npy", "cover.npy", "pop.npy", "key-0.npy", "key-1.npy", "key-2.npy",
              "scale.npz", "joint-1203.pt", "joint-1204.pt", "joint-1205.pt", "stream.so"):
        if not Path(f).exists():
            Path(f).symlink_to(joint / f)
        require(Path(f).samefile(joint / f), "wrong model path")
    source = root / "pub"
    z = np.load(source / "queries.npz")
    warm = np.flatnonzero(z["profile"][:, 0] >= 0)
    u, t, h = [z[k][warm] for k in ("user", "time", "profile")]
    fixed = np.column_stack(lanes(source, warm))
    seq = np.load(source / "bridge.npy")[warm, 500:]
    os.chdir(SNAP)
    before = blocked(u, t)
    require(fixed.shape == (len(t), 2700) and seq.shape == (len(t), 300), "budget")
    for a, b, c, r in zip(fixed, h, before, seq, strict=True):
        ids = set(r)
        require(len(ids) == 300 and ids.isdisjoint(a) and ids.isdisjoint(b) and ids.isdisjoint(c), "sequence")
    np.savez(root / "site.npz", u=u, t=t, h=h, fixed=fixed, seq=seq,
             ptr=np.cumsum([0] + list(map(len, before))), seen=np.concatenate(before).astype("i"))
    past = [h]
    for scene in ("recommendation", "search"):
        src = np.load("base/context/" + scene + ".npz")
        for clicked, width in [(True, 32), (False, 64)]:
            sel = src["click"] == int(clicked)
            past.append(histories(u, t, [src[k][sel] for k in ("completed", "uid", "note")], width))
    np.save(root / "site-past.npy", np.column_stack(past))
    os.chdir(root)
    build("site", "seq")
    guard(True)
    os.chdir(SNAP)
    keys, q = old_index(u, t, h)
    os.chdir(root)
    for j, v in enumerate(keys):
        require(np.array_equal(v.cpu().numpy(), np.load(f"key-{j}.npy", mmap_mode="r")), "index")
    np.savez("site-query.npz", *[v.cpu().numpy() for v in q])
    del keys, q, v
    torch.cuda.empty_cache()
    content("site", "seq", table())
    vec = bank()
    for label, notes in (("fixed", fixed), ("seq", seq)):
        features("site", label, notes, vec, h)


if __name__ == "__main__":
    main()
