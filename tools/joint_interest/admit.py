"""Keep 2700+300 retrieval slots and 210 ranker slots, replacing 24 in each."""
import sys
import torch
import numpy as np

from network import Joint, feats, KEEP, ADD
from history_io import base
from metrics import check, match


@torch.inference_mode()
def run(tag):
    torch.set_num_threads(5)
    model = Joint()
    model.load_state_dict(torch.load("joint.pt", map_location="cpu", weights_only=True))
    model.eval()
    d = base(tag.removesuffix("-control"))
    x = feats(tag, slice(None))
    idx, logits = [], []
    for chunk in torch.from_numpy(x).split(256):
        _, ii, scores = model(chunk)
        idx.append(ii.numpy())
        logits.append(scores.numpy())
    ix = np.vstack(idx)
    items = np.load(tag+"-items.npy")
    ids = np.take_along_axis(items, ix, axis=1)
    if tag.endswith("-control"):
        # All 24 tail slots survive, only the output order differs.
        assert np.array_equal(np.sort(ids, axis=1), np.sort(d["pool"], axis=1))
        np.savez(tag+"-admit.npz", ids=ids, ix=ix, logits=np.vstack(logits))
        return
    fresh = ids[:, KEEP:]
    orig = np.column_stack([d["fixed"],d["seq"]])
    assert not match(fresh,orig).any()
    seq = np.column_stack([d["seq"][:,:-ADD],fresh])
    assert seq.shape == d["seq"].shape and d["fixed"].shape[1] == 2700
    check(seq,300)
    check(ids,210)
    assert match(ids[:,:KEEP],d["pool"]).all()
    assert match(ids,np.column_stack([d["fixed"],seq])).all()
    np.save(tag+"-fresh.npy",seq)
    np.savez(tag+"-admit.npz", ids=ids, ix=ix, logits=np.vstack(logits))
    print("admitted", tag, ids.shape)


if __name__ == "__main__":
    run(sys.argv[1])
