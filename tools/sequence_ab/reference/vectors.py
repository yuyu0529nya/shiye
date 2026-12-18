"""Catalog-only PCA and batched candidate/history similarities."""

import os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from metrics import SIZE, STAGES, require


def guard(start=False):
    if start:
        require(os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-"), "use env.sh on_gpu")
        require(torch.cuda.device_count() == 1, "dedicated device")
        torch.cuda.set_per_process_memory_fraction(0.44)
        torch.manual_seed(6753)
        torch.set_num_threads(3)
    require(torch.cuda.mem_get_info()[0] > (32 if start else 13) * 2**30, "GPU reserve")


def gpu(a):
    return torch.as_tensor(a, device="cuda")


def project():
    root = Path(os.environ["SNAPSHOT"])
    present = np.load(root / "prev/vis/cache/present.npy")[:SIZE]
    print("covers", present.sum(), SIZE)
    for modality, path, k in [
        ("text", "rec/q.npy", 128),
        ("cover", "prev/vis/cache/image.npy", 64),
    ]:
        raw = np.load(root / path, mmap_mode="c")
        ok = present if modality == "cover" else np.ones(SIZE, bool)
        idx = np.random.default_rng(233).choice(np.flatnonzero(ok), 65536, replace=False)
        x = gpu(raw[idx]).float()
        mean = x.mean(0)
        x -= mean
        eig, mat = torch.linalg.eigh(x.T @ x)
        basis = mat[:, -k:].contiguous()
        print(modality, float(eig[-k:].sum() / eig.sum()))
        np.savez(modality + "-pca.npz", center=mean.cpu().numpy(), basis=basis.cpu().numpy())
        out = np.lib.format.open_memmap(
            modality + ".npy", "w+", dtype="float16", shape=(SIZE + 1, k)
        )
        for j in range(0, SIZE, 16384):
            guard()
            sl = slice(j, min(SIZE, j + 16384))
            data = (gpu(raw[sl]).float() - mean) @ basis
            out[sl] = (F.normalize(data) * gpu(ok[sl])[:, None]).half().cpu().numpy()
        out[-1] = 0
        out.flush()


def bank():
    return [gpu(np.load(s + ".npy", mmap_mode="c")) for s in ("text", "cover")]


def features(stage, label, ids, vec, h):
    out = np.lib.format.open_memmap(
        stage + "-" + label + "-sim.npy", "w+", dtype="float16", shape=(*ids.shape, 10)
    )
    for j in range(0, len(h), 96):
        guard()
        sl = slice(j, j + 96)
        notes, hist = gpu(ids[sl]).long(), gpu(h[sl]).long()
        both = []
        for x in vec:
            sim = torch.bmm(x[notes], x[hist].transpose(1, 2)).float()
            sim.masked_fill_(hist[:, None, :] < 0, -1)
            best = sim.topk(3, dim=2).values
            both.extend(
                [
                    sim[:, :, 0],
                    sim[:, :, :4].amax(2),
                    best[:, :, 0],
                    best.mean(2),
                    sim.clamp_min(0).mean(2),
                ]
            )
        out[sl] = torch.stack(both, 2).half().cpu().numpy()
    out.flush()
    print(stage, label, ids.shape)


if __name__ == "__main__":
    guard(True)
    project()
    vec = bank()
    for s in ("dev", *STAGES):
        z = dict(np.load(s + ".npz"))
        for key in ["fixed", "seq"]:
            features(s, key, z[key], vec, z["h"])
