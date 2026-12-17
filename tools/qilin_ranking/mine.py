"""Mine only within impressions. Candidate ordinals are local indices for training, never inputs."""

import json
from pathlib import Path

import numpy as np
import torch
from common import C
from neural import batches, gpu
from ranker import PAD, Requests, bank


def mine():
    assert torch.cuda.device_count() == 1 and torch.cuda.mem_get_info()[0] > 26 * 2**30
    torch.cuda.set_per_process_memory_fraction(0.45)
    present = gpu(np.load(C / "present.npy"))
    text, pic = bank(C / "q.npy"), bank(C / "image.npy", present)
    d = Requests(C / "train.npz", PAD, "cuda")
    fold = np.load("splits.npz")["fold"]
    valid = np.repeat(fold >= 0, d.lengths)
    nets = [np.load(f"net-{s}.npy") for s in [8101, 8102, 8103]]
    raw = [np.mean(nets, 0), np.load("ctr.npy"), np.load("rank.npy")]
    assert all(np.array_equal(np.isfinite(v), valid) for v in nets + raw)
    pred = gpu(np.column_stack(raw)).nan_to_num()
    aux = np.load("inputs/aux.npz")["aux"]
    assert len(aux) == len(valid)
    skip_ok = gpu(~aux.astype(bool).any(1))
    target = torch.zeros((len(valid), 3), device="cuda")
    pairs = {
        k: torch.full((len(valid), 2), -1, device="cuda", dtype=torch.int16)
        for k in ["random", "similar", "high", "mixed"]
    }
    metrics = {k: [] for k in pairs}
    counts = {}
    rng = torch.Generator(device="cuda").manual_seed(42012)
    for h, c, m, y, ix in batches(d, np.flatnonzero(fold >= 0)):
        a = pred[ix]

        def norm(x, m=m):
            v = x - (x * m[:, :, None]).sum(1, keepdim=True) / m.sum(1)[:, None, None]
            return v / (
                (v.square() * m[:, :, None]).sum(1, keepdim=True)
                / m.sum(1)[:, None, None]
            ).sqrt().clamp_min(0.1)

        z = norm(a).clamp(-3, 3)
        ensemble = 0.64 * z[:, :, 0] + 0.22 * z[:, :, 1] + 0.14 * z[:, :, 2]
        conf = (z.std(2) * -0.55).exp()
        target[ix[m]] = torch.stack([ensemble, conf, z[:, :, 0]], 2)[m]

        def sim(v, c=c):
            x = v[c].float()
            return x @ x.transpose(1, 2)

        cosine = 0.70 * sim(text) + 0.30 * sim(pic)
        pos = (y > 0) & m
        neg = (y == 0) & m & skip_ok[ix]
        allowed = pos[:, :, None] & neg[:, None, :]
        weights = {
            "random": torch.rand(cosine.shape, device="cuda", generator=rng),
            "similar": cosine,
            "high": ensemble[:, None, :].expand_as(cosine),
            "mixed": cosine * 4
            + 0.70 * ensemble[:, None, :]
            - 0.15 * z.std(2)[:, None, :],
        }
        for mode, w in weights.items():
            v, j = w.masked_fill(~allowed, -1e4).topk(2, dim=2)
            live = v > -1e3
            picked = j.masked_fill(~live, -1)
            pairs[mode][ix[m]] = picked[m].short()
            assert (allowed.gather(2, j) == live).all()
            metrics[mode].append(
                torch.stack(
                    [
                        live.sum(),
                        (cosine.gather(2, j) * live).sum(),
                        (weights["high"].gather(2, j) * live).sum(),
                        (
                            (weights["high"].gather(2, j) > ensemble[:, :, None]) & live
                        ).sum(),
                    ]
                )
            )
    for mode, t in metrics.items():
        num, sim, score, above = torch.stack(t).sum(0).tolist()
        counts[mode] = {
            "pairs": int(num),
            "similarity": sim / num,
            "teacher_z": score / num,
            "above": above / num,
        }
    assert len({x["pairs"] for x in counts.values()}) == 1
    result = {k: v.cpu().numpy() for k, v in pairs.items()}
    target = target.cpu().numpy()
    assert (np.isfinite(target)).all() and (target[~valid] == 0).all()
    np.savez("mined.npz", target=target, **result)
    print(counts)
    Path("mined.json").write_text(json.dumps(counts, indent=2))
    print("DONE")


if __name__ == "__main__":
    mine()
