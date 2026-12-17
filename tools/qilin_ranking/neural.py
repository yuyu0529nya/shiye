"""Past-only neural teachers and matched student models. Only training rows carry labels."""

import sys

import numpy as np
import torch
import torch.nn.functional as F
from common import C, extra, splits, static
from ranker import PAD, Joint, Requests, bank, guard
from torch import nn


def gpu(a):
    return torch.as_tensor(a, device="cuda")


def batches(d, rows, rng=None):
    order = rows[np.argsort(d.lengths[rows], kind="stable")]
    groups = []
    for g in np.array_split(order, 12):
        if rng is not None:
            rng.shuffle(g)
        groups.extend(g[i : i + 192] for i in range(0, len(g), 192))
    if rng is not None:
        rng.shuffle(groups)
    for j, r in enumerate(groups):
        if j % 16 == 0:
            guard()
        n = d.lengths[r]
        a = np.arange(n.max())[None, :]
        m = a < n[:, None]
        ix = gpu(np.where(m, d.flat[r, None] + a, 0))
        mask = gpu(m)
        yield (
            d.hist[r],
            d.ids[ix].masked_fill(~mask, PAD),
            mask,
            d.labels[ix] * mask,
            ix,
        )


class Runner:
    def __init__(self, teacher):
        assert (
            torch.cuda.device_count() == 1 and torch.cuda.mem_get_info()[0] > 26 * 2**30
        )
        torch.cuda.set_per_process_memory_fraction(0.48)
        torch.set_float32_matmul_precision("high")
        present = gpu(np.load(C / "present.npy"))
        self.banks = bank(C / "q.npy"), bank(C / "image.npy", present), present
        self.sets = {}
        self.x = {}
        self.v = {}
        for k in ["train"] if teacher else splits:
            d = self.sets[k] = Requests(C / f"{k}.npz", PAD, "cuda")
            self.x[k] = gpu(static(k)).float().nan_to_num().clamp(0, 1e6).log1p()
            self.v[k] = gpu(extra(k)[:, :-7] if teacher else extra(k))
            if k != "train":
                assert not d.labels.any()
        self.d = self.sets["train"]
        self.z = gpu(
            np.load(C / "notes.npy", mmap_mode="r")[:, :11].astype("f")
        ).nan_to_num()

    def setup(self, fit):
        n = self.d.lengths
        allowed = gpu(np.repeat(np.isin(np.arange(len(n)), fit), n))
        self.fields = {}
        for k in self.sets:
            x = self.x[k]
            v = self.v[k]
            if k == "train":
                a = x[allowed]
                b = v[allowed]
                mu, sd = a.mean(0), a.std(0).clamp_min(0.05)
                center, sig = b.mean(0), b.std(0).clamp_min(0.005)
                self.norm = {
                    k: t.cpu().numpy()
                    for k, t in zip(["mean", "sd", "mu", "sig"], [mu, sd, center, sig])
                }
            self.fields[k] = (
                ((x - mu) / sd).clamp(-5, 5),
                ((v - center) / sig).clamp(-5, 5),
            )
        self.notes = F.pad(
            ((self.z.clamp(0, 1e6).log1p() - mu[:11]) / sd[:11]).clamp(-5, 5),
            (0, 0, 0, 1),
        )
        self.width = v.shape[1]

    def run(self, seed, fit, scores, dest, aux=None, epochs=3, cls=Joint):
        guard()
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = cls(self.notes, self.width).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=0.0013, weight_decay=0.035)

        def predict(k, h, c, ix):
            x, v = self.fields[k]
            return model(self.banks, h, c, x[ix], v[ix])

        for epoch in range(epochs):
            model.train()
            track = []
            for h, c, m, y, ix in batches(self.d, fit, rng):
                s = predict("train", h, c, ix)
                logp = s.masked_fill(~m, -1e4).log_softmax(1)
                loss = -(logp * y).sum(1).div(
                    y.sum(1).clamp_min(1)
                ).mean() + 0.3 * F.binary_cross_entropy_with_logits(s[m], y[m])
                if aux is not None:
                    loss = loss + aux(s, y, m, ix, epoch)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(), 2.0, error_if_nonfinite=True
                )
                opt.step()
                track.append(loss.detach())
            print(
                dest,
                epoch,
                float(torch.stack(track).mean()),
                torch.cuda.max_memory_allocated() // 2**20,
            )
        torch.save(model.state_dict(), dest + ".pt")
        model.eval()
        with torch.inference_mode():
            for k, rows in scores.items():
                d = self.sets[k]
                pred = torch.full((len(d.pid),), torch.nan, device="cuda")
                for j, (h, c, m, y, ix) in enumerate(batches(d, rows)):
                    s = predict(k, h, c, ix)
                    if j == 0:
                        rev = predict(k, h, c.flip(1), ix.flip(1)).flip(1)
                        assert (s[m] - rev[m]).abs().max() < 0.003
                    pred[ix[m]] = s[m]
                result = pred.cpu().numpy()
                assert np.array_equal(
                    np.isfinite(result),
                    np.repeat(np.isin(np.arange(len(d.lengths)), rows), d.lengths),
                )
                np.save(dest + "-" + k + ".npy", result)


def teach(seed):
    r = Runner(True)
    split = np.load("splits.npz")
    fold = split["fold"]
    out = np.full(len(r.d.pid), np.nan, dtype="f")
    for f in range(4):
        fit = split["fit" + str(f)]
        assert np.all(fold[fit] < f)
        score = np.flatnonzero(fold == f)
        r.setup(fit)
        prefix = f"teacher-{seed}-{f}"
        np.savez(prefix + "-norm.npz", **r.norm)
        r.run(seed + 100 * f, fit, {"train": score}, prefix)
        v = np.load(prefix + "-train.npy")
        out[np.isfinite(v)] = v[np.isfinite(v)]
    assert np.array_equal(np.isfinite(out), np.repeat(fold >= 0, r.d.lengths))
    np.save(f"net-{seed}.npy", out)
    print("DONE", seed)


if __name__ == "__main__":
    teach(int(sys.argv[1]))
