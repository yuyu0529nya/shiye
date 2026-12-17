"""Matched comparisons for out-of-time distillation and mined pair losses."""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from common import seeds, splits
from neural import Runner, gpu

# sampling strategy, pair loss coefficient, list distillation coefficient, long-list emphasis
recipes = {
    "fresh": (None, 0, 0, False),
    "kd": (None, 0, 0.30, False),
    "random": ("random", 0.16, 0, False),
    "similar": ("similar", 0.16, 0, False),
    "high": ("high", 0.16, 0, False),
    "mixed": ("mixed", 0.16, 0, False),
    "both": ("mixed", 0.16, 0.30, False),
    "both_random": ("random", 0.16, 0.30, False),
    "gentle": ("mixed", 0.07, 0.20, True),
    "semantic_kd": ("similar", 0.16, 0.30, False),
}


def setup_aux(name):
    kind, pw, kw, long = recipes[name]
    if not pw + kw:
        return None
    z = np.load("mined.npz")
    teacher = gpu(z["target"])
    pairs = gpu(z[kind]).long() if kind else None

    def criterion(s, y, m, ix, epoch):
        t = teacher[ix]
        valid = t[:, 0, 1] > 0
        length = m.sum(1)
        factor = torch.where(length > 10, 1.35, 0.25) if long else 1.0
        loss = 0.0
        if kw:
            # List KL up to a constant, with smoothing toward uniform on uncertain pages.
            conf = (t[:, :, 1] * m).sum(1) / length
            target = (t[:, :, 0] * 0.70).masked_fill(~m, -1e4).softmax(1)
            logp = (s / 1.25).masked_fill(~m, -1e4).log_softmax(1)
            kd = -(logp * target).sum(1)
            loss = loss + kw * (kd * conf * valid * factor).mean()
        if pw:
            j = pairs[ix]
            keep = (j >= 0) & m[:, :, None]
            other = s.gather(1, j.clamp_min(0).flatten(1)).reshape_as(j)
            diff = s[:, :, None] - other
            w = keep.float()
            if long:
                # Reduce pressure when teachers strongly favor an unclicked note.
                other_t = t[:, :, 0].gather(1, j.clamp_min(0).flatten(1)).reshape_as(j)
                w = w * (0.25 + 0.75 * torch.sigmoid(t[:, :, 0, None] - other_t + 1.0))
            reg = (w * (F.softplus(-diff) + 0.05 * diff)).sum((1, 2)) / keep.sum(
                (1, 2)
            ).clamp_min(1)
            loss = loss + pw * (reg * factor * valid).mean()
        return loss

    return criterion


def run(names):
    if not names or not set(names).issubset(recipes):
        raise SystemExit("Choose recipes from " + ", ".join(recipes))
    r = Runner(False)
    fit = np.arange(len(r.d.lengths))
    score = {k: np.arange(len(r.sets[k].lengths)) for k in splits[1:]}
    for name in names:
        p = Path(name)
        p.mkdir(exist_ok=True)
        r.setup(fit)
        np.savez(p / "norm.npz", **r.norm)
        loss = setup_aux(name)
        for seed in seeds:
            r.run(seed, fit, score, str(p / str(seed)), loss)
        print("DONE", name)


if __name__ == "__main__":
    run(sys.argv[1:])
