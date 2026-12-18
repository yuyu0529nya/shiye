"""Shared retrieval / exposure / conditional-click model for a fixed shortlist."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from history_io import CUT, labels, base
from metrics import match

KEEP, ADD = 186, 24


def feats(tag, idx):
    x = np.load(tag+"-features.npy", mmap_mode="c")[idx]
    x[..., 25:39] = np.log1p(x[..., 25:39])
    seen = np.load(tag+"-consumed.npy")[idx]
    return np.concatenate([x, seen[..., None]], axis=2)


def training(tag):
    d = base(tag)
    y, viewed, end = labels(tag, d["u"], d["t"])
    idx = np.flatnonzero((end < CUT) & (y[:, 0] >= 0))
    ids = np.load(tag+"-items.npy")[idx]
    hit, show = match(ids, y[idx]), match(ids, viewed[idx])
    assert (show >= hit).all()
    print(tag, len(idx), int(end[idx].max()), hit[:, KEEP:].sum(), show[:, KEEP:].sum())
    return feats(tag, idx), np.stack([hit,show], axis=2).astype("f")


class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(42,48), nn.SiLU(), nn.Linear(48,32), nn.SiLU())
        self.retrieve = nn.Linear(32,1)
        self.refine = nn.Sequential(nn.Linear(32,24), nn.SiLU(), nn.Linear(24,2))
        self.register_buffer("mean", torch.zeros(42))
        self.register_buffer("scale", torch.ones(42))

    def forward(self, x):
        h = self.shared(((x-self.mean)/self.scale).clamp(-8,8))
        raw = self.retrieve(h).squeeze(2) - 6
        picked = raw[:, KEEP:].argsort(descending=True, stable=True)[:, :ADD]+KEEP
        keep = torch.arange(KEEP, device=x.device).expand(len(x), -1)
        ix = torch.cat([keep,picked], dim=1)
        # Expensive head runs on the 210 admitted items only.
        adjusted = self.refine(h.gather(1, ix[..., None].expand(-1,-1,h.size(-1))))
        prior = raw.gather(1,ix)
        show = .45*prior + adjusted[...,0] - 2
        ctr = adjusted[...,1] - 1
        value = show + F.logsigmoid(ctr)
        return raw, ix, torch.stack([prior, show, ctr, value], dim=2)


def fit():
    torch.manual_seed(231218)
    torch.set_num_threads(6)
    data = [training(t) for t in ("fit","dev","evening")]
    x, y = [torch.from_numpy(np.concatenate(z)) for z in zip(*data)]
    del data
    model = Joint()
    model.mean.copy_(x[::6].mean((0,1)))
    model.scale.copy_(x[::6].std((0,1)).clamp_min(.03))
    opt = torch.optim.AdamW(model.parameters(), lr=.004)
    bce = F.binary_cross_entropy_with_logits
    for epoch in range(7):
        if epoch == 5:
            opt.param_groups[0]["lr"] = .001
        losses = []
        for batch in torch.randperm(len(x)).split(128):
            z = y[batch]
            raw, ix, pred = model(x[batch])
            hit, shown = z.gather(1,ix[...,None].expand(-1,-1,2)).unbind(2)
            _, view, ctr, score = pred.unbind(2)
            target = .75*z[:,:,0]+.25*z[:,:,1]
            # Retrieval learns on all proposals, with extra weight on scarce new items.
            ret = bce(raw,target,reduction="none")
            loss = ret.mean() + 2*ret[:,KEEP:].mean() + bce(view,shown)
            loss += bce(score,hit) + (bce(ctr,hit,reduction="none")*shown).mean()
            loss -= .4*(hit*F.log_softmax(score,dim=1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        print(epoch, np.mean(losses))
    assert np.isfinite(losses).all()
    torch.save(model.state_dict(), "joint.pt")


if __name__ == "__main__":
    fit()
