"""Candidate-aware GRU with a matched cover-presence control and fixed ranking heads."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Requests:
    def __init__(self, path, padding, device):
        with np.load(path) as data:
            lengths = data["sizes"]
            self.rows = len(lengths)
            self.qid = data["qid"]
            self.pid = data["pid"]
            self.hist = torch.as_tensor(data["hist"], device=device, dtype=torch.long)
            self.lengths = lengths
            self.padding = padding
            self.flat = np.cumsum(lengths) - lengths
            self.ids = torch.as_tensor(self.pid, device=device, dtype=torch.long)
            self.labels = torch.as_tensor(
                data["label"], device=device, dtype=torch.float32
            )


PAD = 1983938


def guard():
    if torch.cuda.mem_get_info()[0] < 8 * 1024**3:
        raise RuntimeError("Low free memory")


def bank(path, valid=None):
    values = torch.from_numpy(np.load(path, mmap_mode="c")).cuda()
    if len(values) != PAD + 1 or values[-1].any():
        raise ValueError("Wrong vector index")
    mean = values.sum(0, dtype=torch.float32) / (PAD if valid is None else valid.sum())
    for k in range(0, len(values), 8192):
        guard()
        part = values[k : k + 8192]
        part.copy_(F.normalize(part.float() - mean, dim=-1))
    if valid is not None:
        values[~valid] = 0
    values[-1] = 0
    return values


class Sequence(nn.Module):
    def __init__(self):
        super().__init__()
        self.text = nn.Sequential(
            nn.Linear(2048, 96, bias=False), nn.LayerNorm(96), nn.GELU()
        )
        self.cover = nn.Sequential(
            nn.Linear(512, 32, bias=False), nn.LayerNorm(32), nn.GELU()
        )
        self.recurrent = nn.GRU(129, 64, batch_first=True)
        self.query = nn.Linear(129, 64)
        self.numeric = nn.Sequential(nn.Linear(30, 48), nn.LayerNorm(48), nn.GELU())
        self.head = nn.Sequential(
            nn.Linear(129 * 3 + 64 * 3 + 48 + 6, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(192, 48),
            nn.GELU(),
            nn.Linear(48, 1),
        )

    def forward(self, banks, h, c, static, mode, permutation=None):
        txt, img, present = banks
        ids = torch.cat([h, c], dim=1)
        valid = ids != PAD
        has = present[ids]
        text = txt[ids].float()
        photo = img[ids if permutation is None else permutation[ids]].float()
        if mode == "presence":
            photo.zero_()
        v = torch.cat(
            [
                self.text(text),
                self.cover(photo) * has[:, :, None],
                has.float()[:, :, None],
            ],
            dim=2,
        )
        v = F.dropout(v, 0.12, self.training) * valid[:, :, None]
        hist, cand = v[:, :20], v[:, 20:]
        # Newest first in the raw input. Reverse padded inputs and mask the output states at padding positions.
        state, _ = self.recurrent(hist.flip(1))
        state = state.flip(1) * valid[:, :20, None]
        recent = state[:, 0:1].expand(-1, c.shape[1], -1)
        q = self.query(cand)
        att = (q @ state.transpose(1, 2)) / 8.0
        seen = valid[:, None, :20]
        pos = torch.arange(20, device=h.device)
        interest = []
        for z in (text, photo):
            sim = z[:, 20:] @ z[:, :20].transpose(1, 2)
            att = att + 4 * sim
            interest.extend(
                [
                    sim.amax(2),
                    sim[:, :, :4].amax(2),
                    sim.sum(2) / seen.sum(2).clamp_min(1),
                ]
            )
        a = (att - 0.055 * pos).masked_fill(~seen, -1e4).softmax(2) * seen
        picked = a @ hist
        features = [
            cand,
            picked,
            cand * picked,
            recent,
            q * recent,
            a @ state,
            self.numeric(static),
            torch.stack(interest, -1),
        ]
        return self.head(torch.cat(features, dim=2)).squeeze(-1)


class AttributeSequence(Sequence):
    """Encode changes in preferred formats in parallel with semantic interests."""

    def __init__(self, notes):
        super().__init__()
        self.register_buffer("notes", notes, persistent=False)
        self.format_encoder = nn.GRU(11, 24, batch_first=True)
        self.format_match = nn.Sequential(
            nn.Linear(11 + 24 + 24 + 4, 48),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(48, 1),
        )
        self.format_query = nn.Linear(11, 24)

    def forward(self, banks, h, c, static, mode, permutation=None):
        logits = super().forward(banks, h, c, static, mode, permutation)
        x = self.notes[h]
        v = self.notes[c]
        mask = h.ne(PAD)
        states, _ = self.format_encoder(x.flip(1))
        states = states.flip(1) * mask.unsqueeze(-1)
        sim = -(v[:, :, None, :5] - x[:, None, :, :5]).abs().sum(3)
        att = (self.format_query(v) @ states.transpose(1, 2)) / 5 + sim * 0.5
        weights = att.masked_fill(~mask[:, None, :], -1e4).softmax(2) * mask[:, None, :]
        summary = states[:, 0:1].expand(-1, c.shape[1], -1)
        short = (sim[:, :, :4] * mask[:, None, :4]).sum(-1) / mask[:, :4].sum(
            1, keepdim=True
        ).clamp_min(1)
        long = (sim * mask[:, None, :]).sum(-1) / mask.sum(1, keepdim=True).clamp_min(1)
        aux = torch.stack([long, short, short - long, (weights * sim).sum(-1)], dim=-1)
        return logits + self.format_match(
            torch.cat([v, summary, weights @ states, aux], dim=-1)
        ).squeeze(-1)


class Joint(AttributeSequence):
    def __init__(self, notes, width):
        super().__init__(notes)
        self.head[-1].register_forward_pre_hook(self.capture)
        self.extra = nn.Sequential(nn.Linear(width, 32), nn.LayerNorm(32), nn.GELU())
        self.embed = nn.Sequential(nn.Linear(48 + 32, 64), nn.LayerNorm(64), nn.GELU())
        self.qk = nn.Linear(64, 64)
        self.relative = nn.Sequential(
            nn.Linear(64 * 4 + 10, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.22),
            nn.Linear(96, 1),
        )

    def capture(self, mod, args):
        self.hidden = args[0]

    def forward(self, banks, h, c, static, x):
        raw = super().forward(banks, h, c, static, "joint")
        mask = c.ne(PAD)
        pair = mask[:, None, :] & ~torch.eye(
            c.shape[1], device=c.device, dtype=torch.bool
        )
        den = pair.sum(2).clamp_min(1)
        z = self.embed(torch.cat([self.hidden, self.extra(x)], -1))
        q, k = self.qk(z).chunk(2, -1)
        sim = q @ k.transpose(1, 2) / 32**0.5
        stats = []
        for b in banks[:2]:
            f = b[c].float()
            a = f @ f.transpose(1, 2)
            sim = sim + 3 * a
            avg = (a * pair).sum(2) / den
            stats.extend(
                [
                    avg,
                    (a.masked_fill(~pair, -1)).amax(2),
                    ((a - avg[:, :, None]).square() * pair).sum(2) / den,
                ]
            )
        w = sim.masked_fill(~pair, -1e4).softmax(2) * pair
        other = w @ z
        center = (pair.float() @ z) / den.unsqueeze(-1)
        gap = raw[:, :, None] - raw[:, None, :]
        stats.extend(
            [
                (gap * w).sum(2),
                (gap * pair).sum(2) / den,
                gap.masked_fill(~pair, 1e4).amin(2).clamp(-8, 8),
                den.float().log(),
            ]
        )
        rel = torch.cat([z, z - center, z - other, z * other, torch.stack(stats, 2)], 2)
        return raw + 0.45 * self.relative(rel).squeeze(-1)
