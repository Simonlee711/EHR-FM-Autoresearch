"""Temporal: Poisson regression of how many times each base code occurs in the next 24h
(intensity, not just presence)."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from ..base import Objective
from ._lib import fwd, gather_pos


class Candidate(Objective):
    attn = "causal"

    def __init__(self, d, vocab, horizon=1.0, n_pos=32):
        super().__init__(d, vocab)
        self.head = nn.Linear(d, vocab.n_base)
        self.h, self.n_pos = horizon, n_pos
        self.sample_extra = self._extra

    def _extra(self, rec):
        nv = int(rec.window["valid"].sum())
        pos = rec.rng.choice(nv, size=self.n_pos, replace=nv < self.n_pos)
        t = rec.window_days[pos]
        fd = rec.days[rec.start:]; fb = rec.vocab.tok2base[rec.tokens[rec.start:]]
        lo = np.searchsorted(fd, t, side="right"); hi = np.searchsorted(fd, t + self.h, side="right")
        Y = np.stack([np.bincount(fb[a:b], minlength=self.vocab.n_base) for a, b in zip(lo, hi)]).astype(np.float32)
        return {"pc_pos": pos.astype(np.int64), "pc_y": Y}

    def loss(self, model, batch, progress):
        h = fwd(model, batch, self.attn)
        lr = self.head(gather_pos(h, batch["pc_pos"])).float()
        l = F.poisson_nll_loss(lr, batch["pc_y"], log_input=True)
        return l, {"pois": l.item()}
