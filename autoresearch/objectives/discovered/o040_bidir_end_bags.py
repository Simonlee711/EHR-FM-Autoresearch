"""Readout-aligned forecasting (bags): bidirectional MEM + multi-horizon future bags
(1h/1d/7d/30d) predicted from the last position and from the mean-pooled state of the window
(exactly the two probe readouts). Targets lie beyond the window end."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from ..base import Objective
from ..components import MaskedEvent
from ._lib import fwd, pool

H = [1 / 24, 1.0, 7.0, 30.0]


class Candidate(Objective):
    attn = "bidir"

    def __init__(self, d, vocab, w=1.0):
        super().__init__(d, vocab)
        self.mem = MaskedEvent(d, vocab, rate=0.15)
        self.head = nn.Linear(2 * d, len(H) * vocab.n_base)
        self.w, self.gen = w, None
        self.sample_extra = self._extra

    def _extra(self, rec):
        nv = int(rec.window["valid"].sum())
        t = rec.window_days[nv - 1]
        fut = rec.days > t
        fd, fb = rec.days[fut], rec.vocab.tok2base[rec.tokens[fut]]
        Y = np.zeros((len(H), self.vocab.n_base), bool)
        for j, hz in enumerate(H):
            Y[j, fb[fd <= t + hz]] = True
        return {"eb_y": Y}

    def loss(self, model, batch, progress):
        if self.gen is None:
            self.gen = torch.Generator(device=batch["tokens"].device).manual_seed(0)
        b = self.mem.corrupt(batch, self.gen)
        h = fwd(model, b, self.attn)
        l1, lg = self.mem(h, b, model)
        v = batch["valid"]
        last = h[torch.arange(h.shape[0], device=h.device), v.sum(1) - 1]
        z = torch.cat([last, pool(h, v)], -1)
        l2 = F.binary_cross_entropy_with_logits(self.head(z).float().view(-1, len(H), self.vocab.n_base), batch["eb_y"].float()) * 10
        return l1 + self.w * l2, {**lg, "ebag": l2.item()}
