"""Contrastive-free joint embedding (VICReg): MEM + VICReg between pooled reps of two
independently masked views (2 forwards)."""
import torch, torch.nn as nn
from ..base import Objective
from ..components import MaskedEvent
from ._lib import fwd, pool, vicreg


class Candidate(Objective):
    attn = "bidir"

    def __init__(self, d, vocab, w=0.02):
        super().__init__(d, vocab)
        self.mem = MaskedEvent(d, vocab, rate=0.2)
        self.exp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, 2 * d))
        self.w, self.gen = w, None

    def loss(self, model, batch, progress):
        if self.gen is None:
            self.gen = torch.Generator(device=batch["tokens"].device).manual_seed(0)
        b1, b2 = self.mem.corrupt(batch, self.gen), self.mem.corrupt(batch, self.gen)
        h1, h2 = fwd(model, b1, self.attn), fwd(model, b2, self.attn)
        l1, _ = self.mem(h1, b1, model); l2, _ = self.mem(h2, b2, model)
        lv = vicreg(self.exp(pool(h1, batch["valid"])), self.exp(pool(h2, batch["valid"])))
        return 0.5 * (l1 + l2) + self.w * lv, {"mem": l1.item(), "vic": lv.item()}
