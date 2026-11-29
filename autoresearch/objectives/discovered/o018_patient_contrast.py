"""Contrastive (patient identity): MEM + InfoNCE between pooled representations of two
different (preferably disjoint) windows of the same patient. Hypothesis: encourages stable
patient-level features (chronic state) useful for phenotypes. 2 forwards."""
import torch, torch.nn as nn
from ..base import Objective
from ..components import MaskedEvent
from ._lib import fwd, pool, info_nce, second_window


class Candidate(Objective):
    attn = "bidir"

    def __init__(self, d, vocab, w=0.5):
        super().__init__(d, vocab)
        self.mem = MaskedEvent(d, vocab, rate=0.15)
        self.proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 128))
        self.w, self.gen = w, None
        self.sample_extra = lambda rec: second_window(rec)

    def loss(self, model, batch, progress):
        if self.gen is None:
            self.gen = torch.Generator(device=batch["tokens"].device).manual_seed(0)
        b = self.mem.corrupt(batch, self.gen)
        h = fwd(model, b, self.attn)
        l1, lg = self.mem(h, b, model)
        h2 = model(tokens=batch["w2_tokens"], age=batch["w2_age"], dt=batch["w2_dt"], valid=batch["w2_valid"], attn=self.attn)
        l2 = info_nce(self.proj(pool(h, batch["valid"])), self.proj(pool(h2, batch["w2_valid"])))
        return l1 + self.w * l2, {**lg, "pat": l2.item()}
