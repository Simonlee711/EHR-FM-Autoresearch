"""Masking in time: for 20% of events hide the inter-event gap (dt=0, age frozen to previous
event) and regress log1p(gap hours); plus 15% MEM. Hypothesis: temporal reasoning (pace of
care, sampling frequency) is a strong acuity signal."""
import torch, torch.nn as nn, torch.nn.functional as F
from ..base import Objective
from ..components import MaskedEvent
from ._lib import fwd


class Candidate(Objective):
    attn = "bidir"

    def __init__(self, d, vocab, trate=0.2):
        super().__init__(d, vocab)
        self.mem = MaskedEvent(d, vocab, rate=0.15)
        self.gap = nn.Linear(d, 1)
        self.trate, self.gen = trate, None

    def loss(self, model, batch, progress):
        if self.gen is None:
            self.gen = torch.Generator(device=batch["tokens"].device).manual_seed(0)
        b = self.mem.corrupt(batch, self.gen)
        tm = (torch.rand(batch["dt"].shape, device=batch["dt"].device, generator=self.gen) < self.trate) & batch["valid"]
        tm[:, 0] = False
        dt = batch["dt"].masked_fill(tm, 0.0)
        age = torch.where(tm, batch["age"] - batch["dt"] / (24 * 365.25), batch["age"])
        h = fwd(model, b, self.attn, dt=dt, age=age)
        l1, lg = self.mem(h, b, model)
        l2 = F.smooth_l1_loss(self.gap(h[tm]).squeeze(-1).float(), torch.log1p(batch["dt"][tm])) if tm.any() else h.sum() * 0
        return l1 + l2, {**lg, "tgap": l2.item()}
