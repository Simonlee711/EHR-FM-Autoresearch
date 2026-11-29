"""Dual-mode pretraining: the SAME weights are trained causally (NTP) on half the batch and
bidirectionally (MEM) on the other half; evaluated causally. Hypothesis: bidirectional
training regularises the causal representation (shared weights, two views of attention)."""
import torch, torch.nn as nn, torch.nn.functional as F
from ..base import Objective, masked_mean
from ..components import MaskedEvent
from ._lib import fwd


class Candidate(Objective):
    attn = "causal"

    def __init__(self, d, vocab):
        super().__init__(d, vocab)
        self.ntp = nn.Linear(d, vocab.size)
        self.mem = MaskedEvent(d, vocab, rate=0.25)
        self.gen = None

    def loss(self, model, batch, progress):
        if self.gen is None:
            self.gen = torch.Generator(device=batch["tokens"].device).manual_seed(0)
        B = batch["tokens"].shape[0] // 2
        b1 = {k: v[:B] for k, v in batch.items()}; b2 = {k: v[B:] for k, v in batch.items()}
        h1 = fwd(model, b1, "causal")
        lg = self.ntp(h1[:, :-1]).float()
        ln = masked_mean(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), b1["tokens"][:, 1:].reshape(-1), reduction="none").view(B, -1), b1["valid"][:, 1:])
        c2 = self.mem.corrupt(b2, self.gen)
        h2 = fwd(model, c2, "bidir")
        lm, _ = self.mem(h2, c2, model)
        return ln + lm, {"ntp": ln.item(), "mem": lm.item()}
