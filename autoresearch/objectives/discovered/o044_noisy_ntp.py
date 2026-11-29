"""Denoising autoregression: causal NTP where 15% of *input* events are replaced by [MASK]
(targets stay clean). Forces robust state estimation under missing observations."""
import torch, torch.nn as nn, torch.nn.functional as F
from ..base import Objective, masked_mean
from ._lib import fwd


class Candidate(Objective):
    attn = "causal"

    def __init__(self, d, vocab, rate=0.15):
        super().__init__(d, vocab)
        self.head = nn.Linear(d, vocab.size)
        self.rate, self.gen = rate, None

    def loss(self, model, batch, progress):
        tok, v = batch["tokens"], batch["valid"]
        if self.gen is None:
            self.gen = torch.Generator(device=tok.device).manual_seed(0)
        m = (torch.rand(tok.shape, device=tok.device, generator=self.gen) < self.rate) & v
        m[:, 0] = False
        h = fwd(model, batch, self.attn, tokens=tok.masked_fill(m, self.vocab.MASK))
        lg = self.head(h[:, :-1]).float()
        l = masked_mean(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tok[:, 1:].reshape(-1), reduction="none").view(tok.shape[0], -1), v[:, 1:])
        return l, {"nntp": l.item()}
