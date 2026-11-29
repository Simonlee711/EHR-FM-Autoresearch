"""Hierarchical curriculum: NTP whose target granularity anneals coarse -> fine over training
(level-1 group, then level-2, then exact token), mixed by progress."""
import torch, torch.nn as nn, torch.nn.functional as F
from ..base import Objective, masked_mean
from ._lib import fwd, hierarchy


class Candidate(Objective):
    attn = "causal"

    def __init__(self, d, vocab):
        super().__init__(d, vocab)
        l1, l2, n1, n2 = hierarchy(vocab)
        tb = torch.tensor(vocab.tok2base)
        self.register_buffer("t2l1", torch.tensor(l1)[tb], persistent=False)
        self.register_buffer("t2l2", torch.tensor(l2)[tb], persistent=False)
        self.h_tok, self.h1, self.h2 = nn.Linear(d, vocab.size), nn.Linear(d, n1), nn.Linear(d, n2)

    def loss(self, model, batch, progress):
        h = fwd(model, batch, self.attn)[:, :-1]
        nxt, m = batch["tokens"][:, 1:], batch["valid"][:, 1:]
        def ce(head, tgt):
            lg = head(h).float()
            return masked_mean(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="none").view_as(tgt), m)
        w1 = max(0.0, 1 - 2 * progress); w3 = min(1.0, 2 * progress); w2 = 1 - abs(2 * progress - 1)
        l1, l2, lt = ce(self.h1, self.t2l1[nxt]), ce(self.h2, self.t2l2[nxt]), ce(self.h_tok, nxt)
        return w1 * l1 + w2 * l2 + (w3 + 0.1) * lt, {"l1": l1.item(), "l2": l2.item(), "tok": lt.item()}
