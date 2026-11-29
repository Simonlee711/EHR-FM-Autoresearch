"""Hierarchical NTP: next token CE plus auxiliary CE on the next token's coarse levels
(domain/ICD-chapter/ATC-group, ICD-2char/ATC-subgroup, base code). Hypothesis: coarse targets
are easier and shared across rare codes -> smoother, more transferable representation."""
import torch, torch.nn as nn, torch.nn.functional as F
from ..base import Objective, masked_mean
from ._lib import fwd, hierarchy


class Candidate(Objective):
    attn = "causal"

    def __init__(self, d, vocab, w_aux=0.5):
        super().__init__(d, vocab)
        l1, l2, n1, n2 = hierarchy(vocab)
        tb = torch.tensor(vocab.tok2base)
        self.register_buffer("t2b", tb, persistent=False)
        self.register_buffer("t2l1", torch.tensor(l1)[tb], persistent=False)
        self.register_buffer("t2l2", torch.tensor(l2)[tb], persistent=False)
        self.h_tok, self.h_b = nn.Linear(d, vocab.size), nn.Linear(d, vocab.n_base)
        self.h1, self.h2 = nn.Linear(d, n1), nn.Linear(d, n2)
        self.w = w_aux

    def loss(self, model, batch, progress):
        h = fwd(model, batch, self.attn)[:, :-1]
        nxt, m = batch["tokens"][:, 1:], batch["valid"][:, 1:]
        def ce(head, tgt):
            lg = head(h).float()
            return masked_mean(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="none").view_as(tgt), m)
        lt, lb, l1, l2 = ce(self.h_tok, nxt), ce(self.h_b, self.t2b[nxt]), ce(self.h1, self.t2l1[nxt]), ce(self.h2, self.t2l2[nxt])
        return lt + self.w * (lb + l1 + l2), {"tok": lt.item(), "l1": l1.item(), "l2": l2.item()}
