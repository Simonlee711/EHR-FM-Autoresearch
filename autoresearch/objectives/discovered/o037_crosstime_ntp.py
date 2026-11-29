"""Cross-time NTP: from the last event of each timestamp, predict the first token of the next
timestamp; within-timestamp transitions are not supervised (they leak ordering artefacts)."""
import torch, torch.nn as nn, torch.nn.functional as F
from ..base import Objective
from ._lib import fwd


class Candidate(Objective):
    attn = "causal"

    def __init__(self, d, vocab):
        super().__init__(d, vocab)
        self.head = nn.Linear(d, vocab.size)

    def loss(self, model, batch, progress):
        h = fwd(model, batch, self.attn)
        t, v = batch["t"], batch["valid"]
        m = (t[:, 1:] != t[:, :-1]) & v[:, 1:]
        m[:, 0] = True & v[:, 1]
        lg = self.head(h[:, :-1][m]).float()
        l = F.cross_entropy(lg, batch["tokens"][:, 1:][m])
        return l, {"xntp": l.item()}
