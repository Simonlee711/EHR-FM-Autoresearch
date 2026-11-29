"""NTP with inverse-sqrt-frequency weighting of target base codes (vitals/labs dominate 80%
of events; upweight rare clinical events like diagnoses and meds)."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from ..base import Objective
from ..components import _freq_path
from ._lib import fwd


class Candidate(Objective):
    attn = "causal"

    def __init__(self, d, vocab):
        super().__init__(d, vocab)
        f = np.load(_freq_path()).astype(np.float64) + 100
        w = (f / f.mean()) ** -0.5
        w = w / np.average(w, weights=f)  # mean weight 1 under the data distribution
        self.register_buffer("w", torch.tensor(w, dtype=torch.float32)[torch.tensor(vocab.tok2base)], persistent=False)
        self.head = nn.Linear(d, vocab.size)

    def loss(self, model, batch, progress):
        h = fwd(model, batch, self.attn)
        tgt, m = batch["tokens"][:, 1:], batch["valid"][:, 1:].float()
        lg = self.head(h[:, :-1]).float()
        ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="none").view_as(tgt)
        ww = self.w[tgt] * m
        l = (ce * ww).sum() / ww.sum()
        return l, {"wntp": l.item()}
