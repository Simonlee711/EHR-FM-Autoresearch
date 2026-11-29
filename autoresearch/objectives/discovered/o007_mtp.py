"""Autoregressive multi-token prediction: heads predict tokens t+1..t+4. Hypothesis: same-
timestamp events make t+1 easy; longer horizons force planning-like state features."""
import torch, torch.nn as nn, torch.nn.functional as F
from ..base import Objective, masked_mean
from ._lib import fwd


class Candidate(Objective):
    attn = "causal"

    def __init__(self, d, vocab, K=4):
        super().__init__(d, vocab)
        self.heads = nn.ModuleList([nn.Linear(d, vocab.size) for _ in range(K)])
        self.w = [1.0] + [0.5] * (K - 1)

    def loss(self, model, batch, progress):
        h = fwd(model, batch, self.attn)
        tot, logs = 0, {}
        for k, (hd, w) in enumerate(zip(self.heads, self.w), 1):
            lg = hd(h[:, :-k]).float()
            ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), batch["tokens"][:, k:].reshape(-1), reduction="none")
            l = masked_mean(ce.view(h.shape[0], -1), batch["valid"][:, k:])
            tot = tot + w * l
            logs[f"t{k}"] = l.item()
        return tot, logs
