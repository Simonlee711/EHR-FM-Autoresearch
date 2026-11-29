"""Joint embedding (Barlow Twins) between two windows of the same patient, + NTP (causal)."""
import torch, torch.nn as nn, torch.nn.functional as F
from ..base import Objective, masked_mean
from ._lib import fwd, pool, second_window


class Candidate(Objective):
    attn = "causal"

    def __init__(self, d, vocab, w=0.005):
        super().__init__(d, vocab)
        self.ntp = nn.Linear(d, vocab.size)
        self.proj = nn.Sequential(nn.Linear(d, 2 * d), nn.BatchNorm1d(2 * d), nn.GELU(), nn.Linear(2 * d, 2 * d))
        self.w = w
        self.sample_extra = lambda rec: second_window(rec)

    def loss(self, model, batch, progress):
        h = fwd(model, batch, self.attn)
        h2 = model(tokens=batch["w2_tokens"], age=batch["w2_age"], dt=batch["w2_dt"], valid=batch["w2_valid"], attn=self.attn)
        z1 = self.proj(pool(h, batch["valid"]).float()); z2 = self.proj(pool(h2, batch["w2_valid"]).float())
        z1 = (z1 - z1.mean(0)) / (z1.std(0) + 1e-5); z2 = (z2 - z2.mean(0)) / (z2.std(0) + 1e-5)
        c = z1.T @ z2 / len(z1)
        lb = (torch.diagonal(c) - 1).pow(2).sum() + 0.005 * (c - torch.diag(torch.diagonal(c))).pow(2).sum()
        lg = self.ntp(h[:, :-1]).float()
        ln = masked_mean(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), batch["tokens"][:, 1:].reshape(-1), reduction="none").view(h.shape[0], -1), batch["valid"][:, 1:])
        return ln + self.w * lb, {"ntp": ln.item(), "bt": lb.item()}
