"""Shared weighted next-token-prediction objective (agent-written; hill-climb from o036).

weight(token) is a function of its base code's training-set frequency f:
  "power":   w ∝ f^-alpha                 (o036 used alpha = 0.5)
  "domain":  every domain (LAB, VITAL, MED, DX, EVT) gets equal total weight
  "surprisal": w ∝ -log p_unigram(base)
Weights are normalised to mean 1 under the data distribution. Optional focal modulation and
auxiliary heads: next-day bag (o027), coarse-to-fine hierarchy curriculum (o015), TTE (MOTOR).
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from ..base import Objective, masked_mean
from ..components import _freq_path, FutureBag, TimeToEvent
from ._lib import fwd, hierarchy


def token_weights(vocab, mode="power", alpha=0.5):
    f = np.load(_freq_path()).astype(np.float64) + 100
    if mode == "power":
        w = (f / f.mean()) ** -alpha
    elif mode == "surprisal":
        w = -np.log(f / f.sum())
    elif mode == "domain":
        dom = np.array([b.split("//")[0] if b.split("//")[0] in ("LAB", "VITAL", "MED", "DX") else "EVT" for b in vocab.base_names])
        w = np.ones_like(f)
        for d in np.unique(dom):
            m = dom == d
            w[m] = 1.0 / f[m].sum()
    else:
        raise ValueError(mode)
    w = w / np.average(w, weights=f)
    return torch.tensor(w, dtype=torch.float32)[torch.tensor(vocab.tok2base)]


class WeightedNTP(Objective):
    attn = "causal"

    def __init__(self, d, vocab, mode="power", alpha=0.5, focal=0.0, bag=0.0, c2f=False, tte=0.0):
        super().__init__(d, vocab)
        self.register_buffer("w", token_weights(vocab, mode, alpha), persistent=False)
        self.head = nn.Linear(d, vocab.size)
        self.focal, self.c2f = focal, c2f
        self.bag = FutureBag(d, vocab, horizon=1.0, n_pos=64) if bag else None
        self.tte = TimeToEvent(d, vocab, K=256, n_pos=64) if tte else None
        self.wb, self.wt = bag, tte
        if c2f:
            l1, l2, n1, n2 = hierarchy(vocab)
            tb = torch.tensor(vocab.tok2base)
            self.register_buffer("t2l1", torch.tensor(l1)[tb], persistent=False)
            self.register_buffer("t2l2", torch.tensor(l2)[tb], persistent=False)
            self.h1, self.h2 = nn.Linear(d, n1), nn.Linear(d, n2)
        if self.bag is not None or self.tte is not None:
            self.sample_extra = self._extra

    def _extra(self, rec):
        out = {}
        if self.bag is not None:
            out.update(self.bag.extra(rec))
        if self.tte is not None:
            out.update(self.tte.extra(rec))
        return out

    def loss(self, model, batch, progress):
        h = fwd(model, batch, self.attn)
        hh, tgt, m = h[:, :-1], batch["tokens"][:, 1:], batch["valid"][:, 1:].float()
        lg = self.head(hh).float()
        ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="none").view_as(tgt)
        if self.focal:
            ce = ce * (1 - torch.exp(-ce)).pow(self.focal)
        ww = self.w[tgt] * m
        l = (ce * ww).sum() / ww.sum()
        logs = {"wntp": l.item()}
        if self.c2f:
            def cec(head, t):
                z = head(hh).float()
                return masked_mean(F.cross_entropy(z.reshape(-1, z.shape[-1]), t.reshape(-1), reduction="none").view_as(t), m)
            w1 = max(0.0, 1 - 2 * progress); w3 = min(1.0, 2 * progress); w2 = 1 - abs(2 * progress - 1)
            l1, l2 = cec(self.h1, self.t2l1[tgt]), cec(self.h2, self.t2l2[tgt])
            l = (w3 + 0.1) * l + w1 * l1 + w2 * l2
        if self.bag is not None:
            lb, lgb = self.bag(h, batch, model); l = l + self.wb * lb; logs.update(lgb)
        if self.tte is not None:
            lt, lgt = self.tte(h, batch, model); l = l + self.wt * lt; logs.update(lgt)
        return l, logs
