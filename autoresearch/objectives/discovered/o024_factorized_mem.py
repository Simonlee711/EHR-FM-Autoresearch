"""Hierarchical/ordinal MEM: masked events predict (level-1, level-2, base) codes and, for
measurements, the value decile with an ordinal (cumulative-logit) loss conditioned on the
true base. Hypothesis: ordinal values give metric structure to physiology."""
import torch, torch.nn as nn, torch.nn.functional as F
from ..base import Objective
from ..components import MaskedEvent
from ._lib import fwd, hierarchy


class Candidate(Objective):
    attn = "bidir"

    def __init__(self, d, vocab):
        super().__init__(d, vocab)
        l1, l2, n1, n2 = hierarchy(vocab)
        tb = torch.tensor(vocab.tok2base)
        self.register_buffer("t2b", tb, persistent=False)
        self.register_buffer("t2l1", torch.tensor(l1)[tb], persistent=False)
        self.register_buffer("t2l2", torch.tensor(l2)[tb], persistent=False)
        self.register_buffer("vbin", torch.tensor(vocab.value_bin), persistent=False)
        self.masker = MaskedEvent(d, vocab, rate=0.25)
        self.hb, self.h1, self.h2 = nn.Linear(d, vocab.n_base), nn.Linear(d, n1), nn.Linear(d, n2)
        self.bemb = nn.Embedding(vocab.n_base, d)
        self.ord = nn.Linear(d, vocab.nbins - 1)
        self.gen = None

    def loss(self, model, batch, progress):
        if self.gen is None:
            self.gen = torch.Generator(device=batch["tokens"].device).manual_seed(0)
        b = self.masker.corrupt(batch, self.gen)
        h = fwd(model, b, self.attn)
        m = b["mlm_mask"]
        hm, t = h[m], batch["tokens"][m]
        lb = F.cross_entropy(self.hb(hm).float(), self.t2b[t])
        l1 = F.cross_entropy(self.h1(hm).float(), self.t2l1[t])
        l2 = F.cross_entropy(self.h2(hm).float(), self.t2l2[t])
        vb = self.vbin[t]; isv = vb >= 0
        if isv.any():
            cum = self.ord(hm[isv] + self.bemb(self.t2b[t[isv]])).float()
            tgt = (vb[isv][:, None] > torch.arange(self.vocab.nbins - 1, device=h.device)[None]).float()
            lo = F.binary_cross_entropy_with_logits(cum, tgt)
        else:
            lo = h.sum() * 0
        return lb + 0.5 * (l1 + l2) + lo, {"base": lb.item(), "ord": lo.item()}
