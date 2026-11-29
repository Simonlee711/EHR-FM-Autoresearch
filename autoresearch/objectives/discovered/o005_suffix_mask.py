"""Masking (forecast-MEM): bidirectional, but mask a random contiguous *suffix* (10-40%) of
the window plus 10% random tokens. Hypothesis: trains the representation at the end of the
history (where the probe reads it) to anticipate what comes next, while keeping bidirectional
context elsewhere."""
import torch, torch.nn as nn, torch.nn.functional as F
from ..base import Objective
from ._lib import fwd


class Candidate(Objective):
    attn = "bidir"

    def __init__(self, d, vocab, lo=0.1, hi=0.4, rnd=0.1):
        super().__init__(d, vocab)
        self.head = nn.Linear(d, vocab.size)
        self.lo, self.hi, self.rnd, self.gen = lo, hi, rnd, None

    def loss(self, model, batch, progress):
        tok, valid = batch["tokens"], batch["valid"]
        if self.gen is None:
            self.gen = torch.Generator(device=tok.device).manual_seed(0)
        B, L = tok.shape
        n = valid.sum(1, keepdim=True).float()
        frac = self.lo + (self.hi - self.lo) * torch.rand(B, 1, device=tok.device, generator=self.gen)
        idx = torch.arange(L, device=tok.device)[None].float()
        m = (idx >= n * (1 - frac)) & valid
        m |= (torch.rand(B, L, device=tok.device, generator=self.gen) < self.rnd) & valid
        m[:, 0] = False
        h = fwd(model, batch, self.attn, tokens=tok.masked_fill(m, self.vocab.MASK))
        l = F.cross_entropy(self.head(h[m]).float(), tok[m])
        return l, {"fmem": l.item()}
