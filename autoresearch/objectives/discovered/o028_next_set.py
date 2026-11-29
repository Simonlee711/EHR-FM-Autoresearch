"""Set-valued next-step prediction: from the last event of each timestamp, predict the *set*
of base codes at the next distinct timestamp (permutation-invariant; removes the arbitrary
within-timestamp ordering that makes NTP partly trivial)."""
import torch, torch.nn as nn, torch.nn.functional as F
from ..base import Objective, masked_mean
from ._lib import fwd


class Candidate(Objective):
    attn = "causal"

    def __init__(self, d, vocab):
        super().__init__(d, vocab)
        self.head = nn.Linear(d, vocab.n_base)
        self.register_buffer("t2b", torch.tensor(vocab.tok2base), persistent=False)

    def loss(self, model, batch, progress):
        h = fwd(model, batch, self.attn)
        t, valid, tok = batch["t"], batch["valid"], batch["tokens"]
        B, L = tok.shape
        # timestamp group ids, last-of-group positions
        newg = torch.ones_like(valid); newg[:, 1:] = t[:, 1:] != t[:, :-1]
        g = newg.long().cumsum(1) - 1                      # group index per position
        last = torch.ones_like(valid); last[:, :-1] = g[:, 1:] != g[:, :-1]
        last &= valid
        # multi-hot of codes per group, then target for group k = set of group k+1
        G = int(g.max()) + 2
        Y = torch.zeros(B, G, self.vocab.n_base, device=h.device)
        idx = (g * self.vocab.n_base + self.t2b[tok]).masked_fill(~valid, 0)
        Yf = torch.zeros(B, G * self.vocab.n_base, device=h.device)
        Yf.scatter_(1, idx, valid.float())
        Y = Yf.view(B, G, -1)
        tgt = torch.gather(Y, 1, (g + 1).clamp(max=G - 1)[..., None].expand(-1, -1, Y.shape[-1]))
        has_next = last & ((g + 1) <= (g.masked_fill(~valid, -1).max(1, keepdim=True).values))
        lg = self.head(h[has_next]).float()
        l = F.binary_cross_entropy_with_logits(lg, tgt[has_next].clamp(max=1), reduction="none").sum(-1).mean() / 10
        return l, {"set": l.item()}
