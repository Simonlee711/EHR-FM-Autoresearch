"""Denoising (ELECTRA-style replaced-event detection): 15% of events are replaced by events
sampled from elsewhere in the batch (empirical distribution); predict for every event whether
it is original, plus light MEM on [MASK]ed 5%. Dense signal on all positions."""
import torch, torch.nn as nn, torch.nn.functional as F
from ..base import Objective, masked_mean
from ._lib import fwd


class Candidate(Objective):
    attn = "bidir"

    def __init__(self, d, vocab, rate=0.15, mrate=0.05):
        super().__init__(d, vocab)
        self.disc = nn.Linear(d, 1)
        self.mem = nn.Linear(d, vocab.size)
        self.rate, self.mrate, self.gen = rate, mrate, None

    def loss(self, model, batch, progress):
        tok, valid = batch["tokens"], batch["valid"]
        if self.gen is None:
            self.gen = torch.Generator(device=tok.device).manual_seed(0)
        r = torch.rand(tok.shape, device=tok.device, generator=self.gen)
        cand = valid.clone(); cand[:, 0] = False
        rep = (r < self.rate) & cand
        msk = (r >= self.rate) & (r < self.rate + self.mrate) & cand
        pool_tok = tok[cand]
        new = tok.clone()
        new[rep] = pool_tok[torch.randint(len(pool_tok), (int(rep.sum()),), device=tok.device, generator=self.gen)]
        changed = new != tok
        new[msk] = self.vocab.MASK
        h = fwd(model, batch, self.attn, tokens=new)
        ld = masked_mean(F.binary_cross_entropy_with_logits(self.disc(h).squeeze(-1).float(), changed.float(), reduction="none"), cand)
        lm = F.cross_entropy(self.mem(h[msk]).float(), tok[msk]) if msk.any() else h.sum() * 0
        return 10 * ld + lm, {"rtd": ld.item(), "mem": lm.item()}
