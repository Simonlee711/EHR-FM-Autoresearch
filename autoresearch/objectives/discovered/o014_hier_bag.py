"""Hierarchical x multi-horizon future bags: presence of codes at 3 levels of the code
hierarchy (level-1, level-2, base) at horizons 1h/1d/7d/30d."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from ..base import Objective
from ._lib import fwd, gather_pos, hierarchy

H = [1 / 24, 1.0, 7.0, 30.0]


class Candidate(Objective):
    attn = "causal"

    def __init__(self, d, vocab, n_pos=32):
        super().__init__(d, vocab)
        l1, l2, n1, n2 = hierarchy(vocab)
        self.register_buffer("M1", F.one_hot(torch.tensor(l1), n1).float(), persistent=False)
        self.register_buffer("M2", F.one_hot(torch.tensor(l2), n2).float(), persistent=False)
        self.heads = nn.ModuleList([nn.Linear(d, len(H) * k) for k in (n1, n2, vocab.n_base)])
        self.n_pos, self.sizes = n_pos, (n1, n2, vocab.n_base)
        self.sample_extra = self._extra

    def _extra(self, rec):
        nv = int(rec.window["valid"].sum())
        pos = rec.rng.choice(nv, size=self.n_pos, replace=nv < self.n_pos)
        t = rec.window_days[pos]
        fd = rec.days[rec.start:]; fb = rec.vocab.tok2base[rec.tokens[rec.start:]]
        lo = np.searchsorted(fd, t, side="right")
        Y = np.zeros((self.n_pos, len(H), self.vocab.n_base), bool)
        for j, hz in enumerate(H):
            hi = np.searchsorted(fd, t + hz, side="right")
            for k in range(self.n_pos):
                Y[k, j, fb[lo[k]:hi[k]]] = True
        return {"hb_pos": pos.astype(np.int64), "hb_y": Y}

    def loss(self, model, batch, progress):
        hp = gather_pos(fwd(model, batch, self.attn), batch["hb_pos"])
        yb = batch["hb_y"].float()  # B,P,H,nb
        ys = [(yb @ self.M1 > 0).float(), (yb @ self.M2 > 0).float(), yb]
        tot, logs = 0, {}
        for i, (hd, y) in enumerate(zip(self.heads, ys)):
            lg = hd(hp).float().view(*y.shape)
            l = F.binary_cross_entropy_with_logits(lg, y)
            tot = tot + l
            logs[f"lv{i}"] = l.item()
        return tot, logs
