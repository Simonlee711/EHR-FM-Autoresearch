"""Value-aware time-to-event ("physiology forecasting"): for each measurement concept, predict
the decile of its NEXT observed value (10-way, 70 concepts) plus MOTOR TTE over codes.
Hypothesis: forecasting physiology trajectories encodes acuity better than code presence."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from ..base import Objective
from ..components import TimeToEvent
from ._lib import fwd, gather_pos


class Candidate(Objective):
    attn = "causal"

    def __init__(self, d, vocab, n_pos=32, w_tte=1.0):
        super().__init__(d, vocab)
        mb = sorted(set(vocab.tok2base[vocab.is_meas_value]))
        self.mb = np.array(mb); self.nm = len(mb)
        self.slot = -np.ones(vocab.n_base, np.int64); self.slot[self.mb] = np.arange(self.nm)
        self.head = nn.Linear(d, self.nm * vocab.nbins)
        self.tte = TimeToEvent(d, vocab, K=256, n_pos=n_pos) if w_tte else None
        self.n_pos, self.w_tte = n_pos, w_tte
        self.sample_extra = self._extra

    def _extra(self, rec):
        out = self.tte.extra(rec) if self.tte is not None else {}
        nv = int(rec.window["valid"].sum())
        pos = rec.rng.choice(nv, size=self.n_pos, replace=nv < self.n_pos)
        t = rec.window_days[pos]
        tok = rec.tokens[rec.start:]; day = rec.days[rec.start:]
        vb = rec.vocab.value_bin[tok]; sl = self.slot[rec.vocab.tok2base[tok]]
        keep = (vb >= 0) & (sl >= 0)
        tok_d, tok_s, tok_v = day[keep], sl[keep], vb[keep]
        Y = -np.ones((self.n_pos, self.nm), np.int64)
        order = np.lexsort((tok_d, tok_s))
        ks, kd, kv = tok_s[order], tok_d[order], tok_v[order]
        BIG = 1e6
        key = ks * BIG + (kd - rec.days[rec.start])
        q = np.arange(self.nm)[None] * BIG + (t - rec.days[rec.start])[:, None]
        j = np.searchsorted(key, q.ravel(), side="right").reshape(q.shape)
        if len(key):
            jj = np.minimum(j, len(key) - 1)
            hit = (j < len(key)) & (ks[jj] == np.arange(self.nm)[None])
            Y = np.where(hit, kv[jj], -1)
        out.update({"lf_pos": pos.astype(np.int64), "lf_y": Y.astype(np.int64)})
        return out

    def loss(self, model, batch, progress):
        h = fwd(model, batch, self.attn)
        hp = gather_pos(h, batch["lf_pos"])
        lg = self.head(hp).float().view(*hp.shape[:2], self.nm, self.vocab.nbins)
        y = batch["lf_y"]
        l = F.cross_entropy(lg[y >= 0], y[y >= 0]) if (y >= 0).any() else h.sum() * 0
        logs = {"labf": l.item()}
        if self.tte is not None:
            lt, lgt = self.tte(h, batch, model); l = l + self.w_tte * lt; logs.update(lgt)
        return l, logs
