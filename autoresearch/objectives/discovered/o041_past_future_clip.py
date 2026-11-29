"""Temporal contrastive (past/future CLIP): encode the current window and the immediately
following window of the same patient; InfoNCE between pooled past and pooled future
(+ MEM). Learns representations predictive of the patient's next trajectory segment."""
import numpy as np, torch, torch.nn as nn
from ..base import Objective
from ..components import MaskedEvent
from ._lib import fwd, pool, info_nce


def next_window(rec, L=512):
    st = rec.end; n = len(rec.tokens)
    en = min(st + L - 1, n)
    out = {"w2_tokens": np.zeros(L, np.int64), "w2_age": np.zeros(L, np.float32), "w2_dt": np.zeros(L, np.float32),
           "w2_valid": np.zeros(L, bool), "w2_has": np.array(en > st)}
    out["w2_tokens"][0] = rec.window["tokens"][0]; out["w2_valid"][0] = True
    if en > st:
        tok, day = rec.tokens[st:en], rec.days[st:en]
        birth = rec.window_days[0] - rec.window["age"][0] * 365.25
        k = len(tok) + 1
        out["w2_tokens"][1:k] = tok
        df = np.concatenate([[day[0]], day])
        out["w2_age"][:k] = (df - birth) / 365.25; out["w2_dt"][1:k] = np.maximum(np.diff(df), 0) * 24
        out["w2_valid"][:k] = True
    return out


class Candidate(Objective):
    attn = "bidir"

    def __init__(self, d, vocab, w=0.5):
        super().__init__(d, vocab)
        self.mem = MaskedEvent(d, vocab, rate=0.15)
        self.pp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 128))
        self.pf = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 128))
        self.w, self.gen = w, None
        self.sample_extra = next_window

    def loss(self, model, batch, progress):
        if self.gen is None:
            self.gen = torch.Generator(device=batch["tokens"].device).manual_seed(0)
        b = self.mem.corrupt(batch, self.gen)
        h = fwd(model, b, self.attn)
        l1, lg = self.mem(h, b, model)
        has = batch["w2_has"]
        if has.sum() < 4:
            return l1, lg
        h2 = model(tokens=batch["w2_tokens"], age=batch["w2_age"], dt=batch["w2_dt"], valid=batch["w2_valid"], attn=self.attn)
        l2 = info_nce(self.pp(pool(h, batch["valid"]))[has], self.pf(pool(h2, batch["w2_valid"]))[has])
        return l1 + self.w * l2, {**lg, "pf": l2.item()}
