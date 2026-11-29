"""Cross-window JEPA: from the current window (bidir, MEM-masked) a predictor regresses the EMA
teacher's pooled latent of the NEXT window of the same patient (plus the log time gap to it).
Latent trajectory forecasting without contrastive negatives."""
import torch, torch.nn as nn, torch.nn.functional as F
from ..base import Objective
from ..components import MaskedEvent
from ._lib import fwd, pool, EMATeacher
from .o041_past_future_clip import next_window


class Candidate(Objective):
    attn = "bidir"

    def __init__(self, d, vocab, w=1.0):
        super().__init__(d, vocab)
        self.mem = MaskedEvent(d, vocab, rate=0.15)
        self.pred = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.teacher, self.w, self.gen = EMATeacher(0.996, 0.9999), w, None
        self.sample_extra = next_window

    def loss(self, model, batch, progress):
        if self.gen is None:
            self.gen = torch.Generator(device=batch["tokens"].device).manual_seed(0)
        self.teacher.update(model, progress)
        b = self.mem.corrupt(batch, self.gen)
        h = fwd(model, b, self.attn)
        l1, lg = self.mem(h, b, model)
        has = batch["w2_has"]
        if has.sum() < 2:
            return l1, lg
        w2 = {"tokens": batch["w2_tokens"], "age": batch["w2_age"], "dt": batch["w2_dt"], "valid": batch["w2_valid"]}
        y = pool(self.teacher(model, w2, self.attn), batch["w2_valid"])
        y = F.layer_norm(y, y.shape[-1:])
        v = batch["valid"]
        last = h[torch.arange(h.shape[0], device=h.device), v.sum(1) - 1]
        p = self.pred(torch.cat([last, pool(h, v)], -1)).float()
        l2 = F.mse_loss(p[has], y[has])
        return l1 + self.w * l2, {**lg, "wj": l2.item()}
