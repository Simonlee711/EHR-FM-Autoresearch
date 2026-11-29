"""JEPA/self-distillation (data2vec-EHR): student sees span-masked input, EMA teacher sees the
full window; regress the teacher's average of top-3 layer-normed block outputs at masked
positions. Teacher forward charged to the budget."""
import torch, torch.nn as nn, torch.nn.functional as F
from ..base import Objective
from ..components import MaskedEvent
from ._lib import fwd, EMATeacher


class Candidate(Objective):
    attn = "bidir"

    def __init__(self, d, vocab, rate=0.3, span=3, top_k=3, w_mem=0.0):
        super().__init__(d, vocab)
        self.masker = MaskedEvent(d, vocab, rate=rate, span=span)
        self.reg = nn.Linear(d, d)
        self.teacher, self.top_k, self.w_mem, self.gen = EMATeacher(0.999, 0.9999), top_k, w_mem, None

    def loss(self, model, batch, progress):
        if self.gen is None:
            self.gen = torch.Generator(device=batch["tokens"].device).manual_seed(0)
        self.teacher.update(model, progress)
        b = self.masker.corrupt(batch, self.gen)
        h = fwd(model, b, self.attn)
        y = self.teacher(model, batch, self.attn, top_k=self.top_k)
        m = b["mlm_mask"]
        l = F.smooth_l1_loss(self.reg(h[m]).float(), y[m], beta=1.0) if m.any() else h.sum() * 0
        logs = {"d2v": l.item()}
        if self.w_mem:
            lm, lg = self.masker(h, b, model); l = l + self.w_mem * lm; logs.update(lg)
        return l, logs
