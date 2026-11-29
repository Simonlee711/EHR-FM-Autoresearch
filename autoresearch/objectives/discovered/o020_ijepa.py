"""JEPA (I-JEPA-EHR): 4 target blocks (spans of ~24 events) are removed from the context
encoder's attention (keys invalid); a narrow 2-layer predictor gets context outputs + mask
tokens with the targets' time embeddings and predicts EMA-teacher latents of the blocks."""
import torch, torch.nn as nn, torch.nn.functional as F
from ..base import Objective
from ._lib import fwd, EMATeacher, Predictor


class Candidate(Objective):
    attn = "bidir"

    def __init__(self, d, vocab, n_blocks=4, blk=24):
        super().__init__(d, vocab)
        self.pred = Predictor(d, n_layers=2)
        self.teacher, self.nb, self.blk = EMATeacher(0.996, 0.9999), n_blocks, blk

    def _blocks(self, valid):
        B, L = valid.shape
        n = valid.sum(1)
        idx = torch.arange(L, device=valid.device)[None]
        m = torch.zeros_like(valid)
        for _ in range(self.nb):
            st = (torch.rand(B, device=valid.device) * (n - self.blk).clamp_min(1)).long() + 1
            m |= (idx >= st[:, None]) & (idx < st[:, None] + self.blk)
        return m & valid

    def loss(self, model, batch, progress):
        self.teacher.update(model, progress)
        valid = batch["valid"]
        tgt = self._blocks(valid)
        h = fwd(model, batch, self.attn, valid=valid & ~tgt)
        y = self.teacher(model, batch, self.attn)
        temb = model.backbone.time(model.backbone.time_features(batch["age"], batch["dt"]))
        p = self.pred(h, tgt, temb, valid)
        l = F.mse_loss(F.layer_norm(p[tgt].float(), (p.shape[-1],)), F.layer_norm(y[tgt], (y.shape[-1],)))
        return l, {"ijepa": l.item()}
