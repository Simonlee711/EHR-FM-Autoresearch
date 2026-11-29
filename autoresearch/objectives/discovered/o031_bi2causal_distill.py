"""Bidirectional-to-causal self-distillation: causal student; EMA teacher = same weights run
bidirectionally on the full window; student regresses the teacher's latent at each position
(i.e. predicts its own future-aware 'hindsight' representation), + NTP for grounding."""
import torch, torch.nn as nn, torch.nn.functional as F
from ..base import Objective, masked_mean
from ._lib import fwd, EMATeacher


class Candidate(Objective):
    attn = "causal"

    def __init__(self, d, vocab, w=1.0):
        super().__init__(d, vocab)
        self.ntp = nn.Linear(d, vocab.size)
        self.pred = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.teacher, self.w = EMATeacher(0.996, 0.9999), w

    def loss(self, model, batch, progress):
        self.teacher.update(model, progress)
        h = fwd(model, batch, self.attn)
        y = self.teacher(model, batch, "bidir")
        y = F.layer_norm(y, y.shape[-1:])
        v = batch["valid"]
        ld = masked_mean(F.mse_loss(self.pred(h).float(), y, reduction="none").mean(-1), v)
        lg = self.ntp(h[:, :-1]).float()
        ln = masked_mean(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), batch["tokens"][:, 1:].reshape(-1), reduction="none").view(h.shape[0], -1), batch["valid"][:, 1:])
        return ln + self.w * ld, {"ntp": ln.item(), "b2c": ld.item()}
